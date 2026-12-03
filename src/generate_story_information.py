
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import laspy
import numpy as np
import shapely
from scipy.spatial import Delaunay
from shapely.geometry import Polygon, mapping
from shapely.geometry.polygon import orient

if __package__:
    from . import building_reconstruction as reconstruction
else:
    import building_reconstruction as reconstruction


SOURCE = 'building_story.las'
OUTPUT = 'building_story_information.json'
DEFAULT_TOLERANCE_M = 0.5
MAX_CHANGED_AREA_RATIO = 0.02


def read_caps(source):

    shells = {}
    with laspy.open(source) as reader:
        header = reader.header
        names = set(header.point_format.dimension_names)
        if 'story_id' not in names:
            raise ValueError('The LAS file is missing the story_id field required to identify stories.')
        for batch in reader.chunk_iterator(250_000):
            collect_caps(batch, shells)
    if not shells:
        raise ValueError('The story LAS file contains no points.')
    return header, shells


def collect_caps(batch, shells):

    if not len(batch):
        return


    ids = np.asarray(batch.story_id)
    shell_ids = np.asarray(batch.shell_id) if 'shell_id' in batch.point_format.dimension_names else ids
    starts = np.r_[0, np.flatnonzero((np.diff(ids) != 0) |
                                    (np.diff(shell_ids) != 0)) + 1, len(ids)]
    for a, b in zip(starts[:-1], starts[1:]):
        key = int(ids[a]), int(shell_ids[a])
        z = batch.Z[a:b]
        low, high = int(z.min()), int(z.max())
        if key not in shells:
            shells[key] = [low, high, []]
        state = shells[key]
        state[1] = max(state[1], high)
        if low < state[0]:
            state[0] = low
            state[2].clear()
        if low == state[0]:
            bottom = z == low
            state[2].append(np.column_stack((batch.X[a:b][bottom], batch.Y[a:b][bottom])))


def recover_cap(xy):

    if len(xy) < 3:
        raise ValueError('Too few points to recover the base of the shell.')
    mesh = Delaunay(xy)
    triangles = xy[mesh.simplices]
    a = triangles[:, 1] - triangles[:, 0]
    b = triangles[:, 2] - triangles[:, 0]
    cross = np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])

    lengths = np.linalg.norm
    keep = (lengths(a, axis=1)*lengths(b, axis=1)*lengths(a-b, axis=1)
            <= 2*cross*reconstruction.SPACING*1.05)

    neighbors = mesh.neighbors
    exposed = keep[:, None] & ((neighbors < 0) | ~keep[np.maximum(neighbors, 0)])
    face, side = np.where(exposed)
    if not len(face):
        raise ValueError('No closed footprint could be recovered from the base.')
    indices = mesh.simplices[face[:, None], (side[:, None] + [1, 2]) % 3]
    geom = shapely.build_area(shapely.multilinestrings(shapely.linestrings(xy[indices])))
    if geom.is_empty or not geom.is_valid or geom.geom_type not in ('Polygon', 'MultiPolygon'):
        raise ValueError('Could not recover the story base. Check that the base sampling is complete.')


    return fill_interior_holes(geom)


def fill_interior_holes(geom):
    return shapely.union_all([Polygon(p.exterior) for p in reconstruction._polygon_parts(geom)])


def edge_count(geom):
    return sum(len(r.coords)-1 for p in reconstruction._polygon_parts(geom)
               for r in (p.exterior, *p.interiors))


def topology(geom):
    return sorted(len(p.interiors) for p in reconstruction._polygon_parts(geom))


def simplify_floor(footprints, tolerance):

    original_union = shapely.union_all(footprints)
    result = list(footprints)
    used = []
    radii = sorted(set(np.linspace(0, tolerance, 25)[1:]) |
                   {tolerance/2**i for i in range(1, 11)}, reverse=True)
    for index, polygon in enumerate(footprints):
        best = (edge_count(polygon), 0.)
        chosen_radius = 0.
        for radius in radii:
            if radius < .001:
                continue
            candidate = polygon.simplify(radius, preserve_topology=True)
            error = polygon.symmetric_difference(candidate).area
            score = (edge_count(candidate), error)
            if (score >= best or not candidate.is_valid or topology(candidate) != topology(polygon)
                    or error > MAX_CHANGED_AREA_RATIO*polygon.area):
                continue
            proposed = result[:index]+[candidate]+result[index+1:]
            merged = shapely.union_all(proposed)
            if (topology(merged) != topology(original_union)
                    or sum(p.area for p in proposed)-merged.area >= 1e-7):
                continue
            result[index], best, chosen_radius = candidate, score, radius
        used.append(chosen_radius)
    return result, max(used, default=0.)


def export_geometry(geom):

    geom = fill_interior_holes(geom)

    parts = [orient(p, sign=1.) for p in reconstruction._polygon_parts(geom)]
    result = parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)
    return mapping(result)


def generate_story_information(source, tolerance=DEFAULT_TOLERANCE_M, force=False, cap_data=None):
    source = Path(source)
    if source.is_dir():
        source = source/SOURCE
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Simplification tolerance must be a finite, nonnegative number.')
    target = source.with_name(OUTPUT)
    if target.is_file() and not force:
        print(f'[Skip] Found existing {target.name}')
        return target
    def signature():
        stat = source.stat()
        return dict(source=source.name, size=stat.st_size,
                    mtime_ns=stat.st_mtime_ns, tolerance_m=tolerance)
    stamp = signature()
    if cap_data and cap_data.get('shells'):
        header, caps = cap_data['header'], cap_data['shells']
    else:
        header, caps = read_caps(source)


    floors = {}
    recovered = {}
    for (story, shell), (low, high, chunks) in sorted(caps.items()):
        if high <= low:
            raise ValueError(f'Invalid height for shell {shell} in story {story}.')
        floor = floors.setdefault(story, dict(low=low, high=high, shells=[]))
        floor['low'] = min(floor['low'], low)
        floor['high'] = max(floor['high'], high)
        xy = np.unique(np.concatenate(chunks), axis=0)*header.scales[:2]
        key = hashlib.sha256(xy.tobytes()).digest()
        if key not in recovered:
            recovered[key] = recover_cap(xy)
        footprint = recovered[key]
        floor['shells'].append((shell, low, high, footprint))
    base = min(f['low'] for f in floors.values())
    base_z = base*header.scales[2]+header.offsets[2]
    data = dict(building_id=source.parent.name, units='m', story_count=len(floors),
                coordinate_origin_m=[*header.offsets[:2], base_z],
                coordinate_system='Local XY and Z in metres; add coordinate_origin_m to recover LAS coordinates.',
                max_changed_area_ratio=MAX_CHANGED_AREA_RATIO, stories=[], export_signature=stamp)
    all_polygons = []
    for story, floor in floors.items():
        low = (floor['low']-base)*header.scales[2]
        high = (floor['high']-base)*header.scales[2]
        original = [entry[3] for entry in floor['shells']]
        groups = {}
        for index, (_, bottom, top, _) in enumerate(floor['shells']):
            groups.setdefault((bottom, top), []).append(index)
        simple, radius = list(original), 0.
        for indices in groups.values():
            revised, used = simplify_floor([original[index] for index in indices], tolerance)
            for index, geometry in zip(indices, revised):
                simple[index] = geometry
            radius = max(radius, used)
        for index, a in enumerate(floor['shells']):
            for j, b in enumerate(floor['shells'][:index]):
                if min(a[2], b[2]) > max(a[1], b[1]) and simple[index].intersection(simple[j]).area > 1e-7:
                    raise ValueError(f'Story {story} contains shells that overlap in 3D.')
        shells = []
        for (shell, bottom, top, before), after in zip(floor['shells'], simple):
            record = dict(shell_id=shell, footprint=export_geometry(after),
                          area_m2=after.area, sampled_area_m2=before.area,
                          changed_area_ratio=before.symmetric_difference(after).area/before.area,
                          edges_before=edge_count(before), edges_after=edge_count(after))
            if (bottom, top) != (floor['low'], floor['high']):
                record.update(bottom_z_m=(bottom-base)*header.scales[2],
                              top_z_m=(top-base)*header.scales[2],
                              height_m=(top-bottom)*header.scales[2])
            shells.append(record)
        data['stories'].append(dict(story_id=story, bottom_z_m=low, top_z_m=high,
                                    height_m=high-low, simplification_tolerance_m=radius, shells=shells))
        all_polygons.extend(simple)
    data['building_footprint'] = export_geometry(shapely.union_all(all_polygons))
    with TemporaryDirectory(dir=target.parent) as work:
        tmp = Path(work)/target.name
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        if signature() != stamp:
            raise RuntimeError('The story LAS file changed during export. Run the export again.')
        os.replace(tmp, target)
    edges_before = sum(shell['edges_before'] for floor in data['stories'] for shell in floor['shells'])
    edges_after = sum(shell['edges_after'] for floor in data['stories'] for shell in floor['shells'])
    print(f'Stories exported: {len(floors)}. Footprint edge count: {edges_before} before and {edges_after} after simplification. Output: {target}')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Path to building_story.las or its containing directory')
    parser.add_argument('--tolerance', type=float, default=DEFAULT_TOLERANCE_M, help='Maximum simplification tolerance in metres')
    parser.add_argument('--force', action='store_true', help='Regenerate the existing story information JSON')
    args = parser.parse_args()
    generate_story_information(args.source, args.tolerance, force=args.force)
