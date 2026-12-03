
import argparse
import copy
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import laspy
import numpy as np
import shapely
from scipy import ndimage as ndi
from shapely import affinity
from shapely.geometry import Polygon, mapping

if __package__:
    from .geometry_utils import grid_footprints
    from .delete_trees import voxel_components
    from .rectangle_footprint import fit_projection
else:
    from geometry_utils import grid_footprints
    from delete_trees import voxel_components
    from rectangle_footprint import fit_projection


ROOFTOP_FRAGMENT_RULE = {
    'max_total_area_ratio': 0.20,
    'max_contour_area_ratio': 0.05,
    'min_significant_area_m2': 50.0,
    'tower_persistence_m': 3.0,
}
SPACING = 0.1
SEGMENT_HEIGHT_M = 0.5
MAX_PROTRUSION_WIDTH_M = 2.0
MIN_PROJECTION_HITS = 5
MAX_UPPER_CONTOURS = 3
MIN_UPPER_AREA_M2 = 1.0
MIN_UPPER_AREA_RATIO = 0.10
FACE_GRAY = 200 * 257
EDGE_GRAY = 45 * 257
SOURCE = 'building_delete_trees.las'
CALIBRATION = 'model_calibration_info.json'
OUTPUT = 'building_reconstruction.las'
METADATA = 'building_reconstruction_info.json'


def _stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _sources(root):
    return {name: _stamp(root / name) for name in (SOURCE, CALIBRATION)}


def is_building_reconstruction_current(output_dir):
    root = Path(output_dir)
    try:
        info = json.loads((root / METADATA).read_text(encoding='utf-8'))
        if not (info['sources'] == _sources(root)
                and info['output'] == _stamp(root / OUTPUT)):
            return False
        if 'rooftop_fragment_rule' in info:
            rule = info['rooftop_fragment_rule']
            return isinstance(rule, dict) and all(
                rule.get(key) == value for key, value in ROOFTOP_FRAGMENT_RULE.items()
            )

        layers = info['layers']
        geometries = [shapely.geometry.shape(row['footprint_grid'])
                      if row.get('footprint_grid') else Polygon() for row in layers]
        cuts = [row['z_min'] for row in layers] + [layers[-1]['z_max']]
        _, report = _filter_rooftop_fragments(geometries, cuts, ROOFTOP_FRAGMENT_RULE, log=False)
        return not report['applied']
    except (OSError, TypeError, KeyError, ValueError, IndexError, shapely.errors.GEOSException):
        return False


def _segment_edges(ground, top):

    if not np.isfinite([ground, top]).all() or top <= ground:
        raise ValueError('Could not determine a valid building elevation range.')
    cuts = ground + np.arange(math.ceil((top-ground) / SEGMENT_HEIGHT_M)) * SEGMENT_HEIGHT_M
    edges = np.r_[ground, cuts[1:][cuts[1:] < top - 1e-8], top]
    return edges


def _polygon_parts(geometry):
    if geometry.geom_type == 'Polygon' and not geometry.is_empty:
        yield geometry
    elif geometry.geom_type in ('MultiPolygon', 'GeometryCollection'):
        for child in geometry.geoms:
            yield from _polygon_parts(child)


def _boundary_samples(geometry):

    samples, corners = [], []
    for poly in _polygon_parts(geometry):
        for ring in (poly.exterior, *poly.interiors):
            vertices = np.asarray(ring.coords)
            for a, b in zip(vertices[:-1], vertices[1:]):
                n = max(1, math.ceil(np.linalg.norm(b - a) - 1e-9))
                samples.append(np.linspace(a, b, n, endpoint=False))
                corners.append(np.arange(n) == 0)
    return np.vstack(samples), np.concatenate(corners)


def _unique_samples(xy, flags):

    keys, index = np.unique(np.rint(xy * 100).astype(np.int64), axis=0, return_inverse=True)
    edges = np.zeros(len(keys), dtype=bool)
    np.logical_or.at(edges, index, flags)
    return keys / 100., edges


def _colored_shell(geometry, xy_origin, z_min, z_max, include_bottom, spacing, upper):
    if z_max <= z_min or spacing <= 0:
        raise ValueError('Shell height and sampling spacing must both be positive.')
    if geometry.is_empty:
        return
    xy, corner = _boundary_samples(geometry)
    sides, corners = _unique_samples(xy, corner)
    top, top_edges = sides, np.ones(len(sides), dtype=bool)
    if upper is not None and not upper.is_empty:
        upper_xy, upper_corner = _boundary_samples(upper)
        xy = np.vstack((xy, upper_xy))
        ledges = geometry.boundary.symmetric_difference(upper.boundary)
        visible = shapely.dwithin(ledges, shapely.points(xy), 1e-7)
        top, top_edges = _unique_samples(xy, np.r_[corner, upper_corner] | visible)


    xmin, ymin, xmax, ymax = geometry.bounds
    y = np.arange(math.ceil(ymin), math.floor(ymax) + 1)
    width = math.ceil(ymax) - math.floor(ymin) + 1
    shapely.prepare(geometry)
    intervals = max(1, math.ceil((z_max - z_min) / spacing - 1e-8))
    for level in range(0 if include_bottom else 1, intervals+1):
        z = z_max if level == intervals else z_min + (z_max - z_min) * level / intervals
        border, flags = (top, top_edges) if level == intervals else (sides, corners)
        if level in (0, intervals):
            on_grid = border[(border == np.rint(border)).all(axis=1)].astype(np.int64)
            occupied = on_grid[:, 0] * width + on_grid[:, 1]
            chunk = max(1, 100_000 // max(1, len(y)))
            for start in range(math.ceil(xmin), math.floor(xmax)+1, chunk):
                x = np.arange(start, min(start + chunk, math.floor(xmax)+1))
                i, j = np.where(shapely.contains_xy(geometry, x[:, None], y))
                grid = np.column_stack((x[i], y[j]))
                grid = grid[~np.isin(grid[:, 0] * width + grid[:, 1], occupied)]
                if len(grid):
                    yield np.column_stack((xy_origin + grid*spacing, np.full(len(grid), z))), np.zeros(len(grid), bool)
        if level == 0:
            flags = np.ones(len(border), dtype=bool)
        yield np.column_stack((xy_origin + border*spacing, np.full(len(border), z))), flags


def iter_shell_points(mask, xy_origin, z_min, z_max, include_bottom=True, spacing=SPACING):

    geometry = shapely.union_all(grid_footprints(np.flatnonzero(mask.T), mask.shape[0]))
    for coords, _ in _colored_shell(geometry, xy_origin, z_min, z_max, include_bottom, spacing, None):
        yield coords


def _remove_narrow_voxel_regions(poly):



    poly = Polygon(poly.exterior)
    low = np.floor(poly.bounds[:2]).astype(np.int64)
    high = np.ceil(poly.bounds[2:]).astype(np.int64)
    nx, ny = map(int, high-low)
    if nx <= 0 or ny <= 0:
        return Polygon()
    if nx*ny > 8_000_000:
        raise ValueError('The 0.1 m voxel grid for narrow-region filtering exceeds 8 million cells.')
    inside = np.zeros((nx, ny), dtype=bool)
    core = np.zeros_like(inside)
    radius_m = MAX_PROTRUSION_WIDTH_M/2
    shapely.prepare(poly)
    for start in range(0, nx*ny, 250_000):
        indices = np.arange(start, min(start+250_000, nx*ny))
        i, j = np.divmod(indices, ny)
        x, y = low[0]+i+.5, low[1]+j+.5
        valid = shapely.contains_xy(poly, x, y)
        inside[i, j] = valid
        if valid.any():
            distance_m = shapely.distance(shapely.points(x[valid], y[valid]), poly.exterior)*SPACING
            core[i[valid], j[valid]] = distance_m > radius_m+1e-8
    if not core.any():
        return Polygon()


    expanded = inside & (ndi.distance_transform_edt(~core, sampling=SPACING) <= radius_m+1e-8)
    parts = grid_footprints(np.flatnonzero(expanded.T), nx)
    return affinity.translate(shapely.union_all(parts), xoff=float(low[0]), yoff=float(low[1]))


def _remove_narrow_regions(poly):

    radius = MAX_PROTRUSION_WIDTH_M/(2*SPACING)+1e-8
    try:
        core = poly.buffer(-radius, join_style='mitre')
        if not core.is_valid or not np.isfinite(shapely.get_coordinates(core)).all():
            raise ValueError('Buffer erosion returned invalid geometry.')
        if core.is_empty:
            return Polygon()
        opened = core.buffer(radius, join_style='mitre').intersection(poly)
        if not opened.is_valid or not np.isfinite(shapely.get_coordinates(opened)).all():
            raise ValueError('Buffer dilation returned invalid geometry.')
        return opened
    except (shapely.errors.GEOSException, ValueError, FloatingPointError, OverflowError) as error:
        print(f'[Narrow-region filter] Buffer operation failed. Falling back to voxel distances: {error}')
        return _remove_narrow_voxel_regions(poly)


def _select_contours(geometry, lower):

    parts = []
    for poly in _polygon_parts(geometry):
        opened = _remove_narrow_regions(poly)
        if lower is not None:
            opened = opened.intersection(lower)
        parts.extend(p.normalize().simplify(1e-8) for p in _polygon_parts(opened))
    if lower is None:
        return max(parts, key=lambda p: p.area, default=Polygon())
    min_area = round(MIN_UPPER_AREA_M2 / SPACING**2)
    parts.sort(key=lambda p: -p.area)
    if not parts:
        return Polygon()
    threshold = max(min_area, parts[0].area * MIN_UPPER_AREA_RATIO)
    return shapely.union_all([p for p in parts[:MAX_UPPER_CONTOURS] if p.area >= threshold])


def _rooftop_contour_persistence(geometries, cuts, first, last, min_area):

    previous = []
    longest = 0.0
    for i in range(first, last + 1):
        current = []
        for poly in _polygon_parts(geometries[i]):
            if poly.area * SPACING**2 < min_area - 1e-8:
                continue
            starts = [start for lower, start in previous
                      if poly.intersection(lower).area >= 0.5 * poly.area]
            start = min(starts, default=cuts[i])
            current.append((poly, start))
            longest = max(longest, float(cuts[i + 1] - start))
        previous = current
    return longest


def _filter_rooftop_fragments(geometries, cuts, rule, log=True):






    report = dict(applied=False, removed_layer_indices=[])
    if rule is None:
        return geometries, report
    active = [i for i, geometry in enumerate(geometries) if not geometry.is_empty]
    if not active:
        report['reason'] = 'no_contours'
        return geometries, report
    reference_area = max(geometries[i].area for i in active)
    last = active[-1]
    first = last + 1
    for i in reversed(active):
        geometry = geometries[i]
        parts = list(_polygon_parts(geometry))
        if (geometry.area > reference_area * rule['max_total_area_ratio'] + 1e-8
                or max(p.area for p in parts) > reference_area * rule['max_contour_area_ratio'] + 1e-8):
            break
        first = i
    report['reference_area_m2'] = float(reference_area * SPACING**2)
    if first > last or first == active[0]:
        report['reason'] = 'no_small_terminal_group'
        return geometries, report
    report.update(candidate_z_min=float(cuts[first]), candidate_z_max=float(cuts[last + 1]),
                  candidate_height_m=float(cuts[last + 1] - cuts[first]))
    persistence = _rooftop_contour_persistence(geometries, cuts, first, last,
                                              rule['min_significant_area_m2'])
    report['longest_significant_contour_height_m'] = persistence
    if persistence >= rule['tower_persistence_m'] - 1e-8:
        report['reason'] = 'persistent_tower_present'
        return geometries, report
    filtered = list(geometries)
    removed = [i for i in active if i >= first]
    for i in removed:
        filtered[i] = Polygon()
    report.update(applied=True, reason='small_fragmented_terminal_group',
                  removed_layer_indices=[i + 1 for i in removed],
                  removed_shell_volume_m3=float(sum(geometries[i].area * SPACING**2
                                                    * (cuts[i+1]-cuts[i]) for i in removed)))
    if log:
        print(f'[Rooftop fragment filter] Removed layers between {cuts[first]:.3f} and {cuts[last+1]:.3f} m. '
              f'Layers removed: {len(removed)}. Each footprint covered at most '
              f'{rule["max_contour_area_ratio"]:.0%} of the main building area. Each layer covered at most '
              f'{rule["max_total_area_ratio"]:.0%} of that area. The longest footprint persisted for only {persistence:.3f} m. '
              'Kept the footprints below the removed layers.')
    return filtered, report


def _write_shells(path, points, source_header, cuts, rooftop_fragment_rule=ROOFTOP_FRAGMENT_RULE,
                  rooftop_fragment_report=None):

    order = np.argsort(points[:, 2], kind='stable')
    ordered_z = points[order, 2]
    starts = np.searchsorted(ordered_z, cuts, side='right')
    starts[0] = np.searchsorted(ordered_z, cuts[0], side='left')
    xy = points[order[starts[0]:], :2]
    origin = xy.min(axis=0)
    shape = tuple(int(x) for x in np.floor((xy.max(axis=0)-origin) / SPACING + 1e-7) + 1)
    del xy
    if math.prod(shape) > 8_000_000:
        raise ValueError('The 0.1 m projection grid exceeds 8 million cells. Check the coordinate units or crop the input to one building.')
    header = laspy.LasHeader(point_format=2, version='1.4')
    header.scales = np.full(3, .001)
    header.offsets = np.r_[origin, cuts[0]]
    header.vlrs = copy.deepcopy([v for v in source_header.vlrs if v.user_id == 'LASF_Projection'])
    header.global_encoding.wkt = source_header.global_encoding.wkt


    global_hits = np.zeros(shape, dtype=np.int64)
    for start in range(int(starts[0]), int(starts[-1]), 250_000):
        batch = points[order[start:min(start+250_000, int(starts[-1]))]]
        cells = np.floor((batch[:, :2]-origin) / SPACING + 1e-7).astype(np.int64)
        np.add.at(global_hits, (cells[:, 0], cells[:, 1]), 1)
    valid_xy = global_hits >= MIN_PROJECTION_HITS
    print(f'[Global projection filter] Occupied XY grid cells: {np.count_nonzero(global_hits)}. '
          f'Cells retained with at least {MIN_PROJECTION_HITS} hits: {np.count_nonzero(valid_xy)}.')
    del global_hits
    hits = np.zeros(shape, dtype=bool)
    candidates = []
    projection_counts = []
    retained_counts = []
    for layer in reversed(range(len(cuts)-1)):
        segment = points[order[starts[layer]:starts[layer+1]]]
        xy_cells = np.floor((segment[:, :2]-origin) / SPACING + 1e-7).astype(np.int64)
        hits[xy_cells[:, 0], xy_cells[:, 1]] = True

        projected = hits & valid_xy
        cell_count = int(np.count_nonzero(projected))

        if retained_counts and cell_count == retained_counts[-1]:
            fitted = candidates[-1]
        else:
            fitted = fit_projection(projected)
        candidates.append(fitted)
        projection_counts.append(int(np.count_nonzero(hits)))
        retained_counts.append(cell_count)

    geometries = []
    lower = None
    while candidates:
        lower = _select_contours(candidates.pop(), lower)
        geometries.append(lower)
    unfiltered = geometries
    geometries, filter_report = _filter_rooftop_fragments(geometries, cuts, rooftop_fragment_rule)
    if rooftop_fragment_report is not None:
        rooftop_fragment_report.update(filter_report)
    removed_indices = set(filter_report['removed_layer_indices'])
    stats = []
    with laspy.open(path, mode='w', header=header) as writer:
        for layer in range(len(cuts)-1):
            low, high = cuts[layer:layer+2]
            geometry = geometries[layer]
            count = 0
            if not geometry.is_empty:
                for coords, edges in _colored_shell(geometry, origin, low, high,
                                                   True, SPACING, None):
                    records = laspy.ScaleAwarePointRecord.zeros(len(coords), header=header)
                    records.x, records.y, records.z = coords.T
                    gray = np.where(edges, EDGE_GRAY, FACE_GRAY).astype(np.uint16)
                    records.red = records.green = records.blue = gray
                    writer.write_points(records)
                    count += len(coords)
            parts = list(_polygon_parts(geometry))
            stats.append(dict(index=layer+1, z_min=low, z_max=high, input_points=int(starts[layer+1]-starts[layer]),
                              footprint_grid=mapping(geometry) if parts else None,
                              projected_xy_cells=projection_counts.pop(),
                              retained_xy_cells=retained_counts.pop(),
                              contour_count=len(parts), exterior_edge_counts=[len(p.exterior.coords)-1 for p in parts],
                              area_m2=round(geometry.area * SPACING**2, 2),
                              contour_points=count, shell_points=count))
            if layer+1 in removed_indices:
                stats[-1].update(rooftop_fragment_removed=True,
                                 unfiltered_area_m2=round(unfiltered[layer].area * SPACING**2, 2),
                                 unfiltered_contour_count=len(list(_polygon_parts(unfiltered[layer]))))
    if not any(row['shell_points'] for row in stats):
        raise RuntimeError(f'No reconstructible footprint remains after applying a global minimum of {MIN_PROJECTION_HITS} hits per projected cell, rectangular trimming, and a '
                           f'{MAX_PROTRUSION_WIDTH_M:g} m width filter.')
    return stats


def _main_component(points):
    _, inverse, labels, sizes = voxel_components(points)
    if len(sizes) == 1:
        return points
    return points[labels[inverse] == sizes.argmax()]


def run_building_reconstruction(output_dir, las=None, source_data=None):
    root = Path(output_dir)
    target = root / OUTPUT
    if is_building_reconstruction_current(root):
        return target
    sources = _sources(root)
    calibration = json.loads((root / CALIBRATION).read_text(encoding='utf-8'))
    ground = float(calibration['ground_z'])
    if not math.isfinite(ground) or calibration.get('ground_reference_coordinate_system', 'output_las') != 'output_las':
        raise ValueError('A valid ground_z in the calibrated LAS coordinate system is required.')
    if las is None:
        las = laspy.read(root / SOURCE)
    if source_data is not None:
        source_data['las'] = las

    points = np.column_stack((las.x, las.y, las.z))
    original_header = las.header
    del las
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('building_delete_trees.las contains no usable finite coordinates.')
    input_count = len(points)
    points = _main_component(points)
    cuts = _segment_edges(ground, float(points[:, 2].max()))
    with TemporaryDirectory(dir=root) as work:
        tmp = Path(work)
        rooftop_report = {}
        layers = _write_shells(tmp / OUTPUT, points, original_header, cuts,
                               ROOFTOP_FRAGMENT_RULE, rooftop_report)
        if _sources(root) != sources:
            raise RuntimeError('Upstream inputs changed during reconstruction. Run reconstruction again.')
        info = dict(spacing_m=SPACING, sources=sources, output=_stamp(tmp / OUTPUT),
                    disconnected_points_removed=input_count - len(points), min_projection_hits=MIN_PROJECTION_HITS,
                    projection_filter_scope='global_once',
                    max_protrusion_width_m=MAX_PROTRUSION_WIDTH_M,
                    narrow_region_filter='buffer_opening_with_voxel_distance_fallback',
                    narrow_region_core_distance_m=MAX_PROTRUSION_WIDTH_M/2,
                    narrow_region_expansion_m=MAX_PROTRUSION_WIDTH_M/2,
                    segmentation='fixed_height', segment_height_m=SEGMENT_HEIGHT_M,
                    output_geometry='closed_segment_shells',
                    vertical_extrusion=True, interior_points=False,
                    ground_z=ground, layers=layers)
        info.update(rooftop_fragment_rule=ROOFTOP_FRAGMENT_RULE, rooftop_fragment_filter=rooftop_report)
        (tmp / METADATA).write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False),
                                    encoding='utf-8')
        os.replace(tmp / OUTPUT, target)
        os.replace(tmp / METADATA, root / METADATA)
    print(f"Height segments: {len(layers)}. Segments with footprints: {sum(s['contour_count'] > 0 for s in layers)}. "
          f"Shell points written: {sum(s['shell_points'] for s in layers)}. Output: {target}")
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path, help='Output directory containing building_delete_trees.las and calibration metadata')
    run_building_reconstruction(parser.parse_args().output_dir)
