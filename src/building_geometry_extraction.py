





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
from shapely.geometry import shape

if __package__:
    from . import building_reconstruction as reconstruction
    from .building_config import get_building_information, config_path
else:
    import building_reconstruction as reconstruction
    from building_config import get_building_information, config_path


OUTPUT = 'building_story.las'
MIN_CONTOUR_AREA_M2 = 50.0
MIN_MERGE_AREA_RATIO = .95
MIN_STORY_HEIGHT_M = 3.0
VLR_USER, VLR_ID = 'uav_bim_bem', 1
EPS = 1e-7


def configured_story_count(input_las):
    information = get_building_information(input_las)
    return information['story_number'] if information else None


def _adjacent(lower, upper):
    return math.isclose(lower['z_max'], upper['z_min'], rel_tol=0, abs_tol=EPS)


def retained_layers(layers, spacing):

    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError('The original footprint sampling spacing must be a valid positive number.')
    result = []
    previous_high = -math.inf
    for position, layer in enumerate(sorted(layers, key=lambda s: s['z_min']), 1):
        low, high = float(layer['z_min']), float(layer['z_max'])
        if not np.isfinite([low, high]).all() or high <= low or low < previous_high-EPS:
            raise ValueError('Original height segments have invalid elevations or overlap.')
        previous_high = high
        if not layer.get('contour_count', 0):
            continue
        if not layer.get('footprint_grid'):
            raise ValueError('footprint_grid is missing. Regenerate the reconstruction LAS and its footprint metadata.')
        geometry = shape(layer['footprint_grid'])
        if not geometry.is_valid:
            raise ValueError('The original reconstructed footprint is invalid.')
        parts = []
        for poly in reconstruction._polygon_parts(geometry):
            area = poly.area * spacing**2
            if area >= MIN_CONTOUR_AREA_M2-EPS:
                parts.append(poly)
            else:
                print(f'[Removed small footprint] Elevation: {low:.3f}-{high:.3f} m. Area: {area:.2f} m2.')
        if parts:
            result.append(dict(index=layer.get('index', position), z_min=low, z_max=high, parts=parts))
    if not result:
        raise ValueError(f'No valid footprint of at least {MIN_CONTOUR_AREA_M2:g} m2 remains after area filtering.')
    return result


def merge_contour_tracks(bands, diagnostics=None):

    nodes, groups = [], {}
    for band in bands:
        row = []
        for geometry in band['parts']:
            key = len(groups)
            group = dict(z_min=band['z_min'], z_max=band['z_max'], geometry=geometry)
            groups[key] = group
            row.append(dict(key=key, geometry=geometry))
        nodes.append(row)
    decisions = []
    for i in range(len(bands)-1):
        if not _adjacent(bands[i], bands[i+1]):
            continue
        below, above = nodes[i], nodes[i+1]
        links = [(j, k) for j, low in enumerate(below) for k, up in enumerate(above)
                 if low['geometry'].intersection(up['geometry']).area > EPS]
        for j, k in links:
            if sum(a == j for a, _ in links) != 1 or sum(b == k for _, b in links) != 1:
                continue
            low, up = below[j], above[k]
            ratio = up['geometry'].area/low['geometry'].area
            merged = ratio >= MIN_MERGE_AREA_RATIO-EPS
            decisions.append(dict(lower_layer_index=bands[i]['index'],
                                  upper_layer_index=bands[i+1]['index'],
                                  lower_contour_index=j+1, upper_contour_index=k+1,
                                  upper_to_lower_area_ratio=ratio, merged=merged))
            if not merged:
                continue
            lower_group = groups[low['key']]
            lower_group['z_max'] = bands[i+1]['z_max']
            lower_group['geometry'] = up['geometry']
            del groups[up['key']]
            up['key'] = low['key']
    if diagnostics is not None:
        diagnostics['adjacent_contour_decisions'] = decisions
    return list(groups.values())


def common_height_bands(tracks):

    edges = sorted({g[key] for g in tracks for key in ('z_min', 'z_max')})
    result = []
    for low, high in zip(edges[:-1], edges[1:]):
        midpoint = (low+high)/2
        parts = [g['geometry'] for g in tracks if g['z_min'] <= midpoint < g['z_max']]
        if parts:
            geometry = shapely.union_all(parts)
            result.append(dict(z_min=low, z_max=high, geometry=geometry))
    return result


def footprint_with_minimum_volume_change(bands):

    weighted_footprints = [(band['geometry'], band['z_max'] - band['z_min']) for band in bands]

    def volume_change(candidate):
        footprint = candidate['geometry']

        return math.fsum(footprint.symmetric_difference(original).area * height
                         for original, height in weighted_footprints if original is not footprint)

    return min(bands, key=volume_change)


def merge_short_bands(bands, estimate):

    groups = []
    last_group_start = 0
    i = 0
    while i < len(bands):
        start = i
        group = dict(bands[i])
        i += 1
        while True:
            height = group['z_max']-group['z_min']
            rounded = math.floor(height/estimate+.5)
            if height >= MIN_STORY_HEIGHT_M-EPS and rounded >= 1:
                if i - start > 1:
                    representative = footprint_with_minimum_volume_change(bands[start:i])
                    group['geometry'] = representative['geometry']
                    print(f'[Merged short band upward] Elevation: {group["z_min"]:.3f}-{group["z_max"]:.3f} m. '
                          f'Using the original footprint with the smallest volume change: '
                          f'{representative["z_min"]:.3f}-{representative["z_max"]:.3f} m.')
                groups.append(group)
                last_group_start = start
                break
            tower_above = (i < len(bands) and _adjacent(group, bands[i])
                           and not any(len(list(reconstruction._polygon_parts(b['geometry']))) >= 2
                                       for b in bands[:start])
                           and len(list(reconstruction._polygon_parts(group['geometry']))) == 1
                           and len(list(reconstruction._polygon_parts(bands[i]['geometry']))) >= 2)
            if tower_above:

                if groups and _adjacent(groups[-1], group):
                    representative = footprint_with_minimum_volume_change(bands[last_group_start:i])
                    lower = groups[-1]
                    lower['z_max'] = group['z_max']
                    lower['geometry'] = representative['geometry']
                    print(f'[Merged short band below tower downward] Elevation: {group["z_min"]:.3f}-{group["z_max"]:.3f} m. '
                          f'Using the original footprint with the smallest volume change: '
                          f'{representative["z_min"]:.3f}-{representative["z_max"]:.3f} m.')
                else:
                    print(f'[Removed short band below tower] Elevation: {group["z_min"]:.3f}-{group["z_max"]:.3f} m. '
                          'There was no contiguous band below.')
                break
            if i >= len(bands) or not _adjacent(group, bands[i]):
                if groups and _adjacent(groups[-1], group):

                    representative = footprint_with_minimum_volume_change(bands[last_group_start:i])
                    lower = groups[-1]
                    lower_volume = lower['geometry'].area * (lower['z_max'] - lower['z_min'])
                    short_volume = math.fsum(band['geometry'].area * (band['z_max'] - band['z_min'])
                                             for band in bands[start:i])
                    original_volume = lower_volume + short_volume
                    merged_volume = representative['geometry'].area * (group['z_max'] - lower['z_min'])

                    delete_change = short_volume / original_volume
                    merge_change = abs(merged_volume - original_volume) / original_volume
                    comparison = f'Volume change if removed: {delete_change:.2%}. Volume change if merged: {merge_change:.2%}.'
                    if delete_change < merge_change and not math.isclose(delete_change, merge_change, abs_tol=1e-12):
                        print(f'[Removed short band] Elevation: {group["z_min"]:.3f}-{group["z_max"]:.3f} m. {comparison}')
                        break
                    lower['z_max'] = group['z_max']
                    lower['geometry'] = representative['geometry']
                    print(f'[Merged short band downward] Elevation: {group["z_min"]:.3f}-{group["z_max"]:.3f} m. '
                          f'Using the original footprint from {representative["z_min"]:.3f}-{representative["z_max"]:.3f} m. '
                          f'{comparison}')
                else:
                    print(f'[Removed short band] Elevation: {group["z_min"]:.3f}-{group["z_max"]:.3f} m. '
                          'There was no contiguous band above or below.')
                break
            group['z_max'] = bands[i]['z_max']
            i += 1
    if not groups:
        raise ValueError('No band tall enough for one story remains after merging short bands upward.')
    return groups


def assign_story_counts(groups, count, estimate):

    heights = [g['z_max']-g['z_min'] for g in groups]
    bounds = [(1, math.floor(h/MIN_STORY_HEIGHT_M+EPS)) for h in heights]
    if any(low > high for low, high in bounds):
        raise ValueError('At least one band is shorter than the 3 m minimum story height.')
    minimum, maximum = sum(a for a, _ in bounds), sum(b for _, b in bounds)
    if not minimum <= count <= maximum:
        raise ValueError(f'The configured story count of {count} is incompatible with the current bands and the 3 m minimum story height. '
                         f'The retained bands can accommodate between {minimum} and {maximum} stories.')
    desired = [min(high, max(low, math.floor(h/estimate+.5)))
               for h, (low, high) in zip(heights, bounds)]

    states = {0: ((0, 0.), [])}
    for height, (low, high), target in zip(heights, bounds, desired):
        updated = {}
        for subtotal, (cost, allocations) in states.items():
            for number in range(low, min(high, count-subtotal)+1):
                total = subtotal+number
                candidate = (cost[0]+(number-target)**2,
                             cost[1]+number*(height/number-estimate)**2)
                if total not in updated or candidate < updated[total][0]:
                    updated[total] = (candidate, allocations+[number])
        states = updated
    return states[count][1]


def segment_contours(layers, count, spacing):

    if type(count) is not int or count < 1:
        raise ValueError('The story count must be a positive integer.')
    bands = retained_layers(layers, spacing)
    report = dict(configured_story_count=count, min_contour_area_m2=MIN_CONTOUR_AREA_M2,
                  min_merge_area_ratio=MIN_MERGE_AREA_RATIO,
                  index_definition='Original reconstruction layer index, starting at 1.',
                  merge_rule='Bottom-up; adjacent overlapping one-to-one contours merge when upper/lower area >= 0.95.',
                  stage='before_short_band_merging', units='m', spacing_m=spacing)
    retained = {band['index']: math.fsum(p.area for p in band['parts'])*spacing**2 for band in bands}
    rows = []
    for position, layer in enumerate(sorted(layers, key=lambda item: item['z_min']), 1):
        geometry = shape(layer['footprint_grid']) if layer.get('footprint_grid') else None
        area = geometry.area*spacing**2 if geometry is not None else 0.
        index = layer.get('index', position)
        rows.append(dict(index=index, z_min=layer['z_min'], z_max=layer['z_max'],
                         area_m2=area, retained_area_m2=retained.get(index, 0.)))
    ratios = []
    for lower, upper in zip(rows[:-1], rows[1:]):
        adjacent = _adjacent(lower, upper)
        raw_ratio = upper['area_m2']/lower['area_m2'] if lower['area_m2'] > 0 else None
        eligible = adjacent and lower['retained_area_m2'] > 0 and upper['retained_area_m2'] > 0
        filtered_ratio = upper['retained_area_m2']/lower['retained_area_m2'] if eligible else None
        ratios.append(dict(lower_layer_index=lower['index'], upper_layer_index=upper['index'],
                           boundary_z_m=lower['z_max'], lower_area_m2=lower['area_m2'],
                           upper_area_m2=upper['area_m2'], area_ratio=raw_ratio,
                           decrease_rate=1-raw_ratio if raw_ratio is not None else None,
                           retained_lower_area_m2=lower['retained_area_m2'],
                           retained_upper_area_m2=upper['retained_area_m2'],
                           retained_area_ratio=filtered_ratio, adjacent_retained=eligible))
    report.update(reconstruction_layers=rows, area_ratios=ratios)
    tracks = merge_contour_tracks(bands, diagnostics=report)
    return common_height_bands(tracks), report


def _allocate_story_bands(bands, count):
    total_height = math.fsum(g['z_max']-g['z_min'] for g in bands)
    estimate = total_height/count
    print(f'[Story height estimate] Total height after area filtering: {total_height:.3f} m. Configured stories: {count}. Estimated story height: {estimate:.3f} m.')
    groups = merge_short_bands(bands, estimate)
    counts = assign_story_counts(groups, count, estimate)
    result = []
    for group, number in zip(groups, counts):
        edges = np.linspace(group['z_min'], group['z_max'], number+1)
        print(f'[Story allocation] Elevation: {edges[0]:.3f}-{edges[-1]:.3f} m. Story count: {number}. Story height: {(edges[-1]-edges[0])/number:.3f} m.')
        result.extend((float(low), float(high), group['geometry']) for low, high in zip(edges[:-1], edges[1:]))
    if len(result) != count or any(high-low < MIN_STORY_HEIGHT_M-EPS
                                   for low, high, _ in result):
        raise RuntimeError('Story allocation did not satisfy the required story count or minimum story height.')
    return result


def allocate_stories(layers, count, spacing_m=reconstruction.SPACING):

    bands, _ = segment_contours(layers, count, spacing_m)
    return _allocate_story_bands(bands, count)


def independent_story_shells(stories, bands):

    estimate = math.fsum(b['z_max']-b['z_min'] for b in bands)/len(stories)
    result = []
    for story_id, (low, high, original) in enumerate(stories, 1):
        nodes, previous = [], []
        for band in bands:
            bottom, top = max(low, band['z_min']), min(high, band['z_max'])
            if top <= bottom+EPS:
                continue
            current = []
            for geometry in reconstruction._polygon_parts(band['geometry']):
                parents = [index for index in previous
                           if math.isclose(nodes[index]['z_max'], bottom, abs_tol=EPS)
                           and nodes[index]['geometry'].intersection(geometry).area > EPS]
                node = dict(z_min=bottom, z_max=top, geometry=geometry,
                            parents=parents, children=[])
                for index in parents:
                    nodes[index]['children'].append(len(nodes))
                current.append(len(nodes))
                nodes.append(node)
            previous = current
        terminal_heights = {node['z_max'] for node in nodes if not node['children']}
        if len(terminal_heights) < 2:
            result.append((story_id, low, high, original))
            continue
        roots = {}
        initial = [index for index, node in enumerate(nodes) if not node['parents']]
        separate_initial = len(initial) > 1
        for index, node in enumerate(nodes):
            parents = node['parents']
            if not parents:
                roots[index] = index if separate_initial or node['z_min'] > low+EPS else None
            else:
                parent = max(parents, key=lambda candidate:
                             nodes[candidate]['geometry'].intersection(node['geometry']).area)
                inherited = roots[parent]
                roots[index] = index if inherited is None and len(nodes[parent]['children']) > 1 else inherited
        groups = {}
        for index, node in enumerate(nodes):
            groups.setdefault(roots[index], []).append(node)
        for root, members in groups.items():
            bottom = min(node['z_min'] for node in members)
            top = max(node['z_max'] for node in members)
            height = top-bottom
            if root is not None and (height < MIN_STORY_HEIGHT_M-EPS
                                     or math.floor(height/estimate+.5) < 1):
                print(f'[Removed tower shorter than one story] Story: {story_id}. Elevation: {bottom:.3f}-{top:.3f} m.')
                continue
            intervals = sorted({(node['z_min'], node['z_max']) for node in members})
            candidates = [dict(z_min=a, z_max=b, geometry=shapely.union_all(
                [node['geometry'] for node in members
                 if node['z_min'] == a and node['z_max'] == b]))
                for a, b in intervals]
            representative = footprint_with_minimum_volume_change(candidates)
            result.append((story_id, bottom, top, representative['geometry']))
    return result


def _sources(root):
    return {name: reconstruction._stamp(root/name) for name in (reconstruction.OUTPUT, reconstruction.METADATA)}


def _signature(sources, count):
    return json.dumps([count, MIN_CONTOUR_AREA_M2, MIN_MERGE_AREA_RATIO,
                       MIN_STORY_HEIGHT_M, sources,
                       reconstruction._stamp(Path(__file__)),
                       reconstruction._stamp(Path(reconstruction.__file__))], sort_keys=True).encode('ascii')


def _write_shell_las(path, original, bands, spacing, signature, id_field, cap_data=None, story_ids=None):

    header = laspy.LasHeader(point_format=2, version='1.4')
    header.scales, header.offsets = np.full(3, .001), original.offsets.copy()
    header.vlrs = copy.deepcopy([v for v in original.vlrs if v.user_id == 'LASF_Projection'])
    header.global_encoding.wkt = original.global_encoding.wkt
    header.add_extra_dims([laspy.ExtraBytesParams(name=id_field, type=np.uint32),
                           laspy.ExtraBytesParams(name='shell_id', type=np.uint32)])
    header.vlrs.append(laspy.VLR(user_id=VLR_USER, record_id=VLR_ID, record_data=signature))
    if cap_data is not None:
        if __package__:
            from .generate_story_information import collect_caps
        else:
            from generate_story_information import collect_caps
        cap_data.update(header=header, shells={})
    shell_id = 0
    statistics = []
    with laspy.open(path, mode='w', header=header) as writer:
        for index, (low, high, geometry) in enumerate(bands, 1):
            output_id = story_ids[index-1] if story_ids is not None else index
            count, shells = 0, 0
            for polygon in reconstruction._polygon_parts(geometry):
                shell_id += 1
                shells += 1
                for xyz, edge in reconstruction._colored_shell(polygon, header.offsets[:2], low, high,
                                                               True, spacing, None):
                    records = laspy.ScaleAwarePointRecord.zeros(len(xyz), header=header)
                    records.x, records.y, records.z = xyz.T
                    records.red = records.green = records.blue = np.where(edge, reconstruction.EDGE_GRAY,
                                                                           reconstruction.FACE_GRAY)
                    records[id_field][:], records.shell_id[:] = output_id, shell_id
                    writer.write_points(records)
                    count += len(xyz)
                    if cap_data is not None:
                        collect_caps(records, cap_data['shells'])
            statistics.append(dict(index=output_id, z_min=low, z_max=high, height_m=high-low,
                                   area_m2=geometry.area*spacing**2, shell_count=shells, point_count=count))
    return statistics


def run_building_geometry_extraction(output_dir, input_las=None, cap_data=None):
    root = Path(output_dir)
    input_las = input_las if input_las is not None else root.name+'.las'
    count = configured_story_count(input_las)
    if count is None:
        print(f'[Skipped story allocation] Set story_number for {Path(input_las).name} in {config_path()}.')
        return None
    sources = _sources(root)
    signature = _signature(sources, count)
    target = root/OUTPUT
    if target.is_file():
        try:
            with laspy.open(target) as reader:
                if reader.header.point_count and any(v.user_id == VLR_USER and v.record_id == VLR_ID
                        and v.record_data == signature for v in reader.header.vlrs):
                    print(f'[Skip] Found existing {OUTPUT} for the configured story count of {count}.')
                    return target
        except (OSError, ValueError, laspy.errors.LaspyException):
            pass
    info = json.loads((root/reconstruction.METADATA).read_text(encoding='utf-8'))
    if info.get('output') != sources[reconstruction.OUTPUT]:
        raise ValueError('The reconstructed LAS does not match its footprint metadata. Rerun the building reconstruction stage.')
    spacing = float(info['spacing_m'])
    bands, _ = segment_contours(info['layers'], count, spacing)
    with laspy.open(root/reconstruction.OUTPUT) as reader:
        original = reader.header

    stories = _allocate_story_bands(bands, count)
    shells = independent_story_shells(stories, bands)
    with TemporaryDirectory(dir=root) as work:
        tmp = Path(work)/OUTPUT
        statistics = _write_shell_las(tmp, original,
            [(low, high, geometry) for _, low, high, geometry in shells],
            spacing, signature, 'story_id', cap_data,
            story_ids=[story_id for story_id, _, _, _ in shells])
        if sources != _sources(root) or signature != _signature(sources, configured_story_count(input_las)):
            raise RuntimeError('Inputs, source code, or the configured story count changed during story generation. Run it again.')
        os.replace(tmp, target)
    print(f'Generated {count} stories and {sum(row["shell_count"] for row in statistics)} separate closed shells. Output: {target}')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path, help='Directory containing building_reconstruction.las and its footprint metadata')
    parser.add_argument('--input', type=Path, help='Original LAS filename used to look up the configured story count')
    args = parser.parse_args()
    run_building_geometry_extraction(args.output_dir, args.input)
