import copy
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from shapely.geometry import shape
from shapely.geometry.polygon import orient

from .building_config import get_building_information, load_building_example, update_story_from_template


def convert_stories(data, building_information):
    if data.get('units') != 'm':
        raise ValueError('楼层信息单位必须为 m。')
    floors = data['stories']
    if not floors or len(floors) != data['story_count']:
        raise ValueError('楼层数量与楼层列表不一致。')
    if data['story_count'] != building_information['story_number']:
        raise ValueError('重建楼层数量与配置的 story_number 不一致。')
    building_type = building_information['building_type']
    model = copy.deepcopy(load_building_example(building_type))
    template = copy.deepcopy(model['stories'][0])
    template['spaces'] = [copy.deepcopy(template['spaces'][0])]
    ratios = [x for x in template['spaces'][0].get('wwr_lists', []) if x > 0]
    window_ratio = float(median(ratios)) if ratios else 0.0
    stories = []
    previous_top = -math.inf
    seen = set()
    for floor in sorted(floors, key=lambda item: item['bottom_z_m']):
        number = floor['story_id']
        low, high, height = (float(floor[k]) for k in ('bottom_z_m', 'top_z_m', 'height_m'))
        if (type(number) is not int or number < 1 or number in seen or
                not all(math.isfinite(z) for z in (low, high, height)) or
                height <= 0 or low < previous_top - 1e-6 or
                not math.isclose(high - low, height, rel_tol=0, abs_tol=1e-6)):
            raise ValueError(f'楼层 {number} 的编号或高度无效。')
        seen.add(number)
        previous_top = high
        groups = {}
        occupied = []
        for shell in floor['shells']:
            bottom = float(shell.get('bottom_z_m', low))
            top = float(shell.get('top_z_m', high))
            if (not all(math.isfinite(z) for z in (bottom, top)) or
                    bottom < low - 1e-6 or top > high + 1e-6 or top <= bottom):
                raise ValueError(f'楼层 {number} 的壳体高度无效。')
            geometry = shape(shell['footprint'])
            if geometry.geom_type not in ('Polygon', 'MultiPolygon') or geometry.is_empty or not geometry.is_valid:
                raise ValueError(f'楼层 {number} 的轮廓无效。')
            for other_low, other_high, other in occupied:
                if (min(top, other_high) - max(bottom, other_low) > 1e-6 and
                        geometry.intersection(other).area > 1e-7):
                    raise ValueError(f'楼层 {number} 的壳体重叠。')
            occupied.append((bottom, top, geometry))
            for poly in geometry.geoms if geometry.geom_type == 'MultiPolygon' else [geometry]:
                if poly.interiors:
                    raise ValueError(f'楼层 {number} 含内环。')
                groups.setdefault((bottom, top), []).append(poly)
        if not groups:
            raise ValueError(f'楼层 {number} 没有轮廓。')
        for part, ((bottom, top), polygons) in enumerate(sorted(groups.items()), 1):
            story = None
            for poly in polygons:
                ring = [list(point) for point in orient(poly, sign=1).exterior.coords[:-1]]
                item = update_story_from_template(template, number, bottom, top - bottom, ring)
                if story is None:
                    story = item
                else:
                    story['coordinates'].extend(item['coordinates'])
                    story['spaces'].extend(item['spaces'])
                space = story['spaces'][-1]
                space['name'] = f"Z{len(story['spaces'])}"
                space['wwr_lists'] = [window_ratio if value else 0.0 for value in space['wwr_lists']]
            if len(groups) > 1:
                story['name'] = f'S{number}_P{part}'
                story['logical_story_id'] = number
            for key in ('zone_systems', 'air_loop_systems'):
                systems = story.get(key, [])
                for system in systems if isinstance(systems, list) else [systems]:
                    if 'space_names' in system:
                        system['space_names'] = [space['name'] for space in story['spaces']]
                    if 'name' in system:
                        system['name'] = f"{story['name']}-{system.get('split_type', key)}"
            stories.append(story)
    model.update(method_level=4, building_type=building_type,
                 climate_zone=building_information['climate_zone'],
                 template=building_information['template'], stories=stories, zoning_is_meter=True)
    model.update(copy.deepcopy({key: value for key, value in building_information.items()
                                if key not in ('las_name', 'story_number')}))
    model.pop('photovoltaic_system', None)
    return model


def prepare_building_json(source):
    source = Path(source).resolve()
    if source.is_dir():
        source /= 'building_story_information.json'
    root = source.parent
    information = get_building_information(root.name + '.las')
    if information is None:
        raise ValueError(f'建筑配置缺少 {root.name}.las。')
    model = convert_stories(json.loads(source.read_text(encoding='utf-8-sig')), information)
    target = root / 'building.json'
    payload = (json.dumps(model, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if not target.is_file() or target.read_bytes() != payload:
        with TemporaryDirectory(dir=root) as work:
            staged = Path(work) / target.name
            staged.write_bytes(payload)
            os.replace(staged, target)
        print(f'已生成 {target}')
    else:
        print(f'[跳过] 已有 {target.name}')
    return target
