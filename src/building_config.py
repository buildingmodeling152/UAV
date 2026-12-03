import copy
import json
import math
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / 'config' / 'buildings.json'
TEMPLATE_FILES = {
    'LargeOffice': 'LargeOffice.json',
    'SmallOffice': 'SmallOffice.json',
    'MidriseApartment': 'Residential.json',
}


def config_path():
    return Path(os.environ.get('UAV_BUILDINGS_CONFIG', DEFAULT_CONFIG)).resolve()


def read_buildings_information():
    path = config_path()
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or not data:
        raise ValueError(f'Building configuration must be a nonempty JSON object: {path}')
    result = {}
    for key, value in data.items():
        if not isinstance(value, dict):
            raise ValueError(f'The configuration for {key} must be a JSON object.')
        name = value.get('las_name')
        if not isinstance(name, str) or Path(name).name != name or Path(name).suffix.lower() != '.las':
            raise ValueError(f'Invalid las_name for {key}.')
        if name.casefold() in result:
            raise ValueError(f'Duplicate LAS filename: {name}')
        if type(value.get('story_number')) is not int or value['story_number'] < 1:
            raise ValueError(f'story_number for {name} must be a positive integer.')
        if value.get('building_type') not in TEMPLATE_FILES:
            raise ValueError(f'Invalid building_type for {name}.')
        if value.get('method_level') != 4 or type(value.get('zoning')) is not bool:
            raise ValueError(f'Invalid method_level or zoning for {name}.')
        if not all(isinstance(value.get(k), str) and value[k] for k in ('climate_zone', 'template')):
            raise ValueError(f'Invalid climate_zone or template for {name}.')
        result[name.casefold()] = value
    return result


def get_building_information(input_las):
    return read_buildings_information().get(Path(input_las).name.casefold())


def load_building_example(building_type):
    path = PROJECT_ROOT / 'config' / 'templates' / TEMPLATE_FILES[building_type]
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if data.get('building_type') != building_type or not data.get('stories'):
        raise ValueError(f'Invalid building type template: {path}')
    return data


def update_story_from_template(template, number, elevation, height, coordinates):
    story = copy.deepcopy(template)
    ring = [[float(x), float(y)] for x, y in coordinates]
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring.pop()
    if len(ring) < 3:
        raise ValueError('A story footprint must contain at least three vertices.')
    story['name'] = f'S{number}'
    story['elevation'] = round(elevation, 6)
    story['story_height'] = round(height, 6)
    story['coordinates'] = [ring + [ring[0]]]
    windows = [0.3 if math.dist(ring[i], ring[(i + 1) % len(ring)]) >= 2 else 0
               for i in range(len(ring))]
    for space in story.get('spaces', []):
        space['name'] = space.get('name', 'Z1')
        space['coordinates'] = copy.deepcopy(ring)
        space['wwr_lists'] = copy.deepcopy(windows)
    return story
