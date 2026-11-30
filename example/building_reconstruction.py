import argparse
import importlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CURRENT_DIR.parent


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('并行数量必须是正整数')
    return number


def process_las(input_las, output_dir, refresh_geometry=False):
    started_at = perf_counter()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[name] = '1'
    sys.path.insert(0, str(PROJECT_DIR))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'point_cloud_processing.log').open('a', encoding='utf-8', buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                print(f'输入：{input_las}')
                calibrated = output_dir / 'model_calibration.las'
                las = points = None
                if calibrated.is_file() and (output_dir / 'model_calibration_info.json').is_file():
                    print(f'[跳过] 已有 {calibrated.name}')
                else:
                    from src.building_calibration import run_las_building_calibration
                    las, points, _ = run_las_building_calibration(
                        input_las_path=str(input_las), output_dir=str(output_dir))

                source = calibrated
                for name, module_name, function_name in (
                        ('model_large_cluster.las', 'building_extraction', 'run_las_building_extraction'),
                        ('building_delete_trees.las', 'delete_trees', 'run_delete_trees'),
                        ):
                    target = output_dir / name
                    current = target.is_file()
                    if current and name == 'building_delete_trees.las':
                        from src.delete_trees import is_tree_deletion_current
                        current = is_tree_deletion_current(output_dir)
                    if current:
                        print(f'[跳过] 已有 {name}')
                        las = points = None
                    else:
                        run = getattr(importlib.import_module('src.'+module_name), function_name)
                        if las is None:
                            import laspy
                            import numpy as np
                            las = laspy.read(source)
                            points = np.column_stack((las.x, las.y, las.z))
                        las, points, _ = run(las=las, points=points, output_dir=str(output_dir), n_jobs=1)
                    source = target
                del points
                from src.building_reconstruction import run_building_reconstruction
                run_building_reconstruction(output_dir, las=las)
                del las
                cap_data = {}
                story_file = output_dir / 'building_story.las'
                previous_story = story_file.stat().st_mtime_ns if story_file.is_file() else None
                from src.building_geometry_extraction import run_building_geometry_extraction
                story_file = run_building_geometry_extraction(output_dir, input_las, cap_data=cap_data)
                if story_file is not None:
                    story_changed = previous_story != story_file.stat().st_mtime_ns
                    information = output_dir / 'building_story_information.json'
                    if information.is_file() and not (refresh_geometry or story_changed):
                        print(f'[跳过] 已有 {information.name}')
                    else:
                        from src.generate_story_information import generate_story_information
                        information = generate_story_information(story_file, cap_data=cap_data,
                                                                 force=refresh_geometry or story_changed)
                    del cap_data
                    from src.generate_building_json import prepare_building_json
                    prepare_building_json(information)
                print('处理完成。')
                elapsed_seconds = perf_counter() - started_at
                print(f'总体运行时间：{elapsed_seconds:.2f} 秒')
            except Exception:
                traceback.print_exc()
                raise
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description='从 LAS 点云重建建筑楼层并生成 building.json')
    parser.add_argument('--workers', '-j', type=positive_int, default=1,
                        help='同时处理的 LAS 文件数量，默认 1')
    parser.add_argument('--input', type=Path, default=CURRENT_DIR / 'input',
                        help='LAS 文件或目录，默认 example/input；目录只扫描第一层')
    parser.add_argument('--output', type=Path, default=CURRENT_DIR / 'output',
                        help='输出根目录，默认 example/output；每个文件保存到同名子目录')
    parser.add_argument('--refresh-geometry', action='store_true',
                        help='重新简化已有楼层轮廓并更新 building.json')
    parser.add_argument('--config', type=Path, default=PROJECT_DIR / 'config' / 'buildings.json',
                        help='建筑信息配置 JSON')
    args = parser.parse_args(argv)
    source = args.input.resolve()
    if source.is_file() and source.suffix.lower() == '.las':
        inputs = [source]
    elif source.is_dir():
        inputs = sorted((p for p in source.iterdir() if p.is_file() and p.suffix.lower() == '.las'),
                        key=lambda p: p.name.lower())
    else:
        parser.error(f'输入必须是 LAS 文件或目录：{source}')
    if not inputs:
        parser.error(f'输入目录没有 LAS 文件：{source}')
    os.environ['UAV_BUILDINGS_CONFIG'] = str(args.config.resolve())
    sys.path.insert(0, str(PROJECT_DIR))
    from src.building_config import read_buildings_information
    definitions = read_buildings_information()
    missing = [p.name for p in inputs if p.name.casefold() not in definitions]
    if missing:
        parser.error(f'建筑配置缺少输入文件：{missing}')
    output_root = args.output.resolve()
    for path in inputs:
        target = output_root / path.stem
        if path in {target / 'model_calibration.las', target / 'building_delete_trees.las', target / 'model_large_cluster.las',
                    target / 'building_reconstruction.las', target / 'building_story.las'}:
            parser.error(f'输出会覆盖输入文件，请指定其他 --output：{path}')
    workers = min(args.workers, len(inputs))
    print(f'共 {len(inputs)} 个 LAS 文件，并行数量：{workers}', flush=True)
    print(f'输出根目录：{output_root}', flush=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context('spawn')) as executor:
        futures = {executor.submit(process_las, path, output_root / path.stem,
                                   args.refresh_geometry): path for path in inputs}
        for future in as_completed(futures):
            path = futures[future]
            try:
                result = future.result()
                print(f'[完成] {path.name} → {result}', flush=True)
            except Exception as error:
                failures += 1
                print(f'[失败] {path.name}：{error}', flush=True)
                print(f"  日志：{output_root / path.stem / 'point_cloud_processing.log'}", flush=True)
    print(f'处理结束：成功 {len(inputs) - failures}，失败 {failures}。', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    multiprocessing.freeze_support()
    sys.exit(main())
