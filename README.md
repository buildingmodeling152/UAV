# UAV Point Cloud Building Massing Reconstruction

This repository reconstructs building massing from UAV photogrammetric LAS point clouds. It produces story-level LAS shells and a JSON description suitable for downstream building energy model generation. It does not run an energy or photovoltaic simulation.

## Contents

- `src/`: point cloud calibration, building extraction, tree and fragment removal, contour reconstruction, story allocation, and JSON export.
- `example/building_reconstruction.py`: command-line entry point for one or more LAS files.
- `config/buildings.json`: building metadata and requested story count.
- `config/templates/`: three building-type JSON templates used when producing `building.json`.

The default configuration describes `yunzailou.las` as a six-story `SmallOffice` building. The 380 MB example LAS is omitted from the public repository; provide your own LAS file in `example/input/`. For another building, update `las_name`, `story_number`, `building_type`, `climate_zone`, `template`, and `zoning` in `config/buildings.json`. Supported building types are `LargeOffice`, `SmallOffice`, and `MidriseApartment`.

## Installation

Python 3.12 is recommended. Run from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux or macOS, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

## Run

Create the input directory, place a LAS file named `yunzailou.las` there, then run:

```powershell
New-Item -ItemType Directory -Force example\input
.\.venv\Scripts\python.exe example\building_reconstruction.py --input example\input\yunzailou.las --workers 1
```

The results are written to `example/output/yunzailou/`. To process several configured LAS files in one directory, pass that directory with `--input` and set `--workers` to the number of buildings to process in parallel. The pipeline reuses completed stages. `--refresh-geometry` regenerates the simplified story geometry and `building.json` from available intermediate outputs.

## Outputs

| File | Meaning |
| --- | --- |
| `model_calibration.las` | Point cloud aligned using the estimated ground plane |
| `model_large_cluster.las` | Building points selected from the largest cluster |
| `building_delete_trees.las` | Points after tree and isolated-fragment filtering |
| `building_reconstruction.las` | Reconstructed building contour shells |
| `building_story.las` | Final story-level shell point cloud |
| `building_story_information.json` | Story heights and simplified footprint polygons |
| `building.json` | Building geometry and template-derived metadata for downstream modeling |

The intermediate LAS files remain on the local machine. `example/input/` and `example/output/` are excluded from Git.

## Method overview

The pipeline estimates and aligns the ground plane, removes local ground points, selects the largest building cluster, filters trees and detached fragments, reconstructs contour shells in vertical height bands, allocates those bands to the configured number of stories, and exports the story geometry. The configured story count is an input assumption, not an inferred result.

## Reproducibility and scope

Model accuracy depends on point-cloud quality, building complexity, the configured story count, and the geometric thresholds in the source code. The resulting `building.json` is an input description; it is not an annual energy simulation result. Source code is distributed under the MIT License. Users are responsible for the rights to any LAS data they supply.

## 使用说明

安装 `requirements.txt` 中的依赖后，把 `yunzailou.las` 放进 `example/input/`，执行上面的命令。结果位于 `example/output/yunzailou/`。公开仓库不包含大型点云；更换点云时，先在 `config/buildings.json` 中配置 LAS 文件名、楼层数和建筑类型。多栋建筑可用 `--workers` 指定并行数量。此仓库只完成建筑几何重建和 JSON 导出，不执行能耗或光伏模拟。
