# genception_opt

DVD depth-estimation experiments: DINO conditioning, decoder/DiT joint training, flow matching, 14B training, PiD, and Stable Diffusion refinement.

## Source

Based on [EnVision-Research/DVD](https://github.com/EnVision-Research/DVD), upstream commit `62f52d16faa2cac10e31eb7815ece6e61d5449ec`. The original documentation is preserved in [README_UPSTREAM.md](README_UPSTREAM.md); original license and attribution files are retained. `SOURCE_MANIFEST.json` records the exported experiment files and SHA256 hashes.

## Current experiment entry points

| Experiment | Directory | Training entry |
| --- | --- | --- |
| DVD 1.3B + DINO, joint decoder/DiT continuation from step 12000 | `experiments/dvd_dino_joint_resume12000_cloud4_20261123` | `run_cloud.sh` |
| DVD 14B + DINO continuation from step 8378 | `experiments/dvd14b_dino_8npu_from3230_20261118` | `run_resume8378.sh` |
| SD 1.5 RGB + coarse-depth refinement | `experiments/dvd_joint7000_sd15_refiner_20261122` | `run.sh` |
| DVD 1.3B + DINO flow matching | `experiments/dvd13b_dino_fm_sixdata_20261120` | See launch scripts in directory |
| Additional geometry and point-cloud evaluation | `experiments/dvd_geometry_extra_20261121` | See evaluation scripts in directory |

The other directories under `experiments/` preserve historical experiment implementations and comparisons.

## Environment and data

This is a source snapshot of the existing Linux/Ascend NPU training environment, not a self-contained installation. Launchers retain the original `/mnt/sfs_turbo` paths and environment locations. Adapt these paths before using another machine. Checkpoints, pretrained models, training/sample manifests, benchmark datasets, external dependency environments, logs, and caches are not bundled. Some experiment scripts import helpers from sibling experiment directories and require the external dependencies used by the original environment.

For upstream dependencies and model setup, see [README_UPSTREAM.md](README_UPSTREAM.md) and [requirements.txt](requirements.txt). For each experiment, inspect its launcher, `plan.json`, and Python imports; restore the referenced checkpoints and dataset manifests before launching. Geometry supervision also requires the exported calibration files where referenced.

The training data mixture uses VKITTI, TartanAir, Hypersim, Spring, MVS-Synth, and UnrealStereo4K. This repository does not redistribute those datasets or their licenses.

## 实验整理与结果

- [分类总览、主要结论和最新完整评测](docs/EXPERIMENTS.md)
- [53个实验代码目录的分类清单](docs/EXPERIMENT_CATALOG.md)
- [可追溯的逐 checkpoint 指标 CSV](docs/results/depth_metrics.csv)

该整理为2026-11-23的静态证据快照；不同输入尺寸、深度表示和对齐协议应分别比较。
