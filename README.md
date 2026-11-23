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

## Checkpoints

Weights are hosted in [atian111/gencettion_opt](https://huggingface.co/atian111/gencettion_opt), at verified revision [`8874a922`](https://huggingface.co/atian111/gencettion_opt/tree/8874a922d35d757bc62f6d65888a276b4608578f).

| Checkpoint | Download | Size | Description |
| --- | --- | --- | --- |
| Original DVD 1.1 | [dvd_1.1.safetensors](https://huggingface.co/atian111/gencettion_opt/resolve/8874a922d35d757bc62f6d65888a276b4608578f/original_dvd11/dvd_1.1.safetensors?download=true) | 4.49 GB | Unmodified upstream DVD 1.1 weights |
| DVD + DINO, joint DiT LoRA / VAE decoder, step 15,500 | [trainer.pt](https://huggingface.co/atian111/gencettion_opt/resolve/8874a922d35d757bc62f6d65888a276b4608578f/optimized/checkpoint-step-015500/trainer.pt?download=true) | 9.27 GB | User-selected training checkpoint; includes decoder, DiT LoRA, optimizer and rank RNG states |

Both uploaded weight files were verified against their local byte sizes and SHA-256 hashes; see the [checksum manifest](https://huggingface.co/atian111/gencettion_opt/blob/8874a922d35d757bc62f6d65888a276b4608578f/manifest.json). The optimized checkpoint is not a standalone full model: use the matching experiment code, Wan base/VAE assets, frozen DVD + DINO step-2,500 initialization and DINO backbone. These dependencies are referenced by the experiment's `joint_prior.py`; downloading the two files above alone is insufficient to reproduce optimized inference. Step 15,500 is a selected checkpoint, not a claim of the best historical result.

## Joint fine-tuning results (step 15,500)

This experiment jointly fine-tunes DiT LoRA and the Wan VAE decoder, initialized from DVD + DINO step 2,500. DiT base weights, DINO backbone/adapters, VAE encoder and post-quant convolution remain frozen. Training uses 384 × 672 RGB, a global batch size of 16, learning rate 1e-6, and a pixel-space inverse-depth objective: masked percentile-normalized L1 + 2 × multiscale gradient loss, without virtual-normal or latent loss. The six training domains are listed below.

The table below compares the **original, unmodified DVD 1.1** with the uploaded optimized step-15,500 checkpoint. No DVD + DINO intermediate baseline is shown.

**Protocol difference:** original DVD 1.1 was evaluated at 384 × 768 on KITTI and 480 × 640 on NYUv2/DIODE; the optimized checkpoint was evaluated at 384 × 672 on all datasets. Both use per-image ground-truth-based inverse-depth affine alignment, so these are aligned relative-depth metrics. This is a historical comparison, not a controlled same-resolution ablation; no relative improvement percentage is claimed.

| Dataset | Images | Original DVD 1.1 AbsRel ↓ | Optimized 15,500 AbsRel ↓ | Original δ1 ↑ | Optimized δ1 ↑ | Original RMSE ↓ | Optimized RMSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KITTI | 652 | 0.077025 | 0.072954 | 0.935785 | 0.936786 | 3.544355 | 3.463293 |
| NYUv2 | 654 | 0.053499 | 0.051134 | 0.969596 | 0.972998 | 0.211124 | 0.203398 |
| DIODE | 771 | 0.075774 | 0.062524 | 0.940043 | 0.948443 | 3.021403 | 2.526092 |

All rows use the same uploaded optimized checkpoint, across 2,077 evaluation images. Raw historical original-DVD results are in [original_dvd11_summary.json](results/joint_step15500/original_dvd11_summary.json), with their [protocol](results/joint_step15500/original_dvd11_protocol.json). The optimized results are in [summary.json](results/joint_step15500/summary.json); its `decoder_finetuned` entries supply the optimized columns above, while its embedded intermediate-baseline entries are retained only as original evaluation provenance.

## Environment and data

This is a source snapshot of the existing Linux/Ascend NPU training environment, not a self-contained installation. Launchers retain the original `/mnt/sfs_turbo` paths and environment locations. Adapt these paths before using another machine. Checkpoints, pretrained models, training/sample manifests, benchmark datasets, external dependency environments, logs, and caches are not bundled. Some experiment scripts import helpers from sibling experiment directories and require the external dependencies used by the original environment.

For upstream dependencies and model setup, see [README_UPSTREAM.md](README_UPSTREAM.md) and [requirements.txt](requirements.txt). For each experiment, inspect its launcher, `plan.json`, and Python imports; restore the referenced checkpoints and dataset manifests before launching. Geometry supervision also requires the exported calibration files where referenced.

The training data mixture uses VKITTI, TartanAir, Hypersim, Spring, MVS-Synth, and UnrealStereo4K. This repository does not redistribute those datasets or their licenses.
