# DVD + DINOv3

This branch archives the DINOv3 latent-depth stage and the VAE-decoder + DiT-LoRA joint finetuning stage used on the shared Ascend training system.

## Implementations

- [Stage 1](dvd13b_dinov3_latent_six_cloud16_20261124/): DVD v1.1 + frozen DINOv3 ViT-L/16. Train DiT LoRA rank 512 and DINO adapters; keep the Wan VAE frozen. Six domains: Virtual KITTI 2, TartanAir, Hypersim, Spring, MVS-Synth, Unreal. Inverse-depth latent regression at 384x672, 16 NPUs, global batch 16. See the exact optimizer, schedule and loss in `plan.json` and `train.py`.
- [Joint finetuning](dvd_dinov3_joint_from14785_cloud8_20261125/): initialize from stage-1 step 14785, then update the full VAE decoder and DiT LoRA. Freeze DINOv3, its adapters, the DiT base, VAE encoder and postquant. Pixel inverse-depth masked L1 + 2x multiscale-gradient loss; LR 1e-6, 8 NPUs, global batch 16. Joint steps restart at zero; this is a new optimization stage.

## Running on the original shared system

The archived entry points retain their original absolute paths:

```bash
bash /mnt/sfs_turbo/DVD/experiments/dvd13b_dinov3_latent_six_cloud16_20261124/run_cloud.sh
bash /mnt/sfs_turbo/DVD/experiments/dvd_dinov3_joint_from14785_cloud8_20261125/run_cloud.sh
```

Run each in its separately allocated ModelArts job, with the node/card environment expected by the script. Both source directories must be placed at their corresponding paths. The shared Python/CANN environment is external to this repository. Entry points include preflight checks; inspect them before changing paths or plans.

## External prerequisites and portability

This is a source snapshot, not a self-contained environment or dataset distribution. Before using another server, replace the hard-coded roots in Python and shell entry points and update the paths/checksums in the relevant plan.

Required external artifacts include:

- Wan2.1-T2V-1.3B base, VAE, and original DVD v1.1 weights.
- Hugging Face-compatible DINOv3 ViT-L/16 weights/config at `/mnt/sfs_turbo/DVD/pretrained/dinov3_vitl16_lvd1689m`; stage-1 `plan.json` records the original timm revision and conversion provenance. Use a Transformers version exposing `DINOv3ViTModel`.
- The six-domain data, scene/frame manifests and processed Spring/MVS/Unreal caches. The first-stage `new_loader.py` and joint `training_data_base.py` refer to the existing shared preprocessing outputs; this branch does not contain the dataset manifests themselves.
- Stage-1 trainer checkpoint `source_stage1.pt` for joint initialization. A joint resume additionally needs its model, optimizer, scheduler and rank RNG artifacts as supported by the training code; none are shipped here.
- Full KITTI (652), NYUv2 (654), DIODE (771) benchmark data and registry. Evaluation is report-only; it does not select training samples. Inverse-depth affine alignment is GT-assisted and does not prove metric scale recovery.

The original shared dependency directories (including `cloud_deps`) are not copied. Scripts do not install environments automatically. Existing general DVD code and historical data-preparation implementations remain in this repository; server-local generated manifests must be recreated or supplied separately.

Training checkpoints and full evaluation summaries are hosted on Hugging Face.

## 实验结果

以下为全量单图深度评测的 AbsRel，越低越好。KITTI 652 张、NYUv2 654 张、DIODE 771 张。两组 DVD 使用 384×672 输入，DA3-Giant 使用已有基线评测记录。

| 方法 | KITTI ↓ | NYUv2 ↓ | DIODE ↓ |
|---|---:|---:|---:|
| DVD＋DINOv2＋SD1.5 Refiner（30,000 步） | 0.07433 | 0.04942 | 0.06247 |
| DVD＋DINOv3 联合训练（28,500 步，同轮底座） | 0.06843 | 0.05171 | 0.05944 |
| DVD＋DINOv3＋SD1.5 Refiner（10,000 步） | 0.06866 | 0.05051 | **0.05923** |
| DA3-Giant | **0.06268** | **0.04073** | 0.05926 |

在 DINOv3 底座上，Refiner 使 NYUv2 的 AbsRel 相对下降约 2.3%，DIODE 小幅改善，KITTI 略有回退。与 DINOv2＋Refiner 相比，DINOv3＋Refiner 在 KITTI 和 DIODE 上更好，在 NYUv2 上略逊。DIODE 上与 DA3-Giant 的差值约为 0.00002。

## Experimental results

The table reports AbsRel on the full single-image depth benchmarks. Lower is better. KITTI, NYUv2, and DIODE contain 652, 654, and 771 images, respectively. The DVD runs use 384×672 inputs. The DA3-Giant numbers are from the existing baseline evaluation.

| Method | KITTI ↓ | NYUv2 ↓ | DIODE ↓ |
|---|---:|---:|---:|
| DVD + DINOv2 + SD1.5 Refiner (30,000 steps) | 0.07433 | 0.04942 | 0.06247 |
| Joint DVD + DINOv3 (28,500 steps, paired baseline) | 0.06843 | 0.05171 | 0.05944 |
| DVD + DINOv3 + SD1.5 Refiner (10,000 steps) | 0.06866 | 0.05051 | **0.05923** |
| DA3-Giant | **0.06268** | **0.04073** | 0.05926 |

On the DINOv3 baseline, the refiner reduces NYUv2 AbsRel by about 2.3% relative, slightly improves DIODE, and slightly worsens KITTI. Compared with the DINOv2 refiner run, the DINOv3 refiner scores better on KITTI and DIODE and slightly worse on NYUv2. Its DIODE score is within about 0.00002 of DA3-Giant.

[Checkpoints and evaluation summaries](https://huggingface.co/atian111/dvd-dinov3-sd15-refiner)
