# DVD+DINO → PiD: depth vs residual

Two matched EagleDepth-style second-stage ablations. The frozen prior is **DVD v1.1+DINO, four datasets, latent-supervised step2500**, not the five-data or pixel+decoder run. Original checkpoint: `/mnt/sfs_turbo/DVD/experiments/dino_fourdata_to2500_20261116/training/checkpoint-step-2500/trainer.pt`. `frozen_prior_step2500.pt` exports exactly its trainable tensors without optimizer state for portable inference.

Both arms use raw RGB pixels as PiD input, predicted 16-channel depth latent as condition, a fixed genuine Gemma2 prompt, t=0.5, direct x-prediction, and train all used PiD parameters plus CPM. DVD, DINO, adapters, Wan VAE encoder and decoder remain frozen. The negated pretrained velocity output head initializes both arms identically; residual does not use a special zero head.

- `depth`: final normalized log-depth = mean of PiD's three outputs.
- `residual`: final normalized log-depth = frozen coarse log proxy + mean of PiD's three outputs.

DVD's original decoded inverse score is not metric depth. The GT-free coarse proxy is `log1p(1 / clamp(inverse_score,min=.001))`, then per-image p2/p98 normalization to [-1,1]. This is a defined relative-depth proxy, not calibrated metric depth. No ground-truth statistics are used to build conditioning or this baseline. Both arms decode the baseline during training to match computation; deployment of the direct arm can skip this VAE decoding.

Both arms supervise **the final prediction** with valid-mask log1p GT depth normalized by its own p2/p98: L1 + 2×multiscale gradient matching + 0.5×virtual normal. VNL uses real crop/resize-adjusted K and training GT encoding to recover camera-z units. No FM or latent loss. Invalid GT never enters quantile estimation or normal triples.

CPM follows the original readout normalization, progressively unfolds 2×2 pixels four times, and applies Conv3×3–GELU–Conv3×3 before the pretrained linear output. Its exact identity initialization uses paired positive/negative channels, exploiting GELU(x)-GELU(-x)=x. Original PiD source/weights are unchanged. The head and checkpoint shape are strictly verified; this deployment checkpoint has no auxiliary RGB head. Adapter sr_scale=2 selects the pretrained 16-channel input path and bilinear alignment to the patch grid; it does not request a 2× output image.

Training: two independent ModelArts jobs, **8 NPUs each**, microbatch8 × accumulation1 × world8 = global64, AdamW LR3e-5, 2500 optimizer updates, seed42, 384×672 single-frame input/output. Domain-balanced VKITTI, TartanAir, Hypersim, RE10K train manifests reuse audited available-data lists. Two most recent complete trainer checkpoints are retained per run, with all evaluation metrics retained.

Every500 steps all ranks pause training and distribute the full KITTI652 / NYUv2 654 / DIODE771 evaluation images. Fixed preprocessing/postprocessing is the same in both arms. PiD's normalized log score is converted by **exp(-score)** to a relative inverse-depth proxy, then evaluated by the existing per-image inverse-depth affine scoring protocol. This proxy is explicitly specified, not metric reconstruction from unknown per-test-image GT quantiles. Original DVD+DINO inverse outputs are scored in the same evaluation pass as a baseline. Test scores do not select training steps or hyperparameters. Evaluation timing includes baseline decoding and is not deployment latency.

This is an adaptation of the EagleDepth second-stage method, **not** reproduction of its FLUX prior, 1024-to-4K resolution curriculum, full dataset mixture, or 50k-step schedule. Initial experiments stay at the previously requested same resolution.

`probe*.json` are wiring/update checks, not formal ablation results. A cloud job is considered trained only after `training/acceptance.json` records a real-data optimizer update and world_size8. `run_cloud.sh` refuses to launch without shared preflight acceptance.

The evaluation also reports a **separate log-affine alignment track**, fitting predicted log score to log1p GT solely for benchmark scoring. This respects the normalized log target. Its coarse baseline uses the same log-proxy alignment. Do not mix these scores with the original inverse-affine table or interpret exp(-score) as calibrated inverse depth: per-image normalization leaves the log scale unknown. Report both tracks explicitly when interpreting ablation quality.
