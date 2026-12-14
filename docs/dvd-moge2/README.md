# DVD with MoGe-2 features

The DVD backbone and image encoders were frozen. The experiments trained three feature adapters at blocks 10, 20 and 30. The MoGe-2 variant used its final ViT-L patch features at all three locations. The hybrid used MoGe-2 at block 10 and DINOv3 at blocks 20 and 30.

The evaluation uses the existing DVD protocol. Inputs are resized to 384 × 672. Predictions are resized to the native ground-truth grid and fitted to ground truth in inverse-depth space before scoring. The datasets contain 652 KITTI, 654 NYUv2 and 771 DIODE images.

| Model | Step | KITTI AbsRel ↓ | NYUv2 AbsRel ↓ | DIODE AbsRel ↓ |
|---|---:|---:|---:|---:|
| DVD + DINOv3 baseline | — | 0.06843 | 0.05171 | 0.05944 |
| DVD + MoGe-2 | 6,000 | 0.06215 | 0.05202 | 0.05739 |
| DVD + MoGe-2 + DINOv3 | 6,000 | 0.06157 | 0.05239 | 0.05969 |
| DVD + MoGe-2 | 30,000 | 0.05896 | 0.04842 | 0.05810 |
| DVD + MoGe-2 + DINOv3 | 30,000 | 0.05993 | 0.04996 | 0.06006 |

[Full checkpoint summaries](results.json) include AbsRel, δ₁, RMSE and recorded inference times for the completed evaluations. The results do not include a depth-boundary metric.
