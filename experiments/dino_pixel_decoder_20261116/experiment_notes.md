# DVD＋DINO 当前配置实验结论（2026-11-16）

当前冻结 VAE、使用 latent loss 的 DVD＋DINO 配置收益有限，且跨域不稳定。已按用户决定停止这轮训练，保留权重、优化器和评估结果；不能据此推断 DINO 分支本身无效。

## 完整评估结果

KITTI 652、NYUv2 654、DIODE 771 张，共 2077 张／模型。使用相同处理后的公开评估集、有效深度 mask，逐图在逆深度空间以 GT 拟合 scale＋shift 后统计图均值。这是对齐后的相对深度质量，不是未经对齐的米制深度精度，也不宣称复现论文协议。

| 模型／步数 | KITTI AbsRel ↓ | NYUv2 AbsRel ↓ | DIODE AbsRel ↓ |
|---|---:|---:|---:|
| 原版 DVD 1.1 | 0.077025 | 0.053499 | 0.075774 |
| DA3-GIANT | 0.062683 | 0.040728 | 0.059256 |
| 三数据集 1000 | 0.076224 | 0.054380 | 0.068974 |
| 三数据集 2000 | 0.077527 | 0.054108 | 0.070510 |
| 三数据集 2500 | 0.078700 | 0.054157 | 0.069903 |
| 加 RE10K 1000 | 0.076446 | 0.052271 | 0.071896 |
| 加 RE10K 1512 | 0.075561 | 0.051868 | 0.071027 |
| 加 RE10K 2000 | 0.075250 | 0.051966 | 0.072515 |

加 RE10K 的 2000 步相对原版 DVD，AbsRel 分别下降约 **2.30%／2.86%／4.30%**。但 KITTI δ1 从 0.935785 略降至 0.934779，且三套数据均未超过 DA3。1512→2000 步仅 KITTI 继续改善，NYUv2 基本持平、DIODE 回退，不能称为跨域持续改善。三数据集 2500 步在 KITTI／NYUv2 均不及原版，仅 DIODE 有收益。

## 最终保存状态与结论边界

- 三数据集版：最终保存 **2834** 步；加 RE10K 版：最终保存 **2406** 步。原云道作业 `46019615-e25f-4a36-9ab0-219cda9eb403` 已正常停止，分支均保留 `last.pt`、AdamW 状态和四个 rank 的 RNG。
- 本轮停止时，最新完成的全量评估分别为三数据集 **2500**、加 RE10K **2000**；**不能把上表指标记到 2834／2406 权重上**。新实验已补齐三数据集 2834 的全量评估，作为续训起点参考：KITTI／NYUv2／DIODE AbsRel 为 **0.077704／0.053723／0.069616**；它们属于新补测结果。
- 三数据集为 VKITTI＋TartanAir＋Hypersim；第四域是带 DA3 伪深度的 RE10K。DiT 使用 rank512 LoRA；DINOv2-large 冻结，训练 blocks 9／19／29 的 adapter；Wan VAE 冻结。
- 缺少同数据、同训练预算、不加 DINO 的续训对照，现有收益不能单独归因于 DINO 或 RE10K。
- 中途每卡 batch 56→4，全局 batch 224→16；更新耗时约 330 秒→24～27 秒，但每步样本数减少，不能把步数或速度直接解释为相同数据预算下的进步。
- 混合域训练 loss 的小幅下降没有稳定转化为测试收益；单次运行未建立统计显著性。停止当前配置是资源取舍，不是证明该方向不可能有效。

## 与 decoder 消融的区别

另一个无 DINO 的 decoder 消融已完成 2000 步，DiT 完全冻结，仅训练 decoder／block 注入适配器。block 注入组的 KITTI／NYUv2／DIODE AbsRel 为 **0.075524／0.056368／0.074367**：KITTI 略好，NYUv2 退化，DIODE 没有持续收益。它不等价于接下来的联合续训。

## 新实验：DVD＋DINO＋Wan VAE decoder 的像素监督续训

用户决定从三数据集 **2834 步**继续，使用云道 **8 卡**，保持 DiT LoRA 和 DINO adapter 可训练，解冻 Wan VAE decoder，冻结 DINO backbone、VAE encoder 和 post-quant conv。

- **移除 FM loss 和 latent MSE**，只使用有效像素的归一化逆深度 L1，加 0.5 倍空间／时间梯度 L1。无效深度不计 loss；训练解码不截断，保证像素梯度回到 DiT LoRA。
- 继承原 LoRA／adapter 的 AdamW 状态；新 decoder 参数组初始化 AdamW，学习率均为 1e-5。decoder FP32 主参数、BF16 autocast。
- 每卡 microbatch 1、累积 2、8 卡全局 batch 16；保留 T9 视频与 T1 Hypersim 的三步域采样周期。新增 rank 使用独立种子，不声称位级复现。
- 首轮新增 2000 步，目标累计 4834；先做 3 次真实更新的显存／梯度／rank 一致性检查，再正式训练。检查产生的权重不作为正式续训起点。
- 用户要求**每新增 500 步全量评估 KITTI／NYUv2／DIODE**，对应累计 **3334、3834、4334、4834**；起点 2834 也评估。仅报告，不根据测试集挑选 best。
- 输出目录：`/mnt/sfs_turbo/DVD/experiments/dino_pixel_decoder_20261116`。作业：`dvd-dino-pixel-decoder-8npu-20261116-r2`，ID `99270297-b570-4e71-b56f-e645cdadcccf`。**已核验正式训练达到 3087 步**：像素 loss 0.052550。618 个 LoRA／adapter 张量和 106 个 decoder 张量均有有限梯度，8 rank 参数均值一致。初期视频反向出现显存不足；逐 microbatch 清理 decoder 因果缓存及空闲显存、启用可扩展分配段后，从本阶段 2854 步恢复模型和两组 AdamW，已连续更新超过230步，峰值约52.7 GiB／卡。已重新读取2939步持久 checkpoint，确认724个可训练张量、2组优化器、8份rank RNG均存在。启动／更新证据以该目录 `probe/acceptance.json`、`training/status.json`、`full_evaluation/status.json` 为准。
- 首次提交因新目录权限不足退出，已修复该实验目录的服务用户访问权限后重提；未停止其他实验。

## 证据位置

- 旧版全量结果：`/mnt/sfs_turbo/DVD/experiments/full_benchmark_20261115/summary.csv`。
- 停止回执：`/mnt/sfs_turbo/DVD/experiments/dino_fourdata_cloud8_20261114/user_stop_20261116.json`。
- 新实验冻结配置：`/mnt/sfs_turbo/DVD/experiments/dino_pixel_decoder_20261116/plan.json`。
- 新实验评估结果：`/mnt/sfs_turbo/DVD/experiments/dino_pixel_decoder_20261116/full_evaluation/summary.csv`。

评估接口验收：已成功用包含 LoRA、DINO adapter 和微调 decoder 的2939步 checkpoint 完成1张 NYUv2 推理；该检查仅验证权重装载与推理链路，不作为全量效果结论。全量自动队列正常等待3334步。
