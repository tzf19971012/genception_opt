# Wan2.1 I2V 14B：DVD 式确定性深度回归与 DINO 对照

两组从同一 Wan2.1-I2V-14B-720P 预训练权重初始化，不加载 1.3B DVD 的深度权重。已有 FP32 DiT 权重只转为 BF16，原始目录保留。这是 DVD 训练范式的 14B I2V 适配，不是原版 DVD 论文的严格复现。

## 对照设置

| 项目 | 两组共同设置 |
|---|---|
| 资源 | 两个独立的单节点8卡云道作业，总共16卡；baseline8卡，DINO8卡，按用户要求留出8卡 |
| 微调 | 冻结基模与 Wan VAE；LoRA rank64，q/k/v/o 与 FFN 两层 |
| 优化 | AdamW，LR1e-5，microbatch1，累积3，每组有效 batch24，目标10000步 |
| 输入／目标 | 已知 RGB 的 Wan latent → 归一化逆深度的 Wan latent |
| 任务 | t=500 单次确定性回归；latent MSE＋0.5×时空梯度 L1；无随机 FM 目标 |
| 数据 | VKITTI T9、TartanAir T9、Hypersim T1，三次更新轮换；不加入 RE10K/DL3DV |
| 公平性 | 相同源权重、LoRA 初始化、数据 RNG、预处理、loss；各组内部8卡同步；相同目标更新预算，按相同步数比较 |
| 额外 DINO 条件 | 仅 DINO 组，冻结 DINOv2-L；第9/19/29层，零初始化残差适配器 |
| 评测 | 每1000步，KITTI652、NYUv2654、DIODE771，沿用原全量深度协议 |

## I2V 输入适配

保留预训练36通道 patch embedding 与 I2V 图像交叉注意力：

```text
36通道 = 回归输入 RGB latent16 + 已观察掩码4 + RGB条件 latent16
CLIP = 首张已知 RGB 的冻结 CLIP 特征
文本 = 空白零 embedding
目标 = 深度图经冻结 Wan VAE 编码的16通道 latent
```

所有输入 RGB 均已知，因此掩码为1。目标深度只参与损失，不参与 RGB、CLIP 或 DINO 条件。预测 latent 由原始冻结 Wan VAE 解码为归一化逆深度。没有绝对米制尺度能力的默认假设。

DINO 时间聚合沿用已有实验：首帧对应首 latent，后续四帧均值对应后续时间 latent。这是近似时域对齐，不等于精确 VAE 感受野匹配。

## 数据与评测边界

VKITTI 训练 Scene01/02/06；Hypersim 仅 train 分区并沿用剔除2张无效深度后的59541张清单；TartanAir 沿用已有训练清单。KITTI、NYUv2、DIODE 只做报告，不参与训练或 checkpoint 选择。

评测使用逐图逆深度尺度＋偏移 GT 对齐，报告 AbsRel、δ1、RMSE。这是单图相对深度评测，不能证明米制尺度、视频时序一致性或跨视角重建准确性。公共处理版测试包与 DVD 论文协议存在差异。

## 文件与状态

- `plan.json`：冻结训练配置和数据清单哈希。
- `preflight.log` / `preflight_passed.json`：真实三域前反向、零适配器初始输出一致性、保存读取检查。
- `baseline/`、`dino/`：独立优化器、训练状态、权重、随机状态。
- `checkpoint-step-*/ready.json`：完整保存后的评测入口。
- `evaluation/summary.csv`：完整评测结果；未完成项不会填入指标。
- `node_*.log`：云道各节点控制台日志。

每15分钟和每500步保存；磁盘可用量低于96GiB时保存并暂停。断点恢复恢复本组模型、优化器、训练步数与各 rank 随机状态；不重置到0。支持根目录 `STOP` 文件使两组各自在更新边界保存退出。
