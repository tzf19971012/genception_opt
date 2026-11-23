# DVD＋DINO：pixel loss＋decoder联合微调结果

该配置带来小幅、非全面收益。用户决定停止并将算力优先分配给14B两组实验。**最终保存3956步；最新全量评估是3834步，不能将3834步指标记为3956步结果。**

## 设置

从三数据集DVD＋DINO2834步续训；DiT LoRA和DINO adapter保持可训练，解冻Wan VAE decoder，冻结DINO backbone、VAE encoder及post-quant conv。移除FM／latent MSE，只用有效像素归一化逆深度L1＋0.5空间／时间梯度L1。继承原LoRA／adapter AdamW，为decoder初始化新参数组；学习率1e-5，8卡global16。

## 全量评估

KITTI652、NYUv2654、DIODE771；同样本、mask及逐图GT逆深度scale+shift对齐。仅报告，不用于训练或测试集best选择。

| 数据集 | 累计步数 | 新增步数 | AbsRel ↓ | δ1 ↑ | RMSE ↓ |
|---|---:|---:|---:|---:|---:|
| KITTI | 2834 | 0 | 0.077704 | 0.930663 | 3.582008 |
| KITTI | 3334 | 500 | 0.077236 | 0.932490 | 3.553683 |
| KITTI | 3834 | 1000 | 0.076819 | 0.933067 | 3.519418 |
| NYUv2 | 2834 | 0 | 0.053723 | 0.969371 | 0.212241 |
| NYUv2 | 3334 | 500 | 0.053498 | 0.969406 | 0.213864 |
| NYUv2 | 3834 | 1000 | 0.052592 | 0.970106 | 0.209473 |
| DIODE | 2834 | 0 | 0.069616 | 0.942050 | 2.728254 |
| DIODE | 3334 | 500 | 0.069821 | 0.944764 | 2.777168 |
| DIODE | 3834 | 1000 | 0.069670 | 0.945162 | 2.723466 |

## 新增1000步后的变化

| 数据集 | AbsRel相对下降 | δ1变化（百分点） | RMSE相对下降 |
|---|---:|---:|---:|
| KITTI | +1.14% | +0.240 | +1.75% |
| NYUv2 | +2.11% | +0.073 | +1.30% |
| DIODE | -0.08% | +0.311 | +0.18% |

结论：KITTI／NYU有小幅改善，DIODE AbsRel基本持平略差；不能称为完全没有效果，但当前额外收益不足以优先于其他实验。未建立重复种子显著性，不能据此否定所有decoder微调方式。

## 停止与后续资源调整

已正常保存3956步的LoRA、DINO adapter、decoder、两组AdamW及8个rank RNG，云道作业已Completed。源目录为 `/mnt/sfs_turbo/DVD/experiments/dino_pixel_decoder_20261116`，停止回执为 `user_stop_for_fivedata_20261116.json`。用户随后将优先级改为扩充14B：五数据集排队／刚启动任务已取消，RGB NVS已终止，14B两组从同一539步分别扩为16卡，global24保持不变。

原始指标快照：[pixel-decoder-final.json](data/dino-2026-11-16/pixel-decoder-final.json)。
