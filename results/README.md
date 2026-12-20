# 结果文件

本目录放 JSON 结果与少量预测数组（`ft_pred_*.npy`）；论文正文数字在 `src/paper_content.py` 中（来自同一批结果），补充材料由 `src/build_supp.py` 读取这些文件生成，两份文档可用 `src/build_paper.py`、`src/build_supp.py` 重建。

- `results/` 只包含最终合并数据集（TrashNet + RealWaste，6 114 张）的结果；多数文件名以 `2` 结尾，`cross_domain.json`、`protocol_ablation.json`、`ablation_split_stats.json` 是不带 `2` 的最终版分析结果。早期 TrashNet 单数据集（v1）结果未包含。
- `ft_pred_*.npy` 为端到端微调模型在测试集上的预测数组（主模型、背景随机化 3 轮/6 轮、分割掩码缓解；单视图与 TTA4），用于配对检验与 Grad-CAM 统计。

主要文件：

| 文件 | 内容 |
|---|---|
| `experiments2.json` | 冻结特征 × 分类器（softmax/SVM/kNN/MLP）、训练增强、类别加权与 TTA 的主结果与消融 |
| `finetune2.json` | 端到端微调（12 轮）的单视图/TTA4 结果与训练历史 |
| `backbones2.json` | 同权重 torchvision MobileNetV2、ResNet18、EfficientNet-B0 的冻结特征结果 |
| `backbones2_onnx_main.json` | 主流程 ONNX 特征与额外主干的对照 |
| `trashnet_subset2.json` | 固定 918 张测试集按来源域（TrashNet 380 / RealWaste 538）的准确率、宏 F1 与逐类召回 |
| `resource_latency2.json` | 参数量、模型大小、CPU 单张延迟（中位数/均值/标准差） |
| `object_background2.json` | 中心比例 50%/60%/70% 的对象/背景代理对照 |
| `finetune_bg2.json`、`finetune_bg62.json` | 背景随机化 3 轮/6 轮的训练与测试结果 |
| `object_background_bg2.json`、`object_background_bg62.json` | 背景随机化 3 轮/6 轮后的对象/背景代理 |
| `finetune_seg2.json`、`seg_control2.json`、`seg_control_seg2.json` | GrabCut 掩码缓解与掩码对照 |
| `cross_domain.json`、`domain_adapt2.json` | 留一来源跨域基线与无监督域适应 |
| `leakage_fixed_test2.json` | 固定测试集的近重复泄漏量化 |
| `protocol_ablation.json`、`multiseed2.json` | 划分协议对照与 10 次重复划分 |
| `per_domain2.json` | 按来源域的总体/逐类结果 |
| `ablation_split_stats.json` | 不同划分协议的簇统计与泄漏对照 |
| `dup_audit2.json` | dHash-only 链（最大 371 张）与像素校验后 34 组 94 张的对照 |
| `finetune_stats2.json`、`cluster_boot2.json` | 微调的配对检验与簇 bootstrap |

如重新运行实验，以新生成的结果和论文最终版为准。
