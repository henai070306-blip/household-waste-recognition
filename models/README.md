# 模型文件

本目录包含复现论文主结果所需的两个模型；其余检查点因体积原因未包含。

## `mobilenetv2_feat.onnx`

- ONNX MobileNetV2 特征提取器，13.4 MB。
- 来源：`onnx-community/mobilenet_v2_1.0_224`。
- 输入：`pixel_values`，形状 `[batch, 3, 224, 224]`，float32；归一化为 `(x − 0.5) / 0.5`。
- 输出：
  - `logits`：`[batch, 1001]`（ImageNet 1000 类 + 背景类；本文不使用该头）；
  - `/mobilenet_v2/pooler/GlobalAveragePool_output_0`：`[batch, 1280, 1, 1]`，池化后取 1 280 维作为深度特征。
- ONNX Runtime 可能提示 pooled 输出的形状 `{−1,1280,1,1}` 与 `{−1,1280}` 合并失败；这是无害的警告，`src/features.py` 会在读取后 squeeze。

## `finetune2.pt`

- 端到端微调的 MobileNetV2 检查点，8.7 MB。
- 结构：torchvision `mobilenet_v2`，分类头替换为 6 类线性层；输入使用 ImageNet 均值/标准差。
- 训练：12 轮，冻结 `features[0:8]`，训练 `features[8:]` 与分类头；四视图 TTA 测试准确率 0.9281、宏 F1 0.9247。
- 该检查点是论文主结果（0.9281）对应的模型。

## 未包含的模型

为控制仓库体积，以下文件未提交，可按补充材料 E 节的命令重新生成：

| 文件 | 用途 | 重新生成 |
|---|---|---|
| `finetune_seg2.pt` | GrabCut 掩码缓解（3 轮，初始化自 `finetune2.pt`） | `python src/finetune.py --epochs 3 --init models/finetune2.pt --seg_aug 0.7 --tag seg --lr_head 3e-4 --lr_bb 1e-4` |
| `finetune_bg2.pt` | 背景随机化 f=0.7（3 轮，初始化自 `finetune2.pt`） | `python src/finetune.py --epochs 3 --init models/finetune2.pt --bg_aug 0.7 --bg_frac 0.7 --tag bg --lr_head 3e-4 --lr_bb 1e-4` |
| `finetune_bg62.pt` | 背景随机化 f=0.7（6 轮，初始化自 `finetune_bg2.pt`） | `python src/finetune.py --epochs 3 --init models/finetune_bg2.pt --bg_aug 0.5 --bg_frac 0.7 --tag bg6 --lr_head 1e-4 --lr_bb 5e-5` |
| `mobilenetv2.onnx` | 完整 1000 类 ONNX 模型（本文未直接使用） | 由 torchvision 权重导出 |

这些检查点对应的结果已在 `results/` 中，具体数字见论文第 5.13、5.14 节与补充材料。
