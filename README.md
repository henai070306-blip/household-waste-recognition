# 相似簇感知的生活垃圾图像识别与轻量迁移

**Cluster-Aware Household Waste Image Recognition with Lightweight Transfer Learning**

大数据一班 · 第 44 组 · 胡菲、杨佳凝、季语瞳

本仓库是课程期末报告的代码、结果与补充材料。任务为生活垃圾六分类，数据由 TrashNet（2 527 张白底图像）与 RealWaste（3 587 张填埋场实拍图像）合并为 6 114 张图像；按 dHash 与像素平均绝对差双重校验检测近重复，再以相似簇为单位、按类别与来源域分层划分训练/验证/测试集（4 274/922/918）。

## 文档

- [期末报告（PDF）](docs/第44组_期末报告_相似簇感知的生活垃圾图像识别与轻量迁移.pdf)
- [补充材料（PDF）](docs/第44组_期末报告_补充材料.pdf)
- [T1–T14 自审任务卡（PDF）](docs/第44组_期末报告_T1-T14自审任务卡.pdf)
- 对应的 `.docx` 源文件也在 [`docs/`](docs/) 目录中。

## 主要结果

| 方法 | 全体 918 准确率 | 全体宏 F1 | TrashNet 子集 380 准确率 | TrashNet 子集宏 F1 |
|---|---:|---:|---:|---:|
| 主流程（ONNX MobileNetV2 融合 + TTA4） | 0.8410 | 0.8406 | 0.8474 | 0.8271 |
| 同权重对照（torchvision MobileNetV2 融合 + TTA4） | 0.8595 | 0.8544 | 0.8658 | 0.8481 |
| ResNet18 融合 + TTA4 | 0.8203 | 0.8150 | 0.8158 | 0.7714 |
| EfficientNet-B0 融合 + TTA4 | 0.8649 | 0.8625 | 0.8605 | 0.8213 |
| 端到端微调 MobileNetV2 + TTA4 | **0.9281** | **0.9247** | **0.9368** | **0.9282** |

要点：

- 端到端微调是主要增益来源。相对冻结主流程 +8.7 个百分点；相对同权重冻结对照 +6.9 个百分点（主流程与微调使用了不同来源的 ImageNet 权重与不同输入归一化，因此必须同时报告同权重对照）。
- 在固定测试集的 380 张 TrashNet 图像上，微调为 0.9368、主流程为 0.8474。**这些模型都在合并数据集上训练，只是评估时取 TrashNet 子集，不是仅用 TrashNet 训练的结果**，不能与 TrashNet 单数据集上 0.95 以上的报告值直接等同。
- CPU 推理（i5-13420H、8 线程、批大小 1、224×224）：端到端微调的四视图 TTA 约 59.00 ms/张，快于冻结融合流程的 100.06 ms/张；EfficientNet-B0 的准确率更高，但参数量、模型大小和延迟也更高。
- 背景捷径仍然存在：仅保留外圈背景时，同一微调模型仍有 0.60～0.75 的准确率（多数类基线 0.23）。背景随机化与 GrabCut 掩码缓解可以降低但不能消除背景依赖；分割掩码缓解把对象代理从 0.7756 提高到 0.8322，但全图 TTA4 从 0.9281 降到 0.8965。
- 无监督域适应（目标域 z-score、CORAL、MMD、伪标签等）只能部分缩小来源差异：目标域 z-score 把两个方向的平均跨域准确率从 0.3470 提高到 0.4261，但仍远低于域内 0.8842/0.8457。
- 10 次重复划分的冻结融合准确率为 0.8551±0.0124；本文使用的单次划分为 0.8410。划分协议的详细对照与固定测试集泄漏量化见论文第 5.8 节和补充材料。

完整讨论、限制与参考文献见[论文](docs/第44组_期末报告_相似簇感知的生活垃圾图像识别与轻量迁移.pdf)；所有表格的逐类指标、复现命令与额外对照见[补充材料](docs/第44组_期末报告_补充材料.pdf)。

## 仓库结构

```text
docs/       最终论文、补充材料、T1–T14 自审任务卡（PDF + DOCX）
src/        数据构建、特征提取、分类器、微调、作图与论文构建脚本
tools/      去重、划分、泄漏量化、域适应、分割、资源/延迟、TrashNet 子集等分析脚本
results/    论文与补充材料引用的 JSON 结果与预测数组（所有数字可追溯到这些文件）
figures/    论文中使用的图
data/       index2.csv、split2.json、feat_meta2.json、dup_groups2.json、quality2.json
models/     mobilenetv2_feat.onnx、finetune2.pt 及说明
```

## 数据与模型

**原始图像不包含在仓库中**（体积与数据集许可原因）。请从原数据集页面下载：

- TrashNet：<https://github.com/garythung/trashnet>（Thung and Yang, 2016）
- RealWaste：<https://doi.org/10.3390/info14120633>（Single et al., 2023）

代码期望的目录布局：

```text
data/
  trashnet/<class>/*.jpg          # 六个类别：cardboard, glass, metal, paper, plastic, trash
  external/realwaste_raw/*.jpg    # RealWaste 原始图像，文件名以 Cardboard_、Glass_ 等开头
  merged/                         # 由 src/data_prep2.py 生成，不提交
```

`data/index2.csv`、`data/split2.json`、`data/feat_meta2.json` 是最终合并数据集的索引、划分与特征顺序，随仓库提供；`data/dup_groups2.json` 与 `data/quality2.json` 是去重与数据质量审计结果。`data/merged/`、特征 `.npy`、`masks/` 等大文件不提交，可用脚本重新生成。字段与目录布局见 [`data/README.md`](data/README.md)。

`models/` 中包含两个复现主结果所需的文件：

- `mobilenetv2_feat.onnx`：ONNX MobileNetV2 特征提取器（13.4 MB），来自 `onnx-community/mobilenet_v2_1.0_224`，输出 `logits`（1001 类）与 1 280 维池化特征；输入归一化为 `(x−0.5)/0.5`。
- `finetune2.pt`：端到端微调的 MobileNetV2 检查点（8.7 MB，6 类分类头，12 轮）。

背景随机化与分割掩码缓解所用的其他检查点（`finetune_bg2.pt`、`finetune_bg62.pt`、`finetune_seg2.pt`）未包含，以控制仓库体积；生成命令见补充材料 E 节。`mobilenetv2.onnx`（完整 1000 类模型）也未包含，可用 torchvision 权重重新导出。模型细节见 [`models/README.md`](models/README.md)。

## 复现

环境：Windows 11，Python 3.14.4，CPU 运行；主要版本见 [`requirements.txt`](requirements.txt)。合并数据集通过环境变量 `DSH_DS=2` 选择；默认空值对应早期 TrashNet 单数据集版本。

```powershell
# Windows PowerShell
$env:DSH_DS='2'
pip install -r requirements.txt

# 1) 数据构建（需要先下载原始图像）
python src/data_prep2.py
python tools/rededup.py

# 2) 特征与冻结实验
python src/features.py
python src/experiments.py

# 3) 端到端微调（主结果 0.9281）
python src/finetune.py --epochs 12

# 4) 论文/补充材料/自审任务卡
python src/build_paper.py
python src/build_supp.py
python src/build_audit.py
```

其余分析命令（主流程、同权重对照、重复划分、泄漏量化、对象/背景对照、背景随机化、分割掩码、跨域与域适应、资源/延迟、TrashNet 子集、额外主干）见补充材料 E 节。`tools/doc2pdf.ps1` 使用 Windows + WPS 将 `.docx` 导出为 PDF；PDF 不依赖该脚本即可阅读。

## 说明与限制

- `results/` 只包含最终合并数据集的结果；多数文件名带 `2`，`cross_domain.json`、`protocol_ablation.json`、`ablation_split_stats.json` 等少数不带 `2`，但都是最终版分析结果；早期 TrashNet 单数据集 v1 结果未包含。文件说明见 [`results/README.md`](results/README.md)。
- 论文正文数字在 `src/paper_content.py` 中（来自同一批结果），补充材料由 `src/build_supp.py` 读取 `results/` 生成；如重新运行实验，请同步更新这些文件。
- 仓库范围：收录最终管线、文档构建脚本、论文表格/图所用的分析脚本，以及最终结果与预测数组；开发期的临时脚本（浏览器自动化、排版修复、文献检索、QA 扫描等）和中间结果未收录。原始图像、特征数组、掩码与其他检查点因许可或体积限制未随仓库分发，可按 README/补充材料 E 节重新生成。
- 本文的结论有明确边界：微调显著优于冻结特征（McNemar p = 7.4×10⁻¹³），但 TTA4 相对单视图的提升在 McNemar 检验下不显著（p = 0.064）；跨域准确率仍远低于域内；背景捷径没有被消除；分割掩码与背景随机化是“降低而非消除”背景依赖的尝试。
- 推理延迟是在单台 CPU、单张图像上的中位数；均值、标准差与完整测量条件见补充材料表 M1/M2。

## 许可与引用

本仓库的代码与报告仅用于课程作业和学术研究。TrashNet 与 RealWaste 原始图像按其各自许可使用，本仓库不重新分发。引用本报告时请使用：

```bibtex
@misc{group44_2026_waste,
  title  = {相似簇感知的生活垃圾图像识别与轻量迁移},
  author = {胡菲 and 杨佳凝 and 季语瞳},
  year   = {2026},
  note   = {大数据一班第44组课程期末报告}
}
```
