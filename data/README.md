# 数据目录

本目录只包含最终合并数据集的索引、划分与审计结果；原始图像与特征数组不提交。

## 包含的文件

| 文件 | 内容 |
|---|---|
| `index2.csv` | 6 114 行；列为 `rel, cls, domain, w, h, mode, format, bytes, md5, dhash, split`。`rel` 为相对 `data/merged/` 的路径；`domain` 为 `trashnet` 或 `realwaste`；`split` 为 `train`/`val`/`test`。 |
| `split2.json` | `rel -> split` 的映射；训练 4 274、验证 922、测试 918。 |
| `feat_meta2.json` | 特征数组的元信息：`n=6114`、`views`（`center`、`hflip`、`randcrop`、`randcrop_hflip`）、`hand_dim=1968`、`deep_dim=1280`、`order`（与特征行对应的 `rel` 列表）。 |
| `dup_groups2.json` | 近重复检测参数与簇：dHash 阈值 6、像素平均绝对差阈值 10.0，`groups` 为簇内图像列表。 |
| `quality2.json` | 数据质量审计摘要：图像总数、损坏数、类别/来源计数、类别×来源计数、近重复组数与图像数。 |

## 原始图像

请从原数据集页面下载，并放到以下位置：

```text
data/
  trashnet/<class>/*.jpg          # TrashNet 六类：cardboard, glass, metal, paper, plastic, trash
  external/realwaste_raw/*.jpg    # RealWaste 原始图像；文件名前缀为 Cardboard_、Glass_、Metal_、
                                  # Paper_、Plastic_、Miscellaneous Trash_
```

下载地址：

- TrashNet：<https://github.com/garythung/trashnet>
- RealWaste：<https://doi.org/10.3390/info14120633>

## 生成派生数据

```powershell
$env:DSH_DS='2'
python src/data_prep2.py     # 生成 data/merged/、index2.csv、split2.json、dup_groups2.json、quality2.json
python tools/rededup.py      # 可选：复核近重复检测
python tools/dup_audit2.py   # 可选：复核 dHash-only 链（最大 371 张）与像素校验后 34 组 94 张
python src/features.py       # 生成 feat_hand2.npy、feat_deep2.npy（需要 data/merged/ 与 ONNX 模型）
```

`src/data_prep2.py` 会把两个来源的图像硬链接到 `data/merged/<class>/`，并生成与仓库中同名的索引/划分文件。若只复现论文数字，可直接使用仓库中的 `index2.csv`、`split2.json`、`feat_meta2.json`，无需重新生成划分；但 `feat_hand2.npy`、`feat_deep2.npy` 等特征数组需要由 `src/features.py` 重新提取。

`tools/seg_masks.py` 生成的 `masks/` 与 `tools/seg_control.py` 使用的掩码也不提交，可按补充材料 E 节命令重新生成。
