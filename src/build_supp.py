# -*- coding: utf-8 -*-
"""Build the supplementary material (PDF-ready docx)."""
import json
import os
import sys

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import docx_helpers as H  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "第44组_期末报告_补充材料.docx")

CN = {"cardboard": "纸板", "glass": "玻璃", "metal": "金属",
      "paper": "纸张", "plastic": "塑料", "trash": "其他垃圾"}
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def para(doc, text="", size=10.5, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT,
         before=0, after=2, line=1.25):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = align
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = line
    if text:
        r = p.add_run(text)
        H.set_run_font(r, size=size, bold=bold)
    return p


def heading(doc, text, size=12):
    return para(doc, text, size=size, bold=True, before=10, after=4)


def table(doc, caption, header, rows, widths):
    para(doc, caption, size=8.5, bold=True, before=6, after=2,
         align=WD_ALIGN_PARAGRAPH.CENTER)
    t = H.add_table(doc, header, rows, widths_cm=widths, font_pt=8)
    para(doc, "", size=4, after=2)
    return t


def parse_run(k):
    parts = k.split("|")
    if parts[1].startswith("pca"):
        return parts[0], parts[1], parts[2], parts[3], "—", "noTTA"
    feat, clf, aug, last = parts[0], parts[1], parts[2], parts[3]
    if last in ("no_cw", "cw"):
        return feat, "—", clf, aug, last, "noTTA"
    return feat, "—", clf, aug, "—", last


def main():
    doc = docx.Document()
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.0)
    s.top_margin = s.bottom_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name = H.BODY_EN
    st.font.size = Pt(10.5)

    para(doc, "补充材料", size=18, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    para(doc, "《相似簇感知的生活垃圾图像识别与轻量迁移》", size=11,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    para(doc, "第 44 组　胡菲，杨佳凝，季语瞳", size=9,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    para(doc, "本材料中的表号以 A–N 开头，与正文的表 1–表 19 相互独立。",
         size=9, after=8)

    # ---------------- A
    heading(doc, "A　全部冻结特征实验（39 组）")
    R = json.load(open(os.path.join(RES, "experiments2.json"), encoding="utf-8"))["runs"]
    rows = []
    for k, v in sorted(R.items(), key=lambda kv: -kv[1]["metrics"]["accuracy"]):
        feat, pca, clf, aug, cw, tta = parse_run(k)
        rows.append([feat, pca, clf, aug, cw, tta, f"{v['metrics']['accuracy']:.4f}",
                     f"{v['metrics']['macro_f1']:.4f}"])
    table(doc, "表 A1　全部 39 组冻结特征实验（测试集 918 张）",
          ["特征", "PCA", "分类器", "训练增强", "类别加权", "TTA", "准确率", "宏 F1"],
          rows, [1.3, 1.1, 1.5, 1.5, 1.5, 1.2, 1.5, 1.4])
    para(doc, "说明：特征 hand 为 1 968 维手工特征，deep 为 1 280 维 MobileNetV2 特征，fused 为二者拼接；"
              "PCA 列的 64/128/256 表示降到对应维度；“—”表示该设置不适用。所有结果使用同一划分与同一测试集。",
         size=8.5)

    # ---------------- B
    heading(doc, "B　各类别的精确率、召回率与 F1")
    F = json.load(open(os.path.join(RES, "finetune2.json"), encoding="utf-8"))
    best = json.load(open(os.path.join(RES, "experiments2.json"), encoding="utf-8"))["runs"]["fused|softmax|aug|TTA4"]
    rows = []
    for c in CLASSES:
        b = best["metrics"]["per_class"][c]
        f = F["tta4"]["per_class"][c]
        rows.append([CN[c], f"{b['precision']:.3f}", f"{b['recall']:.3f}", f"{b['f1']:.3f}",
                     f"{f['precision']:.3f}", f"{f['recall']:.3f}", f"{f['f1']:.3f}"])
    table(doc, "表 B1　冻结融合特征（TTA4）与端到端微调（TTA4）的各类别指标",
          ["类别", "冻结 P", "冻结 R", "冻结 F1", "微调 P", "微调 R", "微调 F1"],
          rows, [1.6, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5])

    # ---------------- C
    heading(doc, "C　10 次重复划分的逐次结果")
    M = json.load(open(os.path.join(RES, "multiseed2.json"), encoding="utf-8"))
    rows = [[str(r["seed"]), str(r["n_train"]), str(r["n_test"]),
             f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}"] for r in M["runs"]]
    sm = M["summary"]
    rows.append(["平均±标准差", "—", "—", f"{sm['acc_mean']:.4f}±{sm['acc_std']:.4f}",
                 f"{sm['f1_mean']:.4f}±{sm['f1_std']:.4f}"])
    table(doc, "表 C1　不同随机种子下的划分与结果（冻结融合特征，TTA4）",
          ["随机种子", "训练数", "测试数", "准确率", "宏 F1"], rows,
          [3.2, 1.8, 1.8, 2.2, 2.2])

    # ---------------- D
    heading(doc, "D　RealWaste 的类别映射")
    rows = [["Cardboard", "纸板", "461", "保留"],
            ["Glass", "玻璃", "420", "保留"],
            ["Metal", "金属", "790", "保留"],
            ["Paper", "纸张", "500", "保留"],
            ["Plastic", "塑料", "921", "保留"],
            ["Miscellaneous Trash", "其他垃圾", "495", "保留"],
            ["Food Organics", "—", "—", "未使用"],
            ["Textile Trash", "—", "—", "未使用"],
            ["Vegetation", "—", "—", "未使用"]]
    table(doc, "表 D1　RealWaste 九个类别到六个类别的映射",
          ["RealWaste 类别", "合并后类别", "图像数", "处理"], rows,
          [4.0, 3.0, 2.0, 2.0])
    para(doc, "说明：RealWaste 共 4 752 张、九类；本文使用其中六类共 3 587 张，未使用厨余、纺织物与植被三类"
              "（合计 1 165 张），原因是 TrashNet 与国家标准六分类体系中没有对应类别。", size=8.5)

    # ---------------- E
    heading(doc, "E　复现说明")
    para(doc, "环境：Windows 11，Python 3.14，torch 2.15.0+cpu，torchvision 0.29.2+cpu，NumPy/SciPy/Pillow/"
              "Matplotlib；全部实验在 CPU 上完成。随机种子固定为 20261017（重复划分实验除外）。", size=9.5)
    para(doc, "主要命令：", size=9.5)
    for cmd in ["python src/data_prep2.py",
                "python tools/rededup.py",
                "python tools/dup_audit2.py",
                "python src/features.py",
                "python src/experiments.py",
                "python src/finetune.py --epochs 12",
                "python tools/finetune_stats2.py",
                "python tools/cluster_boot.py",
                "python tools/per_domain.py",
                "python tools/multiseed.py",
                "python tools/protocol_ablation.py",
                "python tools/leakage_fixed_test.py",
                "python tools/object_background_control.py",
                "python src/finetune.py --epochs 3 --init models/finetune2.pt --bg_aug 0.7 --bg_frac 0.7 --tag bg --lr_head 3e-4 --lr_bb 1e-4",
                "python src/finetune.py --epochs 3 --init models/finetune_bg2.pt --bg_aug 0.5 --bg_frac 0.7 --tag bg6 --lr_head 1e-4 --lr_bb 5e-5",
                "python tools/object_background_control.py --ckpt models/finetune_bg62.pt --tag _bg6",
                "python tools/seg_masks.py --split train,test",
                "python tools/seg_control.py --ckpt models/finetune2.pt --mask_dir masks",
                "python src/finetune.py --epochs 3 --init models/finetune2.pt --seg_aug 0.7 --tag seg --lr_head 3e-4 --lr_bb 1e-4",
                "python tools/seg_control.py --ckpt models/finetune_seg2.pt --mask_dir masks --tag _seg",
                "python tools/cross_domain.py",
                "python tools/domain_adapt.py",
                "python tools/resource_latency.py",
                "python tools/trashnet_subset.py",
                "python src/features_backbone.py resnet18",
                "python src/features_backbone.py efficientnet_b0",
                "python src/features_backbone.py mobilenet_v2",
                "python tools/eval_backbone.py mobilenet_v2 resnet18 efficientnet_b0"]:
        p = para(doc, cmd, size=9)
        p.paragraph_format.left_indent = Pt(12)
    para(doc, "数据来源：TrashNet（Thung and Yang，2016）与 RealWaste（Single et al.，2023），"
              "仅用于学术研究；处理后的索引、划分、特征与结果文件随代码一并提供。仓库："
              "https://github.com/henai070306-blip/household-waste-recognition。", size=8.5)

    # ---------------- F
    heading(doc, "F　固定测试集的近重复泄漏量化")
    L = json.load(open(os.path.join(RES, "leakage_fixed_test2.json"), encoding="utf-8"))
    rows = []
    for key, label in (("base", "基线（簇感知训练集）"), ("exact", "精确副本泄漏"),
                       ("aug", "重裁剪副本泄漏")):
        r = L[key]
        rows.append([label, f"{r['main']['test_accuracy']:.4f}",
                     f"{r['tta']['test_accuracy']:.4f}",
                     f"{r['main']['test_cluster_correct']}/19",
                     f"{r['tta']['test_cluster_correct']}/19"])
    table(doc, "表 F1　固定 918 张测试集，只改变训练集（冻结融合特征）",
          ["训练集", "准确率（主协议）", "准确率（TTA4）", "19 张泄漏图像（主）", "19 张泄漏图像（TTA4）"],
          rows, [3.2, 1.8, 1.7, 2.0, 2.0])
    para(doc, "说明：基线为本文簇感知训练集（4 274 张）；精确副本泄漏把 6 个测试簇（规模 8、3、2、2、2、2，"
              "共 19 张）加入训练集，并等量移除同类别、同来源的训练图像；重裁剪副本用新的随机裁剪种子重新提取"
              "这 19 张图像的特征。主协议在验证集第 0 视图上选择正则系数，TTA4 协议在验证集四视图 TTA 上选择。"
              "19 张图像只占测试集的 2.1%，基线有 6 张错误，直接贡献上限为 0.65 个百分点。对这 19 张做 McNemar "
              "检验，6 对不一致（均为基线错、泄漏后对），精确双侧 p=0.031；但整体 918 张的净效应为 0.0～0.3 个百分点。",
         size=8.5)

    # ---------------- G
    heading(doc, "G　近重复簇的规模分布")
    rows = [["1（单张）", "6 020", "6 020", "4 220", "901", "899"],
            ["2", "27", "54", "38", "8", "8"],
            ["3", "4", "12", "6", "3", "3"],
            ["8", "1", "8", "0", "0", "8"],
            ["10", "2", "20", "10", "10", "0"],
            ["合计", "6 054", "6 114", "4 274", "922", "918"]]
    table(doc, "表 G1　近重复簇的规模分布与划分",
          ["簇规模（张）", "组数", "图像数", "训练图像", "验证图像", "测试图像"], rows,
          [1.8, 1.5, 1.6, 1.8, 1.8, 1.8])
    para(doc, "说明：规模≥2 的近重复簇共 34 组 94 张，其余 6 020 张为单张簇；组数合计 6 054 个簇。"
              "测试列的 918 张与正文表 4 的测试集一致。", size=8.5)

    # ---------------- H
    heading(doc, "H　对象/背景代理对照")
    O = json.load(open(os.path.join(RES, "object_background2.json"), encoding="utf-8"))
    rows = []
    for frac in ("0.5", "0.6", "0.7"):
        F = O["fractions"][frac]
        for name, label in (("full", "全图"), ("object", "对象代理"),
                            ("background", "背景代理")):
            a = F[f"{name}_single"]
            b = F[f"{name}_flip"]
            rows.append([frac, label, f"{a['accuracy']:.4f}", f"{b['accuracy']:.4f}",
                         f"{a['macro_f1']:.4f}", f"{b['macro_f1']:.4f}"])
    rows.append(["—", "多数类（塑料）", f"{O['majority_baseline']:.4f}", "—", "—", "—"])
    table(doc, "表 H1　对象/背景代理对照（同一微调模型，测试集 918 张）",
          ["中心比例", "条件", "单视图准确率", "翻转 TTA 准确率", "单视图宏 F1", "翻转 TTA 宏 F1"],
          rows, [1.4, 2.7, 1.9, 1.9, 1.7, 1.7])
    para(doc, "说明：对象代理取中心 f×f 区域并放大回 224；背景代理把中心 f×f 区域替换为该图外圈背景的平均"
              "颜色，保留外圈背景；全图为 224×224 中心视图。同一模型、同一权重、同一预处理，只改变输入区域。"
              "多数类基线为测试集中最多的塑料类（210/918=0.2288）。该对照是中心区域的粗代理，不是精确分割。",
         size=8.5)

    # ---------------- I
    heading(doc, "I　背景随机化缓解")
    F0 = json.load(open(os.path.join(RES, "finetune2.json"), encoding="utf-8"))
    F3 = json.load(open(os.path.join(RES, "finetune_bg2.json"), encoding="utf-8"))
    F6 = json.load(open(os.path.join(RES, "finetune_bg62.json"), encoding="utf-8"))
    O0 = json.load(open(os.path.join(RES, "object_background2.json"), encoding="utf-8"))
    O3 = json.load(open(os.path.join(RES, "object_background_bg2.json"), encoding="utf-8"))
    O6 = json.load(open(os.path.join(RES, "object_background_bg62.json"), encoding="utf-8"))
    rows = []
    for label, F, O in (("基线微调", F0, O0),
                        ("背景随机化 3 轮", F3, O3),
                        ("背景随机化 6 轮", F6, O6)):
        rows.append([label, f"{F['single']['accuracy']:.4f}", f"{F['tta4']['accuracy']:.4f}",
                     f"{O['fractions']['0.6']['background_single']['accuracy']:.4f}",
                     f"{O['fractions']['0.7']['background_single']['accuracy']:.4f}",
                     f"{O['fractions']['0.6']['object_single']['accuracy']:.4f}",
                     f"{O['fractions']['0.7']['object_single']['accuracy']:.4f}"])
    table(doc, "表 I1　背景随机化缓解的完整结果（测试集 918 张）",
          ["模型", "全图单视图", "全图 TTA4", "背景 f=0.6", "背景 f=0.7", "对象 f=0.6", "对象 f=0.7"],
          rows, [3.1, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5])
    para(doc, "说明：全图单视图/TTA4 来自端到端微调结果，背景/对象代理为单视图，来自对象/背景对照。"
              "背景随机化在训练时以概率 p 把图像外圈 30% 替换为随机纯色、保留中心 70%；3 轮模型 p=0.7，"
              "6 轮模型先 p=0.7 再 p=0.5。3 轮模型从基线微调模型继续训练 3 轮（学习率 3e-4/1e-4），"
              "6 轮模型再从 3 轮模型继续训练 3 轮（学习率 1e-4/5e-5）。", size=8.5)

    # ---------------- J
    heading(doc, "J　分割掩码对象/背景对照")
    S0 = json.load(open(os.path.join(RES, "seg_control2.json"), encoding="utf-8"))
    rows = []
    for name, label in (("full", "全图"), ("object", "对象代理"), ("background", "背景代理")):
        a = S0["conditions"][name][f"{name}_single"]
        b = S0["conditions"][name][f"{name}_flip"]
        rows.append([label, f"{a['accuracy']:.4f}", f"{b['accuracy']:.4f}",
                     f"{a['macro_f1']:.4f}", f"{b['macro_f1']:.4f}"])
    rows.append(["多数类（塑料）", f"{0.2288:.4f}", "—", "—", "—"])
    table(doc, "表 J1　分割掩码对象/背景对照（同一微调模型，测试集 918 张）",
          ["条件", "单视图准确率", "翻转 TTA 准确率", "单视图宏 F1", "翻转 TTA 宏 F1"],
          rows, [2.2, 1.8, 1.8, 1.6, 1.6])
    para(doc, "说明：GrabCut 掩码以 4% 边距矩形初始化、5 次迭代、取最大连通域、填洞并平滑；掩码平均面积"
              " 0.391（TrashNet 0.539，RealWaste 0.287）。对象代理保留掩码内对象、用背景均色填充掩码外；"
              "背景代理保留掩码外背景、用背景均色填充掩码内。全图单视图 0.9172（TTA4 0.9281）。"
              "多数类基线为测试集中最多的塑料类（210/918=0.2288）。", size=8.5)

    # ---------------- K
    heading(doc, "K　分割掩码背景随机化缓解")
    S1 = json.load(open(os.path.join(RES, "seg_control_seg2.json"), encoding="utf-8"))
    F1 = json.load(open(os.path.join(RES, "finetune_seg2.json"), encoding="utf-8"))
    rows = []
    for label, F, S in (("基线微调", F0, S0), ("分割掩码背景随机化", F1, S1)):
        rows.append([label, f"{F['single']['accuracy']:.4f}", f"{F['tta4']['accuracy']:.4f}",
                     f"{S['conditions']['background']['background_single']['accuracy']:.4f}",
                     f"{S['conditions']['object']['object_single']['accuracy']:.4f}",
                     f"{S['conditions']['background']['background_single']['macro_f1']:.4f}",
                     f"{S['conditions']['object']['object_single']['macro_f1']:.4f}"])
    table(doc, "表 K1　分割掩码背景随机化缓解的完整结果（测试集 918 张）",
          ["模型", "全图单视图", "全图 TTA4", "背景代理", "对象代理", "背景宏 F1", "对象宏 F1"],
          rows, [3.3, 1.5, 1.5, 1.4, 1.4, 1.4, 1.4])
    para(doc, "说明：全图单视图/TTA4 来自端到端微调结果，背景/对象代理为单视图，来自分割掩码对照。"
              "分割掩码缓解从基线微调模型出发，以概率 0.7 把 GrabCut 掩码外的背景替换为随机纯色，"
              "训练 3 轮（学习率 3e-4/1e-4）。与基线相比，对象代理提高 5.7 个百分点，背景代理下降"
              " 2.1 个百分点，全图 TTA4 下降 3.2 个百分点。", size=8.5)

    # ---------------- L
    heading(doc, "L　无监督域适应")
    DA = json.load(open(os.path.join(RES, "domain_adapt2.json"), encoding="utf-8"))
    rows = []
    for key, label in (("baseline", "基线（源域 z-score）"),
                       ("target_zscore", "目标域 z-score"),
                       ("target_zscore_pseudo", "目标域 z-score+伪标签"),
                       ("mmd_feat", "MMD-feat（512 特征）")):
        for direction, dlabel in (("trashnet->realwaste", "T→R"),
                                  ("realwaste->trashnet", "R→T")):
            pc = DA[direction]["methods"][key]["per_class_recall"]
            rows.append([label, dlabel, f"{pc['cardboard']:.3f}", f"{pc['glass']:.3f}",
                         f"{pc['metal']:.3f}", f"{pc['paper']:.3f}", f"{pc['plastic']:.3f}",
                         f"{pc['trash']:.3f}"])
    table(doc, "表 L1　无监督域适应的逐类召回率（冻结融合特征，留一来源）",
          ["方法", "方向", "纸板", "玻璃", "金属", "纸张", "塑料", "其他"],
          rows, [2.8, 1.8, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2])
    para(doc, "说明：T=TrashNet，R=RealWaste。目标域训练集只使用无标签特征，目标域标签不参与训练或方法选择；"
              "正则系数在源域验证集上"
              "选择。目标域 z-score 把两个域分别标准化；MMD-feat 按线性 MMD 保留 512 个低漂移原始特征；"
              "目标域 z-score+伪标签用源域模型在目标域训练集上选每类置信度最高的 100 个样本（置信度≥0.5）"
              "加入训练后重训。完整方法与准确率/宏 F1 见正文表 17，结果文件为 results/domain_adapt2.json。",
         size=8.5)

    # ---------------- M
    heading(doc, "M　资源与延迟")
    RL = json.load(open(os.path.join(RES, "resource_latency2.json"), encoding="utf-8"))
    para(doc, "测量条件：i5-13420H、8 线程、批大小 1、224×224 输入；预热 5 次，深度前向重复 30 次、"
              "完整流程重复 10 次，取中位数；测试图像为 cardboard/cardboard104.jpg。表 M1 为组件与"
              "深度前向，表 M2 为完整流程；正文表 18 给出中位数汇总，结果文件为 "
              "results/resource_latency2.json。模型大小按 float32 参数量×4 计（ONNX 为文件大小）。", size=8.5)
    rows = []
    for key, label in (("preprocess_frozen_4views", "冻结预处理（4 视图）"),
                       ("preprocess_finetune_4views", "微调预处理（4 视图）"),
                       ("hand_single", "手工特征（单视图）"),
                       ("hand_tta4", "手工特征（4 视图）"),
                       ("mobilenetv2_onnx_single", "ONNX MobileNetV2 深度（单视图）"),
                       ("mobilenetv2_onnx_tta4", "ONNX MobileNetV2 深度（4 视图）"),
                       ("mobilenetv2_torch_single", "torchvision MobileNetV2 深度（单视图）"),
                       ("mobilenetv2_torch_tta4", "torchvision MobileNetV2 深度（4 视图）"),
                       ("resnet18_single", "ResNet18 深度（单视图）"),
                       ("resnet18_tta4", "ResNet18 深度（4 视图）"),
                       ("efficientnet_b0_single", "EfficientNet-B0 深度（单视图）"),
                       ("efficientnet_b0_tta4", "EfficientNet-B0 深度（4 视图）"),
                       ("finetune_single", "端到端微调（单视图）"),
                       ("finetune_tta4", "端到端微调（4 视图）")):
        v = RL["components"].get(key) or RL["deep"][key]
        rows.append([label, f"{v['median']:.2f}", f"{v['mean']:.2f}", f"{v['std']:.2f}"])
    table(doc, "表 M1　资源与延迟的组件测量（单张 224×224 图像）",
          ["组件", "中位数/ms", "均值/ms", "标准差/ms"],
          rows, [5.4, 2.2, 2.2, 2.2])
    rows = []
    for key, label in (("mobilenetv2_onnx", "主流程（ONNX）"),
                       ("mobilenetv2_torch", "同权重对照（torchvision）"),
                       ("resnet18", "ResNet18"), ("efficientnet_b0", "EfficientNet-B0"),
                       ("finetune", "端到端微调")):
        p = RL["pipelines"][key]
        rows.append([label,
                     f"{p['single']['median']:.2f}", f"{p['single']['mean']:.2f}",
                     f"{p['tta4']['median']:.2f}", f"{p['tta4']['mean']:.2f}"])
    table(doc, "表 M2　完整流程的单视图与四视图 TTA 延迟（单张 224×224 图像）",
          ["流程", "单视图中位数/ms", "单视图均值/ms", "TTA4 中位数/ms", "TTA4 均值/ms"],
          rows, [3.4, 2.2, 2.2, 2.2, 2.2])
    para(doc, "说明：单视图列只计深度网络前向；TTA4 列为完整流程，冻结流程含解码/预处理、4 视图手工特征、"
              "4 视图深度特征与 softmax，端到端微调不含手工特征。冻结流程的四视图 TTA 主要耗在手工特征"
              "（4 视图约 74 ms），端到端微调的四视图 TTA 快于冻结融合流程。", size=8.5)

    # ---------------- N
    heading(doc, "N　TrashNet 子集逐类召回率")
    TS = json.load(open(os.path.join(RES, "trashnet_subset2.json"), encoding="utf-8"))
    rows = []
    for key, label in (("mobilenetv2_onnx", "主流程（ONNX 融合）"),
                       ("mobilenetv2_torch", "同权重对照（torchvision 融合）"),
                       ("resnet18", "ResNet18 融合"),
                       ("efficientnet_b0", "EfficientNet-B0 融合"),
                       ("finetune", "端到端微调 MobileNetV2")):
        t = TS[key]["trashnet"]
        pc = t["per_class_recall"]
        rows.append([label, f"{t['accuracy']:.4f}", f"{t['macro_f1']:.4f}",
                     f"{pc['cardboard']:.3f}", f"{pc['glass']:.3f}", f"{pc['metal']:.3f}",
                     f"{pc['paper']:.3f}", f"{pc['plastic']:.3f}", f"{pc['trash']:.3f}"])
    table(doc, "表 N1　固定测试集的 TrashNet 子集结果（n=380）",
          ["方法", "准确率", "宏 F1", "纸板", "玻璃", "金属", "纸张", "塑料", "其他"],
          rows, [3.4, 1.2, 1.2, 1.15, 1.15, 1.15, 1.15, 1.15, 1.15])
    para(doc, "说明：所有模型均在合并数据集上训练，评估时取固定 918 张测试集中的 380 张 TrashNet 图像；"
              "它们不是仅用 TrashNet 训练的模型，不能与 TrashNet 单独数据集的报告值直接等同。准确率/宏 F1 "
              "与正文表 19 对应；结果文件为 results/trashnet_subset2.json。", size=8.5)

    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
