# -*- coding: utf-8 -*-
"""Build the T1-T14 self-audit task card."""
import os
import sys

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import docx_helpers as H  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "第44组_期末报告_T1-T14自审任务卡.docx")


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


def main():
    doc = docx.Document()
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.0)
    s.top_margin = s.bottom_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name = H.BODY_EN
    st.font.size = Pt(10.5)

    para(doc, "第44组　期末报告 T1–T14 自审任务卡", size=16, bold=True,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
    para(doc, "《相似簇感知的生活垃圾图像识别与轻量迁移》", size=10.5,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    para(doc, "说明：原意见 T1–T14 来自旧版 TrashNet 单数据集报告（381 张测试集）的审稿清单；"
              "最终版已改为 TrashNet+RealWaste 合并数据集（6 114 张，918 张测试集），表号与节号均有变化。"
              "本表按问题实质逐条核查其在最终版中的对应位置与现状，而不是按旧表号机械对照。",
         size=9, after=6)
    header = ["编号", "原意见（摘要）", "最终版对应位置", "核查结果与处理"]
    rows = [
        ["T1", "单一因素/基线口径：一行只改变一个因素",
         "5.2、表 4、表 7",
         "发现同类问题：5.2 原以 0.6187/0.7908 为基线，而表 4 的 softmax 是训练增强后的 0.6471/0.8170。"
         "已改为 0.6187→0.6471→0.6590、0.7908→0.8170→0.8410，并注明表 4 前四列为训练增强、"
         "最后一列加 TTA4。已修复。"],
        ["T2", "手工+softmax 数值在表 4、表 7、5.2 间一致",
         "表 4、表 7、5.2",
         "两表均为 0.6471（训练增强）；5.2 明确区分 0.6187（无增强）/0.6471（增强）/0.6590（增强+TTA4）；"
         "旧 0.7559 不存在。已一致。"],
        ["T3", "错误结构“前三名不变”的表述",
         "5.11",
         "5.11 报告 66 个错误的具体类型，不再声称前三名不变；旧结论已删除。已解决。"],
        ["T4", "“有三点”与实际列项数不一致",
         "5.16",
         "5.16 说“三点”并列出三点；局限说“四”并列出四项。已一致。"],
        ["T5", "压缩包大小与解压总量矛盾",
         "3.1",
         "3.1 未报告 zip 大小，仅报告图像张数与类别分布；旧矛盾不存在。不适用。"],
        ["T6", "类内/类间比值 2.30 的方向表述",
         "3.1",
         "最终版未使用该比值，也未给出“可分性尚可”的旧表述。不适用。"],
        ["T7", "数据下载日期与提交日期不自洽",
         "3.1/封面",
         "3.1 未写数据下载日期；封面日期不与之冲突。不适用。"],
        ["T8", "0.23/0.32/0.8451 的口径与数值",
         "5.2",
         "5.2 使用 0.6187/0.6471/0.6590，未出现旧数值。不适用/已替换。"],
        ["T9", "每轮耗时 75 s 与 70 s 不一致",
         "5.1/5.17",
         "未报告每轮训练耗时；5.17 报告推理延迟，口径不同。不适用。"],
        ["T10", "总训练耗时与各分项不相容",
         "5.1/5.17",
         "未报告总训练耗时；5.17 为推理延迟。不适用。"],
        ["T11", "2 527×4×4 ms 与 72 s 的换算",
         "5.17/表 18",
         "用实测 3.12 ms（单视图深度）与 100.06 ms（完整 TTA4）；旧 40 s/72 s 表述不存在。已替代。"],
        ["T12", "HOG/LBP 参数描述与维度矛盾",
         "4.1/补充材料 E",
         "4.1 只给 1 968 维与组成，未写旧 HOG/LBP 参数；实现见 src/handcraft.py，"
         "补充材料 E 给出复现命令。不适用/已简化。"],
        ["T13", "MLP 的“—”脚注与 p 值精度",
         "表 4/表 6",
         "表 4 的 MLP 有完整数值；表 6 的 p 值为 7.4×10⁻¹³ 与 0.064。已解决。"],
        ["T14", "softmax 与 kNN 同分的表注",
         "表 4",
         "表 4 无同分；手工 softmax 0.6471 vs kNN 0.6176，深度 0.7789 vs 0.8083。不适用。"],
    ]
    H.add_table(doc, header, rows, widths_cm=[1.1, 3.5, 2.8, 8.4], font_pt=8)
    para(doc, "", size=4, after=2)
    para(doc, "附加核查（5.8 配对检验）：固定 918 张测试集的泄漏对照中，19 张泄漏图像由 13/19 提高到 19/19"
              "（精确副本与重裁剪副本均为 19/19）；对这 19 张做 McNemar 检验，6 对不一致（均为基线错、"
              "泄漏后对），精确双侧 p=0.031。整体 918 张的净效应为 0.0～0.3 个百分点，不能把 19 张上的"
              "显著性解读为整体性能提升。该检验已补入 5.8 与补充材料表 F1 的说明。",
         size=9, before=6, after=4)
    para(doc, "另：准备 GitHub 仓库时复核背景代理范围，f=0.5/0.6/0.7 的准确率为 0.7495/0.6863/0.5959，"
              "论文原写 0.60～0.76，已将 0.76 更正为 0.75；补充材料表 H 原本即为 0.75/0.69/0.60。"
              "论文与 README 已同步。", size=9, after=4)
    para(doc, "结论：T1 是最终版中唯一仍需处理的同类问题，已修复；T2–T14 已解决或不适用。"
              "5.8 的配对检验已补；背景代理范围 0.76→0.75 已更正。", size=9, bold=True, after=2)
    para(doc, "核查日期：2026-12-20", size=9, after=2)
    H.add_page_number_footer(doc.sections[0])
    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
