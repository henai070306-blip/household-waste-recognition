# -*- coding: utf-8 -*-
"""Build the journal-style paper (two-column body) from paper_content.py."""
import os
import sys

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import docx_helpers as H
import paper_content as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("DSH_OUT", os.path.join(
    ROOT, "第44组_期末报告_相似簇感知的生活垃圾图像识别与轻量迁移.docx"))

BODY_PT = 10.5
CAP_PT = 8.0
TBL_PT = 8.0
TEXT_W = 8.4          # column width in cm


def set_doc_defaults(doc):
    st = doc.styles["Normal"]
    st.font.name = H.BODY_EN
    st.font.size = Pt(BODY_PT)
    rPr = st.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), H.BODY_EN)
    rFonts.set(qn("w:hAnsi"), H.BODY_EN)
    rFonts.set(qn("w:eastAsia"), H.BODY_CN)
    pf = st.paragraph_format
    pf.line_spacing = 1.25
    pf.space_before = Pt(0)
    pf.space_after = Pt(2)


def setup_page(doc):
    s = doc.sections[0]
    s.page_width = Cm(21.0)
    s.page_height = Cm(29.7)
    s.left_margin = Cm(1.8)
    s.right_margin = Cm(1.8)
    s.top_margin = Cm(2.0)
    s.bottom_margin = Cm(2.0)


def para(text="", size=BODY_PT, bold=False, cn=H.BODY_CN, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         indent=0.0, before=0, after=2, line=1.25, keep=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing = line
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.first_line_indent = Pt(size * indent) if indent else Pt(0)
    pf.keep_with_next = keep
    if text:
        r = p.add_run(text)
        H.set_run_font(r, size=size, cn=cn, bold=bold)
    return p


def add_runs(p, parts, size=BODY_PT):
    """parts: list of (text, bold) tuples."""
    for text, bold in parts:
        r = p.add_run(text)
        H.set_run_font(r, size=size, bold=bold)


def top_border(p):
    pPr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    top = OxmlElement("w:top")
    top.set(qn("w:val"), "single")
    top.set(qn("w:sz"), "4")
    top.set(qn("w:space"), "4")
    top.set(qn("w:color"), "000000")
    bdr.append(top)
    pPr.append(bdr)


def front_matter():
    para(C.TITLE_CN, size=18, bold=True, cn="黑体", align=WD_ALIGN_PARAGRAPH.CENTER,
         before=6, after=8, line=1.1)
    para(C.AUTHORS_CN, size=12, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    para(C.AFFIL_CN, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)

    # Chinese abstract
    p = para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=2, line=1.2)
    add_runs(p, [("摘　要：", True)], size=9)
    for i, (label, text) in enumerate(C.ABSTRACT_CN):
        add_runs(p, [(f"【{label}】", True), (text, False)], size=9)
    p = para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=2, line=1.2)
    add_runs(p, [("关键词：", True), (C.KEYWORDS_CN, False)], size=9)
    p = para(align=WD_ALIGN_PARAGRAPH.LEFT, after=10, line=1.2)
    add_runs(p, [(f"中图法分类号：{C.CLC}　　文献标志码：{C.DOC_CODE}", False)], size=9)

    # English block
    para(C.TITLE_EN, size=12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=4, line=1.1)
    para(C.AUTHORS_EN, size=10, align=WD_ALIGN_PARAGRAPH.CENTER, after=1)
    para(C.AFFIL_EN, size=9, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
    p = para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=2, line=1.2)
    add_runs(p, [("Abstract: ", True)], size=9)
    for i, (label, text) in enumerate(C.ABSTRACT_EN):
        add_runs(p, [(f"[{label}] ", True), (text, False)], size=9)
    p = para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=2, line=1.2)
    add_runs(p, [("Keywords: ", True), (C.KEYWORDS_EN, False)], size=9)

    # footnote block
    fn = para(C.FOOTNOTE, size=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=8, after=0, line=1.15)
    top_border(fn)


def two_columns(section):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), "2")
    cols.set(qn("w:space"), "425")
    cols.set(qn("w:sep"), "0")


def caption(text, en, before=2, after=1):
    p = para(text, size=CAP_PT, align=WD_ALIGN_PARAGRAPH.CENTER, before=before, after=after,
             line=1.05, keep=True)
    p2 = para(en, size=CAP_PT, align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=4, line=1.05)
    return p, p2


def tight_margins(t, lr=40, tb=0):
    tblPr = t._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", tb), ("left", lr), ("bottom", tb), ("right", lr)):
        el = OxmlElement("w:" + side)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    look = tblPr.find(qn("w:tblLook"))
    if look is not None:
        look.addprevious(mar)
    else:
        tblPr.append(mar)


def add_table_block(cn_cap, en_cap, header, rows, widths):
    caption(cn_cap, en_cap, before=6, after=2)
    total = sum(widths)
    scale = min(1.0, TEXT_W / total)
    ws = [w * scale for w in widths]
    t = H.add_table(doc, header, rows, widths_cm=ws, font_pt=TBL_PT)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tight_margins(t)
    para("", size=4, after=2, line=1.0)


def add_img_block(path, width, cn_cap, en_cap):
    p = para(align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=0, line=1.0, keep=True)
    r = p.add_run()
    r.add_picture(os.path.join(ROOT, path), width=Cm(min(width, TEXT_W)))
    caption(cn_cap, en_cap, before=2, after=6)


def body_blocks():
    first_ref = True
    for b in C.BLOCKS:
        kind = b[0]
        if kind == "h2":
            para(b[1], size=12, bold=True, cn="黑体", align=WD_ALIGN_PARAGRAPH.LEFT,
                 before=8, after=3, line=1.15, keep=True)
        elif kind == "h3":
            para(b[1], size=10.5, bold=True, cn="黑体", align=WD_ALIGN_PARAGRAPH.LEFT,
                 before=5, after=2, line=1.15, keep=True)
        elif kind == "p":
            para(b[1], size=BODY_PT, indent=2.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=2)
        elif kind == "table":
            add_table_block(b[1], b[2], b[3], b[4], b[5])
        elif kind == "img":
            add_img_block(b[1], b[2], b[3], b[4])
        elif kind == "ref":
            if first_ref:
                para("参考文献", size=12, bold=True, cn="黑体", align=WD_ALIGN_PARAGRAPH.LEFT,
                     before=10, after=4, line=1.15, keep=True)
                first_ref = False
            p = para(size=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=2, line=1.1)
            p.paragraph_format.left_indent = Pt(14)
            p.paragraph_format.first_line_indent = Pt(-14)
            r = p.add_run(b[1])
            H.set_run_font(r, size=8)


def main():
    global doc
    doc = docx.Document()
    setup_page(doc)
    set_doc_defaults(doc)
    front_matter()

    # section break -> two-column body
    sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
    two_columns(sec2)
    sec2.top_margin = Cm(2.0)
    sec2.bottom_margin = Cm(2.0)
    sec2.left_margin = Cm(1.8)
    sec2.right_margin = Cm(1.8)

    body_blocks()

    for s in doc.sections:
        H.add_page_number_footer(s)

    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
