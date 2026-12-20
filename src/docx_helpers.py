# -*- coding: utf-8 -*-
"""Helpers for building the report inside the course template without breaking its styles."""
import copy
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.table import Table
from docx.text.paragraph import Paragraph

BODY_CN = "宋体"
BODY_EN = "Times New Roman"
BODY_PT = 12          # 小四
CAPTION_PT = 10.5     # 五号
TABLE_PT = 10.5
LINE = 1.5


def set_run_font(run, size=None, cn=BODY_CN, en=BODY_EN, bold=None, color=None):
    run.font.name = en
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def style_paragraph(p, indent_chars=2.0, size=BODY_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                    space_before=0, space_after=4, line=LINE, keep_with_next=False):
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing = line
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.first_line_indent = Pt(size * indent_chars) if indent_chars else Pt(0)
    pf.keep_with_next = keep_with_next
    pf.widow_control = True


def add_body(doc, text, anchor=None, indent_chars=2.0, bold_prefix=None, size=BODY_PT,
             align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=4):
    """Add a body paragraph (optionally after a given paragraph element)."""
    p = doc.add_paragraph()
    style_paragraph(p, indent_chars=indent_chars, size=size, align=align, space_after=space_after)
    if bold_prefix:
        r = p.add_run(bold_prefix)
        set_run_font(r, size=size, bold=True)
    r = p.add_run(text)
    set_run_font(r, size=size)
    if anchor is not None:
        anchor.addnext(p._p)
    return p


def add_heading3(doc, text, anchor=None):
    p = doc.add_paragraph()
    style_paragraph(p, indent_chars=0, size=12, align=WD_ALIGN_PARAGRAPH.LEFT,
                    space_before=6, space_after=3, keep_with_next=True)
    r = p.add_run(text)
    set_run_font(r, size=12, cn="黑体", bold=True)
    if anchor is not None:
        anchor.addnext(p._p)
    return p


def add_caption(doc, text, anchor=None, space_before=2, space_after=8):
    p = doc.add_paragraph()
    style_paragraph(p, indent_chars=0, size=CAPTION_PT, align=WD_ALIGN_PARAGRAPH.CENTER,
                    space_before=space_before, space_after=space_after, line=1.0)
    r = p.add_run(text)
    set_run_font(r, size=CAPTION_PT, bold=True)
    if anchor is not None:
        anchor.addnext(p._p)
    return p


def add_picture(doc, path, width_cm, anchor=None, space_before=6, space_after=2):
    p = doc.add_paragraph()
    style_paragraph(p, indent_chars=0, size=BODY_PT, align=WD_ALIGN_PARAGRAPH.CENTER,
                    space_before=space_before, space_after=space_after, line=1.0, keep_with_next=True)
    r = p.add_run()
    r.add_picture(path, width=Cm(width_cm))
    if anchor is not None:
        anchor.addnext(p._p)
    return p


def _border_el(tag, sz=None, val="single"):
    el = OxmlElement(f"w:{tag}")
    el.set(qn("w:val"), val)
    if sz is not None:
        el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), "000000")
    return el


def _set_cell_border(cell, sz=4, color="808080"):
    """Deprecated: kept for compatibility, no longer used by add_table."""
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tcPr.append(borders)


def three_line(t, header_rows=1):
    """Turn a table into a booktabs-style three-line table.

    Top and bottom rules 1.5 pt, one 0.5 pt rule under the header, no vertical
    rules, no shading.
    """
    tblPr = t._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    borders.append(_border_el("top", 12))
    borders.append(_border_el("bottom", 12))
    borders.append(_border_el("left", val="none"))
    borders.append(_border_el("right", val="none"))
    borders.append(_border_el("insideH", val="none"))
    borders.append(_border_el("insideV", val="none"))
    tblPr.append(borders)

    # drop every cell-level border and shading
    for row in t.rows:
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            for tag in ("w:tcBorders", "w:shd"):
                el = tcPr.find(qn(tag))
                if el is not None:
                    tcPr.remove(el)

    # 0.5 pt rule under the header block
    for row in t.rows[:header_rows]:
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            b = OxmlElement("w:tcBorders")
            b.append(_border_el("bottom", 4))
            tcPr.append(b)


def shade_cell(cell, hex_fill="EAF1F8"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def add_table(doc, header, rows, widths_cm=None, anchor=None, font_pt=TABLE_PT,
              first_col_left=True, header_fill=None):
    n_rows = len(rows) + 1
    n_cols = len(header)
    t = doc.add_table(rows=n_rows, cols=n_cols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    # autofit=False already writes w:tblLayout type="fixed"; do not append a second one
    t.autofit = False

    if widths_cm:
        for j, w in enumerate(widths_cm):
            t.columns[j].width = Cm(w)
            for row in t.rows:
                row.cells[j].width = Cm(w)

    def fill(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
        cell.text = ""
        p = cell.paragraphs[0]
        style_paragraph(p, indent_chars=0, size=font_pt, align=align,
                        space_before=1.5, space_after=1.5, line=1.05)
        r = p.add_run(str(text))
        set_run_font(r, size=font_pt, bold=bold)

    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        fill(c, h, bold=True)
    for i, row in enumerate(rows, start=1):
        for j, v in enumerate(row):
            c = t.rows[i].cells[j]
            al = WD_ALIGN_PARAGRAPH.LEFT if (first_col_left and j == 0) else WD_ALIGN_PARAGRAPH.CENTER
            fill(c, v, align=al)

    three_line(t)

    # repeat header row on page breaks
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    trPr.append(th)

    # never split a row, and try to keep the whole table on one page
    for i, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        if i < len(t.rows) - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True

    if anchor is not None:
        anchor.addnext(t._tbl)
    return t


def add_page_number_footer(section, cn=BODY_CN, en=BODY_EN, size=10.5):
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    set_run_font(run, size=size)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    p._p.append(fld)


def delete_paragraph(p):
    el = p._p
    if el.getparent() is not None:
        el.getparent().remove(el)


def set_cell_text_vertical(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    va = OxmlElement("w:vAlign")
    va.set(qn("w:val"), "center")
    tcPr.append(va)
