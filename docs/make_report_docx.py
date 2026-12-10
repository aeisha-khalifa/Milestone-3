"""Build docs/final_report.docx from docs/final_report.md:  python docs/make_report_docx.py

Needs python-docx (pip install python-docx). Handles the Markdown used in the report: headings, paragraphs, bullet and
numbered lists, pipe tables, bold, italic, code, and images (also inside table cells).
"""
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "final_report.md")
OUT = os.path.join(HERE, "final_report.docx")

INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*?\*)")
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def add_runs(par, text, size=None, bold_all=False):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = "Consolas"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
            run.font.size = Pt((size or 10) - 1)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = par.add_run(part[1:-1])
            run.italic = True
        else:
            run = par.add_run(part)
        if bold_all:
            run.bold = True
        if size and not (part.startswith("`") and part.endswith("`")):
            run.font.size = Pt(size)


def shade(cell, colour):
    pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), colour)
    pr.append(shd)


def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip().replace("\\|", "|") for c in line.split("|")]


def add_table(doc, rows):
    header, body = rows[0], rows[2:]
    ncols = len(header)
    table = doc.add_table(rows=1 + len(body), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    size = 8.5 if ncols >= 7 else 9.5
    has_image = any(IMAGE.search(c) for r in rows for c in r)
    for j, text in enumerate(header):
        cell = table.rows[0].cells[j]
        shade(cell, "D9E2F3")
        par = cell.paragraphs[0]
        add_runs(par, text, size=size, bold_all=True)
    for i, row in enumerate(body, start=1):
        for j in range(ncols):
            text = row[j] if j < len(row) else ""
            cell = table.rows[i].cells[j]
            par = cell.paragraphs[0]
            m = IMAGE.search(text)
            if m:
                path = os.path.normpath(os.path.join(HERE, m.group(2)))
                if os.path.exists(path):
                    par.add_run().add_picture(path, width=Inches(2.05))
                continue
            add_runs(par, text, size=size)
    if has_image:
        return
    doc.add_paragraph()


def main():
    if not os.path.exists(SRC):
        sys.exit("missing " + SRC)
    lines = open(SRC, encoding="utf-8").read().split("\n")
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.9)
    sec.top_margin = sec.bottom_margin = Inches(0.9)
    base = doc.styles["Normal"]
    base.font.name = "Calibri"
    base.font.size = Pt(10.5)

    i = 0
    first_h1 = True
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("```"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                par = doc.add_paragraph()
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.left_indent = Inches(0.2)
                r = par.add_run(lines[i])
                r.font.name = "Consolas"
                r.font.size = Pt(7.5)
                i += 1
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            add_table(doc, rows)
            continue
        m = IMAGE.fullmatch(s)
        if m:
            path = os.path.normpath(os.path.join(HERE, m.group(2)))
            if os.path.exists(path):
                doc.add_picture(path, width=Inches(6.6))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = cap.add_run("Figure: " + m.group(1))
                run.italic = True
                run.font.size = Pt(9)
            i += 1
            continue
        h = re.match(r"^(#{1,4})\s+(.*)$", s)
        if h:
            level = len(h.group(1))
            if level == 1 and first_h1:
                title = doc.add_heading(h.group(2).replace("`", ""), level=0)
                first_h1 = False
            else:
                doc.add_heading(h.group(2).replace("`", ""), level=min(level, 3))
            i += 1
            continue
        b = re.match(r"^([*-])\s+(.*)$", s)
        n = re.match(r"^(\d+)\.\s+(.*)$", s)
        if b or n:
            text = (b or n).group(2)
            j = i + 1
            while j < len(lines) and lines[j].startswith("  ") and lines[j].strip() and not re.match(r"^\s*([*-]|\d+\.)\s", lines[j]):
                text += " " + lines[j].strip()
                j += 1
            if b:
                par = doc.add_paragraph(style="List Bullet")
            else:
                par = doc.add_paragraph()
                par.paragraph_format.left_indent = Inches(0.3)
                par.paragraph_format.first_line_indent = Inches(-0.25)
                text = n.group(1) + ". " + text
            add_runs(par, text)
            i = j
            continue
        text = s
        j = i + 1
        while j < len(lines) and lines[j].strip() and not re.match(r"^(#{1,4}\s|\||[*-]\s|\d+\.\s|!\[|---)", lines[j].strip()):
            text += " " + lines[j].strip()
            j += 1
        par = doc.add_paragraph()
        add_runs(par, text)
        i = j
    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
