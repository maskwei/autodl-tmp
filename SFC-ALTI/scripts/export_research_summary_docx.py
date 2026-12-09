#!/usr/bin/env python3
"""Export docs/OP_SAE_Research_Summary_and_Paper_Blueprint.md to a styled Word (.docx) document.

Features:
  - Cover header with title, subtitle, and project metadata
  - Clean Chinese + Latin typography (Microsoft YaHei / Consolas)
  - Automatic LaTeX-to-Unicode cleanup for crisp math readability in Word/WPS
  - Styled tables with navy header shading, zebra rows, light borders, and repeating headers
  - Left-bordered callout boxes for blockquotes and shaded monospace blocks for ASCII diagrams
"""
import argparse
from pathlib import Path
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MD = ROOT / 'docs' / 'OP_SAE_Research_Summary_and_Paper_Blueprint.md'
DEFAULT_DOCX = ROOT / 'docs' / 'OP_SAE_Research_Summary_and_Paper_Blueprint.docx'

NAVY = RGBColor(0x1B, 0x36, 0x5D)
BLUE = RGBColor(0x2C, 0x52, 0x82)
DARK = RGBColor(0x1A, 0x20, 0x2C)
MUTED = RGBColor(0x4A, 0x55, 0x68)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def clean_latex(text):
    """Convert common inline LaTeX math expressions into clean Unicode for Word readability."""
    def _rep(m):
        s = m.group(1)
        repls = [
            (r'\mathcal{J}', 'J'),
            (r'\mathcal{M}', 'M'),
            (r'\sigma_{\max}', 'σ_max'),
            (r'\sigma', 'σ'),
            (r'\Delta', 'Δ'),
            (r'\rho', 'ρ'),
            (r'\lambda', 'λ'),
            (r'\gamma', 'γ'),
            (r'\nabla', '∇'),
            (r'\sum', 'Σ'),
            (r'\prod', 'Π'),
            (r'\times', '×'),
            (r'\to', '→'),
            (r'\rightarrow', '→'),
            (r'\le', '≤'),
            (r'\ge', '≥'),
            (r'\approx', '≈'),
            (r'\top', 'ᵀ'),
            (r'\tilde{s}', 's̃'),
            (r'\tilde{J}', 'J̃'),
            (r'\text{Holm}', 'Holm'),
            (r'\text{concept}', 'concept'),
            (r'\text{margin}', 'margin'),
            (r'\text{pre}', 'pre'),
            (r'\text{NAE}', 'NAE'),
            (r'\text{CLS}', 'CLS'),
            (r'\text{ff}', 'ff'),
            (r'\|', '‖'),
            (r'\,', ' '),
            (r'\ ', ' '),
            (r'{,}', ','),
        ]
        for a, b in repls:
            s = s.replace(a, b)
        s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
        s = re.sub(r'_\{([^}]*)\}', r'_\1', s)
        s = re.sub(r'\^\{([^}]*)\}', r'^\1', s)
        return s

    text = re.sub(r'\$([^$]+)\$', _rep, text)
    text = text.replace(r'\|', '|')
    return text


def set_run_font(run, font_name='Microsoft YaHei', size_pt=10.0, bold=False, italic=False, color=DARK):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.insert(0, rFonts)
    rFonts.set(qn('w:eastAsia'), font_name)
    rFonts.set(qn('w:ascii'), font_name)
    rFonts.set(qn('w:hAnsi'), font_name)


def add_formatted_runs(p, text, base_size=10.0, base_color=DARK, base_bold=False):
    """Parse **bold**, *italic*, and `code` spans into formatted runs."""
    text = clean_latex(text)
    pattern = re.compile(r'(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)')
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
            set_run_font(r, 'Microsoft YaHei', base_size, bold=base_bold, color=base_color)
        tok = m.group(0)
        if tok.startswith('**') and tok.endswith('**'):
            inner = tok[2:-2]
            if inner.startswith('`') and inner.endswith('`'):
                r = p.add_run(inner[1:-1])
                set_run_font(r, 'Consolas', max(8.5, base_size - 0.5), bold=True, color=base_color)
            else:
                r = p.add_run(inner)
                set_run_font(r, 'Microsoft YaHei', base_size, bold=True, color=base_color)
        elif tok.startswith('`') and tok.endswith('`'):
            r = p.add_run(tok[1:-1])
            set_run_font(r, 'Consolas', max(8.5, base_size - 0.5), bold=base_bold, color=BLUE if base_color == DARK else base_color)
        elif tok.startswith('*') and tok.endswith('*'):
            r = p.add_run(tok[1:-1])
            set_run_font(r, 'Microsoft YaHei', base_size, bold=base_bold, italic=True, color=base_color)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_font(r, 'Microsoft YaHei', base_size, bold=base_bold, color=base_color)


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for side, val in (('top', top), ('bottom', bottom), ('left', left), ('right', right)):
        node = OxmlElement(f'w:{side}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color='CBD5E0'):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="1B365D"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_callout_paragraph(doc, lines):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Cm(0.35)
    p.paragraph_format.right_indent = Cm(0.25)
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="8" w:color="2B6CB0"/>'
        f'</w:pBdr>'
    )
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="EBF8FF"/>')
    pPr.append(pBdr)
    pPr.append(shd)
    for idx, line in enumerate(lines):
        if idx > 0:
            p.add_run('\n')
        add_formatted_runs(p, line, base_size=9.5, base_color=DARK)


def add_code_block(doc, lines):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.08
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="4" w:color="CBD5E0"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="4" w:color="CBD5E0"/>'
        f'<w:left w:val="single" w:sz="4" w:space="6" w:color="CBD5E0"/>'
        f'<w:right w:val="single" w:sz="4" w:space="6" w:color="CBD5E0"/>'
        f'</w:pBdr>'
    )
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F4F6F8"/>')
    pPr.append(pBdr)
    pPr.append(shd)
    r = p.add_run('\n'.join(lines))
    set_run_font(r, 'Consolas', 7.8, color=DARK)


def add_table(doc, rows_data):
    if not rows_data:
        return
    n_cols = len(rows_data[0])
    table = doc.add_table(rows=len(rows_data), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_table_borders(table)

    # Compact font size for wider tables
    cell_font = 7.8 if n_cols >= 8 else (8.4 if n_cols >= 6 else 9.0)

    for r_idx, row_vals in enumerate(rows_data):
        row = table.rows[r_idx]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement('w:cantSplit'))
        if r_idx == 0:
            trPr.append(OxmlElement('w:tblHeader'))

        for c_idx in range(n_cols):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ''
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            if r_idx == 0:
                set_cell_shading(cell, '1B365D')
                add_formatted_runs(p, val, base_size=cell_font, base_color=WHITE, base_bold=True)
            else:
                if r_idx % 2 == 0:
                    set_cell_shading(cell, 'F7FAFC')
                add_formatted_runs(p, val, base_size=cell_font, base_color=DARK)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def parse_table_line(line):
    s = line.strip()
    if s.startswith('|'):
        s = s[1:]
    if s.endswith('|'):
        s = s[:-1]
    return [c.strip() for c in s.split('|')]


def is_sep_row(cells):
    return all(re.match(r'^:?-+:?$', c.replace(' ', '')) for c in cells if c != '')


def export_md_to_docx(md_path: Path, docx_path: Path):
    text = md_path.read_text(encoding='utf-8')
    lines = text.splitlines()

    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(1.8)
        section.right_margin = Cm(1.8)

    normal = doc.styles['Normal']
    normal.font.name = 'Microsoft YaHei'
    normal.font.size = Pt(10)
    normal._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')

    i = 0
    n = len(lines)
    first_h1_done = False

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Skip horizontal rules or blank lines
        if not stripped or stripped == '---':
            i += 1
            continue

        # Code block
        if stripped.startswith('```'):
            i += 1
            code_lines = []
            while i < n and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            add_code_block(doc, code_lines)
            continue

        # Blockquote / Callout
        if stripped.startswith('>'):
            q_lines = []
            while i < n and lines[i].strip().startswith('>'):
                q_lines.append(lines[i].strip().lstrip('>').strip())
                i += 1
            add_callout_paragraph(doc, q_lines)
            continue

        # Markdown Table
        if stripped.startswith('|') and i + 1 < n and lines[i + 1].strip().startswith('|'):
            header = parse_table_line(stripped)
            sep = parse_table_line(lines[i + 1])
            if is_sep_row(sep):
                rows_data = [header]
                i += 2
                while i < n and lines[i].strip().startswith('|'):
                    rows_data.append(parse_table_line(lines[i]))
                    i += 1
                add_table(doc, rows_data)
                continue

        # Headings
        if stripped.startswith('# '):
            title_txt = stripped[2:].strip()
            if not first_h1_done:
                first_h1_done = True
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(4)
                r = p.add_run(clean_latex(title_txt))
                set_run_font(r, 'Microsoft YaHei', 18.0, bold=True, color=NAVY)
                sub = doc.add_paragraph()
                sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
                sub.paragraph_format.space_before = Pt(0)
                sub.paragraph_format.space_after = Pt(10)
                rs = sub.add_run('Orthogonal-Projection SAE Attribution & QK Feature-Pair Circuits  |  2026-12-01')
                set_run_font(rs, 'Microsoft YaHei', 9.5, italic=True, color=MUTED)
            else:
                p = doc.add_heading(level=1)
                p.paragraph_format.space_before = Pt(12)
                p.paragraph_format.space_after = Pt(4)
                add_formatted_runs(p, title_txt, base_size=15.0, base_color=NAVY, base_bold=True)
            i += 1
            continue

        if stripped.startswith('## '):
            p = doc.add_heading(level=1)
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(5)
            pPr = p._p.get_or_add_pPr()
            pPr.append(parse_xml(
                f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="1B365D"/></w:pBdr>'
            ))
            add_formatted_runs(p, stripped[3:].strip(), base_size=13.5, base_color=NAVY, base_bold=True)
            i += 1
            continue

        if stripped.startswith('### '):
            p = doc.add_heading(level=2)
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, stripped[4:].strip(), base_size=11.5, base_color=BLUE, base_bold=True)
            i += 1
            continue

        if stripped.startswith('#### '):
            p = doc.add_heading(level=3)
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(2)
            add_formatted_runs(p, stripped[5:].strip(), base_size=10.5, base_color=DARK, base_bold=True)
            i += 1
            continue

        # Bulleted list
        m_bul = re.match(r'^(\s*)[-*]\s+(.*)$', line)
        if m_bul:
            indent_lvl = len(m_bul.group(1)) // 2
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.55 + 0.45 * indent_lvl)
            p.paragraph_format.first_line_indent = Cm(-0.35)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.18
            bullet_char = '• ' if indent_lvl == 0 else '◦ '
            rb = p.add_run(bullet_char)
            set_run_font(rb, 'Microsoft YaHei', 9.8, bold=True, color=BLUE)
            add_formatted_runs(p, m_bul.group(2).strip(), base_size=9.8, base_color=DARK)
            i += 1
            continue

        # Numbered list
        m_num = re.match(r'^(\s*)(\d+\.)\s+(.*)$', line)
        if m_num:
            indent_lvl = len(m_num.group(1)) // 2
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.65 + 0.45 * indent_lvl)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.18
            rn = p.add_run(m_num.group(2) + ' ')
            set_run_font(rn, 'Microsoft YaHei', 9.8, bold=True, color=NAVY)
            add_formatted_runs(p, m_num.group(3).strip(), base_size=9.8, base_color=DARK)
            i += 1
            continue

        # Normal paragraph (merge consecutive plain lines)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (not nxt or nxt == '---' or nxt.startswith(('#', '>', '|', '```', '- ', '* '))
                    or re.match(r'^\d+\.\s+', nxt)):
                break
            para_lines.append(nxt)
            i += 1
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.22
        add_formatted_runs(p, ' '.join(para_lines), base_size=10.0, base_color=DARK)

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--md', type=Path, default=DEFAULT_MD)
    p.add_argument('--docx', type=Path, default=DEFAULT_DOCX)
    args = p.parse_args()
    export_md_to_docx(args.md, args.docx)
    print(f'Exported: {args.docx} ({args.docx.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
