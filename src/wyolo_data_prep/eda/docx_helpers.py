"""Corporate NeuralForge AI Word (.docx) and PDF formatting helpers for EDA reports."""

import os
import subprocess
from typing import Any, List, Optional, Tuple
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

NAVY_HEX = "0F172A"
BLUE_HEX = "3B82F6"
TEAL_HEX = "0A847D"
ICE_HEX = "F8FAFC"
BORDER_HEX = "CBD5E1"

NAVY_RGB = RGBColor(0x0F, 0x17, 0x2A)
BLUE_RGB = RGBColor(0x3B, 0x82, 0xF6)
TEAL_RGB = RGBColor(0x0A, 0x84, 0x7D)
SLATE_RGB = RGBColor(0x33, 0x41, 0x55)
MUTED_RGB = RGBColor(0x64, 0x74, 0x8B)
WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)

TONE_COLORS = {
    "OPTIMAL": ("E8F6EE", "1A8754"),
    "ATTENTION": ("FEF6E7", "C97A10"),
    "CRITICAL": ("FDEEEF", "C23648"),
}


def create_corporate_document(template_docx_path: Optional[str] = None) -> Document:
    """Initialize an A4 Word document, preserving corporate template backgrounds when provided."""
    if template_docx_path and os.path.isfile(template_docx_path):
        doc = Document(template_docx_path)
        for sec in doc.sections:
            for tag_name in ("pgMar", "pgSz"):
                el = sec._sectPr.find(qn(f"w:{tag_name}"))
                if el is not None:
                    for attr_k, attr_v in list(el.attrib.items()):
                        try:
                            if "." in str(attr_v):
                                el.set(attr_k, str(int(round(float(attr_v)))))
                        except ValueError:
                            pass
        body = doc._body._body
        for child in list(body):
            if not child.tag.endswith("}sectPr"):
                body.remove(child)
        return doc
    doc = Document()
    for section in doc.sections:
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.top_margin, section.bottom_margin = Cm(2.3), Cm(2.1)
        section.left_margin, section.right_margin = Cm(2.2), Cm(2.2)
        section.different_first_page_header_footer = True
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = SLATE_RGB
    return doc


def shade_cell(cell: Any, fill_hex: str) -> None:
    """Apply background shading color to a table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def add_section_heading(doc: Document, title: str, level: int = 1, page_break: bool = False) -> None:
    """Append a styled corporate heading with optional page break before Heading 1."""
    if page_break:
        doc.add_page_break()
    heading = doc.add_heading(title, level=level)
    sizes = {1: 15.5, 2: 12.5, 3: 11.0}
    for run in heading.runs:
        run.font.name = "Calibri"
        run.font.bold = True
        run.font.size = Pt(sizes.get(level, 10.5))
        run.font.color.rgb = NAVY_RGB if level == 1 else BLUE_RGB


def add_styled_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    *,
    tone_col: Optional[int] = None,
    insight: str = "",
) -> Any:
    """Insert a corporate table with repeating Navy header and alternating Ice rows."""
    if not headers:
        return None
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr_row = table.rows[0]
    hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))

    for idx, label in enumerate(headers):
        cell = hdr_row.cells[idx]
        shade_cell(cell, NAVY_HEX)
        run = cell.paragraphs[0].add_run(str(label))
        run.bold = True
        run.font.name = "Calibri"
        run.font.size = Pt(9.0)
        run.font.color.rgb = WHITE_RGB

    for r_idx, row_vals in enumerate(rows):
        row_cells = table.add_row().cells
        for c_idx in range(len(headers)):
            val = str(row_vals[c_idx]) if c_idx < len(row_vals) else ""
            cell = row_cells[c_idx]
            if tone_col is not None and c_idx == tone_col and val in TONE_COLORS:
                bg_hex, fg_hex = TONE_COLORS[val]
                shade_cell(cell, bg_hex)
                run = cell.paragraphs[0].add_run(val)
                run.bold = True
                run.font.color.rgb = RGBColor.from_string(fg_hex)
            else:
                if r_idx % 2 == 1:
                    shade_cell(cell, ICE_HEX)
                run = cell.paragraphs[0].add_run(val)
                run.font.color.rgb = SLATE_RGB
            run.font.name = "Calibri"
            run.font.size = Pt(8.8)
    doc.add_paragraph("")
    if insight:
        add_insight_box(doc, "Analisis de Tabla (Ollama / IA)", insight)
    return table


def add_kpi_cards(doc: Document, kpis: List[Tuple[str, str]]) -> None:
    """Render a clean 4-column executive KPI strip."""
    if not kpis:
        return
    table = doc.add_table(rows=1, cols=len(kpis))
    table.style = "Table Grid"
    for idx, (label, value) in enumerate(kpis):
        cell = table.rows[0].cells[idx]
        shade_cell(cell, ICE_HEX)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_lbl = p.add_run(f"{label}\n")
        r_lbl.font.name = "Calibri"
        r_lbl.font.size = Pt(8.0)
        r_lbl.font.color.rgb = MUTED_RGB
        r_lbl.bold = True
        r_val = p.add_run(str(value))
        r_val.font.name = "Calibri"
        r_val.font.size = Pt(13.0)
        r_val.font.color.rgb = NAVY_RGB
        r_val.bold = True
    doc.add_paragraph("")


def _apply_fullpage_header_background(
    header: Any,
    image_path: str,
    width_emu: int,
    height_emu: int,
) -> None:
    """Attach an image as a full-page behind-text background in a Word header."""
    if not image_path or not os.path.isfile(image_path):
        return
    p = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
    run = p.add_run()
    run.add_picture(image_path)
    drawing = run._r.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}drawing")
    if drawing is None:
        return
    blip = drawing.find(".//{http://schemas.openxmlformats.org/drawingml/2006/main}blip")
    if blip is None:
        return
    r_id = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
    if not r_id:
        return
    anchor_xml = (
        f'<wp:anchor {nsdecls("wp", "a", "pic", "r")} '
        'allowOverlap="1" behindDoc="1" distB="0" distT="0" distL="0" distR="0" '
        'hidden="0" layoutInCell="1" locked="0" relativeHeight="0" simplePos="0">'
        '<wp:simplePos x="0" y="0"/>'
        '<wp:positionH relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionH>'
        '<wp:positionV relativeFrom="page"><wp:posOffset>0</wp:posOffset></wp:positionV>'
        f'<wp:extent cx="{width_emu}" cy="{height_emu}"/>'
        '<wp:effectExtent b="0" l="0" r="0" t="0"/>'
        '<wp:wrapNone/>'
        '<wp:docPr id="99" name="corporate_bg"/>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic>'
        '<pic:nvPicPr><pic:cNvPr id="0" name="corporate_bg"/><pic:cNvPicPr preferRelativeResize="0"/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{r_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width_emu}" cy="{height_emu}"/></a:xfrm>'
        '<a:prstGeom prst="rect"/><a:ln/></pic:spPr>'
        '</pic:pic></a:graphicData></a:graphic></wp:anchor>'
    )
    for child in list(drawing):
        drawing.remove(child)
    drawing.append(parse_xml(anchor_xml))


def add_cover_page(
    doc: Document,
    dataset_name: str,
    task_type: str,
    verdict: str,
    tone: str,
    date_str: str,
    kpis: List[Tuple[str, str]],
    cover_image_path: Optional[str] = None,
) -> None:
    """Build an executive corporate cover page with full-page background image."""
    if cover_image_path and os.path.isfile(cover_image_path) and doc.sections:
        sec = doc.sections[0]
        sec.different_first_page_header_footer = True
        _apply_fullpage_header_background(
            sec.first_page_header,
            cover_image_path,
            int(sec.page_width),
            int(sec.page_height),
        )
        # Position executive banner cleanly below the centered corporate logo/title
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_before = Pt(310)
        spacer.paragraph_format.space_after = Pt(0)

    banner = doc.add_table(rows=1, cols=1)
    cell = banner.rows[0].cells[0]
    shade_cell(cell, NAVY_HEX)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(14)
    r1 = p.add_run("NEURALFORGE AI  |  CORPORATE DATASET EDA\n")
    r1.font.name, r1.font.size, r1.bold = "Calibri", Pt(10.0), True
    r1.font.color.rgb = RGBColor(0x80, 0xE6, 0xDB)
    r2 = p.add_run(f"Auditoria Exploratoria de Datos: {dataset_name}\n")
    r2.font.name, r2.font.size, r2.bold = "Calibri", Pt(20.0), True
    r2.font.color.rgb = WHITE_RGB
    r3 = p.add_run(f"Dominio: {task_type.upper()}   |   Fecha: {date_str}   |   Entorno: Air-Gapped")
    r3.font.name, r3.font.size = "Calibri", Pt(9.5)
    r3.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    doc.add_paragraph("")
    add_kpi_cards(doc, kpis)

    bg_hex, fg_hex = TONE_COLORS.get(tone, ("ECF7F6", TEAL_HEX))
    v_tbl = doc.add_table(rows=1, cols=1)
    v_cell = v_tbl.rows[0].cells[0]
    shade_cell(v_cell, bg_hex)
    vp = v_cell.paragraphs[0]
    vp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    vr = vp.add_run(f"DICTAMEN EJECUTIVO DE PREPARACION: {verdict}")
    vr.font.name, vr.font.size, vr.bold = "Calibri", Pt(11.5), True
    vr.font.color.rgb = RGBColor.from_string(fg_hex)


def add_insight_box(doc: Document, title: str, text: str) -> None:
    """Render a bordered, shaded callout paragraph with Ollama/deterministic analysis."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.style = "Table Grid"
    cell = tbl.rows[0].cells[0]
    shade_cell(cell, "F1F5F9")
    p = cell.paragraphs[0]
    rt = p.add_run(f"{title}: ")
    rt.font.name, rt.font.size, rt.bold = "Calibri", Pt(9.5), True
    rt.font.color.rgb = NAVY_RGB
    rb = p.add_run(text)
    rb.font.name, rb.font.size = "Calibri", Pt(9.5)
    rb.font.color.rgb = SLATE_RGB
    doc.add_paragraph("")


def add_figure_block(
    doc: Document,
    image_path: str,
    caption: str,
    insight: str,
    width_inches: float = 6.1,
) -> Optional[str]:
    """Embed a centered figure with caption and Ollama/deterministic explanation."""
    if not image_path or not os.path.isfile(image_path):
        return None
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(image_path, width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rc = p_cap.add_run(caption)
    rc.font.name, rc.font.size, rc.bold = "Calibri", Pt(8.8), True
    rc.font.color.rgb = MUTED_RGB

    if insight:
        add_insight_box(doc, "Analisis Tecnico (IA)", insight)
    return caption


def apply_header_footer(doc: Document, dataset_name: str, bg_image_path: Optional[str] = None) -> None:
    """Apply corporate header/footer with dynamic page numbers and optional background."""
    if not doc.sections:
        return
    sec = doc.sections[0]
    hdr_p = sec.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hdr_p.add_run(f"NeuralForge AI  |  EDA Corporativo: {dataset_name}")
    hr.font.name, hr.font.size = "Calibri", Pt(8.0)
    hr.font.color.rgb = MUTED_RGB

    if bg_image_path and os.path.isfile(bg_image_path):
        with open(bg_image_path, "rb") as fh:
            img_bytes = fh.read()
        swapped = False
        for rel in sec.header.part.rels.values():
            if "image" in rel.reltype:
                rel.target_part._blob = img_bytes
                swapped = True
        if not swapped:
            _apply_fullpage_header_background(sec.header, bg_image_path, int(sec.page_width), int(sec.page_height))

    ftr_p = sec.footer.paragraphs[0]
    for child in list(ftr_p._p):
        if not child.tag.endswith("}pPr"):
            ftr_p._p.remove(child)
    ftr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = ftr_p.add_run("NeuralForge AI  |  https://neuralforge.wisrovi.dev/  |  Pag. ")
    fr.font.name, fr.font.size = "Calibri", Pt(8.0)
    fr.font.color.rgb = MUTED_RGB
    fld = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>')
    ftr_p._p.append(fld)


def insert_index_tables(
    doc: Document,
    toc_titles: List[str],
    fig_captions: List[str],
    tbl_titles: List[str],
) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """Insert TOC, LOF, and LOT tables immediately before the first Heading 1."""
    anchor = next((p for p in doc.paragraphs if p.style.name == "Heading 1"), None)
    if anchor is None:
        return None, None, None

    def _build_before(heading_text: str, col1: str, items: List[str]) -> Optional[Any]:
        if not items:
            return None
        h = anchor.insert_paragraph_before(heading_text, style="Heading 1")
        for r in h.runs:
            r.font.name, r.font.bold, r.font.size, r.font.color.rgb = "Calibri", True, Pt(15.0), NAVY_RGB
        tbl = doc.add_table(rows=1, cols=2)
        tbl.style = "Table Grid"
        for c_i, title in enumerate((col1, "Pag.")):
            cell = tbl.rows[0].cells[c_i]
            shade_cell(cell, NAVY_HEX)
            r = cell.paragraphs[0].add_run(title)
            r.bold, r.font.name, r.font.size, r.font.color.rgb = True, "Calibri", Pt(9.0), WHITE_RGB
        for idx, item in enumerate(items):
            rc = tbl.add_row().cells
            if idx % 2 == 1:
                shade_cell(rc[0], ICE_HEX)
                shade_cell(rc[1], ICE_HEX)
            r0 = rc[0].paragraphs[0].add_run(item)
            r1 = rc[1].paragraphs[0].add_run("—")
            r0.font.name, r0.font.size = "Calibri", Pt(9.0)
            r1.font.name, r1.font.size = "Calibri", Pt(9.0)
        anchor._p.addprevious(tbl._tbl)
        anchor.insert_paragraph_before("")
        return tbl

    toc_tbl = _build_before("Tabla de Contenido", "Capitulo / Seccion", toc_titles)
    lof_tbl = _build_before("Lista de Figuras", "Figura", fig_captions)
    lot_tbl = _build_before("Lista de Tablas", "Tabla", tbl_titles)
    anchor.insert_paragraph_before("", style="Normal").add_run().add_break()
    return toc_tbl, lof_tbl, lot_tbl


def convert_docx_to_pdf(docx_path: str, out_dir: str) -> str:
    """Convert .docx to .pdf via headless LibreOffice when available."""
    for cmd_name in ("libreoffice", "soffice"):
        try:
            subprocess.run(
                [cmd_name, "--headless", "--convert-to", "pdf", "--outdir", out_dir, docx_path],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=90,
            )
            pdf_candidate = os.path.splitext(docx_path)[0] + ".pdf"
            if os.path.isfile(pdf_candidate):
                return pdf_candidate
        except (OSError, subprocess.SubprocessError):
            continue
    return ""


def extract_pdf_pages_text(pdf_path: str) -> List[str]:
    """Extract per-page text from a PDF using pdftotext when available."""
    if not pdf_path or not os.path.isfile(pdf_path):
        return []
    try:
        res = subprocess.run(
            ["pdftotext", pdf_path, "-"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
        raw = res.stdout.decode("utf-8", errors="ignore")
        return [page for page in raw.split("\x0c") if page.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def populate_index_page_numbers(table: Any, items: List[str], pages_text: List[str]) -> int:
    """Populate real page numbers in a TOC/LOF/LOT table from extracted PDF pages."""
    if table is None or not items or not pages_text:
        return 0
    updated = 0
    for idx, title in enumerate(items):
        needle = title[:32].lower()
        found_page = next(
            (
                i + 1
                for i, txt in enumerate(pages_text)
                if i >= 1
                and "tabla de contenido" not in txt.lower()
                and "lista de figuras" not in txt.lower()
                and "lista de tablas" not in txt.lower()
                and needle in txt.lower()
            ),
            None,
        )
        if found_page is not None and idx + 1 < len(table.rows):
            cell = table.rows[idx + 1].cells[1]
            cell.paragraphs[0].text = str(found_page)
            updated += 1
    return updated
