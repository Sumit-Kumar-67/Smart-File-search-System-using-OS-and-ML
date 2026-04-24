"""
extractor.py
------------
Extracts ONLY visually emphasised text from documents:
  - Bold, italic, underlined text
  - Text with larger-than-body font size (headings/titles)
  - Highlighted or coloured text
  - Heading-style paragraphs

WHY ONLY EMPHASISED TEXT?
--------------------------
Authors use formatting to signal importance.
A bold heading like "Project Budget Summary" carries more semantic
meaning than three paragraphs of body text around it.

By indexing ONLY emphasised text:
  1. Vectors are smaller and more focused
  2. Search results match the most important parts of each file
  3. Indexing is faster (less text to process)
  4. Results are more accurate — less noise from filler sentences

Each format uses a different detection strategy:
  PDF   → PyMuPDF span flags (bitmask) + font size vs body size
  DOCX  → python-docx run-level bold/italic/underline/highlight/colour
  XLSX  → openpyxl cell font bold/italic/underline/colour/fill
  TXT   → heuristics (ALL CAPS lines, short title-like lines)
  CSV   → header row + first 3 data rows (structure-based)
  MD    → regex for # headings, **bold**, *italic*
"""

import csv
import logging
import os
import re

logger = logging.getLogger(__name__)


# PDF 

def _extract_pdf(filepath: str) -> str:
    """
    Extract emphasised text from PDF using PyMuPDF span-level data.

    PyMuPDF gives us a 'flags' bitmask per text span:
      bit 4 (value 16) = bold
      bit 1 (value 2)  = italic

    We also compare each span's font size against the most common
    font size in the document (body size). Spans that are larger
    are headings/titles.
    """
    import fitz  # PyMuPDF

    doc       = fitz.open(filepath)
    all_spans = []
    size_counts = {}

    # Pass 1: collect all spans and count font sizes
    for page in doc:
        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]
        for block in blocks:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    size = round(span["size"])
                    size_counts[size] = size_counts.get(size, 0) + 1
                    all_spans.append(span)

    if not size_counts:
        doc.close()
        return ""

    # Most common font size = body text size
    body_size = max(size_counts, key=size_counts.get)

    # Pass 2: keep only emphasised spans
    important = []
    for span in all_spans:
        text = span["text"].strip()
        if not text or len(text) < 3:
            continue

        flags      = span["flags"]
        font_lower = span["font"].lower()
        size       = round(span["size"])

        is_bold       = bool(flags & (1 << 4))
        is_italic     = bool(flags & (1 << 1))
        is_larger     = size > body_size + 1
        is_bold_name  = "bold"    in font_lower
        is_italic_name= "italic"  in font_lower or "oblique" in font_lower
        is_coloured   = span["color"] != 0

        if any([is_bold, is_italic, is_larger, is_bold_name,
                is_italic_name, is_coloured]):
            important.append(text)

    doc.close()
    return " | ".join(important)


# DOCX 

def _extract_docx(filepath: str) -> str:
    """
    Extract emphasised text from Word documents.

    Checks run-level formatting:
      - run.bold        → bold text
      - run.italic      → italic text
      - run.underline   → underlined text
      - run.font.size   → larger than body size
      - run.font.highlight_color → highlighted (yellow/green etc.)
      - run.font.color.rgb → non-black coloured text

    Also captures entire paragraphs styled as Heading 1/2/3 etc.
    """
    from docx import Document
    from docx.shared import RGBColor

    doc = Document(filepath)
    important = []

    # Calculate body font size (most common size across all runs)
    size_counts = {}
    for para in doc.paragraphs:
        for run in para.runs:
            if run.font.size:
                pt = round(run.font.size.pt)
                size_counts[pt] = size_counts.get(pt, 0) + 1

    body_size = max(size_counts, key=size_counts.get) if size_counts else 12

    for para in doc.paragraphs:
        para_text = para.text.strip()
        if not para_text:
            continue

        # Whole paragraph is a heading → always include
        if para.style.name.startswith("Heading"):
            important.append(para_text)
            continue

        # Check individual runs
        for run in para.runs:
            text = run.text.strip()
            if not text or len(text) < 3:
                continue

            is_bold      = run.bold is True
            is_italic    = run.italic is True
            is_underline = run.underline is True

            is_larger = False
            if run.font.size:
                is_larger = round(run.font.size.pt) > body_size + 1

            is_highlighted = run.font.highlight_color is not None

            is_coloured = False
            if run.font.color and run.font.color.type is not None:
                try:
                    colour = run.font.color.rgb
                    is_coloured = (colour != RGBColor(0, 0, 0))
                except Exception:
                    pass

            if any([is_bold, is_italic, is_underline,
                    is_larger, is_highlighted, is_coloured]):
                important.append(text)

    # Also check table cells for bold/italic
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        text = run.text.strip()
                        if text and (run.bold or run.italic or run.underline):
                            important.append(text)

    return " | ".join(important)


#  XLSX 

def _extract_xlsx(filepath: str) -> str:
    """
    Extract emphasised text from Excel files.

    Checks cell-level formatting:
      - font.bold        → bold cell
      - font.italic      → italic cell
      - font.underline   → underlined cell
      - font.color.rgb   → non-black coloured text
      - fill.fgColor.rgb → highlighted/filled background
    """
    import openpyxl

    wb = openpyxl.load_workbook(filepath, read_only=False, data_only=True)
    important = []

    for sheet in wb.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                value = cell.value
                if not value or not str(value).strip():
                    continue

                text = str(value).strip()
                font = cell.font
                fill = cell.fill

                is_bold      = font.bold is True
                is_italic    = font.italic is True
                is_underline = (font.underline is not None
                                and font.underline != "none")

                is_coloured = False
                if font.color and font.color.type == "rgb":
                    rgb = font.color.rgb
                    is_coloured = rgb not in (
                        "FF000000", "00000000", "000000"
                    )

                is_highlighted = False
                if fill and fill.fill_type not in (None, "none"):
                    if hasattr(fill, "fgColor") and fill.fgColor:
                        if fill.fgColor.type == "rgb":
                            fg = fill.fgColor.rgb
                            is_highlighted = fg not in (
                                None, "FFFFFFFF", "00000000",
                                "FFFFFF", "ffffff"
                            )

                if any([is_bold, is_italic, is_underline,
                        is_coloured, is_highlighted]):
                    important.append(text)

    wb.close()
    return " | ".join(important)


#TXT

def _extract_txt(filepath: str) -> str:
    """
    Plain text has no formatting.
    Use heuristics to find likely heading/title lines:
      - ALL CAPS lines (common for section titles)
      - Short lines (< 60 chars) that start with a capital letter
        and do NOT end with sentence-ending punctuation
      - Lines starting with # (markdown-style)
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    important = []
    for line in lines:
        stripped = line.strip()
        if not stripped or len(stripped) < 3:
            continue

        is_all_caps   = stripped.isupper() and len(stripped) > 4
        is_md_heading = stripped.startswith(("#", "##", "###"))
        is_short_title= (
            len(stripped) < 60
            and stripped[0].isupper()
            and stripped[-1] not in ".,:;?!)'"
        )

        if is_all_caps or is_md_heading or is_short_title:
            important.append(stripped)

    return " | ".join(important) if important else ""


# CSV

def _extract_csv(filepath: str) -> str:
    """
    CSV has no visual formatting.
    The first row (column headers) is always the most semantically
    important part — it describes what the data means.
    Also include the first 3 data rows to give context.
    """
    rows = []
    with open(filepath, newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if i == 0:
                rows.append("Headers: " + " | ".join(row))
            elif i <= 3:
                rows.append(" | ".join(str(v) for v in row if v))
            else:
                break
    return "\n".join(rows)


# MARKDOWN 

def _extract_md(filepath: str) -> str:
    """
    For Markdown, extract:
      - Lines starting with # (headings)
      - **bold** or __bold__ text
      - *italic* or _italic_ text
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    important = []

    # Headings: lines starting with one or more #
    headings = re.findall(r"^#{1,6}\s+(.+)$", content, re.MULTILINE)
    important.extend(headings)

    # Bold: **text** or __text__
    bold = re.findall(r"\*\*(.+?)\*\*|__(.+?)__", content)
    important.extend([b[0] or b[1] for b in bold])

    # Italic: *text* or _text_ (not inside bold)
    italic = re.findall(
        r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)"
        r"|(?<!_)_(?!_)(.+?)(?<!_)_(?!_)",
        content
    )
    important.extend([i[0] or i[1] for i in italic if (i[0] or i[1])])

    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for item in important:
        if item not in seen:
            seen.add(item)
            deduped.append(item)

    return " | ".join(deduped)


# Dispatch table ─

_EXTRACTORS = {
    ".pdf":  _extract_pdf,
    ".docx": _extract_docx,
    ".xlsx": _extract_xlsx,
    ".txt":  _extract_txt,
    ".csv":  _extract_csv,
    ".md":   _extract_md,
}


def extract_text(filepath: str, max_chars: int = 1500) -> str:
    """
    Extract only emphasised/important text from a file.
    Returns empty string on failure — indexer will still use the filename.

    Args:
        filepath  : full path to the file
        max_chars : maximum characters to return
    """
    ext       = os.path.splitext(filepath)[1].lower()
    extractor = _EXTRACTORS.get(ext)

    if not extractor:
        return ""

    try:
        text = extractor(filepath)
        return text[:max_chars].strip()
    except Exception as e:
        logger.warning(f"Extraction failed for {filepath}: {e}")
        return ""


if __name__ == "__main__":
    import sys
    path   = sys.argv[1] if len(sys.argv) > 1 else "test.docx"
    result = extract_text(path, max_chars=2000)
    print(f"\nExtracted {len(result)} chars of emphasised text:")
    print(result)
