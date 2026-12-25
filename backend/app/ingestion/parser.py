"""PyMuPDF parser extracting reading-order text, headings, tables, figures, and bounding boxes."""

import hashlib
import re
import statistics
from dataclasses import dataclass, field
from typing import Any

import pymupdf

MIN_FIGURE_PX = 80
_CAPTION_RE = re.compile(r"^\s*(?:fig(?:ure)?\.?\s*\d+[:.\s].+)$", re.IGNORECASE)
_TABLE_CAPTION_RE = re.compile(r"^\s*(?:table\s*\d+[:.\s].+)$", re.IGNORECASE)
_NUMBERED_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*|[IVX]+)\s+[A-Z]")


@dataclass(slots=True)
class ParsedElement:
    """Single extracted layout element from a PDF page."""

    type: str  # "heading" | "text" | "table" | "figure"
    page: int  # 1-indexed
    text: str
    section: str | None = None
    bbox: dict[str, Any] = field(default_factory=dict)
    table_headers: list[str] = field(default_factory=list)
    table_rows: list[list[str]] = field(default_factory=list)
    image_bytes: bytes | None = None
    image_ext: str | None = None
    image_hash: str | None = None
    caption: str | None = None


@dataclass(slots=True)
class ParsedDocument:
    title: str | None
    page_count: int
    elements: list[ParsedElement]


def _make_bbox(rect: Any, page_width: float, page_height: float, page_num: int) -> dict[str, Any]:
    x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    return {
        "page": page_num,
        "x0": round(max(x0, 0.0), 2),
        "y0": round(max(y0, 0.0), 2),
        "x1": round(max(x1, 0.0), 2),
        "y1": round(max(y1, 0.0), 2),
        "page_width": round(page_width, 2),
        "page_height": round(page_height, 2),
    }


def _block_font_stats(block: dict[str, Any]) -> tuple[float, bool, str]:
    sizes: list[float] = []
    bold_chars = 0
    total_chars = 0
    lines_out: list[str] = []

    for line in block.get("lines", []):
        spans_text: list[str] = []
        for span in line.get("spans", []):
            txt = str(span.get("text", ""))
            if not txt:
                continue
            spans_text.append(txt)
            stripped_len = len(txt.strip())
            if stripped_len:
                sizes.append(float(span.get("size", 10.0)))
                total_chars += stripped_len
                flags = int(span.get("flags", 0))
                font_name = str(span.get("font", "")).lower()
                if (flags & 16) or "bold" in font_name:
                    bold_chars += stripped_len
        joined = "".join(spans_text).strip()
        if joined:
            lines_out.append(joined)

    full_text = "\n".join(lines_out).strip()
    median_size = statistics.median(sizes) if sizes else 10.0
    is_mostly_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.6
    return median_size, is_mostly_bold, full_text


def _estimate_body_font_size(doc: pymupdf.Document) -> float:
    sample_sizes: list[float] = []
    for idx in range(min(doc.page_count, 5)):
        page_dict = doc[idx].get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    txt = str(span.get("text", "")).strip()
                    if len(txt) >= 10:
                        sample_sizes.append(round(float(span.get("size", 10.0)), 1))
    return statistics.median(sample_sizes) if sample_sizes else 10.0


def _is_heading(text: str, font_size: float, is_bold: bool, body_size: float) -> bool:
    if not text or len(text) > 140 or "\n" in text and len(text.splitlines()) > 2:
        return False
    if _CAPTION_RE.match(text) or _TABLE_CAPTION_RE.match(text):
        return False
    if font_size >= body_size * 1.18:
        return True
    if is_bold and font_size >= body_size * 0.98 and len(text.split()) <= 14:
        return True
    return bool(_NUMBERED_HEADING_RE.match(text) and len(text.split()) <= 12 and is_bold)


def _format_table_markdown(headers: list[str], rows: list[list[str]]) -> str:
    cols = max(len(headers), max((len(r) for r in rows), default=0))
    if cols == 0:
        return ""
    norm_headers = [headers[i] if i < len(headers) else "" for i in range(cols)]
    lines = [
        "| " + " | ".join(norm_headers) + " |",
        "| " + " | ".join("---" for _ in range(cols)) + " |",
    ]
    for row in rows:
        padded = [row[i] if i < len(row) else "" for i in range(cols)]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def _rects_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _sort_reading_order(
    items: list[tuple[tuple[float, float, float, float], ParsedElement]],
    page_width: float,
) -> list[ParsedElement]:
    """Column-aware reading order: full-width bands first, then left-to-right columns."""
    if not items:
        return []
    mid = page_width / 2.0

    def _key(
        entry: tuple[tuple[float, float, float, float], ParsedElement],
    ) -> tuple[int, float, float]:
        bbox, _ = entry
        x0, y0, x1, _ = bbox
        width = x1 - x0
        is_full_width = width > page_width * 0.58 or (x0 < mid - 20 and x1 > mid + 20)
        if is_full_width:
            col = 0
        elif x0 < mid:
            col = 1
        else:
            col = 2
        # Band full-width headings/title near top before columns
        band = 0 if (col == 0 and y0 < 160) else 1
        return (band, col, y0)

    # If the page has no true right-column blocks, fall back to simple top-to-bottom order.
    has_left = any(b[2] < mid + 20 and (b[2] - b[0]) <= page_width * 0.58 for b, _ in items)
    has_right = any(b[0] > mid - 20 and (b[2] - b[0]) <= page_width * 0.58 for b, _ in items)
    if not (has_left and has_right):
        items.sort(key=lambda e: (round(e[0][1], 1), round(e[0][0], 1)))
    else:
        items.sort(key=_key)
    return [elem for _, elem in items]


def parse_pdf(pdf_path_or_bytes: bytes, *, max_figures: int = 10) -> ParsedDocument:
    """Parse a PDF into ordered elements with page numbers, sections, tables, figures, bboxes."""
    doc = pymupdf.open(stream=pdf_path_or_bytes, filetype="pdf")
    try:
        body_size = _estimate_body_font_size(doc)
        metadata = doc.metadata or {}
        title = str(metadata.get("title") or "").strip()[:512] or None
        current_section: str | None = None
        all_elements: list[ParsedElement] = []
        figure_count = 0

        for page_idx in range(doc.page_count):
            page = doc[page_idx]
            page_num = page_idx + 1
            pw = float(page.rect.width)
            ph = float(page.rect.height)
            page_items: list[tuple[tuple[float, float, float, float], ParsedElement]] = []
            table_rects: list[tuple[float, float, float, float]] = []

            # 1. Tables (kept separate so raw table cell text isn't duplicated as loose paragraphs)
            try:
                finder = page.find_tables()
                found_tables = list(finder.tables) if finder else []
            except Exception:
                found_tables = []

            for table in found_tables:
                raw_rows = table.extract() or []
                cleaned_rows = [
                    [str(cell or "").replace("\n", " ").strip() for cell in row]
                    for row in raw_rows
                    if any(str(cell or "").strip() for cell in row)
                ]
                if len(cleaned_rows) < 2:
                    continue
                t_rect = tuple(float(v) for v in table.bbox)
                table_rects.append((t_rect[0], t_rect[1], t_rect[2], t_rect[3]))
                headers = cleaned_rows[0]
                data_rows = cleaned_rows[1:]
                md = _format_table_markdown(headers, data_rows)
                page_items.append(
                    (
                        (t_rect[0], t_rect[1], t_rect[2], t_rect[3]),
                        ParsedElement(
                            type="table",
                            page=page_num,
                            text=md,
                            bbox=_make_bbox(t_rect, pw, ph, page_num),
                            table_headers=headers,
                            table_rows=data_rows,
                        ),
                    )
                )

            # 2. Text blocks & headings
            captions: list[tuple[tuple[float, float, float, float], str]] = []
            page_dict = page.get_text("dict")
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                raw_bbox = block.get("bbox", (0, 0, 0, 0))
                b_rect = (
                    float(raw_bbox[0]),
                    float(raw_bbox[1]),
                    float(raw_bbox[2]),
                    float(raw_bbox[3]),
                )
                if any(_rects_overlap(b_rect, tr) for tr in table_rects):
                    continue
                font_size, is_bold, text = _block_font_stats(block)
                if not text:
                    continue
                if _CAPTION_RE.match(text):
                    captions.append((b_rect, text))
                elem_type = (
                    "heading"
                    if _is_heading(text, font_size, is_bold, body_size)
                    else "text"
                )
                if elem_type == "heading" and title is None and page_num == 1 and b_rect[1] < 220:
                    title = text[:512]
                page_items.append(
                    (
                        b_rect,
                        ParsedElement(
                            type=elem_type,
                            page=page_num,
                            text=text,
                            bbox=_make_bbox(b_rect, pw, ph, page_num),
                        ),
                    )
                )

            # 3. Figures (embedded images above min pixel threshold, capped at max_figures)
            if figure_count < max_figures:
                seen_xrefs: set[int] = set()
                for img_info in page.get_images(full=True):
                    if figure_count >= max_figures:
                        break
                    xref = int(img_info[0])
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    try:
                        extracted = doc.extract_image(xref)
                    except Exception:
                        continue
                    if not extracted:
                        continue
                    width = int(extracted.get("width", 0))
                    height = int(extracted.get("height", 0))
                    if width < MIN_FIGURE_PX or height < MIN_FIGURE_PX:
                        continue
                    rects = page.get_image_rects(xref)
                    f_rect = (
                        (
                            float(rects[0].x0),
                            float(rects[0].y0),
                            float(rects[0].x1),
                            float(rects[0].y1),
                        )
                        if rects
                        else (0.0, 0.0, pw, ph)
                    )
                    # Attach nearest caption directly below or above the figure
                    matched_caption: str | None = None
                    best_dist = 180.0
                    for c_rect, c_text in captions:
                        dist = abs(c_rect[1] - f_rect[3])
                        if dist < best_dist:
                            best_dist = dist
                            matched_caption = c_text
                    img_bytes = bytes(extracted["image"])
                    img_hash = hashlib.sha256(img_bytes).hexdigest()
                    img_ext = str(extracted.get("ext", "png"))
                    caption_text = matched_caption or f"Figure on page {page_num}"
                    figure_count += 1
                    page_items.append(
                        (
                            f_rect,
                            ParsedElement(
                                type="figure",
                                page=page_num,
                                text=caption_text,
                                bbox=_make_bbox(f_rect, pw, ph, page_num),
                                image_bytes=img_bytes,
                                image_ext=img_ext,
                                image_hash=img_hash,
                                caption=matched_caption,
                            ),
                        )
                    )

            ordered = _sort_reading_order(page_items, pw)
            for elem in ordered:
                if elem.type == "heading":
                    current_section = elem.text[:512]
                elem.section = current_section
                all_elements.append(elem)

        return ParsedDocument(title=title, page_count=doc.page_count, elements=all_elements)
    finally:
        doc.close()
