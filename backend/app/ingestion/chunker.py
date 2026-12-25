"""Parent/child chunker (~1600 parent tokens, ~400 child tokens with 60 overlap)."""

import uuid
from dataclasses import dataclass, field
from typing import Any

from app.ingestion.parser import ParsedElement

DEFAULT_PARENT_TOKENS = 1600
DEFAULT_CHILD_TOKENS = 400
DEFAULT_CHILD_OVERLAP = 60


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator calibrated for academic prose (~1.3 tokens/word)."""
    words = text.split()
    if not words:
        return 0
    return max(1, int(round(len(words) * 1.3)))


@dataclass(slots=True)
class ChunkDraft:
    """In-memory chunk ready to persist to PostgreSQL and embed into Qdrant."""

    id: uuid.UUID
    parent_id: uuid.UUID | None
    chunk_index: int
    type: str  # "text" | "table" | "figure"
    page: int
    section: str | None
    text: str
    token_count: int
    bboxes: list[dict[str, Any]] = field(default_factory=list)
    image_hash: str | None = None
    image_bytes: bytes | None = None
    image_ext: str | None = None
    caption: str | None = None


def _split_words_window(
    words: list[str],
    target_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    if not words:
        return []
    window_words = max(10, int(target_tokens / 1.3))
    overlap_words = max(0, min(window_words - 1, int(overlap_tokens / 1.3)))
    step = max(1, window_words - overlap_words)

    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + window_words)
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return pieces


def _split_table_with_header(
    headers: list[str],
    rows: list[list[str]],
    max_tokens: int,
) -> list[str]:
    """Keep a table whole if it fits; otherwise split by row repeating the header row."""
    cols = max(len(headers), max((len(r) for r in rows), default=0))
    norm_headers = [headers[i] if i < len(headers) else "" for i in range(cols)]
    header_line = "| " + " | ".join(norm_headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in range(cols)) + " |"
    header_block = f"{header_line}\n{sep_line}"
    header_tokens = estimate_tokens(header_block)

    formatted_rows = [
        "| " + " | ".join(r[i] if i < len(r) else "" for i in range(cols)) + " |"
        for r in rows
    ]
    full_table = "\n".join([header_block, *formatted_rows])
    if estimate_tokens(full_table) <= max_tokens:
        return [full_table]

    chunks: list[str] = []
    current_rows: list[str] = []
    current_tokens = header_tokens
    for row_line in formatted_rows:
        row_tokens = estimate_tokens(row_line)
        if current_rows and current_tokens + row_tokens > max_tokens:
            chunks.append("\n".join([header_block, *current_rows]))
            current_rows = [row_line]
            current_tokens = header_tokens + row_tokens
        else:
            current_rows.append(row_line)
            current_tokens += row_tokens
    if current_rows:
        chunks.append("\n".join([header_block, *current_rows]))
    return chunks


def build_parent_child_chunks(
    elements: list[ParsedElement],
    *,
    parent_target_tokens: int = DEFAULT_PARENT_TOKENS,
    child_target_tokens: int = DEFAULT_CHILD_TOKENS,
    child_overlap_tokens: int = DEFAULT_CHILD_OVERLAP,
) -> tuple[list[ChunkDraft], list[ChunkDraft]]:
    """Build parent chunks (~1600 tok) and child chunks (~400 tok, 60 overlap)."""
    parents: list[ChunkDraft] = []
    children: list[ChunkDraft] = []
    chunk_idx = 0

    buf_texts: list[str] = []
    buf_bboxes: list[dict[str, Any]] = []
    buf_tokens = 0
    buf_page = 1
    buf_section: str | None = None

    def _flush_text_buffer() -> None:
        nonlocal buf_texts, buf_bboxes, buf_tokens, buf_section, chunk_idx
        if not buf_texts:
            return
        parent_text = "\n\n".join(buf_texts).strip()
        if not parent_text:
            buf_texts = []
            buf_bboxes = []
            buf_tokens = 0
            return
        parent_id = uuid.uuid4()
        parent_draft = ChunkDraft(
            id=parent_id,
            parent_id=None,
            chunk_index=chunk_idx,
            type="text",
            page=buf_page,
            section=buf_section,
            text=parent_text,
            token_count=estimate_tokens(parent_text),
            bboxes=list(buf_bboxes),
        )
        chunk_idx += 1
        parents.append(parent_draft)

        words = parent_text.split()
        child_slices = (
            [parent_text]
            if parent_draft.token_count <= child_target_tokens
            else _split_words_window(words, child_target_tokens, child_overlap_tokens)
        )
        for slice_text in child_slices:
            children.append(
                ChunkDraft(
                    id=uuid.uuid4(),
                    parent_id=parent_id,
                    chunk_index=chunk_idx,
                    type="text",
                    page=buf_page,
                    section=buf_section,
                    text=slice_text,
                    token_count=estimate_tokens(slice_text),
                    bboxes=list(buf_bboxes),
                )
            )
            chunk_idx += 1

        buf_texts = []
        buf_bboxes = []
        buf_tokens = 0

    for elem in elements:
        if elem.type in ("heading", "text"):
            t_count = estimate_tokens(elem.text)
            if not buf_texts:
                buf_page = elem.page
                buf_section = elem.section
            elif (
                elem.type == "heading" and buf_tokens >= parent_target_tokens * 0.5
            ) or buf_tokens + t_count > parent_target_tokens:
                _flush_text_buffer()
                buf_page = elem.page
                buf_section = elem.section
            buf_texts.append(elem.text)
            if elem.bbox:
                buf_bboxes.append(elem.bbox)
            buf_tokens += t_count
            continue

        # Flush prose before emitting table/figure so type & section stay clean
        _flush_text_buffer()

        if elem.type == "table":
            table_parts = (
                _split_table_with_header(elem.table_headers, elem.table_rows, parent_target_tokens)
                if elem.table_headers and elem.table_rows
                else [elem.text]
            )
            for part_text in table_parts:
                if not part_text.strip():
                    continue
                p_id = uuid.uuid4()
                bboxes = [elem.bbox] if elem.bbox else []
                parents.append(
                    ChunkDraft(
                        id=p_id,
                        parent_id=None,
                        chunk_index=chunk_idx,
                        type="table",
                        page=elem.page,
                        section=elem.section,
                        text=part_text,
                        token_count=estimate_tokens(part_text),
                        bboxes=bboxes,
                    )
                )
                chunk_idx += 1
                children.append(
                    ChunkDraft(
                        id=uuid.uuid4(),
                        parent_id=p_id,
                        chunk_index=chunk_idx,
                        type="table",
                        page=elem.page,
                        section=elem.section,
                        text=part_text,
                        token_count=estimate_tokens(part_text),
                        bboxes=bboxes,
                    )
                )
                chunk_idx += 1
            continue

        if elem.type == "figure":
            p_id = uuid.uuid4()
            bboxes = [elem.bbox] if elem.bbox else []
            parents.append(
                ChunkDraft(
                    id=p_id,
                    parent_id=None,
                    chunk_index=chunk_idx,
                    type="figure",
                    page=elem.page,
                    section=elem.section,
                    text=elem.text,
                    token_count=estimate_tokens(elem.text),
                    bboxes=bboxes,
                    image_hash=elem.image_hash,
                )
            )
            chunk_idx += 1
            children.append(
                ChunkDraft(
                    id=uuid.uuid4(),
                    parent_id=p_id,
                    chunk_index=chunk_idx,
                    type="figure",
                    page=elem.page,
                    section=elem.section,
                    text=elem.text,
                    token_count=estimate_tokens(elem.text),
                    bboxes=bboxes,
                    image_hash=elem.image_hash,
                    image_bytes=elem.image_bytes,
                    image_ext=elem.image_ext,
                    caption=elem.caption,
                )
            )
            chunk_idx += 1

    _flush_text_buffer()
    return parents, children
