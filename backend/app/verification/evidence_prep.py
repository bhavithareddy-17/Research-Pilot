"""Prepare evidence passages for NLI verification: overlapping windows & table row statements."""

import re

_SEPARATOR_ROW_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")


def sliding_windows(
    text: str,
    *,
    window_words: int = 220,
    overlap_words: int = 60,
) -> list[str]:
    """Split long evidence into overlapping word windows so the 512-token NLI sees every span."""
    words = text.split()
    if not words:
        return []
    if len(words) <= window_words:
        return [" ".join(words)]
    step = max(1, window_words - overlap_words)
    windows: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + window_words)
        windows.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return windows


def table_to_row_statements(markdown_table: str) -> list[str]:
    """Convert a Markdown table into natural-language row statements for NLI verification."""
    lines = [ln.strip() for ln in markdown_table.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 2:
        return [markdown_table.strip()] if markdown_table.strip() else []

    def _cells(line: str) -> list[str]:
        parts = line.strip().strip("|").split("|")
        return [p.strip() for p in parts]

    headers = _cells(lines[0])
    statements: list[str] = []
    for line in lines[1:]:
        if _SEPARATOR_ROW_RE.match(line):
            continue
        values = _cells(line)
        pairs = [
            f"{headers[i]}: {val}" if i < len(headers) and headers[i] else val
            for i, val in enumerate(values)
            if val
        ]
        if pairs:
            statements.append("; ".join(pairs) + ".")
    return statements or ([markdown_table.strip()] if markdown_table.strip() else [])


def build_nli_premises(text: str, *, chunk_type: str) -> list[str]:
    """Return NLI premise strings for an evidence block (rows for tables, windows for text)."""
    if chunk_type == "table":
        return table_to_row_statements(text)
    return sliding_windows(text)
