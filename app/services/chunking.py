"""Structure-aware chunking service with parent-child relationship support."""

import re
from typing import Callable, Optional

import tiktoken

_ROW_GROUP_SIZE = 6
_TABLE_MIN_ROWS = 8


def _looks_like_table(text: str) -> bool:
    """Detect fixed-width / whitespace-delimited / pipe-delimited tabular content."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < _TABLE_MIN_ROWS:
        return False
    multi_field = 0
    for ln in lines:
        pipe_fields = len(ln.split("|"))
        if pipe_fields >= 2:
            multi_field += 1
            continue
        space_fields = len(re.split(r"[ \t]{2,}|\t", ln.strip()))
        if space_fields >= 2:
            multi_field += 1
    return multi_field / len(lines) >= 0.9


def chunk_table(
    text: str,
    chunk_size: int = 400,
    overlap_pct: float = 0.0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> list[dict]:
    """Chunk fixed-width / whitespace-delimited table content row-by-row.

    Preserves each row intact (no mid-row splits), prefixes a header line onto
    every chunk, and groups a small number of rows per chunk for precise
    retrieval of individual records.
    """
    encoding = tiktoken.get_encoding("cl100k_base")

    # Normalize each line to a single pipe-delimited row, preserving field boundaries.
    lines = []
    for raw in text.splitlines():
        ln = raw.replace("\x0c", "").rstrip()
        if not ln.strip():
            continue
        if "|" in ln:
            lines.append(" | ".join(p.strip() for p in ln.split("|")))
        else:
            lines.append(" | ".join(ln.split()))

    header = lines[0] if lines else ""
    rows = lines[1:] if lines else []
    total_rows = len(rows)

    token_budget = min(chunk_size // 2, 200)
    chunks = []
    chunk_index = 0
    i = 0
    while i < len(rows):
        group = []
        tokens = len(encoding.encode(header))
        while i < len(rows) and len(group) < _ROW_GROUP_SIZE:
            row_tokens = len(encoding.encode(rows[i]))
            if group and tokens + row_tokens > token_budget:
                break
            group.append(rows[i])
            tokens += row_tokens
            i += 1
        content = "\n".join([header] + group)
        chunks.append(
            {
                "content": content,
                "token_count": tokens,
                "chunk_index": chunk_index,
                "parent_content": content,
            }
        )
        chunk_index += 1
        if progress_cb is not None:
            progress_cb(min(i, total_rows), total_rows)

    if progress_cb is not None:
        progress_cb(total_rows, total_rows)
    return chunks


def structure_aware_chunk(
    text: str,
    chunk_size: int = 400,
    overlap_pct: float = 0.15,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> list[dict]:
    """Structure-aware chunking.

    1. If content is tabular, chunk row-by-row with a header prefix (chunk_table).
    2. Otherwise split by markdown headers (##, ###) and paragraph breaks (\n\n) to form logical sections.
    3. Split section into target ~chunk_size token chunks with ~overlap_pct overlap.
    4. Returns list of dicts:
       {
           'content': str,
           'token_count': int,
           'chunk_index': int,
           'parent_content': str (full section text)
       }
    """
    if not text or not text.strip():
        return []

    if _looks_like_table(text):
        return chunk_table(text, chunk_size, overlap_pct, progress_cb)

    # Split by markdown headers or double newlines to retain document structure
    raw_sections = re.split(r"(?=\n#{1,4}\s)|\n\n+", text)
    sections = [s.strip() for s in raw_sections if s and s.strip()]
    total_sections = len(sections)

    encoding = tiktoken.get_encoding("cl100k_base")
    chunks = []
    chunk_index = 0
    overlap_tokens = int(chunk_size * overlap_pct)

    for si, section in enumerate(sections):
        tokens = encoding.encode(section)
        if not tokens:
            continue

        if len(tokens) <= chunk_size:
            chunks.append(
                {
                    "content": section,
                    "token_count": len(tokens),
                    "chunk_index": chunk_index,
                    "parent_content": section,
                }
            )
            chunk_index += 1
        else:
            step = chunk_size - overlap_tokens
            if step <= 0:
                step = chunk_size

            i = 0
            while i < len(tokens):
                chunk_tokens = tokens[i : i + chunk_size]
                chunk_text = encoding.decode(chunk_tokens)

                chunks.append(
                    {
                        "content": chunk_text,
                        "token_count": len(chunk_tokens),
                        "chunk_index": chunk_index,
                        "parent_content": section,
                    }
                )
                chunk_index += 1
                i += step

        if progress_cb is not None:
            progress_cb(si + 1, total_sections)

    if progress_cb is not None:
        progress_cb(total_sections, total_sections)
    return chunks
