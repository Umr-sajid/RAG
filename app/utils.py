"""Helper utilities for hashing, token counting, and text truncation."""

import hashlib
import tiktoken


def hash_content(text: str) -> str:
    """Return SHA-256 hash string for text content deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """Return token count for string using tiktoken."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


def truncate_to_tokens(text: str, max_tokens: int, model: str = "gpt-4o-mini") -> str:
    """Truncate text to max_tokens using tiktoken."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text

    return encoding.decode(tokens[:max_tokens])
