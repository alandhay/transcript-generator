"""Shared utility functions for ID generation, slugification, and timestamps.

Provides make_item_id, make_character_id, make_timestamp, and slugify
helpers used across the transcription pipeline.
"""

import re
from datetime import datetime, timezone


def make_item_id(index: int) -> str:
    """Generates item IDs matching ecosystem format: item001, item002, ...

    Args:
        index: Positive integer index for the item.

    Returns:
        A string like "item001" that matches ``^item\\d{3,}$``
        and the UID pattern ``^[A-Za-z0-9_-]{6,}$``.
    """
    return f"item{index:03d}"


def make_character_id(index: int) -> str:
    """Generates character IDs matching ecosystem format: char01, char02, ...

    Args:
        index: Positive integer index for the character.

    Returns:
        A string like "char01" that matches ``^char\\d{2,}$``
        and the UID pattern ``^[A-Za-z0-9_-]{6,}$``.
    """
    return f"char{index:02d}"


def make_timestamp() -> str:
    """Returns ISO 8601 compact timestamp: 20260501T143022Z"""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def slugify(text: str) -> str:
    """Converts text to a filesystem-safe slug.

    Lowercases the input, replaces non-alphanumeric characters with
    underscores, collapses consecutive underscores, and strips
    leading/trailing underscores.

    Examples:
        >>> slugify("My Session")
        'my_session'
        >>> slugify("  Hello--World!  ")
        'hello_world'
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9]", "_", text)
    text = re.sub(r"_+", "_", text)
    text = text.strip("_")
    return text
