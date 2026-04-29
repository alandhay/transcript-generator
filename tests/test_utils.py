"""Tests for TranscriptGenerator.utils — ID generation, slugify, and timestamp helpers."""

import re
from datetime import datetime

from TranscriptGenerator.utils import (
    make_character_id,
    make_item_id,
    make_timestamp,
    slugify,
)

# ---------------------------------------------------------------------------
# Regex patterns from the spec
# ---------------------------------------------------------------------------
ITEM_ID_PATTERN = re.compile(r"^item\d{3,}$")
CHAR_ID_PATTERN = re.compile(r"^char\d{2,}$")
UID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{6,}$")
TIMESTAMP_PATTERN = re.compile(r"^\d{8}T\d{6}Z$")


# ---------------------------------------------------------------------------
# make_item_id
# ---------------------------------------------------------------------------
class TestMakeItemId:
    def test_basic_examples(self):
        assert make_item_id(1) == "item001"
        assert make_item_id(12) == "item012"
        assert make_item_id(999) == "item999"

    def test_zero_padded(self):
        assert make_item_id(5) == "item005"

    def test_large_index_exceeds_three_digits(self):
        result = make_item_id(1000)
        assert result == "item1000"
        assert ITEM_ID_PATTERN.match(result)
        assert UID_PATTERN.match(result)

    def test_matches_item_pattern(self):
        for i in [1, 10, 100]:
            assert ITEM_ID_PATTERN.match(make_item_id(i))

    def test_matches_uid_pattern(self):
        for i in [1, 10, 100]:
            result = make_item_id(i)
            assert UID_PATTERN.match(result), f"{result} does not match UID pattern"
            assert len(result) >= 6

    def test_minimum_length_is_seven(self):
        # "item" (4) + 3 digits = 7 chars minimum
        assert len(make_item_id(1)) == 7


# ---------------------------------------------------------------------------
# make_character_id
# ---------------------------------------------------------------------------
class TestMakeCharacterId:
    def test_basic_examples(self):
        assert make_character_id(1) == "char01"
        assert make_character_id(3) == "char03"
        assert make_character_id(99) == "char99"

    def test_large_index_exceeds_two_digits(self):
        result = make_character_id(100)
        assert result == "char100"
        assert CHAR_ID_PATTERN.match(result)
        assert UID_PATTERN.match(result)

    def test_matches_char_pattern(self):
        for i in [1, 10, 50]:
            assert CHAR_ID_PATTERN.match(make_character_id(i))

    def test_matches_uid_pattern(self):
        for i in [1, 10, 50]:
            result = make_character_id(i)
            assert UID_PATTERN.match(result), f"{result} does not match UID pattern"
            assert len(result) >= 6

    def test_minimum_length_is_six(self):
        # "char" (4) + 2 digits = 6 chars minimum
        assert len(make_character_id(1)) == 6


# ---------------------------------------------------------------------------
# make_timestamp
# ---------------------------------------------------------------------------
class TestMakeTimestamp:
    def test_format_matches_iso8601_compact(self):
        ts = make_timestamp()
        assert TIMESTAMP_PATTERN.match(ts), f"{ts} does not match ISO 8601 compact"

    def test_parseable_back_to_datetime(self):
        ts = make_timestamp()
        parsed = datetime.strptime(ts, "%Y%m%dT%H%M%SZ")
        assert isinstance(parsed, datetime)

    def test_ends_with_z(self):
        assert make_timestamp().endswith("Z")


# ---------------------------------------------------------------------------
# slugify
# ---------------------------------------------------------------------------
class TestSlugify:
    def test_basic_space(self):
        assert slugify("My Session") == "my_session"

    def test_special_characters(self):
        assert slugify("Hello--World!") == "hello_world"

    def test_leading_trailing_whitespace(self):
        assert slugify("  Hello World  ") == "hello_world"

    def test_already_clean(self):
        assert slugify("clean") == "clean"

    def test_numbers_preserved(self):
        assert slugify("Session 42") == "session_42"

    def test_mixed_case(self):
        assert slugify("CamelCaseTitle") == "camelcasetitle"

    def test_empty_string(self):
        assert slugify("") == ""

    def test_only_special_chars(self):
        assert slugify("---") == ""

    def test_consecutive_underscores_collapsed(self):
        assert slugify("a   b") == "a_b"

    def test_unicode_replaced(self):
        assert slugify("café résumé") == "caf_r_sum"
