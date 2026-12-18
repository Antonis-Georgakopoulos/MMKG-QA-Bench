"""Answer normalisation shared by every evaluation, applied identically to gold and predicted answers.

`normalize_answer` turns one answer value into a canonical string. Dates are recognised first,
then numbers, and only what is neither gets textual normalisation, so negative signs and date
separators are never stripped by the text rules.

Dates (canonical "YYYY-MM-DD", or "YYYY-MM" for a month without a day):
  - ISO dates "1970-01-15" and the unpadded DB15K form "1963-7-27"; also BC dates stored by DB15K
    as "-383-1-1". A midnight time part ("1970-01-15T00:00:00.000000", "... 00:00:00Z") is the
    same date and is dropped; any other time part is not a date and stays unparsed.
  - "YYYY/MM/DD" (year first, unambiguous).
  - Written-out English months: "January 15, 1970", "15 January 1970", "Jan. 15 1970",
    "15th January 1970", and "January 1970" (month granularity).
  - Day-month orders that cannot be told apart ("01/02/1970", "1970-01" ...) are not guessed: they
    stay as text and can only match identical text.
  - A year alone is a number ("1970"), so it never equals a full date: granularity is preserved.

Numbers (canonical: shortest exact decimal, e.g. "1970", "-12.5", "53.5448"):
  - "1970", "1970.0" and "1970.00" are the same; "+91" equals "91"; a minus sign is kept.
  - Thousands separators are accepted only in the strict 3-digit grouping ("3,610,156").
  - No rounding and no tolerance: 53.5448 != 53.54. Units or words ("100 episodes") make the
    answer text, not a number.
  - FB15K-237 only: Freebase stores dates as fractional years (1948.75 is late 1948), and the QA
    generator turned them into the year, rounded down (fb15k237_subgraph_sampling.as_literal).
    With `fb_fractional_year=True` (set for gold answers drawn from such a date attribute) a
    fractional number is converted the same way. Whole numbers are unchanged.

Text: lowercase, hyphens and underscores -> spaces, strip, collapse runs of whitespace. Nothing
else (no punctuation or accent removal, no aliases, no fuzzy or substring matching).
"""

from __future__ import annotations

import calendar
import json
import math
import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

MONTHS = {}
for _number in range(1, 13):
    MONTHS[calendar.month_name[_number].lower()] = _number
    MONTHS[calendar.month_abbr[_number].lower()] = _number
MONTHS["sept"] = 9

_MONTH = r"(?P<month>[A-Za-z]+)\.?"
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?P<year>\d{1,4})"
_MIDNIGHT = r"(?:[T ]00:00(?::00(?:\.0+)?)?(?:Z|[+-]00:?00)?)?"

ISO_DATE = re.compile(rf"^(?P<year>-?\d{{1,4}})-(?P<month>\d{{1,2}})-(?P<day>\d{{1,2}}){_MIDNIGHT}$")
SLASH_DATE = re.compile(r"^(?P<year>\d{4})/(?P<month>\d{1,2})/(?P<day>\d{1,2})$")
MONTH_DAY_YEAR = re.compile(rf"^{_MONTH}\s+{_DAY},?\s+{_YEAR}$")
DAY_MONTH_YEAR = re.compile(rf"^{_DAY}\s+(?:of\s+)?{_MONTH},?\s+{_YEAR}$")
MONTH_YEAR = re.compile(rf"^{_MONTH},?\s+{_YEAR}$")

NUMBER = re.compile(r"^[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?$")


def _valid_day(year: int, month: int, day: int) -> bool:
    if not 1 <= month <= 12 or day < 1:
        return False
    if year >= 1:
        try:
            date(year, month, day)
            return True
        except ValueError:
            return False
    # BC / year 0: no proleptic calendar in datetime; only check the month length bound.
    return day <= 31


def as_date(text: str) -> Optional[str]:
    """Canonical "YYYY-MM-DD" / "YYYY-MM" for an unambiguous date, else None."""
    for pattern in (ISO_DATE, SLASH_DATE):
        match = pattern.match(text)
        if match:
            year, month, day = (int(match.group(g)) for g in ("year", "month", "day"))
            return f"{year:04d}-{month:02d}-{day:02d}" if _valid_day(year, month, day) else None
    for pattern in (MONTH_DAY_YEAR, DAY_MONTH_YEAR):
        match = pattern.match(text)
        if match:
            month = MONTHS.get(match.group("month").lower())
            year, day = int(match.group("year")), int(match.group("day"))
            if month and _valid_day(year, month, day):
                return f"{year:04d}-{month:02d}-{day:02d}"
            return None
    match = MONTH_YEAR.match(text)
    if match:
        month = MONTHS.get(match.group("month").lower())
        if month:
            return f"{int(match.group('year')):04d}-{month:02d}"
    return None


def as_number(text: str, fb_fractional_year: bool = False) -> Optional[str]:
    """Canonical exact decimal string for a plain number, else None."""
    if not NUMBER.match(text):
        return None
    try:
        value = Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None
    if fb_fractional_year and value != value.to_integral_value():
        value = Decimal(math.floor(value))
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def normalize_text(text: str) -> str:
    text = text.lower().replace("-", " ").replace("_", " ")
    return " ".join(text.split())


def to_text(value: Any) -> str:
    """Raw answer value -> string. Non-scalar values (dicts, nested lists) are serialised as JSON
    text: they are not answers and can only match identical text."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        # Plain positional digits (repr would give "1e+16" for large floats), so a number
        # returned as a JSON number is evaluated exactly like the same number as a string.
        return format(Decimal(repr(value)), "f") if math.isfinite(value) else repr(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def normalize_answer(value: Any, fb_fractional_year: bool = False) -> str:
    text = to_text(value).strip()
    return as_date(text) or as_number(text, fb_fractional_year) or normalize_text(text)
