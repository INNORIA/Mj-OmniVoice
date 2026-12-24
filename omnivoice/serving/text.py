"""Mojo serving text helpers: dependency-free normalization and sentence splitting.

Upstream ``omnivoice.utils.text.normalize_text`` needs WeTextProcessing/pynini
for Chinese and English, which is not installed in the Mojo production image.
This module provides a lightweight fallback for Vietnamese and English (numbers,
dates, times, currency, percentages and common abbreviations) so that
``normalize_text=True`` never fails with 500. Inline ``[...]`` control tags are
always preserved verbatim.
"""

from __future__ import annotations

import importlib.util
import logging
import re
from typing import Callable, List, Optional

from omnivoice.utils.text import ABBREVIATIONS, normalize_text as _upstream_normalize_text

logger = logging.getLogger(__name__)

_BRACKET_RE = re.compile(r"\[[^\[\]]*\]")
_CLOSING_MARKS = set("\"'“”‘’）]》>」】")
_SPLIT_PUNCT = set(".,;!?。，；！？\n")
_SENT_END_PUNCT = set(".!?。！？\n")

_VI_ONES = [
    "không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín",
    "mười", "mười một", "mười hai", "mười ba", "mười bốn", "mười lăm",
    "mười sáu", "mười bảy", "mười tám", "mười chín",
]
_EN_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
]
_VI_SCALES = [(10**9, "tỷ"), (10**6, "triệu"), (10**3, "nghìn"), (100, "trăm")]
_EN_SCALES = [(10**9, "billion"), (10**6, "million"), (10**3, "thousand"), (100, "hundred")]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_EN_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


def _vi_under_hundred(n: int) -> str:
    if n < 20:
        return _VI_ONES[n]
    tens, ones = divmod(n, 10)
    word = _VI_ONES[tens] + " mươi"
    if ones == 0:
        return word
    if ones == 1:
        return word + " mốt"
    if ones == 4:
        return word + " tư"
    if ones == 5:
        return word + " lăm"
    return word + " " + _VI_ONES[ones]


def int_to_words_vi(n: int) -> str:
    """Convert a non-negative integer to spoken Vietnamese."""
    if n < 0:
        return "âm " + int_to_words_vi(-n)
    if n < 100:
        return _vi_under_hundred(n)
    for scale, label in _VI_SCALES:
        if n >= scale:
            q, r = divmod(n, scale)
            prefix = int_to_words_vi(q) + " " + label
            if r == 0:
                return prefix
            if scale == 100 and r < 10:
                return prefix + " lẻ " + _VI_ONES[r]
            return prefix + " " + int_to_words_vi(r)
    return str(n)


def int_to_words_en(n: int) -> str:
    """Convert a non-negative integer to spoken English."""
    if n < 0:
        return "minus " + int_to_words_en(-n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _EN_TENS[tens] + ("-" + _EN_ONES[ones] if ones else "")
    for scale, label in _EN_SCALES:
        if n >= scale:
            q, r = divmod(n, scale)
            return int_to_words_en(q) + " " + label + (" " + int_to_words_en(r) if r else "")
    return str(n)


def _num_to_words(raw: str, lang: str) -> str:
    """Normalize one numeric token (integer, thousand-grouped or decimal)."""
    num2words = int_to_words_vi if lang == "vi" else int_to_words_en
    sep_dec = "," if lang == "vi" else "."
    cleaned = raw.strip()

    # Detect a decimal part: last separator matching the language's decimal mark,
    # or a comma in vi (decimal comma) / dot in en, when not a 3-digit group.
    dec_match = None
    if sep_dec in cleaned:
        head, _, tail = cleaned.rpartition(sep_dec)
        if tail.isdigit() and not (len(tail) == 3 and head.isdigit() and sep_dec == "." and lang == "vi"):
            dec_match = (head, tail)
    elif cleaned.count(",") == 1 and lang == "vi":
        head, _, tail = cleaned.partition(",")
        if tail.isdigit():
            dec_match = (head, tail)

    if dec_match is not None:
        head, tail = dec_match
        head_digits = re.sub(r"[.,]", "", head)
        decimal_word = "phẩy" if lang == "vi" else "point"
        digits = " ".join(_VI_ONES[int(c)] if lang == "vi" else _EN_ONES[int(c)] for c in tail)
        if not head_digits:
            return digits
        return num2words(int(head_digits)) + " " + decimal_word + " " + digits

    integer = int(re.sub(r"[.,]", "", cleaned))
    return num2words(integer)


def _detect_lang(language: Optional[str], text: str) -> str:
    code = (language or "").strip().lower()
    if code:
        if code.startswith("vi"):
            return "vi"
        if code.startswith("en"):
            return "en"
        # Other languages are not covered by the fallback; skip rewriting
        # non-ASCII-language text aggressively.
        return code.split("-", 1)[0]
    if re.search(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", text, re.IGNORECASE):
        return "vi"
    return "en"


def fallback_normalize_text(text: str, language: Optional[str] = None) -> str:
    """Dependency-free normalization for Vietnamese/English spoken text."""
    if not text or not text.strip():
        return text
    lang = _detect_lang(language, text)
    if lang not in {"vi", "en"}:
        # For other languages without WeTextProcessing, leave text unchanged
        # rather than reading digits with the wrong language's number words.
        return text

    def nw(raw: str) -> str:
        return _num_to_words(raw, lang)

    # Work on protected segments so [...]/control tags stay untouched.
    spans = [m.span() for m in _BRACKET_RE.finditer(text)]
    out: List[str] = []
    last = 0
    for start, end in spans:
        if start > last:
            out.append(_normalize_segment(text[last:start], lang, nw))
        out.append(text[start:end])
        last = end
    if last < len(text):
        out.append(_normalize_segment(text[last:], lang, nw))
    return "".join(out)


def _normalize_segment(segment: str, lang: str, nw: Callable[[str], str]) -> str:
    if not segment.strip():
        return segment
    lead = segment[: len(segment) - len(segment.lstrip())]
    trail = segment[len(segment.rstrip()) :]
    s = segment.strip()

    if lang == "vi":
        s = _normalize_vi(s, nw)
    else:
        s = _normalize_en(s, nw)
    return lead + s + trail


def _normalize_vi(s: str, nw: Callable[[str], str]) -> str:
    # Date: 24/12/2026, 24-12-2026
    def _numeric_date(m: re.Match) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        out = f"ngày {int_to_words_vi(d)} tháng {int_to_words_vi(mo)}"
        if y:
            if len(y) == 2:
                y = "20" + y
            out += f" năm {nw(y)}"
        return out

    def _written_date(m: re.Match) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        out = f"{int_to_words_vi(d)} tháng {int_to_words_vi(mo)}"
        if y:
            out += f" năm {nw(y)}"
        return out

    s = re.sub(
        r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})(?!\d)",
        _numeric_date,
        s,
    )
    # Vietnamese written date: 24 tháng 12 (năm 2026) -- "ngày" stays outside.
    s = re.sub(
        r"(?<!\d)(\d{1,2})\s+tháng\s+(\d{1,2})(?:\s+(?:năm\s+)?(\d{4}))?",
        _written_date,
        s,
        flags=re.IGNORECASE,
    )
    # Short date without year: 24/12 -> ngày 24 tháng 12
    s = re.sub(
        r"(?<!\d)(\d{1,2})/(\d{1,2})(?![\d/])",
        lambda m: f"ngày {int_to_words_vi(int(m.group(1)))} tháng {int_to_words_vi(int(m.group(2)))}",
        s,
    )
    # Numeric ranges with no spaces around the dash: 140-590 -> 140 đến 590
    s = re.sub(
        r"(?<![\w.,])(\d[\d.,]*)[-–—](\d[\d.,]*)(?![\w.,])",
        lambda m: f"{nw(m.group(1))} đến {nw(m.group(2))}",
        s,
    )
    # Time: 9h30, 9:30, 14 giờ 45, and bare "15h" -> "15 giờ"
    s = re.sub(
        r"(?<!\d)(\d{1,2})\s*(?:[:h]|giờ)\s*(\d{2})(?!\d)",
        lambda m: f"{nw(m.group(1))} giờ {nw(m.group(2))}",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"(?<!\d)(\d{1,2})\s*giờ(?!\s*\d)", lambda m: f"{nw(m.group(1))} giờ", s)
    s = re.sub(r"(?<!\d)(\d{1,2})\s*h(?![\w])", lambda m: f"{nw(m.group(1))} giờ", s)
    # Common news/fuel abbreviations and units.
    _roman = {"I": "một", "II": "hai", "III": "ba", "IV": "bốn", "V": "năm"}

    def _fuel_grade(m: re.Match) -> str:
        grade = nw(m.group(1))
        roman = m.group(2)
        if roman:
            grade += " " + (_roman.get(roman.upper(), "") or nw(roman))
        return "R O N " + grade

    s = re.sub(
        r"(?<![\w])RON\s*[- ]?(\d{2,3})(?:\s*-\s*([IVX]{1,4}|\d{1,3}))?(?!\w)",
        _fuel_grade,
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"(?<![\w])E\s*(\d{1,2})(?![\w])", lambda m: "E " + nw(m.group(1)), s)
    s = re.sub(r"\bUSD\b", "đô la Mỹ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bkg\b", "ki lô gam", s, flags=re.IGNORECASE)
    # Spaced hyphen between words marks a pause/apposition, not a minus sign.
    s = re.sub(r"(?<=[^\W\d_]) - (?=[^\W\d_])", ", ", s)
    # Currency: 500.000đ / 500.000 đồng / 12 triệu đồng
    s = re.sub(
        r"(?<![\w])(\d[\d.,]*)\s*(triệu|nghìn|tỷ)?\s*(?:đồng|đ|VND|vnđ)\b",
        lambda m: f"{nw(m.group(1))}" + (f" {m.group(2)}" if m.group(2) else "") + " đồng",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"(?<![\w])\$\s*(\d[\d.,]*)", lambda m: nw(m.group(1)) + " đô la", s)
    # Percentage
    s = re.sub(r"(?<![\w])(\d[\d.,]*)\s*%", lambda m: nw(m.group(1)) + " phần trăm", s)
    # Temperature and common unit abbreviations
    s = re.sub(r"(?<![\w])°\s*C\b", "độ Xê", s)
    s = re.sub(r"\bđộ\s*C\b", "độ Xê", s, flags=re.IGNORECASE)
    s = re.sub(r"\bkm/h\b", "kilômét trên giờ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTP\.?\s*HCM\b", "Thành phố Hồ Chí Minh", s, flags=re.IGNORECASE)
    s = re.sub(r"\bMgr?\.?\b", "Anh", s, flags=re.IGNORECASE)
    s = re.sub(r"\bMrs?\.?\b", "Chị", s, flags=re.IGNORECASE)
    s = re.sub(r"\bDr\.?\b", "Bác sĩ", s, flags=re.IGNORECASE)
    s = re.sub(r"\betc\.?\b", "vân vân", s, flags=re.IGNORECASE)
    s = re.sub(r"\bvs\.?\b", "đấu với", s, flags=re.IGNORECASE)
    return _bare_numbers(s, "vi", nw)


def _normalize_en(s: str, nw: Callable[[str], str]) -> str:
    def _date(m: re.Match) -> str:
        mo, d, y = int(m.group(1)), int(m.group(2)), m.group(3)
        name = _EN_MONTHS[mo - 1] if 1 <= mo <= 12 else nw(str(mo))
        out = f"{name} {nw(str(d))}"
        if y:
            if len(y) == 2:
                y = "20" + y
            out += f", {nw(y)}"
        return out

    s = re.sub(r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})(?!\d)", _date, s)
    s = re.sub(
        r"(?<!\d)(\d{1,2})\s*(?:[:]|o'clock)\s*(\d{2})(?!\d)",
        lambda m: f"{nw(m.group(1))} {nw(m.group(2))}",
        s,
    )
    s = re.sub(r"(?<![\w])\$\s*(\d[\d.,]*)", lambda m: nw(m.group(1)) + " dollars", s)
    s = re.sub(r"(?<![\w])(\d[\d.,]*)\s*(USD|EUR|GBP)\b", lambda m: nw(m.group(1)) + " " + m.group(2), s, flags=re.IGNORECASE)
    s = re.sub(r"(?<![\w])(\d[\d.,]*)\s*%", lambda m: nw(m.group(1)) + " percent", s)
    s = re.sub(r"(?<![\w])°\s*C\b", "degrees Celsius", s)
    for abbr, spoken in (
        ("Mr.", "Mister"), ("Mrs.", "Misess"), ("Ms.", "Miz"),
        ("Dr.", "Doctor"), ("Prof.", "Professor"), ("etc.", "etcetera"),
        ("vs.", "versus"), ("St.", "Street"), ("No.", "Number"),
    ):
        s = re.sub(re.escape(abbr), spoken, s)
    return _bare_numbers(s, "en", nw)


def _bare_numbers(s: str, lang: str, nw: Callable[[str], str]) -> str:
    # Match integers with optional thousands separators / decimal part,
    # avoiding tokens attached to letters or dots (e.g. "TP.HCM", "v1.2").
    pattern = r"(?<![\w.,])(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)(?![\w.,])"
    return re.sub(pattern, lambda m: nw(m.group(1)), s)


_TN_AVAILABLE: Optional[bool] = None


def _has_upstream_tn() -> bool:
    global _TN_AVAILABLE
    if _TN_AVAILABLE is None:
        _TN_AVAILABLE = importlib.util.find_spec("tn") is not None
    return _TN_AVAILABLE


def normalize_text_with_fallback(text: str, language: Optional[str] = None) -> str:
    """Use upstream WeTextProcessing when available, else the Mojo fallback."""
    lang = _detect_lang(language, text)
    if lang in {"vi", "en"} and not _has_upstream_tn():
        return fallback_normalize_text(text, language)
    try:
        return _upstream_normalize_text(text, language)
    except ImportError:
        return fallback_normalize_text(text, language)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Text normalization failed (%s); keeping text unchanged.", type(exc).__name__)
        return text


def split_sentences(
    text: str,
    *,
    max_chars: int = 120,
    min_chars: int = 8,
) -> List[str]:
    """Split *text* into sentence-sized chunks while preserving ``[...]`` tags.

    Used by streaming synthesis to emit audio per sentence. Abbreviations and
    inline control spans are not split; short fragments are merged, and overlong
    sentences are split at commas/clauses near *max_chars*.
    """
    text = (text or "").strip()
    if not text:
        return []

    # Hold bracketed control tags out of punctuation scanning.
    tags: List[str] = []

    def _protect(match: re.Match) -> str:
        tags.append(match.group(0))
        return f"\x00{len(tags) - 1}\x00"

    protected = _BRACKET_RE.sub(_protect, text)
    pieces: List[tuple[str, bool]] = []
    current: List[str] = []

    for ch in protected:
        current.append(ch)
        if ch in _SPLIT_PUNCT:
            candidate = "".join(current).strip()
            if ch == "." and candidate:
                last_word = candidate.split()[-1] if candidate.split() else ""
                if last_word in ABBREVIATIONS or re.fullmatch(r"\d", last_word):
                    continue
            pieces.append((candidate, ch in _SENT_END_PUNCT))
            current = []
    tail = "".join(current).strip()
    if tail:
        if pieces and all(c in _CLOSING_MARKS for c in tail):
            prev, end = pieces[-1]
            pieces[-1] = ((prev + tail).strip(), end)
        else:
            pieces.append((tail, False))

    # Closing quotes/brackets immediately after split punctuation belong to the
    # preceding sentence, not the next one.
    fixed: List[tuple[str, bool]] = []
    for piece, end in pieces:
        if fixed and piece:
            i = 0
            while i < len(piece) and piece[i] in _CLOSING_MARKS:
                i += 1
            if i:
                prev, prev_end = fixed[-1]
                fixed[-1] = ((prev + piece[:i]).strip(), end or prev_end)
                piece = piece[i:].strip()
        if piece:
            fixed.append((piece, end))
    pieces = fixed

    # Merge comma-separated clauses into sentence-sized chunks (smoother
    # prosody than one chunk per comma); keep hard sentence boundaries apart.
    merged: List[tuple[str, bool]] = []
    for piece, end in pieces:
        if not piece:
            continue
        while len(piece) > max_chars:
            cut = _find_clause_break(piece, max_chars)
            if cut <= 0:
                break
            merged.append((piece[:cut].strip(), False))
            piece = piece[cut:].strip()
        if not piece:
            continue
        if merged:
            prev, prev_end = merged[-1]
            fits = len(prev) + 1 + len(piece) <= max_chars
            if (fits and not prev_end) or len(prev) < min_chars or len(piece) < min_chars:
                merged[-1] = ((prev + " " + piece).strip(), end)
                continue
        merged.append((piece, end))

    def _restore(s: str) -> str:
        return re.sub(r"\x00(\d+)\x00", lambda m: tags[int(m.group(1))], s)

    return [p for p in (_restore(text) for text, _ in merged) if p]


def _find_clause_break(piece: str, max_chars: int) -> int:
    window = piece[:max_chars]
    best = -1
    for sep in (", ", "，", "; ", "；", ": ", " — "):
        idx = window.rfind(sep)
        if idx > best and idx >= max_chars // 2:
            best = idx + len(sep)
    if best > 0:
        return best
    # Last whitespace near the limit.
    idx = window.rfind(" ")
    return idx + 1 if idx >= max_chars // 2 else -1
