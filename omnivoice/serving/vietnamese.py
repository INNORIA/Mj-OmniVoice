"""Vietnamese voice-design instruct and non-verbal tag support (Mojo fork).

Upstream ``OmniVoice`` only accepts fixed English/Chinese speaker-attribute
tokens in ``instruct`` (gender, age, pitch, whisper, accents, dialects) and a
small set of English inline non-verbal tags (``[laughter]``, ``[sigh]``, ...).
Vietnamese users naturally describe voices with Vietnamese terms and write
emotion cues as Vietnamese bracketed tags (``[cười]``, ``[thở dài]``, ...),
which upstream either rejects or reads out as literal words.

This module keeps the fork thin: it translates Vietnamese (with or without
diacritics) and common English descriptors into canonical upstream-valid
instruct attributes, and localizes Vietnamese non-verbal tags to the tags the
model was trained on. Unsupported modifiers are dropped (logged at debug)
instead of failing the whole request, mirroring the "soft reject" behaviour of
the serving layer.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Optional

logger = logging.getLogger(__name__)

_ZH_RE = re.compile(r"[\u4e00-\u9fff]")
_BRACKET_RE = re.compile(r"\[([^\[\]]*)\]")
_MISSING = object()

# Upstream canonical instruct tokens (see omnivoice/utils/voice_design.py).
_CANONICAL_TOKENS = {
    "gender": ("male", "female"),
    "age": ("child", "teenager", "young adult", "middle-aged", "elderly"),
    "pitch": (
        "very low pitch",
        "low pitch",
        "moderate pitch",
        "high pitch",
        "very high pitch",
    ),
    "style": ("whisper",),
    "accent": (
        "american accent",
        "british accent",
        "australian accent",
        "chinese accent",
        "canadian accent",
        "indian accent",
        "korean accent",
        "portuguese accent",
        "russian accent",
        "japanese accent",
    ),
    "dialect": (
        "河南话",
        "陕西话",
        "四川话",
        "贵州话",
        "云南话",
        "桂林话",
        "济南话",
        "石家庄话",
        "甘肃话",
        "宁夏话",
        "青岛话",
        "东北话",
    ),
}
_CATEGORY_ORDER = ("gender", "age", "pitch", "style", "accent", "dialect")

# Attribute priorities inside one category: an explicit user attribute wins
# over an emotion-implied pitch, which wins over a timbre approximation.
_EXPLICIT = 0
_EMOTION = 1
_APPROX = 2


def _fold(text: str) -> str:
    """Lowercase, strip Vietnamese diacritics and normalise punctuation to spaces."""
    s = unicodedata.normalize("NFD", text.casefold())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _norm_plain(text: str) -> str:
    """Lowercase, keep diacritics and normalise punctuation to spaces."""
    s = unicodedata.normalize("NFC", text.casefold())
    return re.sub(r"[\W_]+", " ", s).strip()


def _norm_tag(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).strip().casefold())


# ---------------------------------------------------------------------------
# Voice-design instruct localisation
# ---------------------------------------------------------------------------

_PHRASES_RAW: dict[str, tuple[tuple[str, str, int], ...]] = {}
_IGNORED_RAW: set[str] = set()


def _merge_attrs(
    *groups: tuple[tuple[str, str, int], ...],
) -> tuple[tuple[str, str, int], ...]:
    merged: list[tuple[str, str, int]] = []
    for group in groups:
        for attr in group:
            if attr not in merged:
                merged.append(attr)
    return tuple(merged)


def _add(phrase: str, *attrs: tuple[str, str, int]) -> None:
    key = _norm_plain(phrase)
    if not key:
        return
    _PHRASES_RAW[key] = _merge_attrs(_PHRASES_RAW.get(key, ()), attrs)


def _vi(phrase: str, category: str, token: str, kind: int = _EXPLICIT) -> None:
    _add(phrase, (category, token, kind))


def _ignore(*phrases: str) -> None:
    for phrase in phrases:
        key = _norm_plain(phrase)
        if key:
            _IGNORED_RAW.add(key)


def _init_instruct_maps() -> None:
    # Canonical upstream tokens always pass through.
    for category, tokens in _CANONICAL_TOKENS.items():
        for token in tokens:
            _vi(token, category, token)

    # --- Gender ---------------------------------------------------------
    for word in ("woman", "girl", "lady", "nữ", "giọng nữ", "phụ nữ",
                 "người phụ nữ", "con gái", "cô", "bà", "chị", "má", "mẹ"):
        _vi(word, "gender", "female")
    for word in ("man", "boy", "guy", "gentleman", "nam", "giọng nam",
                 "nam giới", "đàn ông", "người đàn ông", "con trai", "ông",
                 "chú", "anh", "bố"):
        _vi(word, "gender", "male")
    # Natural phrases carrying more than one attribute.
    _vi("cô gái", "gender", "female")
    _vi("cô gái", "age", "young adult")
    _vi("chàng trai", "gender", "male")
    _vi("chàng trai", "age", "young adult")
    _vi("cô bé", "gender", "female")
    _vi("cô bé", "age", "child")
    _vi("bé gái", "gender", "female")
    _vi("bé gái", "age", "child")
    _vi("cậu bé", "gender", "male")
    _vi("cậu bé", "age", "child")
    _vi("bé trai", "gender", "male")
    _vi("bé trai", "age", "child")
    _vi("thiếu nữ", "gender", "female")
    _vi("thiếu nữ", "age", "teenager")
    for phrase, token in (
        ("bà cụ", "female"), ("bà lão", "female"),
        ("ông cụ", "male"), ("ông lão", "male"),
    ):
        _vi(phrase, "gender", token)
        _vi(phrase, "age", "elderly")
    _vi("old man", "gender", "male")
    _vi("old man", "age", "elderly")
    for phrase in ("old woman", "old lady"):
        _vi(phrase, "gender", "female")
        _vi(phrase, "age", "elderly")

    # --- Age ------------------------------------------------------------
    for word in ("child", "children", "kid", "kids", "trẻ em", "trẻ con",
                 "con nít", "em bé", "em nhỏ", "thiếu nhi", "nhi đồng", "bé"):
        _vi(word, "age", "child")
    for word in ("teenager", "teen", "thiếu niên", "thanh thiếu niên",
                 "tuổi teen", "vị thành niên"):
        _vi(word, "age", "teenager")
    for word in ("young adult", "young", "youth", "thanh niên", "người trẻ",
                 "trẻ tuổi", "trẻ trung", "tuổi trẻ", "trẻ", "đôi mươi"):
        _vi(word, "age", "young adult")
    for word in ("middle-aged", "middle aged", "middleaged", "trung niên",
                 "người trung niên", "trung tuổi", "tuổi trung niên"):
        _vi(word, "age", "middle-aged")
    for word in ("elderly", "old", "senior", "senior citizen", "già",
                 "người già", "người lớn tuổi", "lớn tuổi", "cao tuổi",
                 "già cả", "cụ già"):
        _vi(word, "age", "elderly")

    # --- Pitch (explicit) ----------------------------------------------
    for word in ("very low pitch", "very low", "very deep", "rất trầm",
                 "cực trầm", "siêu trầm", "trầm sâu", "rất thấp", "cực thấp",
                 "siêu thấp"):
        _vi(word, "pitch", "very low pitch")
    for word in ("low pitch", "low", "deep", "deep voice", "trầm",
                 "giọng trầm", "hơi trầm", "trầm ấm", "thấp", "giọng thấp",
                 "hơi thấp"):
        _vi(word, "pitch", "low pitch")
    for word in ("moderate pitch", "moderate", "medium pitch", "medium",
                 "neutral pitch", "neutral", "trung bình", "giọng trung bình",
                 "cao độ trung bình", "tông trung bình", "trung tính"):
        _vi(word, "pitch", "moderate pitch")
    for word in ("high pitch", "high", "high voice", "cao", "giọng cao",
                 "hơi cao", "cao độ cao", "cao vừa", "giọng thanh",
                 "thanh thoát", "trong trẻo", "giọng trong"):
        _vi(word, "pitch", "high pitch")
    for word in ("very high pitch", "very high", "rất cao", "cực cao",
                 "siêu cao", "cao vút", "the thé", "chói tai", "chói"):
        _vi(word, "pitch", "very high pitch")

    # --- Style ----------------------------------------------------------
    for word in ("whisper", "whispering", "whispery", "thì thầm",
                 "giọng thì thầm", "nói thì thầm", "thầm thì", "thì thào",
                 "thầm"):
        _vi(word, "style", "whisper")

    # --- Emotion -> approximate pitch ----------------------------------
    # Upstream has no emotion dimension in instruct; emotion words nudge the
    # pitch attribute so they still have a controllable effect.
    for word in ("vui", "vui vẻ", "vui tươi", "vui nhộn", "vui sướng",
                 "phấn khởi", "phấn khích", "hào hứng", "nhiệt tình",
                 "sôi nổi", "hăng hái", "hân hoan", "sung sướng", "hạnh phúc",
                 "buồn cười", "happy", "cheerful", "cheery", "joyful",
                 "excited", "energetic", "lively", "upbeat", "enthusiastic",
                 "playful", "giận", "tức giận", "giận dữ", "phẫn nộ",
                 "hung hăng", "angry", "furious", "mad", "upset", "sợ",
                 "sợ hãi", "hoảng hốt", "lo lắng", "hồi hộp", "bất an",
                 "nervous", "anxious", "scared", "afraid", "frightened"):
        _vi(word, "pitch", "high pitch", _EMOTION)
    for word in ("buồn", "buồn bã", "buồn rầu", "buồn thảm", "u sầu",
                 "ảm đạm", "bi thương", "bi ai", "buồn ngủ", "ngái ngủ",
                 "mệt mỏi", "uể oải", "sad", "sorrowful", "melancholy",
                 "melancholic", "somber", "gloomy", "sleepy", "tired", "weary",
                 "calm", "bình tĩnh", "điềm tĩnh", "điềm đạm", "trầm lắng",
                 "thư thái", "nhẹ nhàng", "dịu dàng", "nhỏ nhẹ", "từ tốn",
                 "gentle", "soft", "softly", "serene", "soothing", "relaxed",
                 "relaxing", "peaceful"):
        _vi(word, "pitch", "low pitch", _EMOTION)

    # --- Timbre approximations -----------------------------------------
    for word in ("ấm", "ấm áp", "ấm giọng", "warm", "warm voice", "sâu lắng"):
        _vi(word, "pitch", "low pitch", _APPROX)
    for word in ("lanh lảnh",):
        _vi(word, "pitch", "high pitch", _APPROX)

    # --- Accents (English-only upstream) -------------------------------
    for phrases, token in (
        (("american", "giọng mỹ", "tiếng mỹ", "chất mỹ", "giọng mĩ", "tiếng mĩ",
          "us accent"), "american accent"),
        (("british", "giọng anh quốc", "tiếng anh quốc", "anh quốc",
          "uk accent"), "british accent"),
        (("australian", "giọng úc", "tiếng úc"), "australian accent"),
        (("canadian", "giọng canada", "tiếng canada", "canada"),
         "canadian accent"),
        (("indian", "giọng ấn độ", "tiếng ấn độ", "ấn độ"), "indian accent"),
        (("chinese", "giọng trung quốc", "tiếng trung quốc", "trung quốc"),
         "chinese accent"),
        (("korean", "giọng hàn quốc", "tiếng hàn quốc", "hàn quốc",
          "giọng hàn", "tiếng hàn"), "korean accent"),
        (("japanese", "giọng nhật bản", "tiếng nhật bản", "nhật bản",
          "giọng nhật", "tiếng nhật"), "japanese accent"),
        (("portuguese", "giọng bồ đào nha", "tiếng bồ đào nha", "bồ đào nha"),
         "portuguese accent"),
        (("russian", "giọng nga", "tiếng nga", "nga"), "russian accent"),
    ):
        for phrase in phrases:
            _vi(phrase, "accent", token)

    # --- Ignored phrases (avoid false positives from ambiguous words) ---
    _ignore(
        # Regions / countries / languages: unsupported by upstream instruct.
        "miền bắc", "miền nam", "miền trung", "miền tây", "bắc bộ",
        "trung bộ", "nam bộ", "hà nội", "sài gòn", "sai gon", "tp hcm",
        "hồ chí minh", "đà nẵng", "huế", "cần thơ", "miền", "vùng miền",
        "địa phương", "regional", "region", "northern", "southern", "central",
        "hanoi", "saigon", "vietnam", "vietnamese", "việt nam", "tiếng việt",
        "tiếng anh", "giọng anh", "anh ngữ", "anh văn", "nước anh",
        "ngôn ngữ", "language", "english", "ngân nga",
        # Speed is controlled by the request's ``speed`` field, not instruct.
        "tốc độ", "tốc độ trung bình", "tốc độ nói", "nhịp độ", "nói nhanh",
        "nói chậm", "chậm rãi", "nhanh nhẹn", "speed", "fast", "slow",
        "slowly", "quickly", "pace",
        # Politeness / filler phrases.
        "vui lòng", "làm ơn", "please", "chiều cao",
    )


_init_instruct_maps()


def _compile_scan_re(keys: set[str]) -> re.Pattern[str]:
    ordered = sorted(keys, key=lambda key: (-len(key), key))
    return re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(key) for key in ordered) + r")(?!\w)"
    )


def _build_instruct_scanners() -> None:
    global _ACCENTED_MAP, _FOLDED_MAP, _ACCENTED_RE, _FOLDED_RE
    # Accented text: strict exact spelling (so "có"/"cổ"/"giá cả" never match
    # "cô"/"già cả"); ASCII English tokens and canonical tokens are in this map.
    accented: dict[str, tuple[tuple[str, str, int], ...]] = dict(_PHRASES_RAW)
    ignored_accented = set(_IGNORED_RAW)
    # Diacritic-free text: match on the fully folded form.
    folded: dict[str, tuple[tuple[str, str, int], ...]] = {}
    ignored_folded: set[str] = set()

    for key, attrs in _PHRASES_RAW.items():
        folded_key = _fold(key)
        if not folded_key:
            continue
        folded[folded_key] = _merge_attrs(folded.get(folded_key, ()), attrs)
    for key in _IGNORED_RAW:
        folded_key = _fold(key)
        if folded_key:
            ignored_folded.add(folded_key)

    _ACCENTED_MAP = accented
    _FOLDED_MAP = folded
    _ACCENTED_RE = _compile_scan_re(set(accented) | ignored_accented)
    _FOLDED_RE = _compile_scan_re(set(folded) | ignored_folded)


_ACCENTED_MAP: dict[str, tuple[tuple[str, str, int], ...]] = {}
_FOLDED_MAP: dict[str, tuple[tuple[str, str, int], ...]] = {}
_ACCENTED_RE: re.Pattern[str]
_FOLDED_RE: re.Pattern[str]
_build_instruct_scanners()

_NO_ATTRS_MSG = (
    "Unsupported voice description: no recognized voice-design attributes. "
    "Use Vietnamese keywords (giọng nữ/nam, trẻ, trung niên, lớn tuổi, trầm, "
    "cao, thì thầm, vui vẻ, buồn, bình tĩnh) or English (female, male, "
    "young adult, low pitch, whisper)."
)


def normalize_instruct(instruct: Optional[str]) -> Optional[str]:
    """Translate a voice-design description into canonical OmniVoice tokens.

    Vietnamese (with or without diacritics) and common English descriptors are
    mapped to upstream-valid attributes. Unknown modifiers are dropped and
    logged at debug level. Chinese instructs are passed through unchanged so
    upstream validation/normalisation handles them as before.

    Raises:
        ValueError: when *instruct* contains no recognized attribute at all.
    """
    if instruct is None:
        return None
    raw = instruct.strip()
    if not raw:
        return None
    if _ZH_RE.search(raw):
        return raw

    plain = _norm_plain(raw)
    folded = _fold(raw)
    if not folded:
        raise ValueError(_NO_ATTRS_MSG)
    accentless = plain == folded
    scan_text = folded if accentless else plain
    scan_re = _FOLDED_RE if accentless else _ACCENTED_RE
    attr_map = _FOLDED_MAP if accentless else _ACCENTED_MAP

    best: dict[str, tuple[int, int, str]] = {}
    spans: list[tuple[int, int]] = []
    for match in scan_re.finditer(scan_text):
        spans.append(match.span())
        attrs = attr_map.get(match.group(0))
        if not attrs:
            continue  # ignored phrase
        for category, token, kind in attrs:
            candidate = (kind, match.start(), token)
            current = best.get(category)
            if current is None or candidate[:2] < current[:2]:
                best[category] = candidate

    if not best:
        logger.debug("Rejected unsupported voice instruct: %r", raw)
        raise ValueError(_NO_ATTRS_MSG)

    canonical = ", ".join(
        best[category][2] for category in _CATEGORY_ORDER if category in best
    )

    leftovers: list[str] = []
    last = 0
    for start, end in spans:
        if start > last:
            leftovers.append(scan_text[last:start])
        last = end
    if last < len(scan_text):
        leftovers.append(scan_text[last:])
    leftover_text = " ".join(" ".join(leftovers).split())
    if leftover_text:
        logger.debug(
            "Ignored unsupported voice descriptors %r in instruct %r",
            leftover_text,
            raw,
        )
    return canonical


# ---------------------------------------------------------------------------
# Vietnamese non-verbal tag localisation
# ---------------------------------------------------------------------------

SUPPORTED_NONVERBAL_TAGS = (
    "laughter",
    "sigh",
    "confirmation-en",
    "question-en",
    "question-ah",
    "question-oh",
    "question-ei",
    "question-yi",
    "surprise-ah",
    "surprise-oh",
    "surprise-wa",
    "surprise-yo",
    "dissatisfaction-hnn",
)

_TAG_EXACT: dict[str, str] = {}
_TAG_FOLDED: dict[str, Optional[str]] = {}


def _tag(canonical: str, *aliases: str) -> None:
    for alias in (canonical, *aliases):
        exact = _norm_tag(alias)
        if exact:
            _TAG_EXACT[exact] = canonical
        folded = _fold(alias)
        if not folded:
            continue
        prev = _TAG_FOLDED.get(folded, _MISSING)
        if prev is _MISSING:
            _TAG_FOLDED[folded] = canonical
        elif prev != canonical:
            # Ambiguous without diacritics (e.g. ơ/ồ): require exact spelling.
            _TAG_FOLDED[folded] = None


def _init_tag_maps() -> None:
    _tag(
        "laughter",
        "laugh",
        "cười",
        "cười lớn",
        "cười to",
        "cười nhẹ",
        "cười khẽ",
        "cười khúc khích",
        "cười khì",
        "cười vui",
        "cười sảng khoái",
        "cười sặc",
        "cười tươi",
        "cười mỉm",
        "mỉm cười",
        "khúc khích",
        "haha",
        "hahaha",
        "hehe",
        "hihi",
        "hô hô",
    )
    _tag(
        "sigh",
        "thở dài",
        "thở hắt",
        "thở dài não nề",
        "thở dài thườn thượt",
        "thở phào",
        "thở ra",
    )
    _tag(
        "confirmation-en",
        "confirmation",
        "đồng ý",
        "xác nhận",
        "gật đầu",
        "gật gù",
        "ừ",
        "ừm",
        "vâng",
        "dạ",
    )
    _tag("question-en", "hỏi tiếng anh")
    _tag("question-ah", "question", "hỏi", "thắc mắc", "nghi vấn", "hả", "hử")
    _tag("question-oh", "ơ", "ờ")
    _tag("question-ei", "nhỉ")
    _tag("question-yi")
    _tag(
        "surprise-ah",
        "ngạc nhiên",
        "bất ngờ",
        "kinh ngạc",
        "sửng sốt",
        "bàng hoàng",
        "trời ơi",
        "trời đất ơi",
        "chà",
        "á",
        "à",
    )
    _tag("surprise-oh", "ồ", "ối", "ôi", "ôi chao")
    _tag("surprise-wa", "oa", "oà", "wow", "quao")
    _tag("surprise-yo", "yô")
    _tag(
        "dissatisfaction-hnn",
        "dissatisfaction",
        "khó chịu",
        "thất vọng",
        "chán nản",
        "chán",
        "chậc",
        "chậc chậc",
        "hừ",
        "hừm",
        "phản đối",
        "không đồng ý",
        "bực mình",
        "bực bội",
        "uể oải",
    )


_init_tag_maps()


def localize_nonverbal_tags(text: str) -> str:
    """Rewrite Vietnamese ``[...]`` non-verbal tags to upstream model tags.

    Matching is case- and diacritic-insensitive where unambiguous; tags that
    are already canonical are lowercased, while unrecognized bracketed spans
    (pronunciation hints, unknown tags) are left untouched.
    """
    if not text or "[" not in text:
        return text

    def _replace(match: re.Match) -> str:
        raw = match.group(1)
        canonical = _TAG_EXACT.get(_norm_tag(raw))
        if canonical is None:
            folded = _fold(raw)
            if folded:
                canonical = _TAG_FOLDED.get(folded)
        if canonical is None:
            return match.group(0)
        return f"[{canonical}]"

    return _BRACKET_RE.sub(_replace, text)
