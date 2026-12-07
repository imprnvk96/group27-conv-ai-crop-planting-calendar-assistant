"""Rule-based natural language understanding (intent and slot extraction).

Owner: Member 2.

Phase I is deliberately rule-based (no LLM). Every decision is made by an
explicit, explainable rule defined as a module-level constant:

* **Intents** are detected with keyword/regex patterns, checked in the fixed
  priority order documented in :data:`INTENT_PRIORITY`.
* **Entities** (crop, region) are found by exact word-boundary matching against
  the calendar vocabulary, then the synonym maps, then fuzzy matching with
  :func:`difflib.get_close_matches` for typos.
* **Dates** are parsed by :func:`parse_date_range`, which understands ISO,
  Indian day-first numeric dates, month names, month-only ranges and relative
  phrases such as "next 3 weeks".

The vocabulary is always passed in by the caller (from
``PlantingCalendar.crops()`` / ``.regions()``) and "today" is always an
argument, so results are fully deterministic and testable.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from difflib import SequenceMatcher, get_close_matches
from typing import Literal

YesNo = Literal["yes", "no"]

# --------------------------------------------------------------------------- #
# Tunable constants
# --------------------------------------------------------------------------- #
EXACT_CONFIDENCE: float = 1.0
SYNONYM_CONFIDENCE: float = 0.9
FUZZY_CONFIDENCE: float = 0.7
FUZZY_CUTOFF: float = 0.8
MIN_FUZZY_TOKEN_LEN: int = 4
# Short synonym keys ("corn", "soya", "pune") are only matched exactly; fuzzy
# matching them would turn ordinary words such as "corner" into crops.
MIN_FUZZY_SYNONYM_LEN: int = 5
MAX_RANGE_DAYS: int = 365

# --------------------------------------------------------------------------- #
# Synonyms (only used when the canonical value exists in the caller's vocab)
# --------------------------------------------------------------------------- #
CROP_SYNONYMS: dict[str, str] = {
    "paddy": "rice",
    "corn": "maize",
    "kapas": "cotton",
    "soya": "soybean",
    "soyabean": "soybean",
    "soy bean": "soybean",
    "peanut": "groundnut",
    "peanuts": "groundnut",
    "tomatoes": "tomato",
    "onions": "onion",
}

REGION_SYNONYMS: dict[str, str] = {
    "UP": "Uttar Pradesh",
    "WB": "West Bengal",
    "Bengal": "West Bengal",
    "Kolkata": "West Bengal",
    "Calcutta": "West Bengal",
    "Bombay": "Maharashtra",
    "Mumbai": "Maharashtra",
    "Pune": "Maharashtra",
    "Nagpur": "Maharashtra",
    "Ludhiana": "Punjab",
    "Amritsar": "Punjab",
    "Bangalore": "Karnataka",
    "Bengaluru": "Karnataka",
    "Mysore": "Karnataka",
    "Mysuru": "Karnataka",
    "Lucknow": "Uttar Pradesh",
    "Kanpur": "Uttar Pradesh",
}

# Abbreviations that are also ordinary English words ("up") only count when
# typed in capitals, e.g. "I farm in UP" but not "set up a plan".
CASE_SENSITIVE_SYNONYMS: frozenset[str] = frozenset({"UP", "WB"})

MONTH_NAMES: tuple[str, ...] = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
MONTH_WORDS: frozenset[str] = frozenset({*MONTH_NAMES, *(m[:3] for m in MONTH_NAMES), "sept"})

# Common words that must never be fuzzy-matched to a crop or region
# (e.g. "what" ~ "wheat", "price" ~ "rice").
FUZZY_STOPWORDS: frozenset[str] = frozenset({
    "what", "when", "where", "which", "while", "whom", "whose", "want", "wants",
    "wanted", "plant", "plants", "planted", "planting", "rich", "price", "prices",
    "rise", "ride", "nice", "wheel", "white", "whole", "heat", "with", "from",
    "until", "till", "through", "between", "about", "maybe", "make", "main",
    "mail", "could", "would", "should", "there", "their", "these", "those",
    "this", "that", "then", "than", "them", "they", "have", "here", "help",
    "hello", "please", "thanks", "thank", "today", "tomorrow", "week", "weeks",
    "month", "months", "days", "year", "years", "next", "region", "regions",
    "state", "states", "crop", "crops", "grow", "growing", "sow", "sowing",
    "harvest", "date", "dates", "time", "something", "anything", "nothing",
    "some", "more", "much", "also", "just", "only", "know", "like", "sure",
    "okay", "yeah", "nope", "sorry", "actually", "instead", "change", "update",
    "switch", "explain", "reason", "start", "over", "again", "reset", "west",
    "corner", "come", "good", "great", "farm", "farmer", "field",
})

# Words after "grow"/"plant"/... that are not crop names, so they must not
# trigger an ``unknown_crop`` error ("I want to plant something").
UNKNOWN_CROP_IGNORE: frozenset[str] = FUZZY_STOPWORDS | MONTH_WORDS | frozenset({
    "in", "on", "at", "it", "is", "my", "our", "a", "an", "the", "to", "for",
    "and", "or", "of", "by", "during", "now", "soon", "later", "early", "late",
    "mid", "best", "well", "any", "all", "seeds", "seed", "season", "window",
    "calendar", "stuff", "can", "will", "shall", "may", "might", "must", "are",
    "was", "were", "be", "been", "do", "does", "did", "you", "we", "he", "she",
    "its", "your", "his", "her", "how", "why", "who", "not", "yet", "too",
})

# --------------------------------------------------------------------------- #
# Intent rules (patterns are case-insensitive)
# --------------------------------------------------------------------------- #
_I = re.IGNORECASE

INTENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "reset": re.compile(
        r"\b(?:reset|restart|start\s+(?:over|again)|begin\s+again|new\s+(?:query|request|plan|search)"
        r"|clear\s+(?:all|everything)|forget\s+(?:it|everything))\b",
        _I,
    ),
    "goodbye": re.compile(r"\b(?:bye|goodbye|good\s+bye|see\s+you|quit|exit|that'?s\s+all)\b", _I),
    "list_crops": re.compile(
        r"\b(?:which|what|list|show|available|supported|other)\b(?:\s+\w+){0,3}?\s+crops?\b"
        r"|\bcrops?\s+(?:are\s+|do\s+you\s+)?(?:available|supported|options|list)\b"
        r"|\bwhat\s+(?:can|should)\s+i\s+(?:grow|plant|sow)\b",
        _I,
    ),
    "list_regions": re.compile(
        r"\b(?:which|what|list|show|available|supported|other)\b(?:\s+\w+){0,3}?\s+"
        r"(?:regions?|states?|areas?|locations?)\b"
        r"|\b(?:regions?|states?)\s+(?:are\s+|do\s+you\s+)?(?:available|supported|options|list)\b",
        _I,
    ),
    "ask_harvest": re.compile(
        r"\bwhen\b(?:\s+\w+){0,5}?\s+harvest"
        r"|\bharvest(?:ing)?\s+(?:date|time|period|window|season)s?\b"
        r"|\bhow\s+long\b(?:\s+\w+){0,5}?\s+(?:harvest|grow|mature|take)",
        _I,
    ),
    "ask_explain": re.compile(r"\b(?:why|explain|explanation|reasons?|how\s+come|justify)\b", _I),
    "help": re.compile(
        r"\bhelp\b|\bwhat\s+can\s+you\s+do\b|\bhow\s+(?:does\s+this|do\s+you)\s+work\b"
        r"|\bhow\s+(?:do\s+i|to)\s+use\b",
        _I,
    ),
    "greet": re.compile(
        r"\b(?:hi|hello|hey|hiya|namaste|namaskar|greetings|good\s+(?:morning|afternoon|evening))\b",
        _I,
    ),
}

# "no"-style answers are checked before "yes"-style ones so that
# "not correct" is a denial even though it contains "correct".
DENY_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:no|nope|nah|negative|incorrect|wrong|not\s+(?:really|correct|right|quite))\b", _I
)
AFFIRM_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:yes|yeah|yea|yep|yup|ya|sure|correct|ok|okay|alright|all\s+right|absolutely"
    r"|definitely|confirm(?:ed)?|go\s+ahead|sounds\s+good|that'?s\s+right)\b",
    _I,
)

# Strong cues mark a correction even without a new value ("change the region").
STRONG_CORRECTION_CUES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bactually\b", _I),
    re.compile(r"\bchang(?:e|ed|ing)\b", _I),
    re.compile(r"\binstead\b", _I),
    re.compile(r"\bi\s+meant?\b", _I),
    re.compile(r"\bmake\s+it\b", _I),
    re.compile(r"\bnot\s+\w+(?:\s+\w+)?\s*,?\s+but\b", _I),
    re.compile(r"\bswitch(?:ed)?\s+(?:it\s+)?to\b", _I),
    re.compile(r"\brather\s+than\b", _I),
)
# Weak cues only count as a correction when a new value is also given.
WEAK_CORRECTION_CUES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsorry\b", _I),
    re.compile(r"\bupdat(?:e|ed|ing)\b", _I),
)

# Text directly before an entity that marks it as the OLD value being replaced,
# e.g. "not wheat but maize", "maize instead of wheat".
OLD_VALUE_PREFIX: re.Pattern[str] = re.compile(
    r"\b(?:not|instead\s+of|rather\s+than|no\s+longer|from)\s+(?:(?:in|the|to)\s+)?$", _I
)

# Words that introduce a crop name, used to report unknown crops.
UNKNOWN_CROP_CUE: re.Pattern[str] = re.compile(
    r"\b(?:plant|grow|sow|cultivate|crop)(?:s|ed|ing|n)?\s+"
    r"(?:(?:some|a|an|the|my|more)\s+)?([a-z]+)\b",
    _I,
)

INTENT_CONFIDENCE: dict[str, float] = {
    "empty": 1.0,
    "reset": 0.95,
    "goodbye": 0.95,
    "correction": 0.85,
    "list_crops": 0.9,
    "list_regions": 0.9,
    "ask_harvest": 0.9,
    "ask_explain": 0.85,
    "help": 0.9,
    "affirm": 0.9,
    "deny": 0.9,
    "provide_info": 0.85,
    "greet": 0.9,
    "out_of_scope": 0.3,
}

#: Order in which intent rules are checked; the first rule that fires wins.
INTENT_PRIORITY: tuple[str, ...] = (
    "empty",          # blank input
    "reset",          # "start over"
    "goodbye",        # "bye"
    "correction",     # correction cue + a new value
    "list_crops",     # "which crops ..."
    "list_regions",   # "which regions ..."
    "ask_harvest",    # "when will I harvest"
    "ask_explain",    # "why", "explain"
    "help",           # "help" (only without entities)
    "affirm",         # "yes" (only without entities)
    "deny",           # "no" (only without entities; "no, Punjab" is a correction)
    "provide_info",   # any crop / region / date found
    "greet",          # "hello"
    "out_of_scope",   # nothing matched
)


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass
class EntityMatch:
    """A crop or region found in the user's text.

    Attributes:
        value: Canonical vocabulary value, e.g. ``"Maharashtra"``.
        raw: The text that was actually matched, e.g. ``"maharastra"``.
        confidence: 1.0 exact, 0.9 synonym, about 0.7 fuzzy.
        fuzzy: True if the value came from typo-tolerant matching.
    """

    value: str
    raw: str
    confidence: float
    fuzzy: bool = False


@dataclass
class NLUResult:
    """Everything the NLU extracted from one user message.

    ``entities`` always has the keys ``"crop"`` and ``"region"``
    (:class:`EntityMatch` or ``None``) and ``"start_date"`` and ``"end_date"``
    (:class:`~datetime.date` or ``None``).
    """

    intent: str
    confidence: float
    entities: dict[str, EntityMatch | date | None]
    is_correction: bool = False
    raw_text: str = ""
    errors: list[str] = field(default_factory=list)
    suggestions: dict[str, str] = field(default_factory=dict)
    yes_no: YesNo | None = None

    @property
    def crop(self) -> EntityMatch | None:
        """The crop entity, if any."""
        value = self.entities.get("crop")
        return value if isinstance(value, EntityMatch) else None

    @property
    def region(self) -> EntityMatch | None:
        """The region entity, if any."""
        value = self.entities.get("region")
        return value if isinstance(value, EntityMatch) else None

    @property
    def start_date(self) -> date | None:
        """The parsed start date, if any."""
        value = self.entities.get("start_date")
        return value if isinstance(value, date) else None

    @property
    def end_date(self) -> date | None:
        """The parsed end date, if any."""
        value = self.entities.get("end_date")
        return value if isinstance(value, date) else None


@dataclass(frozen=True)
class _Candidate:
    """An entity occurrence in the text before the final choice is made."""

    kind: str  # "crop" or "region"
    value: str
    raw: str
    start: int
    end: int
    confidence: float
    fuzzy: bool


@dataclass(frozen=True)
class _Term:
    """A searchable vocabulary term (canonical name or synonym)."""

    kind: str
    pattern: re.Pattern[str]
    value: str
    confidence: float
    words: int
    length: int


@dataclass(frozen=True)
class _DateMention:
    """One date expression found in the text.

    ``day`` is ``None`` for month-only mentions ("June"); ``fixed`` holds an
    already-concrete date ("today", "tomorrow").
    """

    pos: int
    month: int = 0
    day: int | None = None
    year: int | None = None
    fixed: date | None = None


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _resolve_today(today: date | None) -> date:
    """Return ``today`` or, if not given, the system date (the only clock access)."""
    return today if today is not None else date.today()


def _empty_entities() -> dict[str, EntityMatch | date | None]:
    """A fresh entities dict with every slot set to ``None``."""
    return {"crop": None, "region": None, "start_date": None, "end_date": None}


def _canonical_lookup(vocab: list[str]) -> dict[str, str]:
    """Map lower-cased vocabulary names to their stored spelling."""
    return {" ".join(v.split()).casefold(): v for v in vocab}


def _mask(work: str, start: int, end: int) -> str:
    """Blank out ``work[start:end]`` so later rules cannot match it again."""
    return work[:start] + " " * (end - start) + work[end:]


# --------------------------------------------------------------------------- #
# Entity extraction
# --------------------------------------------------------------------------- #
def _build_terms(kind: str, vocab: list[str], synonyms: dict[str, str], plural: bool) -> list[_Term]:
    """Compile exact-name and synonym patterns for one entity type.

    Synonyms whose canonical value is not in ``vocab`` are skipped.
    """
    lookup = _canonical_lookup(vocab)
    terms: list[_Term] = []
    suffix = r"(?:e?s)?" if plural else ""
    for name in vocab:
        words = name.split()
        body = r"\s+".join(re.escape(w) for w in words)
        terms.append(_Term(kind, re.compile(rf"\b{body}{suffix}\b", _I), name,
                           EXACT_CONFIDENCE, len(words), len(name)))
    for key, canonical in synonyms.items():
        target = lookup.get(canonical.casefold())
        if target is None:
            continue
        words = key.split()
        body = r"\s+".join(re.escape(w) for w in words)
        flags = 0 if key in CASE_SENSITIVE_SYNONYMS else _I
        terms.append(_Term(kind, re.compile(rf"\b{body}\b", flags), target,
                           SYNONYM_CONFIDENCE, len(words), len(key)))
    return terms


def _exact_candidates(text: str, terms: list[_Term]) -> tuple[list[_Candidate], str]:
    """Find exact/synonym matches, longest (multi-word) terms first.

    Returns the candidates and a copy of ``text`` with matched spans blanked,
    so "West Bengal" is not also matched as the synonym "Bengal".
    """
    work = text
    found: list[_Candidate] = []
    for term in sorted(terms, key=lambda t: (-t.words, -t.length)):
        for m in list(term.pattern.finditer(work)):
            found.append(_Candidate(term.kind, term.value, text[m.start():m.end()],
                                    m.start(), m.end(), term.confidence, False))
            work = _mask(work, m.start(), m.end())
    return found, work


def _fuzzy_pool(vocab: list[str], synonyms: dict[str, str]) -> dict[str, str]:
    """Lower-cased fuzzy targets (vocab names + long synonyms) -> canonical value."""
    lookup = _canonical_lookup(vocab)
    pool = dict(lookup)
    for key, canonical in synonyms.items():
        target = lookup.get(canonical.casefold())
        if target and key not in CASE_SENSITIVE_SYNONYMS and len(key) >= MIN_FUZZY_SYNONYM_LEN:
            pool[key.casefold()] = target
    return pool


def _fuzzy_candidates(work: str, text: str, pools: dict[str, dict[str, str]]) -> list[_Candidate]:
    """Typo-tolerant matching on single tokens and 2-word n-grams.

    A match must reach :data:`FUZZY_CUTOFF`, share its first letter with the
    target, and single tokens must not be common words or month names.
    At most one fuzzy candidate per entity type is returned.
    """
    tokens = list(re.finditer(r"[A-Za-z]+", work))
    spans: list[tuple[str, int, int, bool]] = []
    for tok in tokens:
        word = tok.group().casefold()
        if len(word) >= MIN_FUZZY_TOKEN_LEN and word not in FUZZY_STOPWORDS and word not in MONTH_WORDS:
            spans.append((word, tok.start(), tok.end(), False))
    for first, second in zip(tokens, tokens[1:]):
        if work[first.end():second.start()].isspace():
            spans.append((f"{first.group()} {second.group()}".casefold(),
                          first.start(), second.end(), True))

    hits: list[tuple[float, _Candidate]] = []
    for phrase, start, end, is_bigram in spans:
        for kind, pool in pools.items():
            keys = [k for k in pool if (" " in k) == is_bigram and k[0] == phrase[0]]
            match = get_close_matches(phrase, keys, n=1, cutoff=FUZZY_CUTOFF)
            if match:
                ratio = SequenceMatcher(None, phrase, match[0]).ratio()
                hits.append((ratio, _Candidate(kind, pool[match[0]], text[start:end], start, end,
                                               FUZZY_CONFIDENCE, True)))
    hits.sort(key=lambda h: (-h[0], h[1].start))

    chosen: list[_Candidate] = []
    for _, cand in hits:
        if any(c.kind == cand.kind or (cand.start < c.end and c.start < cand.end) for c in chosen):
            continue
        chosen.append(cand)
    return chosen


def _choose(text: str, candidates: list[_Candidate], prefer_last: bool) -> _Candidate | None:
    """Pick one candidate of a type.

    Values marked as the OLD value ("not X", "instead of X") are dropped when an
    alternative exists. Corrections prefer the last mention ("wheat, sorry
    maize"); otherwise the first mention wins.
    """
    if not candidates:
        return None
    ordered = sorted(candidates, key=lambda c: c.start)
    fresh = [c for c in ordered if not OLD_VALUE_PREFIX.search(text[:c.start])]
    pool = fresh or ordered
    return pool[-1] if prefer_last else pool[0]


def _extract_entities(
    text: str, vocab_crops: list[str], vocab_regions: list[str], prefer_last: bool
) -> dict[str, _Candidate | None]:
    """Find the crop and region in ``text`` (exact -> synonym -> fuzzy)."""
    terms = (_build_terms("crop", vocab_crops, CROP_SYNONYMS, plural=True)
             + _build_terms("region", vocab_regions, REGION_SYNONYMS, plural=False))
    exact, work = _exact_candidates(text, terms)

    pools = {
        kind: pool
        for kind, pool in (("crop", _fuzzy_pool(vocab_crops, CROP_SYNONYMS)),
                           ("region", _fuzzy_pool(vocab_regions, REGION_SYNONYMS)))
        if not any(c.kind == kind for c in exact)
    }
    candidates = exact + (_fuzzy_candidates(work, text, pools) if pools else [])
    return {
        kind: _choose(text, [c for c in candidates if c.kind == kind], prefer_last)
        for kind in ("crop", "region")
    }


def _unknown_crop(text: str, vocab_crops: list[str], vocab_regions: list[str]) -> str | None:
    """Return an unknown crop word following "grow"/"plant"/"sow"/..., if any."""
    known = {v.casefold() for v in [*vocab_crops, *vocab_regions, *CROP_SYNONYMS, *REGION_SYNONYMS]}
    for m in UNKNOWN_CROP_CUE.finditer(text):
        word = m.group(1).casefold()
        if len(word) >= 3 and word not in UNKNOWN_CROP_IGNORE and word not in known:
            return word
    return None


# --------------------------------------------------------------------------- #
# Date parsing
# --------------------------------------------------------------------------- #
_MONTH_RE = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_NUMBER_WORDS: dict[str, int] = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_NUM_RE = r"(\d{1,3}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"

ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
NUMERIC_DMY_RE = re.compile(r"\b(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})\b")
NUMERIC_DM_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})\b(?!/)")
DAY_SPAN_RE = re.compile(  # "10 to 20 June"
    rf"\b(\d{{1,2}})\s*(?:-|to|till|until|through|and)\s*(\d{{1,2}})\s*(?:of\s+)?({_MONTH_RE})\b"
    rf"(?:\s+(\d{{4}})\b)?"
)
DAY_MONTH_RE = re.compile(rf"\b(\d{{1,2}})\s*(?:of\s+)?({_MONTH_RE})\b(?:\s+(\d{{4}})\b)?")
MONTH_DAY_RE = re.compile(rf"\b({_MONTH_RE})\s+(\d{{1,2}})\b(?:\s+(\d{{4}})\b)?")
MONTH_ONLY_RE = re.compile(rf"\b({_MONTH_RE})\b(?:\s+(\d{{4}})\b)?")
RELATIVE_DAY_RE = re.compile(r"\b(today|tomorrow)\b")

FOR_PERIOD_RE = re.compile(
    rf"\b(today|tomorrow|now)\s+(?:for|over)\s+(?:the\s+next\s+)?{_NUM_RE}\s+(day|week|month)s?\b"
)
NEXT_PERIOD_RE = re.compile(rf"\b(?:next|coming)\s+(?:{_NUM_RE}\s+)?(day|week|month)s?\b")
THIS_MONTH_RE = re.compile(r"\b(?:this|current|rest\s+of\s+(?:the|this)?)\s*month\b")

# "may" is also a verb, so a bare "May" needs a date-like word before it.
_MAY_CONTEXT_RE = re.compile(
    r"(?:\b(?:in|during|from|to|till|until|through|between|and|by|of|early|mid|late|before|after)|-)\s*$"
)
_END_ONLY_RE = re.compile(r"\b(?:till|until|by|before|up\s+to)\s*$")


def _month_number(name: str) -> int:
    """Month number for a month name or abbreviation ("sept" -> 9)."""
    return next(i for i, m in enumerate(MONTH_NAMES, start=1) if m.startswith(name[:3]))


def _year(value: str | None) -> int | None:
    """Parse a 2- or 4-digit year (``"27"`` -> 2027)."""
    if value is None:
        return None
    number = int(value)
    return number + 2000 if number < 100 else number


def _normalise_date_text(text: str) -> str:
    """Lower-case, unify dashes, drop ordinal suffixes ("1st" -> "1") and commas."""
    out = text.casefold().replace("\u2013", "-").replace("\u2014", "-")
    out = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", out)
    return out.replace(",", " ")


def _last_day(year: int, month: int) -> int:
    """Number of days in ``month`` of ``year``."""
    return calendar.monthrange(year, month)[1]


def _add_months(day: date, months: int) -> date:
    """Add calendar months, clamping the day (31 Jan + 1 month -> 28/29 Feb)."""
    year, month0 = divmod(day.month - 1 + months, 12)
    year += day.year
    return date(year, month0 + 1, min(day.day, _last_day(year, month0 + 1)))


def _period_end(start: date, count: int, unit: str) -> date:
    """Last day (inclusive) of a period of ``count`` units starting on ``start``."""
    if unit == "month":
        return _add_months(start, count) - timedelta(days=1)
    days = count * (7 if unit == "week" else 1)
    return start + timedelta(days=days - 1)


def _count(value: str | None) -> int:
    """Turn a digit string or number word into a positive int (default 1)."""
    if value is None:
        return 1
    return max(int(value) if value.isdigit() else _NUMBER_WORDS[value], 1)


def _parse_relative(text: str, today: date) -> tuple[date, date] | None:
    """Parse "from today for 4 weeks", "next 10 days", "next month", "this month"."""
    m = FOR_PERIOD_RE.search(text)
    if m:
        start = today + timedelta(days=1) if m.group(1) == "tomorrow" else today
        return start, _period_end(start, _count(m.group(2)), m.group(3))
    m = NEXT_PERIOD_RE.search(text)
    if m:
        number, unit = m.group(1), m.group(2)
        if unit == "month" and number is None:  # "next month" = the whole calendar month
            first = _add_months(today.replace(day=1), 1)
            return first, first.replace(day=_last_day(first.year, first.month))
        return today, _period_end(today, _count(number), unit)
    if THIS_MONTH_RE.search(text):
        return today, today.replace(day=_last_day(today.year, today.month))
    return None


def _find_date_mentions(text: str, today: date) -> list[_DateMention]:
    """Collect date expressions in reading order without overlaps.

    Every pattern is applied; where matches overlap, the earliest and then the
    longest match wins (so "15 June" beats the bare month "June").
    """
    raw: list[tuple[int, int, list[_DateMention]]] = []

    def add(m: re.Match[str], *mentions: _DateMention) -> None:
        raw.append((m.start(), m.end(), list(mentions)))

    for m in ISO_DATE_RE.finditer(text):
        add(m, _DateMention(m.start(), int(m.group(2)), int(m.group(3)), int(m.group(1))))
    for m in NUMERIC_DMY_RE.finditer(text):
        add(m, _DateMention(m.start(), int(m.group(3)), int(m.group(1)), _year(m.group(4))))
    for m in NUMERIC_DM_RE.finditer(text):
        add(m, _DateMention(m.start(), int(m.group(2)), int(m.group(1))))
    for m in DAY_SPAN_RE.finditer(text):
        month, year = _month_number(m.group(3)), _year(m.group(4))
        add(m, _DateMention(m.start(), month, int(m.group(1)), year),
            _DateMention(m.start(2), month, int(m.group(2)), year))
    for m in DAY_MONTH_RE.finditer(text):
        add(m, _DateMention(m.start(), _month_number(m.group(2)), int(m.group(1)), _year(m.group(3))))
    for m in MONTH_DAY_RE.finditer(text):
        add(m, _DateMention(m.start(), _month_number(m.group(1)), int(m.group(2)), _year(m.group(3))))
    for m in MONTH_ONLY_RE.finditer(text):
        if m.group(1) == "may" and m.group(2) is None and not _MAY_CONTEXT_RE.search(text[:m.start()]):
            continue
        add(m, _DateMention(m.start(), _month_number(m.group(1)), None, _year(m.group(2))))
    for m in RELATIVE_DAY_RE.finditer(text):
        fixed = today + timedelta(days=1) if m.group(1) == "tomorrow" else today
        add(m, _DateMention(m.start(), fixed=fixed))

    raw.sort(key=lambda r: (r[0], -(r[1] - r[0])))
    mentions: list[_DateMention] = []
    last_end = -1
    for start, end, items in raw:
        if start >= last_end:
            mentions.extend(items)
            last_end = end
    return mentions


def _infer_year(mention: _DateMention, today: date) -> int:
    """Year of the next occurrence on/after ``today`` for a date without a year.

    A month-only mention stays in the current year while any of the month is left.
    """
    year = today.year
    if mention.day is None:
        if date(year, mention.month, _last_day(year, mention.month)) < today:
            year += 1
    elif (mention.month, mention.day) < (today.month, today.day):
        year += 1
    return year


def _build_date(year: int, month: int, day: int | None, end_of_month: bool) -> date:
    """Create a date; month-only mentions become the 1st or last day of the month.

    Raises:
        ValueError: for impossible dates such as 31 June.
    """
    if day is None:
        day = _last_day(year, month) if end_of_month else 1
    return date(year, month, day)


def _resolve_mentions(
    first: _DateMention, second: _DateMention | None, today: date
) -> tuple[date, date | None, bool]:
    """Turn one or two mentions into concrete dates with year inference.

    Returns ``(start, end, both_years_explicit)``.

    Raises:
        ValueError: if a mentioned date does not exist.
    """
    if first.fixed is not None:
        start = first.fixed
    else:
        if first.year is not None:
            year = first.year
        elif second is not None and second.year is not None:
            # Only the end has a year ("10 Dec to 5 Jan 2028"): anchor on it.
            year = second.year
            if (first.month, first.day or 1) > (second.month, second.day or 31):
                year -= 1
        else:
            year = _infer_year(first, today)
        start = _build_date(year, first.month, first.day, end_of_month=False)

    if second is None:
        if first.fixed is None and first.day is None:  # "in June" -> whole month
            return start, _build_date(start.year, first.month, None, end_of_month=True), False
        return start, None, False

    if second.fixed is not None:
        end = second.fixed
    elif second.year is not None:
        end = _build_date(second.year, second.month, second.day, end_of_month=True)
    else:
        end = _build_date(start.year, second.month, second.day, end_of_month=True)
        if end < start:  # Dec -> Jan rolls into the following year
            end = _build_date(start.year + 1, second.month, second.day, end_of_month=True)

    explicit = (first.fixed is not None or first.year is not None) and (
        second.fixed is not None or second.year is not None
    )
    return start, end, explicit


def _validate_range(start: date | None, end: date | None, today: date, explicit: bool) -> list[str]:
    """Return validation error codes for a parsed range."""
    errors: list[str] = []
    if start is not None and end is not None:
        if end < start and explicit:
            errors.append("end_before_start")
        if (end - start).days > MAX_RANGE_DAYS:
            errors.append("range_too_long")
    reference = end if end is not None else start
    if reference is not None and reference < today:
        errors.append("date_in_past")
    return errors


def parse_date_range(
    text: str, today: date | None = None
) -> tuple[date | None, date | None, list[str]]:
    """Extract an availability date range from free text.

    Supported forms include ISO ("2027-06-10 to 2027-07-15"), day-first numeric
    ("10/06/2027 - 15/07/2027"), named months ("15 June to 30 July",
    "June 15 - July 30", "between 5 Jun and 10 Jul"), month-only ("in June",
    "June to July"), single dates ("from 10 June", "till 20 July") and relative
    phrases ("next 3 weeks", "next month", "this month",
    "from tomorrow for 4 weeks").

    Years are inferred as the next occurrence on/after ``today``; an end date
    that falls before the start rolls into the following year (Dec -> Jan).

    Args:
        text: User message.
        today: Reference date (defaults to the system date).

    Returns:
        ``(start, end, errors)``. Error codes: ``invalid_date``,
        ``end_before_start`` (only when both years are explicit),
        ``range_too_long`` (> 365 days) and ``date_in_past``.
    """
    today = _resolve_today(today)
    norm = _normalise_date_text(text)

    relative = _parse_relative(norm, today)
    if relative is not None:
        start, end = relative
        return start, end, _validate_range(start, end, today, explicit=True)

    mentions = _find_date_mentions(norm, today)
    if not mentions:
        return None, None, []

    first = mentions[0]
    second = mentions[1] if len(mentions) > 1 else None
    try:
        if second is None and first.day is not None and _END_ONLY_RE.search(norm[:first.pos]):
            year = first.year if first.year is not None else _infer_year(first, today)
            end = first.fixed or _build_date(year, first.month, first.day, end_of_month=True)
            return None, end, _validate_range(None, end, today, explicit=False)
        start, end, explicit = _resolve_mentions(first, second, today)
    except ValueError:
        return None, None, ["invalid_date"]
    return start, end, _validate_range(start, end, today, explicit)


# --------------------------------------------------------------------------- #
# Intent classification
# --------------------------------------------------------------------------- #
def _detect_yes_no(text: str) -> YesNo | None:
    """Return ``"no"``/``"yes"`` if the text contains a denial/affirmation."""
    if DENY_PATTERN.search(text):
        return "no"
    if AFFIRM_PATTERN.search(text):
        return "yes"
    return None


def _correction_cue(text: str) -> tuple[bool, bool]:
    """Return ``(any_cue, strong_cue)`` for correction phrases."""
    strong = any(p.search(text) for p in STRONG_CORRECTION_CUES)
    weak = any(p.search(text) for p in WEAK_CORRECTION_CUES)
    return strong or weak, strong


def _classify(
    text: str, has_info: bool, has_entity: bool, yes_no: YesNo | None, cue: bool, strong_cue: bool
) -> str:
    """Apply the intent rules in :data:`INTENT_PRIORITY` order; first match wins."""

    def matches(name: str) -> bool:
        return bool(INTENT_PATTERNS[name].search(text))

    rules: list[tuple[str, bool]] = [
        ("reset", matches("reset")),
        ("goodbye", matches("goodbye")),
        ("correction", cue and has_info),
        ("list_crops", matches("list_crops")),
        ("list_regions", matches("list_regions")),
        ("ask_harvest", matches("ask_harvest")),
        ("ask_explain", matches("ask_explain")),
        ("help", matches("help") and not has_entity),
        ("correction", yes_no == "no" and has_info),
        ("affirm", yes_no == "yes" and not has_info),
        ("deny", yes_no == "no" and not has_info),
        ("correction", strong_cue),
        ("provide_info", has_info),
        ("greet", matches("greet")),
    ]
    return next((intent for intent, fired in rules if fired), "out_of_scope")


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def parse(
    text: str,
    vocab_crops: list[str],
    vocab_regions: list[str],
    today: date | None = None,
) -> NLUResult:
    """Understand one user message.

    Args:
        text: Raw user message.
        vocab_crops: Known crops, e.g. ``PlantingCalendar.crops()``.
        vocab_regions: Known regions, e.g. ``PlantingCalendar.regions()``.
        today: Reference date for date parsing (defaults to the system date).

    Returns:
        An :class:`NLUResult` with the intent, entities, correction flag,
        error codes, fuzzy "did you mean" suggestions and yes/no answer.
    """
    raw_text = text or ""
    if not raw_text.strip():
        return NLUResult("empty", INTENT_CONFIDENCE["empty"], _empty_entities(), raw_text=raw_text)

    today = _resolve_today(today)
    cue, strong_cue = _correction_cue(raw_text)
    yes_no = _detect_yes_no(raw_text)

    found = _extract_entities(raw_text, vocab_crops, vocab_regions, prefer_last=cue)
    start, end, errors = parse_date_range(raw_text, today)

    entities = _empty_entities()
    suggestions: dict[str, str] = {}
    for kind, cand in found.items():
        if cand is not None:
            entities[kind] = EntityMatch(cand.value, cand.raw, cand.confidence, cand.fuzzy)
            if cand.fuzzy:
                suggestions[kind] = cand.value
    entities["start_date"], entities["end_date"] = start, end

    if found["crop"] is None:
        unknown = _unknown_crop(raw_text, vocab_crops, vocab_regions)
        if unknown:
            errors.append(f"unknown_crop:{unknown}")

    has_entity = any(c is not None for c in found.values())
    has_info = has_entity or start is not None or end is not None or bool(errors)
    intent = _classify(raw_text, has_info, has_entity, yes_no, cue, strong_cue)

    confidence = INTENT_CONFIDENCE[intent]
    if intent in ("provide_info", "correction") and suggestions:
        confidence = FUZZY_CONFIDENCE

    return NLUResult(
        intent=intent,
        confidence=confidence,
        entities=entities,
        is_correction=intent == "correction",
        raw_text=raw_text,
        errors=errors,
        suggestions=suggestions,
        yes_no=yes_no,
    )


def to_dict(result: NLUResult) -> dict[str, object]:
    """JSON-serialisable view of an :class:`NLUResult` (dates as ISO strings)."""
    entities: dict[str, object] = {}
    for key, value in result.entities.items():
        if isinstance(value, EntityMatch):
            entities[key] = asdict(value)
        elif isinstance(value, date):
            entities[key] = value.isoformat()
        else:
            entities[key] = None
    return {
        "intent": result.intent,
        "confidence": result.confidence,
        "entities": entities,
        "is_correction": result.is_correction,
        "raw_text": result.raw_text,
        "errors": list(result.errors),
        "suggestions": dict(result.suggestions),
        "yes_no": result.yes_no,
    }
