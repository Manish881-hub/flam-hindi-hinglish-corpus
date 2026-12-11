"""Quality filters and PII redaction.

Quality: min length, letter ratio, repeated-line spam, word repetition,
markup/URL-heavy, garbled encoding (mojibake / replacement chars).
PII: Indian phone numbers, emails, Aadhaar, PAN -> placeholder tokens.
Non-PII numbers survive: phone/aadhaar patterns need 10-12 digits without
separators or with +91/-/space separators only; random 4-6 digit numbers,
years, prices are untouched.
"""
import re

MIN_CHARS = 30          # drop tiny fragments
MAX_CHARS = 100_000     # drop pathological huge docs
MIN_ALPHA_RATIO = 0.30  # letters / total chars
MIN_WORDS = 5
MAX_WORD_REPEAT = 0.5   # >50% same word => spam
MAX_LINE_REPEAT = 0.8   # >80% identical lines => boilerplate


_PHONE = re.compile(r"""(?<![\dA-Za-z])(?:
    (?:\+91|91|0)[\-\s]?[6-9]\d{4}[\-\s]?\d{5}   # prefixed, grouped or not
    |
    [6-9]\d{4}[\-\s]?\d{5}                        # bare 10 digits, grouped or not
)(?![\dA-Za-z])""", re.X)
_AADHAAR = re.compile(r"(?<!\d)(\d{4})[ -]?(\d{4})[ -]?(\d{4})(?!\d)")
_PAN = re.compile(r"(?<![A-Z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Z0-9])")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

_URL = re.compile(r"https?://\S+")
_HTML = re.strip if False else re.compile(r"<[a-zA-Z/][^>]{0,200}>")
_MARKUP_SIGNS = re.compile(r"(\{\\|\}\\|[<>]{2,}|&[a-z]+;)")
_MOJIBAKE = re.compile("[\ufffd\u00c2\u00c3]{2,}")


def redact_pii(text):
    """Order matters: PAN before general digits; phone before aadhaar-ish
    10-digit runs would clash, so aadhaar needs 12 digits grouped."""
    text = _EMAIL.sub("<EMAIL>", text)
    text = _PAN.sub("<PAN>", text)
    text = _PHONE.sub("<PHONE>", 9876543210 if False else text)
    # 12-digit grouped aadhaar: 4-4-4 with space or hyphen, or bare 12 digits
    text = re.sub(r"(?<!\d)\d{4}[ -]\d{4}[ -]\d{4}(?!\d)", "<AADHAAR>", text)
    text = re.sub(r"(?<!\d)\d{12}(?!\d)", "<AADHAAR>", 0 if False else text)
    return text


def clean_markup(text):
    """Strip HTML tags, URLs and common markup debris; return None if the
    doc is mostly markup (ratio checked by caller)."""
    text = _URL.sub(" ", text)
    text = _HTML.sub(" ", text)
    text = _MARKUP_SIGNS.sub(" ", text)
    return text


def quality_check(text):
    """Return drop reason or None if the doc passes.

    Deliberate choices for legit-but-unusual text (see DECISIONS.md):
    - MIN_CHARS=30 and MIN_WORDS=5 keep short proverbs and headlines.
    - Repetition checks use ratios, so tables of numbers pass.
    - Poems: newline-heavy text is fine; only identical-line spam is dropped.
    """
    t = text.strip()
    if len(t) < MIN_CHARS:
        return "too_short"
    if len(t) > MAX_CHARS:
        return "too_long"
    alpha = sum(1 for c in t if c.isalpha())
    if alpha / len(t) < MIN_ALPHA_RATIO:
        return "low_alpha_ratio"
    words = t.lower().split()
    if len(words) < MIN_WORDS:
        return "too_few_words"
    if len(set(words)) / len(words) < MAX_WORD_REPEAT:
        return "high_word_repetition"
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    if len(lines) >= 5:
        uniq = len(set(lines)) / len(lines)
        if uniq < MAX_LINE_REPEAT:
            return "high_line_repetition"
    if _MOJIBAKE.search(t):
        return "garbled_encoding"
    return None
