"""Quality filters and PII redaction.

Quality: min length, letter ratio, repeated-line spam, word repetition,
markup/URL-heavy, garbled encoding (mojibake / replacement chars).
PII: Indian phone numbers, emails, Aadhaar, PAN -> placeholder tokens.
Non-PII numbers survive: phone/aadhaar patterns need 10-12 digits without
separators or with +91/-/space separators only; random 4-6 digit numbers,
years, prices are untouched.
"""
import re

PUNCT = ".,!?;:\"'()[]{}<>\u0964\u0965-"

# Hindi + English function words that legitimately repeat in prose.
_STOPWORDS = {
    "hai","hain","hoon","thi","tha","the","ka","ki","ke","ko","me","mein",
    "se","par","aur","ya","jo","ki","bhi","nahi","nahin","na","to","hi",
    "ek","koi","kuch","kar","hone","hua","hote","huyi","liye","wala","wale",
    "the","of","and","in","on","for","with","to","a","an","is","are","was",
    "were","that","it","this","as","by","at","from","or","be","have","has",
    "had","not","but","they","he","she","we","you","i",
}

MIN_CHARS = 20          # was 30; Jev audit FP-rate 1.00 on too_short: short
                        # Hinglish commands ("Prague me kitni thand hai") are
                        # exactly the user-style text this corpus wants
MAX_CHARS = 100_000     # drop pathological huge docs
MIN_ALPHA_RATIO = 0.30  # letters / total chars
MIN_WORDS = 4           # was 5; Jev audit: 4-word utterances
                        # ("pleaseFriday ka weather bataye") judged keep-able

# Scope call (see DECISIONS.md): the deliverable is a Hindi + Hinglish
# corpus. English is labelled by langid but not emitted, because the Jev
# benchmark scored the 'en' bucket at 60% language agreement and mean
# naturalness 0.515 - it is a mislabel/low-quality sink, not useful data.
KEEP_EN = False
MAX_CONTENT_REPEAT = 0.25  # <25% unique content words => spam
MAX_LINE_REPEAT = 0.8   # >80% identical lines => boilerplate


_PHONE = re.compile(r"""(?<![\dA-Za-z])(?:
    (?:\+?91|0)[\s.\-]?[6-9]\d{4}[\s.\-]?\d{5}   # +91 / 91 / 0 prefix
    |
    [6-9]\d{4}[\s.\-]?\d{5}                        # bare 10 digits
)(?![\dA-Za-z])""", re.X)

# PAN: 5 letters, 4 digits, 1 letter. Strict shape so 10-char alphanumeric
# codes that are not PANs survive. 4th char is an entity type, 5th is a
# name initial - we require the documented entity letters to cut false hits.
_PAN = re.compile(
    r"(?<![A-Z0-9])[A-Z]{3}[ABCFGHLJPTK][A-Z][0-9]{4}[A-Z](?![A-Z0-9])")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# ---- Aadhaar: 12 digits + Verhoeff checksum -----------------------------
# Validating the checksum is what stops us clobbering 12-digit order /
# tracking / invoice numbers, which are far more common than Aadhaar in
# scraped text. ~90% of random 12-digit numbers fail Verhoeff.
_VERHOEFF_D = [
    [0,1,2,3,4,5,6,7,8,9],[1,2,3,4,0,6,7,8,9,5],[2,3,4,0,1,7,8,9,5,6],
    [3,4,0,1,2,8,9,5,6,7],[4,0,1,2,3,9,5,6,7,8],[5,9,8,7,6,0,4,3,2,1],
    [6,5,9,8,7,1,0,4,3,2],[7,6,5,9,8,2,1,0,4,3],[8,7,6,5,9,3,2,1,0,4],
    [9,8,7,6,5,4,3,2,1,0]]
_VERHOEFF_P = [
    [0,1,2,3,4,5,6,7,8,9],[1,5,7,6,2,8,3,0,9,4],[5,8,0,3,7,9,6,1,4,2],
    [8,9,1,6,0,4,3,5,2,7],[9,4,5,3,1,2,6,8,7,0],[4,2,8,6,5,7,3,9,0,1],
    [2,7,9,3,8,0,6,4,1,5],[7,0,4,6,9,1,3,2,5,8]]


def verhoeff_ok(num: str) -> bool:
    """True if the digit string passes the Verhoeff checksum."""
    c = 0
    for i, ch in enumerate(reversed(num)):
        if not ch.isdigit():
            return False
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def _aadhaar_ok(digits: str) -> bool:
    # Aadhaar never starts with 0 or 1, and carries a Verhoeff check digit.
    return len(digits) == 12 and digits[0] in "23456789" and verhoeff_ok(digits)


_AADHAAR_CAND = re.compile(r"(?<!\d)(\d{4})[ -]?(\d{4})[ -]?(\d{4})(?!\d)")

_URL = re.compile(r"https?://\S+")
_HTML = re.strip if False else re.compile(r"<[a-zA-Z/][^>]{0,200}>")
_MARKUP_SIGNS = re.compile(r"(\{\\|\}\\|[<>]{2,}|&[a-z]+;)")
_MOJIBAKE = re.compile("[\ufffd\u00c2\u00c3]{3,}")
# was {2,}; Jev audit FP-rate 0.75: two stray Latin-1 bytes in an otherwise
# clean Hindi news doc should not kill the whole document


def redact_pii(text):
    """Replace Indian PII with <PHONE>/<EMAIL>/<AADHAAR>/<PAN>.

    Matching runs on a digit-normalized copy (Devanagari digits -> ASCII) so
    \u096f\u096e\u096d... phone numbers are caught too. That mapping is
    length-preserving, so spans found in the copy apply to the original and
    non-PII Devanagari digits are left untouched in the output.

    Order: email, then PAN (letters+digits), then Aadhaar (12 digits,
    Verhoeff-validated), then phone (10 digits). Aadhaar before phone so a
    grouped 12-digit number is not half-eaten as a 10-digit phone.
    """
    from normalize import digits_ascii
    probe = digits_ascii(text)
    spans = []  # (start, end, tag)

    for m in _EMAIL.finditer(probe):
        spans.append((m.start(), m.end(), "<EMAIL>"))
    for m in _PAN.finditer(probe):
        spans.append((m.start(), m.end(), "<PAN>"))
    for m in _AADHAAR_CAND.finditer(probe):
        digits = "".join(m.groups())
        if _aadhaar_ok(digits):
            spans.append((m.start(), m.end(), "<AADHAAR>"))
    for m in _PHONE.finditer(probe):
        spans.append((m.start(), m.end(), "<PHONE>"))

    if not spans:
        return text
    # drop spans that overlap an earlier (higher-priority) span
    spans.sort(key=lambda s: (s[0], -s[1]))
    kept = []
    for s in spans:
        if kept and s[0] < kept[-1][1]:
            continue
        kept.append(s)
    out, pos = [], 0
    for start, end, tag in kept:
        out.append(text[pos:start])
        out.append(tag)
        pos = end
    out.append(text[pos:])
    return "".join(out)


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
    # Repetition over CONTENT words only: Hindi/English function words
    # (hai, ke, ki, the, of...) repeat heavily in legitimate prose, so raw
    # uniq-ratio false-positives on news articles (found in audit).
    content = [w for w in words if w.strip(PUNCT) and w not in _STOPWORDS]
    if len(content) >= 10 and len(set(content)) / len(content) < MAX_CONTENT_REPEAT:
        return "high_word_repetition"
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    if len(lines) >= 5:
        uniq = len(set(lines)) / len(lines)
        if uniq < MAX_LINE_REPEAT:
            return "high_line_repetition"
    if _MOJIBAKE.search(t):
        return "garbled_encoding"
    return None
