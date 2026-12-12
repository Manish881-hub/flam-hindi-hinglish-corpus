"""Text normalization shared by the pipeline and the contamination check.

- NFC (not NFKC: NFKC rewrites Devanagari digits to ASCII and can change
  composed forms, which we do not want in the stored corpus text).
- Remove only TRULY invisible characters: ZWSP, BOM, soft hyphen, word
  joiner, LRM/RLM, and other Cf format marks.
- KEEP ZWJ (U+200D) and ZWNJ (U+200C): in Devanagari they control
  half-forms and conjuncts (e.g. क्\u200dष vs क्ष), so stripping them
  corrupts valid text.
- KEEP nukta (U+093C): क़/ख़/ज़/ड़/ढ़/फ़ are distinct letters, not
  क+accent. Removing it changes words.
- KEEP danda (U+0964/U+0965): Devanagari sentence punctuation.
- For cross-script matching we transliterate Devanagari to a rough Roman
  scheme so a Devanagari eval item can be caught in training in Latin script.
"""
import re
import unicodedata

# ZWSP, LRM/RLM, word-joiner/invisible operators, BOM, soft hyphen, mongolian
# vowel separator. Deliberately NOT ZWNJ/ZWJ (U+200C/U+200D) and NOT nukta.
_INVISIBLES = re.compile(
    "[\u200b\u200e\u200f\u2060-\u2064\ufeff\u00ad\u180e]"
)

# Devanagari digits -> ASCII, used ONLY for PII matching (never for output).
_DEVA_DIGITS = str.maketrans("\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f",
                             "0123456789")

# Devanagari to rough romanization (cross-script matching only, not output).
_VOW = {"\u0905":"a","\u0906":"a","\u0907":"i","\u0908":"i","\u0909":"u",
        "\u090a":"u","\u090f":"e","\u0910":"ai","\u0913":"o","\u0914":"au",
        "\u090b":"ri"}
_CONS = {"\u0915":"k","\u0916":"kh","\u0917":"g","\u0918":"gh","\u0919":"ng",
         "\u091a":"c","\u091b":"ch","\u091c":"j","\u091d":"jh","\u091e":"ny",
         "\u091f":"t","\u0920":"th","\u0921":"d","\u0922":"dh","\u0923":"n",
         "\u0924":"t","\u0925":"th","\u0926":"d","\u0927":"dh","\u0928":"n",
         "\u092a":"p","\u092b":"ph","\u092c":"b","\u092d":"bh","\u092e":"m",
         "\u092f":"y","\u0930":"r","\u0932":"l","\u0933":"l","\u0935":"v",
         "\u0936":"sh","\u0937":"sh","\u0938":"s","\u0939":"h","\u0958":"k",
         "\u0959":"kh","\u095a":"g","\u095b":"z","\u095c":"d","\u095d":"dh",
         "\u095e":"f","\u095f":"y"}
_MAR = {"\u093e":"a","\u093f":"i","\u0940":"i","\u0941":"u","\u0942":"u",
        "\u0945":"e","\u0946":"e","\u0947":"e","\u0948":"ai","\u094b":"o",
        "\u094c":"o","\u094d":""}

_WS = re.compile(r"\s+")


def basic(s: str) -> str:
    """NFC + truly-invisible removal + whitespace collapse. Used everywhere."""
    s = unicodedata.normalize("NFC", _INVISIBLES.sub("", s))
    return _WS.sub(" ", s).strip()


def digits_ascii(s: str) -> str:
    """Map Devanagari digits to ASCII for PII pattern matching only.
    Length-preserving, so match offsets stay valid against the original."""
    return s.translate(_DEVA_DIGITS)


def romanize(s: str) -> str:
    """Devanagari -> crude consonant-skeleton Roman, for cross-script
    near-dup matching only. Latin text passes through lowercased."""
    s = basic(s).lower()
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        if "\u0900" <= ch <= "\u097f":
            if ch in _VOW:
                out.append(_VOW[ch])
            elif ch in _CONS:
                out.append(_CONS[ch])
            elif ch in _MAR:
                out.append(_MAR[ch])
            elif ch == "\u0902":
                out.append("n")
            elif ch == "\u0903":
                out.append("h")
            # else: skip (nukta, vedic accents, digits, danda)
        else:
            out.append(ch)
        i += 1
    return "".join(out)
