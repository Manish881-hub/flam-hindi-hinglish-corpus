"""Text normalization shared by the pipeline and the contamination check.

- NFC, strip invisibles (ZWJ/ZWNJ, BOM, soft hyphen...), collapse whitespace.
- For cross-script matching we transliterate Devanagari to a rough Roman
  scheme so a Devanagari eval item can be caught in training in Latin script.
"""
import re
import unicodedata

_INVISIBLES = re.compile(
    "[\u200b-\u200f\u2060-\u2064\ufeff\u00ad\u180e\u093c\u0964]"
)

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
    """NFC + invisible removal + whitespace collapse. Used everywhere."""
    s = unicodedata.normalize("NFC", _INVISIBLES.sub("", s))
    return _WS.sub(" ", s).strip()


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
