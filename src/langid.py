"""Language labelling: exactly one of hi, hi-Latn, en, other.

Script-based first (reliable), token evidence second.
"""
import re
import unicodedata

_DEVA = re.compile(r"[\u0900-\u097F]")
_LATIN = re.compile(r"[A-Za-z]")
_DEVG_DIGIT = re.compile(r"[०-९]")
_ARABIC_DIGIT = re.compile(r"[0-9]")

# Common Hinglish/Hindi function words in Latin script.
# Deliberately EXCLUDED because they are also ordinary English words and
# caused false 'en -> hi-Latn' flips: me, to, is, na, hi, par, the.
# Their Hinglish forms are covered by _HI_STRONG postpositions instead.
_HI_LATIN_WORDS = {
    "hai","hain","hain","nahi","nahin","kya","kyun","kyo","aur","hoga","thi",
    "tha","hu","hoon","hun","mein","mera","meri","tera",
    "tera","koi","kuch","kar","karke","karna","karne","kiya","ki","ka","ke",
    "liye","wala","wali","wale","bhi","tou","nhi","hn","haan","ha",
    "acha","achha","matlab","jaldi","abhi","kal","yaar","bhagwan","dost",
    "didi","bhai","bhaiya","behen","ammi","abbu","kaise","kaisa","kaisi",
    "kitna","kitni","kahan","kab","koi","kuch","jyada","zyada","kam",
    "karo","karna","karne","karke","batao","bata","bhejo","bhej","pucho",
    "dekho","dekha","dekh","jao","aao","aana","lena","dena","pe",
    "se","ko","woh","wo","ye","yeh","bahut","sab","log","apna","apni",
    "bas","chalo","chalega","nah","haanji","namaste","namaskar","dhanyavad",
    # added after Jev audit FP: "sabhi alarms dikhao", "soona soona laage.."
    # dropped as lang_other; standard forms the lists missed
    "dikhao","dikhaao","dikho","dikh","sabhi","soona","sunna","laage","laag",
    "dhundo","dhund","sunao","bolao","likho","padho","sikho","khaido",
}
# Unambiguous Hinglish markers: one hit is enough (a real English sentence
# essentially never contains them). Calibrated via Jev audit, see DECISIONS.md.
# The postposition/verb set is the ROOT fix for code-mixed Hinglish being
# labeled 'en': in "David ko puche how the roads are in Minneapolis" English
# content words outnumber Hindi ones, but standalone 'ko' is Hindi grammar
# that English never produces. Excluded on purpose: 'me', 'hi', 'na', 'par',
# 'to', 'is' (all valid English words).
_HI_STRONG = {
    "karo","kare","banaye","bajao","dwara","mujhe","apne","rahe","rahi",
    "rahega","rahegi","hogi","hoga","waalo","walo","kholo","batao","bhejo",
    "pucho","namaste","bhai","yaar","acha","achha","nahi","nahin","matlab",
    "zyada","jaldi","abhi","chalo","haan","nhi",
    # added after Jev audit FP (unambiguous imperatives)
    "dikhao","dikhaao","dhundo","sunao","likho","padho","sabhi",
    # postpositions + core verbs: grammar markers, not vocabulary
    "ko","ki","ke","ka","se","bhi","hai","hain","tha","thi",
    "gaya","gayi","raha","karna","karke","wala","wali","wale",
    "apna","apni","puche","banaen","banao","lagao","karo","hoga",
    # round 3: extracted from the actual Jev-adjudicated disagreements
    # (pipeline said 'en', Jev said hi-Latn). All are unambiguous Hindi
    # forms that English does not produce. Excluded as ambiguous: he, the,
    # me, to, is, hue, hum, mere, fir, ab.
    "kijiye","kesa","agar","jaoon","pahunchunga","paida","hoti","aati",
    "subha","karden","khud","aap","jaati","dubara","dheeli","padh",
    "mai","tum","woh","yeh","chahiye","theek","sahi","galat","sakta",
    "sakti","sakte","karta","karti","karte","jaata","jaate","aata",
    "aate","deta","deti","phir","bahut","thoda","zyada","hua","hui",
}

_EN_STOP = {
    "the","and","is","are","was","were","of","to","in","that","it","for",
    "with","as","on","at","by","this","be","have","from","or","an","which",
}


def classify(text: str) -> str:
    s = text.strip()
    if not s:
        return "other"
    deva = len(_DEVA.findall(s))
    latin = len(_LATIN.findall(s))
    total_alpha = deva + latin
    if total_alpha == 0:
        return "other"
    deva_ratio = deva / total_alpha

    # Any meaningful Devanagari presence => hi (incl. Devanagari + English mix)
    if deva_ratio >= 0.15:
        return "hi"
    if deva_ratio > 0 and latin < 20 and deva >= 3:
        return "hi"

    # Latin script: distinguish hi-Latn vs en
    tokens = re.findall(r"[a-zA-Z]+", s.lower())
    if not tokens:
        return "other"
    if any(t in _HI_STRONG for t in tokens):
        return "hi-Latn"
    hinglish_hits = sum(1 for t in tokens if t in _HI_LATIN_WORDS)
    en_hits = sum(1 for t in tokens if t in _EN_STOP)
    # Code-mixed Hinglish has Hinglish function words (postpositions, verbs)
    # alongside English content AND function words, so Hinglish markers win
    # at a ratio, not a majority (calibrated against Jev audit, see
    # DECISIONS.md): hinglish_hits >= 2 and >= half the English-stop hits.
    if hinglish_hits >= 2 and hinglish_hits * 2 >= en_hits:
        return "hi-Latn"
    if en_hits >= 2:
        return "en"
    if hinglish_hits == 1 and en_hits == 0:
        return "hi-Latn"
    if en_hits == 1 and hinglish_hits == 0:
        return "en"
    return "other"
