#!/usr/bin/env python3
"""Jev (TypeSafe AI) judgment layer — network required, NOT part of run.sh.

The offline pipeline stays authoritative (the assignment requires run.sh to
work offline). This module uses Jev for the judgment calls documented in
DECISIONS.md, but every judgment is stored in a LOCAL, append-only,
content-addressed state file:

    judgments/jev_state.jsonl   one line per judgment:
        {k, questions, state_preview, v, ts}

Properties:
  * content-hash keyed  -> reruns after any pipeline change reuse only
                          judgments whose text still exists; new texts
                          are judged and appended.
  * append-only + committed to git -> durable, reviewable evidence of
                          exactly what Jev judged and how it ruled.
  * --offline           -> replay the full report from local state with
                          no network and no API calls.

Sections:
  A. eval quality      every eval item judged (language-correctness +
                       naturalness); low-quality items are the rejected
                       eval candidates.
  B. dedup borderline  pairs straddling the J=0.7 threshold judged
                       duplicates-vs-distinct => backing for the threshold.
  C. filter fairness   dropped docs judged keep-vs-drop => measured
                       false-positive rate per filter reason, including
                       langid (lang_other) drops.
  D. corpus quality    Noul naturalness + language agreement on a sample
                       of the final clean corpus.

Usage:
  python3 src/jev_judge.py <raw_dir> <out_dir>            # call Jev on misses
  python3 src/jev_judge.py <raw_dir> <out_dir> --offline  # local state only
"""
import gzip
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import basic                    # noqa: E402
from filters import clean_markup, redact_pii   # noqa: E402
from dedup import shingles, jaccard as jac     # noqa: E402
from readers import iter_file                  # noqa: E402

from typesafe_sdk import Choice, Noul, TypeSafeClient

SEED = 20261211
STATE_DIR = "judgments"
LANG_CRITERIA = {
    "hi": "Hindi in Devanagari script, may include English words",
    "hi-Latn": "Hindi written in Latin script, including code-mixed Hinglish",
    "en": "English",
    "other": "Any other language or not meaningful text",
}


# ---------------- local judgment state ----------------

class JevState:
    """Append-only local store of Jev judgments, keyed by (text, questions).

    Written to disk immediately after every API answer (crash-safe);
    loaded fully at startup (reruns cost zero API calls for known texts).
    """

    def __init__(self, path):
        self.path = path
        self.data = {}
        self.hits = 0
        self.misses = 0
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                        self.data[d["k"]] = d["v"]
                    except Exception:
                        pass  # tolerate a torn last line

    @staticmethod
    def key(state, questions):
        return hashlib.sha1(
            (json.dumps(questions, sort_keys=True) + "\x00" + state)
            .encode("utf-8")).hexdigest()[:20]

    def get(self, state, questions):
        v = self.data.get(self.key(state, questions))
        if v is not None:
            self.hits += 1
        else:
            self.misses += 1
        return v

    def put(self, state, questions, value):
        k = self.key(state, questions)
        self.data[k] = value
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(
                {"k": k,
                 "questions": questions,
                 "state_preview": state[:120],
                 "v": value,
                 "ts": int(time.time())},
                ensure_ascii=False) + "\n")

    def stats(self):
        return {"local_state_hits": self.hits,
                "jev_calls_or_misses": self.misses,
                "total_judgments_stored": len(self.data)}


# ---------------- question definitions ----------------

Q_EVAL = ["eval_lang", "eval_natural"]
Q_PAIR = ["pair_verdict"]
Q_FILTER = ["filter_verdict"]
Q_LANGID = ["langid_verdict"]
Q_CORPUS = ["corpus_lang", "corpus_natural"]
Q_ADJUDICATE = ["adjudicate_lang"]
Q_PII = ["pii_residual"]


def build_questions(question_names):
    if question_names == Q_EVAL or question_names == Q_CORPUS:
        return {
            "lang": Choice(
                instructions="What language is this text written in",
                criteria=LANG_CRITERIA),
            "natural": Noul(
                instructions=("This is natural, fluent text a native "
                              "speaker would write (not spam, boilerplate, "
                              "or garbled)")),
        }
    if question_names == Q_PAIR:
        return {
            "verdict": Choice(
                instructions=("Are these two passages duplicates of the "
                              "same content?"),
                criteria={
                    "duplicates": ("Near-identical content: one passage is "
                                    "a copy or lightly-edited version of the "
                                    "other; keeping both in an LLM training "
                                    "set would double-count"),
                    "distinct": ("Different content, even if the topic is "
                                 "related; both could legitimately appear "
                                 "in a training set"),
                }),
        }
    if question_names == Q_FILTER:
        return {
            "verdict": Choice(
                instructions=("You are curating a Hindi/Hinglish LLM "
                              "training corpus. Should this text be kept "
                              "in it?"),
                criteria={
                    "keep": ("Natural, meaningful, coherent text useful for "
                             "training a Hindi/Hinglish model"),
                    "drop": ("Spam, boilerplate, garbled encoding, "
                             "meaningless fragments, or otherwise useless "
                             "for training"),
                }),
        }
    if question_names == Q_PII:
        # Recall audit: the redactor already ran, so any identifier Jev can
        # still see is a MISS. Placeholders (<PHONE> etc.) are expected.
        return {
            "verdict": Choice(
                instructions=("This text has already been through PII "
                              "redaction, which replaces identifiers with "
                              "tokens like <PHONE>, <EMAIL>, <AADHAAR>, "
                              "<PAN>. Ignore those tokens. Does any REAL "
                              "personal identifier remain in the text?"),
                criteria={
                    "clean": ("No real phone number, email address, "
                              "Aadhaar number or PAN remains. Ordinary "
                              "numbers (years, prices, counts, dates, "
                              "pincodes, order ids) are not personal "
                              "identifiers"),
                    "residual_pii": ("At least one real personal "
                                     "identifier is still visible, e.g. a "
                                     "phone number, email, Aadhaar or PAN"),
                }),
        }
    if question_names == Q_ADJUDICATE:
        # Deliberately different framing from Q_CORPUS/Q_EVAL: asks for the
        # DOMINANT language, so a second call can adjudicate a disagreement
        # instead of repeating the same question and getting the same answer.
        return {
            "verdict": Choice(
                instructions=("Ignore proper nouns and English loanwords. "
                              "What is the dominant language of the "
                              "sentence itself?"),
                criteria={
                    "hi": ("Hindi grammar in Devanagari script; English "
                            "words may appear but the sentence is Hindi"),
                    "hi-Latn": ("Hindi grammar written in Latin script "
                                 "(Hinglish), even if many words are "
                                 "English"),
                    "en": ("English grammar and vocabulary; Hindi words "
                            "may appear only as names or loanwords"),
                    "other": "Any other language",
                }),
        }
    return {  # Q_LANGID
        "verdict": Choice(
            instructions=("A curation pipeline labeled this text "
                          "'other' (not Hindi, not Hinglish, not "
                          "English) and dropped it. What language is "
                          "it actually?"),
            criteria=LANG_CRITERIA),
    }


def ask(state, question_names, client, st):
    """Resolve a judgment from local state; on miss, call Jev (unless
    offline) and append the answer to the local state."""
    state = state[:2000]
    value = st.get(state, question_names)
    if value is not None:
        return value
    if client is None:          # --offline: nothing in local state
        return {"error": "not_in_local_state"}
    try:
        r = client.system_one(state=state,
                              questions=build_questions(question_names))
    except Exception as e:
        return {"error": str(e)[:120]}

    if question_names == Q_EVAL or question_names == Q_CORPUS:
        value = {"lang": r.choices["lang"].choice,
                 "lang_p": {k: round(v, 3) for k, v
                            in r.choices["lang"].probabilities.items()},
                 "noul": round(r.nouls["natural"].noul, 3)}
    else:
        value = {"verdict": r.choices["verdict"].choice}
    st.put(state, question_names, value)   # persist immediately
    return value


# ---------------- helpers ----------------

def dedup_stage_text(raw_text):
    """Re-derive the text the dedup stage saw (normalize -> markup ->
    redact), so recomputed Jaccards match the pipeline's decision."""
    t = basic(raw_text)
    s = clean_markup(t)
    if s:
        t = basic(s)
    return redact_pii(t)


def recover_raw_texts(raw_dir, needed):
    """needed: {doc_id: source_id}. Stream only the relevant sources and
    return {doc_id: raw_text_or_None} for the ids found."""
    by_source = {}
    for doc_id, src in needed.items():
        by_source.setdefault(src, set()).add(doc_id)
    found = {}
    for source_id in sorted(by_source):
        src_dir = os.path.join(raw_dir, source_id)
        if not os.path.isdir(src_dir):
            continue
        want = by_source[source_id]
        for fn in sorted(os.listdir(src_dir)):
            if fn.startswith("."):
                continue
            for doc_id, text in iter_file(os.path.join(src_dir, fn),
                                          source_id):
                if doc_id in want and doc_id not in found:
                    found[doc_id] = text
            if want <= set(found):
                break
    return found


def load_ledger(out_dir):
    rows = []
    with open(os.path.join(out_dir, "ledger.jsonl"), encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def load_corpus_texts(clean_path, wanted_ids):
    out = {}
    with gzip.open(clean_path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["id"] in wanted_ids:
                out[d["id"]] = d["text"]
                if len(out) == len(wanted_ids):
                    break
    return out


# ---------------- audit sections ----------------

def audit_eval(eval_items, client, st):
    stats = {"n": 0, "lang_agree": 0, "rejected": [], "noul_sum": 0.0}
    for ev in eval_items:
        r = ask(ev["text"], Q_EVAL, client, st)
        if "error" in r:
            continue
        stats["n"] += 1
        stats["noul_sum"] += r["noul"]
        if r["lang"] == ev["lang"]:
            stats["lang_agree"] += 1
        else:
            stats["rejected"].append({
                "eval_id": ev["eval_id"], "issue": "lang_mismatch",
                "labeled": ev["lang"], "jev": r["lang"],
                "p": r["lang_p"], "text": ev["text"][:160],
            })
        if r["noul"] < 0.5:
            stats["rejected"].append({
                "eval_id": ev["eval_id"], "issue": "unnatural",
                "noul": r["noul"], "text": ev["text"][:160],
            })
    stats["lang_agreement"] = round(stats["lang_agree"] / max(1, stats["n"]), 3)
    stats["mean_noul"] = round(stats["noul_sum"] / max(1, stats["n"]), 3)
    stats["rejected"] = stats["rejected"][:20]
    return stats


def audit_dedup(ledger, clean_path, raw_dir, client, st, rng):
    near_rows = [r for r in ledger if r["reason"] == "near_dup"]
    if not near_rows:
        return {"n": 0}
    sample = rng.sample(near_rows, min(50, len(near_rows)))
    dropped = recover_raw_texts(
        raw_dir, {r["id"]: r["source"] for r in sample})
    kept = load_corpus_texts(clean_path, {r["dup_of"] for r in sample})
    pairs = []
    for r in sample:
        d_text = dropped.get(r["id"])
        k_text = kept.get(r["dup_of"])
        if d_text is None or k_text is None:
            continue
        j = jac(shingles(dedup_stage_text(d_text)), shingles(k_text))
        if 0.45 <= j <= 0.95:
            pairs.append({"j": round(j, 3), "a": d_text, "b": k_text,
                          "id": r["id"], "dup_of": r["dup_of"]})
    pairs.sort(key=lambda p: p["j"])
    # spread across the range, dense around the 0.7 threshold
    picked = []
    if pairs:
        lo = [p for p in pairs if p["j"] < 0.7]
        hi = [p for p in pairs if p["j"] >= 0.7]
        for lst, k in ((lo, 6), (hi, 6)):
            step = max(1, len(lst) // k)
            picked.extend(lst[::step][:k])
    out = []
    for p in picked:
        state = f"PASSAGE A:\n{p['a'][:1200]}\n\nPASSAGE B:\n{p['b'][:1200]}"
        r = ask(state, Q_PAIR, client, st)
        if "error" in r:
            continue
        out.append({"jaccard": p["j"], "jev": r["verdict"],
                    "id": p["id"], "dup_of": p["dup_of"],
                    "a": p["a"][:200], "b": p["b"][:200]})
    return {"n": len(out), "pairs": out}


def audit_filters(ledger, raw_dir, client, st, rng):
    reasons = {}
    for r in ledger:
        if r["stage"] in ("filter", "langid") and r["status"] == "dropped":
            reasons.setdefault((r["stage"], r["reason"]), []).append(r)
    top = sorted(reasons.items(), key=lambda kv: -len(kv[1]))[:6]
    report = []
    for (stage, reason), rows in top:
        sample = rng.sample(rows, min(10, len(rows)))
        texts = recover_raw_texts(raw_dir, {r["id"]: r["source"]
                                            for r in sample})
        n = agree = 0
        fps = []
        for r in sample:
            raw = texts.get(r["id"])
            if not raw:
                continue
            shown = dedup_stage_text(raw)  # ~what the filter saw
            if stage == "langid":
                # 'lang_other' docs were labelled 'other'; 'en_out_of_scope'
                # docs were labelled 'en' and dropped for SCOPE, so asking
                # "what language is it" is the wrong question there - ask
                # the keep/drop question instead.
                if reason == "lang_en_out_of_scope":
                    res = ask(shown, Q_FILTER, client, st)
                    if "error" in res:
                        continue
                    n += 1
                    if res["verdict"] == "drop":
                        agree += 1
                    else:
                        fps.append({"id": r["id"], "jev_says_keep": True,
                                    "text": shown[:160]})
                    continue
                res = ask(shown, Q_LANGID, client, st)
                if "error" in res:
                    continue
                n += 1
                # pipeline said 'other'; Jev agreeing means the drop was right
                if res["verdict"] == "other":
                    agree += 1
                else:
                    fps.append({"id": r["id"], "jev_says": res["verdict"],
                                "text": shown[:160]})
            else:
                res = ask(shown, Q_FILTER, client, st)
                if "error" in res:
                    continue
                n += 1
                if res["verdict"] == "drop":
                    agree += 1
                else:
                    fps.append({"id": r["id"], "jev_says_keep": True,
                                "text": shown[:160]})
        if n:
            report.append({
                "stage": stage, "reason": reason, "judged": n,
                "jev_agrees_drop": agree,
                "false_positive_rate": round(1 - agree / n, 3),
                "false_positives": fps[:5],
            })
    return report


def audit_corpus(clean_path, client, st, rng, n=80):
    rows = []
    with gzip.open(clean_path, "rt", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    sample = rng.sample(rows, min(n, len(rows)))
    del rows
    agree = n_ok = 0
    noul_sum = 0.0
    low = []
    for d in sample:
        r = ask(d["text"], Q_CORPUS, client, st)
        if "error" in r:
            continue
        n_ok += 1
        noul_sum += r["noul"]
        if r["lang"] == d["lang"]:
            agree += 1
        else:
            low.append({"id": d["id"], "labeled": d["lang"],
                        "jev": r["lang"], "text": d["text"][:160]})
        if r["noul"] < 0.5:
            low.append({"id": d["id"], "noul": r["noul"],
                        "text": d["text"][:160]})
    return {"judged": n_ok,
            "lang_agreement": round(agree / max(1, n_ok), 3),
            "mean_noul": round(noul_sum / max(1, n_ok), 3),
            "flagged": low[:10]}


def audit_pii(clean_path, client, st, rng, n=120):
    """Recall audit of PII redaction: sample corpus docs (biased toward
    docs that still contain digits) and ask Jev whether any real identifier
    survived. Any 'residual_pii' verdict is a redactor miss."""
    with_digits, other = [], []
    with gzip.open(clean_path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            (with_digits if any(c.isdigit() for c in d["text"])
             else other).append(d)
    # oversample digit-bearing docs: that is where misses can hide
    take_d = min(n, len(with_digits))
    sample = rng.sample(with_digits, take_d) if take_d else []
    rest = max(0, n - take_d)
    if rest and other:
        sample += rng.sample(other, min(rest, len(other)))

    judged = clean = 0
    misses = []
    for d in sample:
        r = ask(d["text"], Q_PII, client, st)
        if "error" in r:
            continue
        judged += 1
        if r["verdict"] == "clean":
            clean += 1
        else:
            misses.append({"id": d["id"], "text": d["text"][:220]})
    return {
        "judged": judged,
        "clean": clean,
        "residual_pii_found": len(misses),
        "recall_estimate_pct": round(100.0 * clean / judged, 1) if judged else None,
        "misses": misses[:10],
    }


def main():
    if len(sys.argv) < 3:
        print("usage: jev_judge.py <raw_dir> <out_dir> [--offline]")
        return 1
    raw_dir, out_dir = sys.argv[1], sys.argv[2]
    offline = "--offline" in sys.argv[3:]

    st = JevState(os.path.join(STATE_DIR, "jev_state.jsonl"))
    client = None
    if not offline:
        client = TypeSafeClient(model="jev-latest").__enter__()
    rng = random.Random(SEED)

    eval_items = []
    with open(os.path.join(out_dir, "eval.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if "text" in d:
                eval_items.append(d)
    ledger = load_ledger(out_dir)
    clean_path = os.path.join(out_dir, "clean", "corpus.jsonl.gz")

    report = {"mode": "offline_replay" if offline else "jev_calls"}
    print("A. eval set quality ...")
    report["eval_quality"] = audit_eval(eval_items, client, st)
    print("B. dedup borderline pairs ...")
    report["dedup_pairs"] = audit_dedup(ledger, clean_path, raw_dir,
                                        client, st, rng)
    print("C. filter fairness ...")
    report["filter_audit"] = audit_filters(ledger, raw_dir, client, st, rng)
    print("D. corpus quality ...")
    report["corpus_quality"] = audit_corpus(clean_path, client, st, rng)
    print("E. PII redaction recall ...")
    report["pii_recall"] = audit_pii(clean_path, client, st, rng)
    report["local_state"] = st.stats()

    if not offline:
        client.__exit__(None, None, None)

    path = os.path.join(STATE_DIR, "jev_judgments.json")
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: report[k] for k in
                      ("mode", "local_state")}, indent=2))
    print("full report:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
