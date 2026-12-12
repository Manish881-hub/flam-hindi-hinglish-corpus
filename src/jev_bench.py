#!/usr/bin/env python3
"""Jev benchmark harness — evals and decision benchmarks (network optional).

Rerunnable benchmarks that turn pipeline decisions into measured numbers.
Every judgment goes to the same local state (judgments/jev_state.jsonl), so
reruns after a pipeline change cost no API calls for already-judged text.

  B1 corpus quality by language
     Sample N docs per language from the clean corpus; Jev rates language
     correctness + naturalness. Gives a per-language quality score you can
     compare across pipeline versions (a regression gate).

  B2 decision benchmark: the MIN_CHARS 30 -> 20 call
     A/B: docs in the 20-29 char band (recovered by the change) vs docs in
     the 30-39 char band (control, kept either way). Jev's keep-rate on
     each band quantifies whether the change bought real data or noise.

  B3 eval-set benchmark
     Score all held-out eval items; report the naturalness distribution and
     the weak tail (rejected eval candidates).

  B4 language-ID adjudication
     Where the pipeline label and Jev disagree, ask a second, differently
     framed question (dominant language) to decide who is right. Reports
     honest error attribution instead of assuming the pipeline is right.

Usage:
  python3 src/jev_bench.py <raw_dir> <out_dir> [--offline] [--per-lang N]
"""
import gzip
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jev_judge import (JevState, ask, Q_CORPUS, Q_EVAL, Q_ADJUDICATE,  # noqa: E402
                       Q_FILTER, Q_PAIR, STATE_DIR)
from dedup import (NearDupIndex, minhash, shingles, shingle_hashes,  # noqa: E402
                   jaccard64)
from normalize import basic                    # noqa: E402
from filters import clean_markup               # noqa: E402
from langid import classify                    # noqa: E402
from readers import iter_file                  # noqa: E402

from typesafe_sdk import TypeSafeClient

SEED = 20261211


def load_corpus(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def pct(x, n):
    return round(100.0 * x / n, 1) if n else None


# ---------------- B1 + B4 ----------------

def bench_corpus_quality(rows, client, st, per_lang):
    rng = random.Random(SEED)
    by_lang = {}
    for d in rows:
        by_lang.setdefault(d["lang"], []).append(d)
    out = {}
    disagreements = []
    for lang in sorted(by_lang):
        pool = by_lang[lang]
        sample = rng.sample(pool, min(per_lang, len(pool)))
        n = agree = 0
        nouls = []
        for d in sample:
            r = ask(d["text"], Q_CORPUS, client, st)
            if "error" in r:
                continue
            n += 1
            nouls.append(r["noul"])
            if r["lang"] == lang:
                agree += 1
            else:
                disagreements.append({
                    "id": d["id"], "pipeline": lang, "jev": r["lang"],
                    "p": r["lang_p"], "text": d["text"][:200],
                })
        nouls.sort()
        out[lang] = {
            "sampled": n,
            "lang_agreement_pct": pct(agree, n),
            "mean_noul": round(sum(nouls) / len(nouls), 3) if nouls else None,
            "median_noul": nouls[len(nouls) // 2] if nouls else None,
            "pct_noul_below_0.5": pct(sum(1 for x in nouls if x < 0.5), n),
        }
    return out, disagreements


def adjudicate(disagreements, client, st):
    """Second, differently-framed Jev call decides who was right."""
    out = []
    for d in disagreements:
        r = ask(d["text"], Q_ADJUDICATE, client, st)
        if "error" in r:
            continue
        verdict = r["verdict"]
        if verdict == d["pipeline"]:
            winner = "pipeline"
        elif verdict == d["jev"]:
            winner = "jev"
        else:
            winner = "neither"
        out.append({**d, "adjudicated": verdict, "winner": winner})
    return out


# ---------------- B2 ----------------

def bench_min_chars(raw_dir, client, st, n=60):
    """A/B the MIN_CHARS 30->20 decision on Hinglish text only, so the
    comparison is not confounded by language mix."""
    rng = random.Random(SEED)
    band_a, band_b = [], []   # 20-29 (recovered), 30-39 (control)
    for src in sorted(os.listdir(raw_dir)):
        d = os.path.join(raw_dir, src)
        if not os.path.isdir(d) or src.startswith("_"):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.startswith("."):
                continue
            for _did, raw in iter_file(os.path.join(d, fn), src):
                if raw is None:
                    continue
                t = basic(raw)
                if not t:
                    continue
                s = clean_markup(t)
                if s:
                    t = basic(s)
                t = t.strip()
                if classify(t) != "hi-Latn":
                    continue
                if 20 <= len(t) < 30:
                    band_a.append(t)
                elif 30 <= len(t) < 40:
                    band_b.append(t)
    res = {}
    for name, pool in (("recovered_20_29", band_a), ("control_30_39", band_b)):
        sample = rng.sample(pool, min(n, len(pool)))
        keep = drop = 0
        for t in sample:
            r = ask(t, Q_FILTER, client, st)
            if "error" in r:
                continue
            if r["verdict"] == "keep":
                keep += 1
            else:
                drop += 1
        res[name] = {"pool_size": len(pool), "judged": keep + drop,
                     "keep_pct": pct(keep, keep + drop)}
    a = res["recovered_20_29"]["keep_pct"]
    b = res["control_30_39"]["keep_pct"]
    res["delta_keep_pct"] = (round(a - b, 1)
                             if a is not None and b is not None else None)
    return res


# ---------------- B3 ----------------

def bench_eval_set(eval_items, client, st):
    nouls = []
    weak = []
    for ev in eval_items:
        r = ask(ev["text"], Q_EVAL, client, st)
        if "error" in r:
            continue
        nouls.append(r["noul"])
        if r["noul"] < 0.5:
            weak.append({"eval_id": ev["eval_id"], "noul": r["noul"],
                         "text": ev["text"][:160]})
    nouls.sort()
    n = len(nouls)
    return {
        "judged": n,
        "mean_noul": round(sum(nouls) / n, 3) if n else None,
        "median_noul": nouls[n // 2] if n else None,
        "p10_noul": nouls[max(0, n // 10)] if n else None,
        "pct_below_0.5": pct(sum(1 for x in nouls if x < 0.5), n),
        "weak_items": weak[:20],
    }


def bench_threshold(rows, client, st, n_per_band=12):
    """B5: validate the near-dup threshold on the CURRENT corpus.

    The corpus was deduped at J>=0.75, so any pair still present with
    J in [0.70, 0.75) is exactly the set that a 0.70 threshold would have
    merged and 0.75 keeps. Asking Jev whether those pairs are duplicates
    or distinct is a direct test of the threshold decision: if most are
    distinct, 0.75 is right; if most are duplicates, 0.70 was right.
    """
    rng = random.Random(SEED)
    sample = rng.sample(rows, min(30000, len(rows)))
    idx = NearDupIndex(threshold=0.70)
    band = []
    for d in sample:
        sh = shingles(d["text"])
        sig = minhash(sh)
        dup = idx.check(d["id"], sig, sh)
        if dup is not None:
            j = jaccard64(shingle_hashes(sh), idx.seen_sigs[dup][1])
            if 0.70 <= j < 0.75:
                band.append((j, d["text"], dup))
        idx.add(d["id"], sig, sh)

    texts = {d["id"]: d["text"] for d in sample}
    picked = rng.sample(band, min(n_per_band, len(band))) if band else []
    judged = {"duplicates": 0, "distinct": 0}
    cases = []
    for j, a, dup_id in picked:
        b = texts.get(dup_id)
        if b is None:
            continue
        state = f"PASSAGE A:\n{a[:1200]}\n\nPASSAGE B:\n{b[:1200]}"
        r = ask(state, Q_PAIR, client, st)
        if "error" in r:
            continue
        judged[r["verdict"]] += 1
        cases.append({"jaccard": round(j, 3), "jev": r["verdict"],
                      "a": a[:120], "b": b[:120]})
    total = judged["duplicates"] + judged["distinct"]
    return {
        "band": "0.70-0.75 (kept at 0.75, would be merged at 0.70)",
        "pairs_found_in_30k_sample": len(band),
        "judged": total,
        "duplicates": judged["duplicates"],
        "distinct": judged["distinct"],
        "verdict": ("0.75 justified" if judged["distinct"] > judged["duplicates"]
                    else "0.70 would have been better" if total else "no pairs"),
        "cases": cases,
    }


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2:
        print("usage: jev_bench.py <raw_dir> <out_dir> [--offline] [--per-lang N]")
        return 1
    raw_dir, out_dir = args[0], args[1]
    offline = "--offline" in sys.argv
    per_lang = 60
    if "--per-lang" in sys.argv:
        per_lang = int(sys.argv[sys.argv.index("--per-lang") + 1])

    st = JevState(os.path.join(STATE_DIR, "jev_state.jsonl"))
    client = None if offline else TypeSafeClient(model="jev-latest").__enter__()

    rows = load_corpus(os.path.join(out_dir, "clean", "corpus.jsonl.gz"))
    eval_items = []
    with open(os.path.join(out_dir, "eval.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if "text" in d:
                eval_items.append(d)

    report = {"mode": "offline_replay" if offline else "jev_calls"}

    print("B1 corpus quality by language ...")
    report["B1_corpus_quality"], disagreements = bench_corpus_quality(
        rows, client, st, per_lang)

    print(f"B4 adjudicating {len(disagreements)} langid disagreements ...")
    adj = adjudicate(disagreements, client, st)
    report["B4_langid_adjudication"] = {
        "disagreements": len(disagreements),
        "adjudicated": len(adj),
        "pipeline_right": sum(1 for a in adj if a["winner"] == "pipeline"),
        "jev_right": sum(1 for a in adj if a["winner"] == "jev"),
        "neither": sum(1 for a in adj if a["winner"] == "neither"),
        "cases": adj[:10],
    }

    print("B2 decision benchmark: MIN_CHARS 30->20 ...")
    report["B2_min_chars_decision"] = bench_min_chars(raw_dir, client, st)

    print("B3 eval-set benchmark ...")
    report["B3_eval_set"] = bench_eval_set(eval_items, client, st)

    print("B5 near-dup threshold validation ...")
    report["B5_threshold_validation"] = bench_threshold(rows, client, st)
    del rows

    report["local_state"] = st.stats()
    if client is not None:
        client.__exit__(None, None, None)

    path = os.path.join(STATE_DIR, "jev_bench.json")
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2)[:2500])
    print("full report:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
