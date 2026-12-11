#!/usr/bin/env python3
"""Optional Jev (TypeSafe) audit pass — network required, NOT part of run.sh.

The assignment requires run.sh to work offline, so the deterministic
heuristic pipeline stays authoritative. This module uses Jev (System One,
typed questions with calibrated probabilities) two ways:

  1. langid audit: compare the heuristic lang labels against Jev's Choice
     over {hi, hi-Latn, en, other} on a random sample; report agreement.
  2. quality audit: Noul "is this natural, fluent text of its language?"
     on borderline docs; low-noul docs can be flagged for review.

Usage: python3 src/jev_audit.py <out_dir> [sample_size]
"""
import gzip
import json
import os
import random
import sys

from typesafe_sdk import Choice, Noul, TypeSafeClient

SEED = 20261211


def audit_lang(sample, client):
    stats = {"n": 0, "agree": 0, "disagreements": []}
    for d in sample:
        try:
            r = client.system_one(
                state=d["text"][:2000],
                questions={
                    "lang": Choice(
                        instructions="What language is this text written in",
                        criteria={
                            "hi": "Hindi in Devanagari script, may include English words",
                            "hi-Latn": "Hindi written in Latin script, including code-mixed Hinglish",
                            "en": "English",
                            "other": "Any other language or not meaningful text",
                        },
                    ),
                },
            )
        except Exception as e:
            stats.setdefault("errors", []).append(str(e)[:100])
            continue
        stats["n"] += 1
        jev = r.choices["lang"].choice
        if jev == d["lang"]:
            stats["agree"] += 1
        else:
            stats["disagreements"].append({
                "id": d["id"], "pipeline": d["lang"], "jev": jev,
                "p_jev": dict(r.choices["lang"].probabilities),
                "text": d["text"][:160],
            })
    return stats


def audit_naturalness(sample, client):
    out = []
    for d in sample:
        try:
            r = client.system_one(
                state=d["text"][:2000],
                questions={
                    "natural": Noul(
                        instructions="This is natural, fluent text a native speaker would write (not spam, boilerplate, or garbled)",
                    ),
                },
            )
        except Exception as e:
            out.append({"id": d["id"], "error": str(e)[:100]})
            continue
        out.append({"id": d["id"], "lang": d["lang"], "noul": r.nouls["natural"].noul})
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "out"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    clean_path = os.path.join(out_dir, "clean", "corpus.jsonl.gz")

    # stratified deterministic sample
    by_lang = {"hi": [], "hi-Latn": [], "en": []}
    rng = random.Random(SEED)
    with gzip.open(clean_path, "rt", encoding="utf-8") as f:
        rows = []
        for line in f:
            d = json.loads(line)
            if d["lang"] in by_lang:
                rows.append(d)
    by_lang = {}
    for d in rows:
        by_lang.setdefault(d["lang"], []).append(d)
    sample = []
    per = max(1, n // max(1, len([k for k in by_lang if by_lang[k]])))
    for lang, pool in sorted(by_lang.items()):
        sample.extend(rng.sample(pool, min(per, len(pool))))

    with TypeSafeClient(model="jev-latest") as client:
        lang_stats = audit_lang(sample, client)
        natural = audit_naturalness(sample, client)

    report = {
        "sample_size": len(sample),
        "lang_agreement": (lang_stats["agree"] / lang_stats["n"]
                           if lang_stats["n"] else None),
        "lang_disagreements": lang_stats["disagreements"][:20],
        "naturalness": {
            "mean_noul": (sum(x["noul"] for x in natural if "noul" in x)
                          / max(1, sum(1 for x in natural if "noul" in x))),
            "low_noul": sorted([x for x in natural if "noul" in x and x["noul"] < 0.5],
                               key=lambda x: x["noul"])[:10],
        },
        "errors": lang_stats.get("errors", [])[:5],
    }
    path = os.path.join(out_dir, "jev_audit.json")
    with open(path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items()
                      if k != "lang_disagreements"}, indent=2)[:800])
    print(f"full report: {path}")


if __name__ == "__main__":
    main()
