#!/usr/bin/env python3
"""Deterministic stratified 1,000-row sample of the clean corpus.

Proportional stratification by language, seeded RNG => same sample on
every rerun. Output: <out_dir>/sample.jsonl.gz with the same row schema
as the clean corpus.
"""
import gzip
import json
import os
import random
import sys

SEED = 20261211
SAMPLE_SIZE = 1000


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "out"
    clean_path = os.path.join(out_dir, "clean", "corpus.jsonl.gz")
    out_path = os.path.join(out_dir, "sample.jsonl.gz")

    by_lang = {}
    with gzip.open(clean_path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            by_lang.setdefault(d["lang"], []).append(line.rstrip("\n"))

    total = sum(len(v) for v in by_lang.values())
    if total == 0:
        print("sample: corpus is empty, nothing to write")
        with gzip.open(out_path, "wt", encoding="utf-8"):
            pass
        return
    # A tiny corpus (e.g. the follow-up's messy file) must not crash:
    # take everything rather than asking for more rows than exist.
    target = min(SAMPLE_SIZE, total)
    rng = random.Random(SEED)
    # Proportional allocation with largest-remainder rounding so the sample
    # is EXACTLY `target` rows (naive per-language round() can sum to
    # target-1 or target+1).
    langs = sorted(by_lang)
    exact = {l: target * len(by_lang[l]) / total for l in langs}
    take = {l: int(exact[l]) for l in langs}
    short = target - sum(take.values())
    for l in sorted(langs, key=lambda x: exact[x] - take[x], reverse=True)[:short]:
        take[l] += 1
    picked = []
    for lang in langs:
        pool = by_lang[lang]
        k = min(take[lang], len(pool))
        if k <= 0:
            continue
        idxs = sorted(rng.sample(range(len(pool)), k))
        picked.extend(pool[i] for i in idxs)

    with gzip.open(out_path, "wt", encoding="utf-8") as g:
        for line in picked:
            g.write(line + "\n")
    print(f"sample written: {len(picked)} rows -> {out_path}")


if __name__ == "__main__":
    main()
