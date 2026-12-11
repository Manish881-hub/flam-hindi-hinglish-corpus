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
    rng = random.Random(SEED)
    picked = []
    for lang in sorted(by_lang):
        pool = by_lang[lang]
        take = min(len(pool), round(SAMPLE_SIZE * len(pool) / total))
        idxs = sorted(rng.sample(range(len(pool)), take))
        picked.extend(pool[i] for i in idxs)

    with gzip.open(out_path, "wt", encoding="utf-8") as g:
        for line in picked:
            g.write(line + "\n")
    print(f"sample written: {len(picked)} rows -> {out_path}")


if __name__ == "__main__":
    main()
