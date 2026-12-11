#!/usr/bin/env python3
"""Repair out/ artifacts after a killed run, so resume is safe.

 1. corpus.jsonl.gz: salvage all complete lines from a truncated gzip
    (incremental zlib) and rewrite it as a valid single-member gzip.
 2. ledger.jsonl: drop a torn trailing line (killed mid-write).
 3. ledger rows with status=kept whose corpus row is missing (killed
    between the two writes) are dropped from the ledger so the resume
    reprocesses those docs -- no lost docs, no duplicate rows.

Idempotent; prints a summary of what it did. Run BEFORE ./run.sh after
an interrupted run:  python3 src/repair.py <out_dir>
"""
import gzip
import json
import os
import sys
import zlib


def repair_corpus(path):
    if not os.path.exists(path):
        return 0
    good = []
    buf = b""
    corrupt = False
    # gzip.open handles multi-member files transparently and raises
    # EOFError on a truncated (killed mid-write) trailing member.
    try:
        with gzip.open(path, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                buf += chunk
                *lines, buf = buf.split(b"\n")
                good.extend(l for l in lines if l)
    except (EOFError, zlib.error):
        corrupt = True
    if not corrupt:
        return -1  # intact; nothing to do
    tmp = path + ".repaired.gz"
    with gzip.open(tmp, "wt", encoding="utf-8") as g:
        for l in good:
            g.write(l.decode("utf-8", "replace") + "\n")
    os.replace(tmp, path)
    return len(good)


def repair_ledger(path, corpus_ids):
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    kept_rows, torn, stale = [], 0, 0
    for line in lines:
        try:
            r = json.loads(line)
        except Exception:
            torn += 1
            continue
        if r.get("status") == "kept" and r["id"] not in corpus_ids:
            stale += 1  # killed before its corpus row landed; reprocess
            continue
        kept_rows.append(line)
    with open(path, "w", encoding="utf-8") as f:
        for line in kept_rows:
            f.write(line + "\n")
    return len(kept_rows), torn, stale


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "out"
    clean = os.path.join(out_dir, "clean", "corpus.jsonl.gz")
    ledger = os.path.join(out_dir, "ledger.jsonl")

    n = repair_corpus(clean)
    if n == -1:
        print("corpus: intact")
    else:
        print(f"corpus: salvaged {n} complete rows, rewrote gzip")

    corpus_ids = set()
    with gzip.open(clean, "rt", encoding="utf-8") as f:
        for line in f:
            corpus_ids.add(json.loads(line)["id"])
    rows, torn, stale = repair_ledger(ledger, corpus_ids)
    print(f"ledger: {rows} rows kept, {torn} torn dropped, "
          f"{stale} stale-kept dropped (will be reprocessed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
