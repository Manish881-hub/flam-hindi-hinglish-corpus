#!/usr/bin/env python3
"""Repair out/ artifacts after a killed run, so resume is safe.

 1. corpus.jsonl.gz: one streaming pass; if the trailing gzip member is
    truncated (killed mid-write), salvage all complete lines and rewrite
    ATOMICALLY (tmp + rename). The same pass collects corpus ids.
 2. ledger.jsonl: drop a torn trailing line and rows whose status=kept
    corpus row is missing (killed between the two writes) so the resume
    reprocesses them -- no lost docs, no duplicate rows. Rewrite is atomic.

Idempotent; prints a summary. Run BEFORE ./run.sh after an interrupted
run:  python3 src/repair.py <out_dir>
"""
import gzip
import json
import os
import sys


def stream_corpus(path, corpus_ids):
    """One pass over the corpus: collect ids and complete rows.
    Returns (rows, truncated). A missing corpus is not 'truncated' - it means
    no docs were committed yet, so every kept ledger row must be reprocessed."""
    rows = []
    buf = b""
    truncated = False
    if not os.path.exists(path):
        return rows, False
    try:
        with gzip.open(path, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for l in lines:
                    if l:
                        rows.append(l)
    except (EOFError, OSError):
        truncated = True
    for l in rows:
        try:
            corpus_ids.add(json.loads(l)["id"])
        except Exception:
            pass
    return rows, truncated


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "out"
    clean = os.path.join(out_dir, "clean", "corpus.jsonl.gz")
    ledger = os.path.join(out_dir, "ledger.jsonl")

    corpus_ids = set()
    rows, truncated = stream_corpus(clean, corpus_ids)
    if truncated:
        tmp = clean + ".repaired.gz"
        with gzip.open(tmp, "wt", encoding="utf-8") as g:
            for l in rows:
                g.write(l.decode("utf-8", "replace") + "\n")
        os.replace(tmp, clean)  # atomic: never a half-written corpus
        print(f"corpus: salvaged {len(rows)} complete rows, atomically rewrote")
    elif not os.path.exists(clean):
        print("corpus: not created yet (fresh or interrupted before first write)")
    else:
        print(f"corpus: intact ({len(corpus_ids)} rows)")

    with open(ledger, encoding="utf-8") as f:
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
    tmp = ledger + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for line in kept_rows:
            f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ledger)  # atomic: never a truncated ledger
    print(f"ledger: {len(kept_rows)} rows kept, {torn} torn dropped, "
          f"{stale} stale-kept dropped (will be reprocessed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
