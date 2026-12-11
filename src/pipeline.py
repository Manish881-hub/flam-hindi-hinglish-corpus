#!/usr/bin/env python3
"""Flam assignment curation pipeline.  Usage: python3 src/pipeline.py <raw_dir> <out_dir>

Stages per document:
  read -> normalize -> langid -> quality filter -> PII redaction ->
  exact dedup -> near dedup -> output

Outputs (in <out_dir>):
  clean/*.jsonl.gz   kept docs: {id, text, lang, source}
  ledger.jsonl       one row per input doc: {id, status, stage, reason, dup_of, source}
  manifest.json      sources, file hashes, thresholds, counts per stage
  (eval.jsonl and contamination.jsonl are produced by src/eval.py)

Streaming: documents are processed one at a time; nothing is buffered whole.
Deterministic: doc ids derive from (source, filename, row index); dedup keeps
the first occurrence in a stable input order; hash seeds are fixed. A run
killed partway can be restarted: input files already fully ledgered are
skipped (state kept in manifest of the previous run via .done marker files).
"""
import glob
import gzip
import hashlib
import json
import os
import sys
from collections import Counter

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import basic, romanize          # noqa: E402
from langid import classify                    # noqa: E402
from filters import redact_pii, quality_check, clean_markup  # noqa: E402
from filters import (                          # noqa: E402
    MIN_CHARS, MAX_CHARS, MIN_ALPHA_RATIO, MAX_CONTENT_REPEAT, MAX_LINE_REPEAT,
    KEEP_EN)
from dedup import NearDupIndex, minhash, shingles, sha1_hex  # noqa: E402
from dedup import NUM_PERM, BANDS, ROWS, NEAR_THRESHOLD, SHINGLE_K  # noqa: E402
from readers import iter_file                  # noqa: E402


def discover_sources(raw_dir):
    """raw_dir layout: <raw_dir>/<source_id>/<file>. Source id = dir name.
    File order is sorted for deterministic doc ids."""
    out = []
    for src_dir in sorted(os.listdir(raw_dir)):
        full = os.path.join(raw_dir, src_dir)
        if not os.path.isdir(full) or src_dir.startswith("_"):
            continue
        for fn in sorted(os.listdir(full)):
            if fn.startswith("."):
                continue
            out.append((src_dir, os.path.join(full, fn)))
    return out


class Ledger:
    """Append-only JSONL ledger with per-file done-markers for resumability."""

    def __init__(self, out_dir):
        self.path = os.path.join(out_dir, "ledger.jsonl")
        self.stage_dir = os.path.join(out_dir, "_stages")
        os.makedirs(self.stage_dir, exist_ok=True)
        # resume: collect ids already ledgered, per file
        self.done_ids = set()
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    try:
                        self.done_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass

    def marker(self, file_key):
        return os.path.join(self.stage_dir, hashlib.sha1(
            file_key.encode()).hexdigest()[:16] + ".done")

    def file_done(self, file_key):
        return os.path.exists(self.marker(file_key))

    def mark_done(self, file_key):
        open(self.marker(file_key), "w").close()

    def write(self, row):
        with open(self.path, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def ledgered_ids(self):
        return self.done_ids


def process_doc(source_id, doc_id, raw_text, exact_seen, near_idx):
    """Run one document through all stages.

    Returns (ledger_row, clean_row_or_None, roman_key).
    """
    row = {"id": doc_id, "source": source_id, "status": "kept",
           "stage": "", "reason": "", "dup_of": None}

    # 1. malformed / empty from reader
    if raw_text is None:
        row.update(status="dropped", stage="read", reason="malformed_or_empty")
        return row, None, None

    # 2. normalize
    text = basic(raw_text)
    if not text:
        row.update(status="dropped", stage="normalize", reason="empty_after_normalize")
        return row, None, None

    # 3. language label
    lang = classify(text)
    if lang == "other":
        row.update(status="dropped", stage="langid", reason="lang_other")
        return row, None, None
    if lang == "en" and not KEEP_EN:
        # labelled correctly, but out of scope for a Hindi/Hinglish corpus
        row.update(status="dropped", stage="langid",
                   reason="lang_en_out_of_scope")
        return row, None, None

    # 4. markup strip + quality filter
    stripped = clean_markup(text)
    if stripped is not None:
        text = basic(stripped)
    reason = quality_check(text)
    if reason:
        row.update(status="dropped", stage="filter", reason=reason)
        return row, None, None

    # 5. PII redaction
    text = redact_pii(text)

    # 6. exact dedup (on normalized text)
    key = sha1_hex(text)
    if key in exact_seen:
        row.update(status="dropped", stage="dedup_exact", reason="exact_dup",
                   dup_of=exact_seen[key])
        return row, None, None

    # 7. near dedup (MinHash LSH, J >= 0.7)
    sh = shingles(text)
    sig = minhash(sh)
    dup_of = near_idx.check(doc_id, sig, sh)
    if dup_of is not None:
        row.update(status="dropped", stage="dedup_near", reason="near_dup",
                   dup_of=dup_of)
        return row, None, None

    # kept
    row.update(stage="kept")
    clean = {"id": doc_id, "text": text, "lang": lang, "source": source_id}
    return row, clean, (key, sig, sh, doc_id, text, lang)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        print("usage: run.sh <raw_dir> <out_dir> [--text-column NAME]")
        return 1
    raw_dir, out_dir = args
    # optional: force a column name for an unseen file (live follow-up)
    col = os.environ.get("TEXT_COLUMN")
    if "--text-column" in sys.argv:
        i = sys.argv.index("--text-column")
        if i + 1 < len(sys.argv):
            col = sys.argv[i + 1]
    if col:
        import readers
        readers.FORCED_COLUMN = col
        print(f"text column forced: {col}", flush=True)
    os.makedirs(os.path.join(out_dir, "clean"), exist_ok=True)

    clean_path = os.path.join(out_dir, "clean", "corpus.jsonl.gz")
    ledger = Ledger(out_dir)

    exact_seen = {}   # normalized-sha1 -> first doc_id
    near_idx = NearDupIndex()
    counts = Counter()
    lang_counts = Counter()
    # rebuild dedup state for docs already kept in a previous (killed) run
    resumed_kept = set()
    if os.path.exists(clean_path):
        with gzip.open(clean_path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                resumed_kept.add(d["id"])
                text = d["text"]
                key = sha1_hex(text)
                exact_seen.setdefault(key, d["id"])
                sh = shingles(text)
                near_idx.add(d["id"], minhash(sh), sh)
        counts["resumed_kept"] = len(resumed_kept)

    # open clean output in append mode; rewritten files must be truncated first
    # if we are not resuming (fresh out dir => file does not exist anyway)
    mode = "at" if resumed_kept else "wt"
    sources = discover_sources(raw_dir)
    manifest_files = []

    with gzip.open(clean_path, mode) as clean_f:
        for source_id, path in sources:
            file_key = os.path.relpath(path, raw_dir)
            if ledger.file_done(file_key):
                counts["files_skipped_done"] += 1
                manifest_files.append({
                    "source": source_id, "file": file_key,
                    "docs": None, "resumed": True,
                })
                continue
            n_in_file = 0
            for doc_id, raw_text in iter_file(path, source_id):
                counts["input"] += 1
                n_in_file += 1
                if doc_id in resumed_kept or doc_id in ledger.ledgered_ids():
                    continue
                row, clean, state = process_doc(
                    source_id, doc_id, raw_text, exact_seen, near_idx)
                ledger.write(row)
                if clean is not None:
                    clean_f.write(json.dumps(clean, ensure_ascii=False) + "\n")
                    exact_seen[state[0]] = doc_id
                    near_idx.add(doc_id, state[1], state[2])
                    lang_counts[clean["lang"]] += 1
                counts["stage_" + (row["stage"] or "?")] += 1
                if counts["input"] % 25000 == 0:
                    print(f"... {counts['input']} docs in, "
                          f"{counts['stage_kept']} kept, "
                          f"mem-index buckets={len(near_idx.buckets)}",
                          flush=True)
            ledger.mark_done(file_key)
            manifest_files.append({
                "source": source_id, "file": file_key,
                "docs": n_in_file,
                "sha256": None,  # filled below from SOURCES.json if present
            })

    # ---- manifest ----
    sources_meta = {}
    src_json = os.path.join(raw_dir, "SOURCES.json")
    if os.path.exists(src_json):
        with open(src_json) as f:
            for s in json.load(f):
                sources_meta[s["id"]] = s

    manifest = {
        "thresholds": {
            "near_dup_jaccard": NEAR_THRESHOLD,
            "minhash_perms": NUM_PERM,
            "lsh_bands": BANDS,
            "lsh_rows": ROWS,
            "shingle_k": SHINGLE_K,
            "min_chars": MIN_CHARS,
            "max_chars": MAX_CHARS,
            "min_alpha_ratio": MIN_ALPHA_RATIO,
            "max_content_word_repeat": MAX_CONTENT_REPEAT,
            "max_line_repeat": MAX_LINE_REPEAT,
            "keep_en": KEEP_EN,
        },
        "counts": dict(counts),
        "lang_counts": dict(lang_counts),
        "sources": sources_meta,
        "input_files": manifest_files,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps({
        "input": counts["input"],
        "kept": counts["stage_kept"],
        "dropped": {k.replace("stage_", "", 1): v
                    for k, v in counts.items()
                    if k.startswith("stage_") and k != "stage_kept"},
        "langs": dict(lang_counts),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
