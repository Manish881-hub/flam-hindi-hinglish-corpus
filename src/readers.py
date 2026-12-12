"""Streaming readers: yield (doc_id, text_or_None) from raw files.

- Streaming: pyarrow iter_batches over parquet row groups; nothing is
  fully loaded into memory.
- Doc ids: sha1(source_id|filename|row_index) -> deterministic across runs.
- Known sources have a precise extractor (exact column). Unknown sources
  fall back to a generic extractor that picks the longest string value in
  the row, so the pipeline runs on an unseen file without code changes.
- An explicit column name can be forced (--text-column / TEXT_COLUMN) for
  the live follow-up: "run it on our file".
- text None marks a malformed/empty row; the pipeline counts it as skipped.
"""
import ast
import gzip
import hashlib
import json
import os

import pyarrow.parquet as pq

# Optional global override, set by pipeline.py from --text-column.
FORCED_COLUMN = None


def doc_id(source_id, fname, idx):
    return hashlib.sha1(f"{source_id}|{fname}|{idx}".encode()).hexdigest()[:16]


def _sangraha(row):
    return row.get("text")


def _rvv_row(row):
    return row.get("hi_en")


def _cmu(row):
    tr = row.get("translation")
    if isinstance(tr, str):
        try:
            tr = ast.literal_eval(tr)
        except (ValueError, SyntaxError):
            return None
    if isinstance(tr, dict):
        return tr.get("hi_en")
    return None


def _longest_str(value, depth=0):
    """Longest string anywhere in a value, recursing into dicts/lists.
    HF datasets commonly nest text ({"translation": {"hi_en": ...}}),
    so a non-recursive extractor silently drops whole files."""
    if depth > 6:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        strs = [_longest_str(v, depth + 1) for v in value.values()]
    elif isinstance(value, list):
        strs = [_longest_str(v, depth + 1) for v in value]
    else:
        return None
    strs = [s for s in strs if s]
    return max(strs, key=len) if strs else None


def _generic(row):
    """Unknown schema: longest string value in the row (handles nested
    dict/list columns, which is how HF datasets often store translations)."""
    best = None
    for v in row.values():
        s = _longest_str(v)
        if s is not None and (best is None or len(s) > len(best)):
            best = s
    return best


def _forced(row):
    v = row.get(FORCED_COLUMN)
    return v if isinstance(v, str) else _longest_str(v)


def _pick(source_id):
    """Precise extractor for known sources; generic for anything else."""
    if FORCED_COLUMN:
        return _forced
    if "sangraha" in source_id:
        return _sangraha
    if "cmu" in source_id:
        return _cmu
    if "rvv" in source_id or "hinglish" in source_id:
        return _rvv_row
    return _generic


def iter_parquet(path, source_id, extractor=None):
    """Stream (doc_id, text|None) from a parquet file."""
    if extractor is None:
        extractor = _pick(source_id)
    pf = pq.ParquetFile(path)
    idx = 0
    for batch in pf.iter_batches(batch_size=1000):
        for row in batch.to_pylist():
            try:
                text = extractor(row)
            except Exception:
                text = None
            if text is None and extractor is not _generic:
                # defensive: a known-source extractor that misses (schema
                # drift, renamed column) must not silently drop every row
                try:
                    text = _generic(row)
                except Exception:
                    text = None
            if text is not None and not isinstance(text, str):
                text = None
            yield doc_id(source_id, os.path.basename(path), idx), text
            idx += 1


def iter_jsonl(path, source_id):
    """Stream from .jsonl / .json / .jsonl.gz: longest string per line."""
    opener = gzip.open if path.endswith(".gz") else open
    idx = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            text = None
            try:
                obj = json.loads(line)
                if FORCED_COLUMN and isinstance(obj, dict):
                    text = _longest_str(obj.get(FORCED_COLUMN))
                else:
                    text = _longest_str(obj)
            except Exception:
                text = None
            yield doc_id(source_id, os.path.basename(path), idx), text
            idx += 1


def iter_lines(path, source_id):
    """Plain text: one document per line."""
    idx = 0
    with open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            yield doc_id(source_id, os.path.basename(path), idx), line
            idx += 1


def iter_csv(path, source_id):
    """CSV/TSV: one document per row, longest text cell (skips the header
    row when it looks like a header)."""
    import csv
    delim = "\t" if path.lower().endswith(".tsv") else ","
    idx = 0
    with open(path, "rt", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter=delim)
        for row in reader:
            cells = [c for c in row if isinstance(c, str)]
            text = max(cells, key=len) if cells else None
            if idx == 0 and text and text.strip().lower() in {
                    "text", "content", "sentence", "body", "doc"}:
                idx += 1
                continue  # header row
            yield doc_id(source_id, os.path.basename(path), idx), text
            idx += 1


def iter_file(path, source_id):
    """Dispatch on extension. Used for both known and unknown files."""
    name = os.path.basename(path).lower()
    if name.endswith(".parquet"):
        yield from iter_parquet(path, source_id)
    elif name.endswith((".jsonl", ".json", ".json.gz")):
        yield from iter_jsonl(path, source_id)
    elif name.endswith((".csv", ".tsv")):
        yield from iter_csv(path, source_id)
    else:
        yield from iter_lines(path, source_id)
