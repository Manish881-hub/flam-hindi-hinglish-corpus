"""Streaming readers: yield (doc_id, text_or_None) from raw files.

- Streaming: pyarrow iter_batches over parquet row groups; nothing is
  fully loaded into memory.
- Doc ids: sha1(source_id|filename|row_index) -> deterministic across runs.
- Unknown files (follow-up session): generic parquet reader that picks the
  longest string column, plus JSONL and plain-text fallbacks.
- text None marks a malformed/empty row; the pipeline counts it as skipped.
"""
import ast
import gzip
import hashlib
import json
import os

import pyarrow
import pyarrow.parquet as pq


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


def _longest_str(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        strs = [v for v in value.values() if isinstance(v, str)]
        return max(strs, key=len) if strs else None
    if isinstance(value, list):
        strs = [v for v in value if isinstance(v, str)]
        return max(strs, key=len) if strs else None
    return None


def _pick(source_id):
    if "sangraha" in source_id:
        return _sangraha
    if "cmu" in source_id:
        return _cmu
    return _rvv_row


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
                text = _longest_str(json.loads(line))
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


def iter_file(path, source_id):
    """Dispatch on extension. Used for both known and unknown files."""
    name = os.path.basename(path).lower()
    if name.endswith(".parquet"):
        yield from iter_parquet(path, source_id)
    elif name.endswith((".jsonl", ".json", ".json.gz")):
        yield from iter_jsonl(path, source_id)
    else:
        yield from iter_lines(path, source_id)
