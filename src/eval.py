#!/usr/bin/env python3
"""Eval set construction + contamination check + leak removal.

Eval set: 200 items held out of training (seeded, stratified hi / hi-Latn).
What it measures is recorded in eval.jsonl's header row and DECISIONS.md.

Contamination check of the training corpus, three methods:
  exact:       normalized eval text == normalized train text
  normalized:  same after romanization (catches Devanagari vs Latin-script
               copies of the same sentence)
  near_dup:    MinHash LSH candidate + Jaccard >= 0.7 on shingles, computed
               on romanized text so cross-script near copies are caught too.

Leaking training docs are removed from the training corpus; each affected
eval item gets a row in contamination.jsonl. Idempotent: rerunning keeps
eval.jsonl, re-checks, and only rewrites the corpus if anything changed.
"""
import gzip
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import basic, romanize            # noqa: E402
from dedup import NearDupIndex, minhash, shingles, sha1_hex  # noqa: E402

EVAL_SIZE = 200
SEED = 20261211


def holdout(clean_path):
    """Deterministically pick eval items from the training corpus.
    Returns eval_items; corpus on disk is NOT changed."""
    by_lang = {"hi": [], "hi-Latn": []}
    with gzip.open(clean_path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["lang"] in by_lang:
                by_lang[d["lang"]].append(d)
    rng = random.Random(SEED)
    eval_items = []
    for lang in ("hi", "hi-Latn"):
        pool = by_lang[lang]
        # Cap the holdout at a FRACTION of the pool, not the whole pool.
        # On a small follow-up file (50-100 rows) taking min(200, len) would
        # swallow every kept doc and leave clean/ empty. At most 1/5 of a
        # language's docs are held out, and at least one doc is always left
        # in the training corpus.
        take = min(EVAL_SIZE // 2, max(1, len(pool) // 5))
        if len(pool) - take < 1:
            take = max(0, len(pool) - 1)
        if take <= 0:
            continue
        idxs = sorted(rng.sample(range(len(pool)), take))
        eval_items.extend(pool[i] for i in idxs)
    return eval_items


def rewrite_without(clean_path, exclude_ids):
    """Rewrite the corpus skipping docs whose id is in exclude_ids.
    Returns number of rows removed."""
    tmp = clean_path + ".tmp"
    removed = 0
    with gzip.open(clean_path, "rt", encoding="utf-8") as f, \
         gzip.open(tmp, "wt", encoding="utf-8") as g:
        for line in f:
            d = json.loads(line)
            if d["id"] in exclude_ids:
                removed += 1
                continue
            g.write(json.dumps(d, ensure_ascii=False) + "\n")
    os.replace(tmp, clean_path)
    return removed


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "out"
    clean_path = os.path.join(out_dir, "clean", "corpus.jsonl.gz")
    eval_path = os.path.join(out_dir, "eval.jsonl")
    cont_path = os.path.join(out_dir, "contamination.jsonl")

    # ---- 1. eval set ----
    if os.path.exists(eval_path):
        print("eval.jsonl exists; keeping it (idempotent rerun)")
        eval_items = []
        for l in open(eval_path, encoding="utf-8"):
            d = json.loads(l)
            if "text" in d:
                eval_items.append(d)
    else:
        eval_items = holdout(clean_path)
        eval_ids = {d["id"] for d in eval_items}
        removed = rewrite_without(clean_path, eval_ids)
        print(f"held out {len(eval_items)} eval items, "
              f"removed {removed} from train")
        with open(eval_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "measures": (
                    "short-text language quality: can a model produce natural "
                    "Hindi (Devanagari) and Hinglish (Latin) sentences of the "
                    "kind real users write; used to compare checkpoints and to "
                    "spot training-contaminated eval items"),
                "size": len(eval_items),
                "heldout_seed": SEED,
            }, ensure_ascii=False) + "\n")
            for d in eval_items:
                f.write(json.dumps({
                    "eval_id": d["id"], "text": d["text"],
                    "lang": d["lang"], "source": d["source"],
                }, ensure_ascii=False) + "\n")
    eval_ids = {ev.get("eval_id", ev.get("id")) for ev in eval_items}

    # ---- 2. contamination scan ----
    # index the training corpus: exact + romanized keys, plus LSH over
    # romanized shingles for cross-script near-dups.
    index = NearDupIndex()
    norm_map = {}     # sha1(normalized text) -> [train_id]
    roman_map = {}    # sha1(romanized text)  -> [(train_id, norm_sha)]
    train_has_eval = False
    with gzip.open(clean_path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["id"] in eval_ids:
                train_has_eval = True  # holdout was not applied (crash?)
            n = basic(d["text"])
            r = romanize(d["text"])
            norm_map.setdefault(sha1_hex(n), []).append(d["id"])
            roman_map.setdefault(sha1_hex(r), []).append((d["id"], sha1_hex(n)))
            sh = shingles(r)
            index.add(d["id"], minhash(sh), sh)

    n_hits = {"exact": 0, "normalized": 0, "near_dup": 0}
    leaked = set()
    with open(cont_path, "w", encoding="utf-8") as cf:
        for ev in eval_items:
            ev_id = ev.get("eval_id", ev.get("id"))
            t_norm = basic(ev["text"])
            t_roman = romanize(ev["text"])
            hits = {}

            for tid in norm_map.get(sha1_hex(t_norm), []):
                if tid != ev_id:
                    hits.setdefault("exact", set()).add(tid)

            for tid, tnk in roman_map.get(sha1_hex(t_roman), []):
                if tid != ev_id and tnk != sha1_hex(t_norm):
                    # same romanized text but not the same normalized text
                    # => script-variant copy (Devanagari <-> Latin)
                    hits.setdefault("normalized", set()).add(tid)

            sh = shingles(t_roman)
            dup = index.check(ev_id, minhash(sh), sh)
            if dup is not None and dup != ev_id:
                hits.setdefault("near_dup", set()).add(dup)

            if hits:
                all_ids = set()
                for s in hits.values():
                    all_ids |= s
                leaked |= all_ids
                for m, s in hits.items():
                    n_hits[m] += len(s)
                cf.write(json.dumps({
                    "eval_id": ev_id,
                    "train_ids": sorted(all_ids),
                    "method": sorted(hits.keys()),
                }, ensure_ascii=False) + "\n")

    # ---- 3. remove leaks (and re-apply holdout if a crashed run left
    #         eval items inside the training corpus) ----
    exclude = leaked | (eval_ids if train_has_eval else set())
    if exclude:
        removed = rewrite_without(clean_path, exclude)
        print(f"removed {removed} rows from train "
              f"({len(leaked)} leaks, holdout re-applied: {train_has_eval})")
    print("contamination hits:", json.dumps(n_hits),
          f"; see {cont_path}")


if __name__ == "__main__":
    main()
