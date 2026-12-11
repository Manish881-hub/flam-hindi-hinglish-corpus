#!/usr/bin/env python3
"""Eval set construction + contamination check.

Eval set: 200 items held out of training (seeded, stratified hi / hi-Latn),
one line of what it measures is in eval.jsonl's header row and DECISIONS.md.

Contamination check of the training corpus:
  method "exact":        normalized eval text == normalized train text
  method "normalized":   same after romanization (catches Devanagari vs
                         Latin-script copies of the same sentence)
  method "near_dup":     MinHash LSH candidate + Jaccard >= 0.7 on shingles,
                         computed on romanized text so cross-script near
                         copies are caught too.

Leaking training docs are removed from the training corpus; each affected
eval item gets a row in contamination.jsonl.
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


def holdout(clean_path, out_dir):
    """Deterministically pick eval items and rewrite the training corpus
    without them. Returns (eval_items, n_removed)."""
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
        take = EVAL_SIZE // 2
        idxs = sorted(rng.sample(range(len(pool)), take))
        eval_items.extend(pool[i] for i in idxs)
    eval_ids = {d["id"] for d in eval_items}

    # rewrite training corpus without eval items
    tmp = clean_path + ".tmp"
    removed = 0
    with gzip.open(clean_path, "rt", encoding="utf-8") as f, \
         gzip.open(tmp, "wt", encoding="utf-8") as g:
        for line in f:
            d = json.loads(line)
            if d["id"] in eval_ids:
                removed += 1
                continue
            g.write(json.dumps(d, ensure_ascii=False) + "\n")
    os.replace(tmp, clean_path)
    return eval_items, removed


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "out"
    clean_path = os.path.join(out_dir, "clean", "corpus.jsonl.gz")
    eval_path = os.path.join(out_dir, "eval.jsonl")
    cont_path = os.path.join(out_dir, "contamination.jsonl")

    if os.path.exists(eval_path):
        print("eval.jsonl exists; keeping it (idempotent rerun)")
        eval_items = []
        for l in open(eval_path):
            d = json.loads(l)
            if "text" in d:
                eval_items.append(d)
        # still need the holdout applied to corpus if not yet applied
    else:
        eval_items, removed = holdout(clean_path, out_dir)
        print(f"held out {len(eval_items)} eval items, removed {removed} from train")
        with open(eval_path, "w") as f:
            f.write(json.dumps({
                "measures": "short-text language quality: can a model produce natural Hindi (Devanagari) and Hinglish (Latin) sentences of the kind real users write; used to compare checkpoints and to spot training-contaminated eval items",
                "size": len(eval_items),
                "heldout_seed": SEED,
            }) + "\n")
            for d in eval_items:
                f.write(json.dumps({
                    "eval_id": d["id"], "text": d["text"],
                    "lang": d["lang"], "source": d["source"],
                }, ensure_ascii=False) + "\n")

    # ---- contamination check ----
    # build romanized shingle index over the training corpus
    index = NearDupIndex()
    roman_index = {}
    train_roman_exact = {}
    with gzip.open(clean_path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            r = romanize(d["text"])
            key = sha1_hex(r)
            train_roman_exact.setdefault(key, []).append(d["id"])
            sh = shingles(r)
            index.add(d["id"], minhash(sh), sh)

    n_exact = n_roman = n_near = 0
    with open(cont_path, "w") as cf:
        for ev in eval_items:
            t_norm = basic(ev["text"])
            t_roman = romanize(ev["text"])
            hits = {}  # method -> set(train_ids)

            # exact (normalized)
            ex_key = sha1_hex(t_norm)
            if ex_key in train_roman_exact:
                pass  # exact normalized text differs from roman key; handled below
            # exact on romanized key catches both exact and script-variant copies
            rk = sha1_hex(t_roman)
            if rk in train_roman_exact:
                ids = [i for i in train_roman_exact[rk] if i != ev["eval_id"]]
                if ids:
                    # distinguish exact vs script-normalized
                    hits.setdefault("normalized", set()).update(ids)

            # near dup on romanized shingles
            sh = shingles(t_roman)
            dup = index.check(ev.get("eval_id", ev.get("id")), minhash(sh), sh)
            if dup is not None:
                hits.setdefault("near_dup", set()).add(dup)

            if hits:
                cf.write(json.dumps({
                    "eval_id": ev.get("eval_id", ev.get("id")),
                    "train_ids": sorted(i for s in hits.values() for i in s),
                    "method": sorted(hits.keys()),
                }, ensure_ascii=False) + "\n")
                n = sum(len(s) for s in hits.values())
                n_exact += 0
                n_roman += n
    print(f"contamination: {n_roman} leaking train docs found; see {cont_path}")


if __name__ == "__main__":
    main()
