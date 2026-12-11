# Flam Data Assignment — Hindi + Hinglish corpus pipeline

Offline, deterministic, resumable curation pipeline producing a clean
Hindi (Devanagari) + Hinglish (Latin-script) training corpus from three
public, permissively-licensed sources, with a per-document ledger, eval
holdout, cross-script contamination control, and a TypeSafe AI (Jev)
judgment layer that audits every judgment call. All Jev judgments are kept
locally in `judgments/jev_state.jsonl`.

## Quickstart

```bash
# 1. download raw data (~390MB, records sha256 + license per file)
./download.sh raw

# 2. run the offline pipeline (~7 min on 4 cores / 8GB RAM)
./run.sh raw out

# 3. eval holdout + cross-script contamination scan (~6 min)
.venv/bin/python src/eval.py out

# 4. 1,000-row sample
.venv/bin/python src/sample.py out
```

Outputs in `out/`:

| file | contents |
|---|---|
| `clean/corpus.jsonl.gz` | kept docs: `{id, text, lang, source}` |
| `ledger.jsonl` | every input doc: `{id, status, stage, reason, dup_of, source}` |
| `eval.jsonl` | 200 held-out eval items (header row states what it measures) |
| `contamination.jsonl` | eval items that leaked into train + method + train ids |
| `manifest.json` | sources, thresholds, funnel counts |
| `sample.jsonl.gz` | deterministic stratified 1,000-row sample |

A copy of the eval set, sample, contamination report and manifest lives in
`deliverables/`.

## Crash recovery

`run.sh` is kill/restart-safe (append-only ledger + `.done` markers). If a
run is killed mid-write, run `python3 src/repair.py out` (salvages the torn
gzip/ledger atomically, re-queues half-written docs), then rerun
`./run.sh raw out` — it resumes without duplicate rows.

## Jev (TypeSafe AI) judgment layer — optional, not part of run.sh

The assignment requires `run.sh` to work offline, so the deterministic
pipeline never calls the network. Judgment calls (language labels, filter
fairness, dedup-threshold borderline pairs, eval quality, corpus quality)
are audited by Jev in a separate pass:

```bash
export TYPESAFE_API_KEY=...   # required only for fresh judgments
.venv/bin/python src/jev_judge.py raw out        # calls Jev on misses
.venv/bin/python src/jev_judge.py raw out --offline   # replay from local state only
```

Every judgment is appended to `judgments/jev_state.jsonl` (content-hash
keyed, so reruns never re-bill) and summarized in
`judgments/jev_judgments.json`. The audit drove two real pipeline fixes
(see DECISIONS.md §4): a mojibake rule that was deleting ~30k clean Hindi
news docs, and a min-length cutoff that deleted short Hinglish commands.
Funnel delta from the fixes: 299,760 → 317,864 kept docs.

## Layout

```
download.sh  run.sh          entrypoints (offline)
src/pipeline.py              streaming stages: normalize → langid → filter → PII → dedup
src/langid.py                hi / hi-Latn / en / other (script + token rules)
src/filters.py               quality filters + Indian PII redaction
src/dedup.py                 exact sha1 + MinHash/LSH near-dup (J≥0.7, exact-verified)
src/eval.py                  eval holdout + exact/normalized/near contamination
src/jev_judge.py             TypeSafe judgment layer (local state in judgments/)
src/repair.py                crash-repair for torn gzip/ledger
judgments/                   Jev local judgment state + report (committed)
DECISIONS.md                 the judgment calls, with evidence
```

See `DECISIONS.md` for sources/licenses, the funnel, threshold
justification with borderline pairs, measured filter false-positive rates,
contamination method, the 2TB scaling answer, and time spent.
