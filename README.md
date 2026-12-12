# Flam Data Assignment — Hindi + Hinglish corpus pipeline

Offline, deterministic, resumable curation pipeline producing a clean
Hindi (Devanagari) + Hinglish (Latin-script) training corpus from three
public, permissively-licensed sources, with a per-document ledger, eval
holdout, cross-script contamination control, and a TypeSafe AI (Jev)
judgment layer that audits every judgment call. All Jev judgments are kept
locally in `judgments/jev_state.jsonl`.

## Quickstart

```bash
# 0. environment (Python 3.10+)
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1. download raw data (~390MB, records sha256 + license per file)
./download.sh raw

# 2. run the offline pipeline (~7 min on 4 cores / 8GB RAM)
./run.sh raw out

# 3. eval holdout + cross-script contamination scan (~6 min)
.venv/bin/python src/eval.py out

# 4. 1,000-row sample
.venv/bin/python src/sample.py out
```

Final corpus: **313,752 docs** (171,121 Hindi Devanagari + 142,631 Hinglish)
from 372,885 input docs across 3 sources.

`run.sh` calls `.venv/bin/python`, so create the venv at the repo root as
shown above. Only `numpy` and `pyarrow` are needed for the pipeline itself;
`typesafe-sdk` is used solely by the optional Jev layer.

Running on an unseen file needs no code changes (generic extractor handles
unknown schemas and nested columns); force a column with
`./run.sh raw out --text-column NAME`.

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
`deliverables/`, plus two review aids so the corpus and ledger can be read
**without running anything**:

| file | contents |
|---|---|
| `deliverables/sample.jsonl` | the 1,000-row corpus sample, plain text (renders on GitHub) |
| `deliverables/ledger_sample.jsonl` | 4,100 ledger rows, stratified so every `stage`/`reason` is represented (2,000 kept + up to 300 per drop reason) |
| `deliverables/eval.jsonl` | the 200-item eval set |
| `deliverables/contamination.jsonl` | leak report (empty on this run — see DECISIONS.md §5 for the positive control proving the check works) |
| `deliverables/manifest.json` | sources, thresholds, funnel counts |

Ledger row shape: `{id, source, status, stage, reason, dup_of}`. `status` is
`kept` or `dropped`; `stage` names the stage that decided; `reason` is the
specific rule; `dup_of` points at the kept doc for duplicates.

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
.venv/bin/python src/jev_bench.py raw out        # benchmarks B1-B4
```

Every judgment is appended to `judgments/jev_state.jsonl` (content-hash
keyed, so reruns never re-bill) and summarised in
`judgments/jev_judgments.json` and `judgments/jev_bench.json`.

**What the audit actually changed** (details in DECISIONS.md):

| finding | action |
|---|---|
| `too_short` false-positive rate 1.0 | MIN_CHARS 30→20, which exposed an 18:1 language bias in the length filter |
| 21 langid disagreements, pipeline right in 2 | Hindi postpositions as strong markers + vocabulary from the adjudicated cases → **1 disagreement** |
| J=0.714 pairs judged *distinct* (Wednesday vs Tuesday), J≥0.75 *duplicates* | near-dup threshold 0.70 → **0.75** |
| `en` bucket: 60% agreement, noul 0.515 | English labelled but not emitted (scope call, cost documented) |

Benchmarks (`jev_bench.py`): B1 corpus quality per language, B2 the
MIN_CHARS decision A/B, B3 eval-set quality distribution, B4 langid
disagreement adjudication.

## Layout

```
download.sh  run.sh          entrypoints (offline)
src/pipeline.py              streaming stages: normalize → langid → filter → PII → dedup
src/langid.py                hi / hi-Latn / en / other (script + token rules)
src/filters.py               quality filters + Indian PII redaction
src/dedup.py                 exact sha1 + MinHash/LSH near-dup (J≥0.7, exact-verified)
src/eval.py                  eval holdout + exact/normalized/near contamination
src/jev_judge.py             TypeSafe judgment layer (local state in judgments/)
src/jev_bench.py             Jev benchmarks B1-B4 (quality, decisions, evals)
src/repair.py                crash-repair for torn gzip/ledger
judgments/                   Jev local judgment state + report (committed)
DECISIONS.md                 the judgment calls, with evidence
```

See `DECISIONS.md` for sources/licenses, the funnel, threshold
justification with borderline pairs, measured filter false-positive rates,
contamination method, the 2TB scaling answer, and time spent.
