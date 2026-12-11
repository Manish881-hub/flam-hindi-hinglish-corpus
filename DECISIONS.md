# DECISIONS.md — Flam Data Curation Assignment

Hindi + Hinglish training-corpus pipeline. Everything in `run.sh` is offline,
deterministic and resumable. Judgment calls were audited with **Jev
(TypeSafe AI)**; every Jev judgment is stored locally in
`judgments/jev_state.jsonl` (content-addressed, append-only, committed to
this repo) and summarized in `judgments/jev_judgments.json`.

---

## 1. Sources

| source | what | license | docs pulled |
|---|---|---|---|
| `ai4bharat/sangraha` (verified Hindi split, one parquet shard) | Hindi news/wiki prose, Devanagari | CC-BY-4.0 | 174,763 |
| `rvv-karma/English-Hinglish` | Hinglish utterances (assistant-style commands) | Apache-2.0 | 189,102 |
| `festvox/cmu_hinglish_dog` | conversational Hinglish ( dog-training domain) | CC-BY-SA-3.0 | 9,020 |

Licenses recorded per source in `raw/SOURCES.json` together with sha256 of
every downloaded file; `download.sh` re-verifies them. Raw files are never
modified — all cleaning happens downstream.

**Total input: 372,885 documents from 3 sources** (requirement: ≥10k docs,
≥2 sources, ≥1k Hinglish — met with 145k Hinglish).

---

## 2. Funnel

```
372,885  docs in
 -6,444   langid        (not hi / hi-Latn / en)
 -8,896   quality filter (short, garbled, repetitive, markup-heavy)
-37,066   exact dedup   (sha1 of normalized+redacted text)
 -2,615   near dedup    (MinHash LSH, J >= 0.7, exact-Jaccard verified)
=317,864  kept → clean/corpus.jsonl.gz
           171,177 hi (Devanagari) + 145,000 hi-Latn + 1,687 en
```

Per-doc ledger with stage/reason/dup_of for every input doc: `ledger.jsonl`
(one row per doc, kept or dropped).

**The judgment-audited iteration.** The first full pass kept 299,760 docs.
The Jev filter-fairness audit (Section 4) measured false-positive rates per
drop reason and exposed two systematic over-drops: the mojibake rule
(`Â/Ã/�` ×2) was killing ~30k clean Hindi news docs that contained a
couple of stray Latin-1 bytes, and `MIN_CHARS=30` was deleting exactly the
short Hinglish commands ("Prague me kitni thand hai") that an assistant-
style corpus wants. After fixing those (`{3,}`, MIN_CHARS→20, MIN_WORDS→4,
langid wordlist gaps), a fresh run kept **317,864 docs (+18,104, +17,974 of
them Hinglish)**. Re-audit: eval-set language agreement 98%→99.5%, corpus
sample agreement 98.8%→100%.

---

## 3. Near-dup threshold — why J ≥ 0.7

Word 5-gram shingles, MinHash (96 perms) + LSH (24 bands × 4 rows),
candidate pairs then verified with exact Jaccard on shingle-hash arrays.
First document of a cluster (deterministic input order) is kept; later ones
get `dup_of`.

The threshold trades collapse-of-paraphrase against false merges. With
k=5 shingles, a 1-word edit in an n-word doc gives J ≈ (n−9)/(n+1):
at n=13 J≈0.29 (kept as distinct — fine, it *is* substantially different at
that length), at n≈48 J≈0.87 (collapsed). J=0.7 sits at the knee:
template-variants (the rvv corpus is literally En→Hinglish paraphrase
pairs) collapse, unrelated text never comes close.

Three borderline pairs from the actual drops, with Jev's judgment (all six
audited borderline pairs ruled "duplicates"; the full set is in
`judgments/jev_judgments.json`):

| J | A | B | Jev verdict |
|---|---|---|---|
| 0.71 | "har Tuesday subah 9 bajhe ke liye alarm set kare please" | "Tuesday subah 9 bajhe ke liye alarm set kare" | duplicates |
| 0.75 | "kitne inches ki barf padne waali hai" | "aj kitne inches ki barf padne waali hai" | duplicates |
| 0.75 | "mujhe ghar ke liye sabse tez route khoje" | "ghar ke liye sabse tez route khoje" | duplicates |

Below the line, J≈0.3–0.6 pairs (shared boilerplate around different
content) are kept as distinct — that is the behavior we want, and the LSH
params (24×4 ⇒ candidate recall ≥ 0.5-Jaccard pairs) are consistent with
the verification threshold.

**Cross-script dups**: a Devanagari doc and its romanized twin have
near-zero shingle overlap, so the pipeline's dedup cannot see them. The
contamination pass (Section 5) romanizes both sides and catches exactly
these — 2 existed in the final corpus and were removed there. At scale I
would add a romanized-text exact-dedup key to the pipeline itself (Section 7).

---

## 4. Filters and their false positives (measured, not guessed)

Jev audited a sample of dropped docs per reason — "should this be in a
Hindi/Hinglish training corpus?" — giving a measured false-positive rate:

| drop reason | FP rate (before fix) | FP rate (after fix) | verdict |
|---|---|---|---|
| `garbled_encoding` | 0.75 (~30k docs!) | 0.60 | **fixed the big one** ({2,}→{3,}); remaining FPs are news with genuine encoding dust |
| `too_short` | 1.00 | 1.00 | "Prague me kitni thand hai" (26 ch) judged keepable; now MIN_CHARS=20. Residual FP: 16-char docs like "kya aj dhoop hai" — accepted tension, next stop is per-language cutoffs |
| `too_few_words` | 0.50 | 0.60 | 4-word commands recovered (MIN_WORDS 5→4) |
| `high_word_repetition` | 0.80 | 0.80 | repeats over *content* words (stopwords excluded) after the first audit found Hindi function words (hai/ke/ki) false-flagging legit news; remaining FPs are Sanskrit verse (Gita shlokas), which is repetitive by nature |
| `langid:lang_other` | 1.00 | 1.00 | "sabhi alarms dikhao" is Hinglish; wordlist gaps (dikhao, sabhi, soona, laage added, ~540 docs recovered). Round 2 still finds "Sabse best route dhundh do" (dhundh/sabse) — **wordlist LID is whack-a-mole; at scale use a statistical LID (fastText-style) and keep the rules as backoff** |

Concrete FP examples (before → after): see `judgments/jev_judgments.json`
`filter_audit[].false_positives`.

This section is the core of why Jev is in the loop: the audit turned
"which filters do you *suspect* produce FPs" into measured rates, and the
funnel delta (+18k docs) proves the fixes.

---

## 5. Eval set and contamination

**Eval set** (`eval.jsonl`, 200 items): 100 hi + 100 hi-Latn, seeded
stratified sample held out *before* anything else touches the corpus.
What it measures (also in the file's header record): short-text language
quality — can a model produce natural Hindi (Devanagari) and Hinglish
(Latin) sentences of the kind real users write; used for checkpoint
comparison and contamination control.

**Jev judgment of the eval items**: language agreement 99.5%
(1 disagreement is a Jev miss — clear Devanagari text it called hi-Latn);
mean naturalness noul 0.722; 20 items flagged low-quality
(`eval_quality.rejected`), e.g. Sangraha boilerplate fragments
("शॉर्टकटः मतभेद, समानता, समानता गुणांक…") — these are **rejected eval
candidates**; they stay in the file (they are legitimate held-out training
text) but would be excluded if the eval set were hand-curated.

**Contamination check** (`contamination.jsonl`), three methods against the
training corpus:
1. *exact*: sha1 of normalized eval text vs normalized train text — 0 hits
2. *normalized*: sha1 of **romanized** text — catches Devanagari↔Latin
   script-variant copies — **2 hits**
3. *near_dup*: LSH + J≥0.7 on romanized shingles — the same 2 pairs

The 2 hits are exactly the cross-script case: the same sentence exists in
Sangraha (Devanagari) and in rvv (romanized). Both leaking train rows were
removed from the training corpus; the eval items stay held out.

---

## 6. Reproducibility

- `download.sh` → fixed URLs, sha256 recorded per file (`raw/SOURCES.json`);
  raw data is never mutated.
- `run.sh raw out` → deterministic: doc ids = sha1(source|file|row-index),
  fixed hash seeds, sorted file order, first-of-cluster kept. Rerun on the
  same raw dir produces byte-identical clean output.
- **Kill/restart-safe**: the ledger is append-only with per-file `.done`
  markers; a killed run resumes without duplicate rows. A kill can tear the
  trailing gzip/ledger line — `src/repair.py out` salvages complete rows and
  re-queues half-written docs atomically (idempotent), then rerun resumes.
  (This got exercised a lot on a memory-tight machine; the final index
  stores shingle *hashes* (int64) not strings, 0.3GB vs 5GB, and vectorized
  minhash is bit-identical to the reference loop so decisions never shift.)
- PII redaction verified on the output: 333 `<PHONE>`, 118 `<EMAIL>`,
  22 `<AADHAAR>`, 2 `<PAN>` placeholders present; years/pincodes/OTPs
  survive by construction (regexes require 10-digit Indian mobile shapes,
  grouped 4-4-4 Aadhaar, structured PAN).

## 7. If the raw dump were 2TB

Same code, three changes:
1. **Shard everything.** One parquet shard per worker; the ledger and
   clean output are append-only JSONL, so N workers write independent
   shards; manifests merge trivially (they're per-shard).
2. **Exact dedup** stays as-is (sha1 in a RocksDB/DuckDB set instead of a
   dict). **Near-dedup** moves from an in-memory LSH to a persistent
   banding table (parquet keyed by band-hash, joined per band); the scan
   cap already bounds verification cost.
3. **Cross-script dedup**: add the romanized sha1 as a second exact key
   (it caught 2 leaks here; at 2TB there will be thousands of
   Devanagari↔Latin mirror pairs).

Not scaled up: the LSH candidate scan is O(docs×hot-bucket) — the cap
(64/band) makes it linear, at the (documented, rare) risk of missing a dup
>64 entries deep in all 24 buckets. Jev/LLM auditing stays a sampled
judgment layer, not a per-doc dependency, so the pipeline remains offline.

## 8. What I skipped + time spent

Skipped / deliberately not done:
- Statistical LID (fastText) — script rules + calibrated wordlists pass
  the Jev audit at 99.5–100% agreement; the residual FP class is documented.
- Sentence-level PII (names/addresses) — token-level placeholders only,
  per the assignment's spec.
- Semantic/embedding dedup (FAISS) — MinHash+LSH with exact Jaccard
  verification is the right cost point at 2TB; embedding dedup is O(n²)
  unless you accept ANN misses anyway.
- Curating the 20 low-noul eval items out of the eval file (kept, flagged).

Time spent (fresh eyes, incl. debugging): ~6h total. Breakdown:
source verification + download ~45 min; pipeline v1 ~1.5h; eval +
contamination ~45 min; Jev judgment layer + the audit-driven fix cycle
(incl. a memory-wall rewrite of the dedup index and the crash-repair
tooling that the harness aborts forced) ~2.5h; this document ~30 min.
