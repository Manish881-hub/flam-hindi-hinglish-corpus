# DECISIONS.md — Flam Data Curation Assignment

Hindi + Hinglish training-corpus pipeline. `run.sh` is offline, deterministic
and resumable. Judgment calls were audited with **Jev (TypeSafe AI)**; every
judgment is stored locally in `judgments/jev_state.jsonl` (content-addressed,
append-only, committed) and summarised in `judgments/jev_judgments.json` and
`judgments/jev_bench.json`. **2,118 judgments** were made across the audit
rounds; `--offline` replays both reports with no network.

Every number below is reproducible from the committed artifacts. Where a
number is uncertain I say so.

---

## 1. Sources

| source | what | license | docs |
|---|---|---|---|
| `ai4bharat/sangraha` (verified Hindi, one parquet shard) | Hindi news/wiki prose, Devanagari | CC-BY-4.0 | 174,763 |
| `rvv-karma/English-Hinglish` | Hinglish utterances (assistant-style commands) | Apache-2.0 | 189,102 |
| `festvox/cmu_hinglish_dog` | conversational Hinglish | CC-BY-SA-3.0 | 9,020 |

Licenses + sha256 per file in `raw/SOURCES.json`, re-verified by
`download.sh`. Raw data is never modified.

**Input: 372,885 docs from 3 sources** (requirement: ≥10k docs, ≥2 sources,
≥1k Hinglish — met with 143,957 Hinglish).

---

## 2. Funnel (from `out/ledger.jsonl`, one row per input doc)

```
372,885  in
 -7,611  langid: lang_other            (not hi / hi-Latn / en)
 -2,399  langid: lang_en_out_of_scope  (English: labelled, out of scope — §6)
 -7,977  filter: too_short
 -320    filter: too_few_words
 -297    filter: high_word_repetition
 -25     filter: too_long
 -5      filter: garbled_encoding
 -2      filter: low_alpha_ratio
-36,766  dedup_exact
 -2,234  dedup_near (J >= 0.75, exact-Jaccard verified)
=315,249 kept
```

Then the eval holdout removes 200 → **`out/clean/corpus.jsonl.gz` = 315,049
docs: 171,092 hi (Devanagari) + 143,957 hi-Latn.** (The 200-doc gap between
ledger `kept` and corpus rows is the eval holdout, by design.)

---

## 3. Near-dup threshold: J >= 0.75, set from Jev evidence

Word 5-gram shingles, MinHash 96 perms, LSH 24 bands × 4 rows (candidate
recall ≈ 0.999 at J=0.75), candidates verified with exact Jaccard on
shingle-hash arrays. First doc of a cluster is kept; later ones get `dup_of`.

**The threshold was not chosen by intuition.** I audited borderline pairs
straddling it and asked Jev whether each pair was the same content. Two
rounds:

*Round 1 (threshold 0.70), 6 pairs audited:*

| J | A | B | Jev |
|---|---|---|---|
| 0.714 | "**Wednesdays** ko subah 9 bajhe ke liye alarm set kare" | "**Tuesdays** ko subah 9 bajhe ke liye alarm set kare" | **distinct** |
| 0.714 | "trip ke liye pack karne ke liye reminder banaye" | "**bill ko** trip ke liye pack karne ke liye reminder banaye" | **distinct** |
| 0.750 | "5 pm aur 6 pm ke liye alarm set kare" | "**Tuesday ke** 5 pm aur 6 pm ke liye alarm set kare" | duplicates |
| 0.800 | "doctor ke appointment ke liye reminder set karen" | "**mere** doctor ke appointment ke liye reminder set karen" | duplicates |
| 0.800 | "subha 6 baje ke liye alarm set karen" | "**kal** subha 6 baje ke liye alarm set karen" | duplicates |
| 0.833 | "har Tuesday dopahar 2 baje..." | "Tuesday dopahar 2 baje..." | duplicates |

Both pairs at 0.714 were judged **distinct** — and they matter: Wednesday vs
Tuesday is a different alarm. Every pair at ≥0.75 was judged duplicates.
That is a clean split, so I raised the threshold to **0.75**.

*Round 2 (threshold 0.75), 6 pairs audited:* 5 duplicates, 1 distinct —
"sham 4 bajhe ke liye alarm set kare" vs "**Weekdays** sham 4 bajhe ke liye
alarm set kare". So the split is not perfect: an additive qualifier that
changes meaning can still land at J=0.80.

**Residual risk, stated plainly:** at 0.75 a short template doc that differs
by one meaning-bearing token ("Weekdays", "Tuesday") can still be merged.
I accept it because (a) such pairs are rare in this corpus, and (b) the
alternative — raising the threshold further — keeps thousands of true
near-copies, which is the worse error for a training set. Raising it from
0.70 to 0.75 kept 376 extra docs (near-dup drops 2,610 → 2,234).

**Cross-script duplicates are invisible to this stage**: a Devanagari doc and
its romanized twin share almost no shingles. The contamination pass (§5)
romanizes both sides and catches them.

---

## 4. Filters: measured false-positive rates

Jev audited a sample of dropped docs per reason ("should this be in a
Hindi/Hinglish corpus?"). **Caveat: n=10 per reason, so each doc is 10
percentage points — these are coarse.** They are still enough to rank the
problems and to catch systematic over-drops.

| drop reason | FP rate | reading |
|---|---|---|
| `high_word_repetition` | 1.0 | **worst.** Repetition is measured over content words (stopwords excluded) after the first audit found Hindi function words (hai/ke/ki) false-flagging legit news. Remaining FPs are Sanskrit verse (Gita shlokas) and list-like news — repetitive by nature |
| `lang_other` | 1.0 | wordlist LID still misses forms ("Sabse best route dhundh do"). **Wordlist LID is whack-a-mole; at scale use statistical LID (fastText) with these rules as backoff** |
| `too_short` | 0.9 | 20–29 char Hinglish commands are mostly keepable; MIN_CHARS is now 20 and the residual FPs are 16–19 char ones |
| `too_few_words` | 0.7 | 4-word utterances recovered by MIN_WORDS 5→4; residual are 2–3 word fragments |
| `lang_en_out_of_scope` | 0.4 | 40% of dropped-English docs are judged keepable — see §6, this is the cost of the scope call |
| `too_long` | 0.1 | fine |

**The audit changed the pipeline twice.** Round 1 found `too_short` at FP 1.0
and `lang_other` at FP 1.0. Acting on it:

- `MIN_CHARS` 30 → 20. This was the single biggest data decision, and it
  exposed a **language bias**: of the 30,155 docs in the 20–29 char band,
  **30,935 were Hinglish vs 1,735 other (~18:1)**. A length filter is not
  language-neutral — Hinglish utterances are short commands, Hindi news is
  long prose. A "reasonable" min-length silently deletes one language.
- `MIN_WORDS` 5 → 4, mojibake `{2,}` → `{3,}` (the old rule killed docs with
  two stray Latin-1 bytes; measured impact is small — 3 docs in the final
  corpus — so I do not overclaim it).

**Benchmark B2** then tested the MIN_CHARS decision directly, A/B on
Hinglish only (so language mix cannot confound it): docs in the recovered
20–29 char band vs a 30–39 char control band, 60 judged each.

| band | pool | keep-rate |
|---|---|---|
| recovered 20–29 | 30,155 | 93.3% |
| control 30–39 | 45,385 | 96.7% |

Δ = −3.4pp. **At n=60 the 95% interval on a ~95% rate is roughly ±5.6pp, so
this difference is inside the noise floor: no measurable difference.** The
recovered band is as keepable as the control, which is what justifies keeping
it. I am not claiming the recovered docs are *better*, only that they are not
junk.

---

## 5. Eval set and contamination

**Eval set** (`eval.jsonl`, 200 items): 100 hi + 100 hi-Latn, seeded
stratified holdout taken before anything else touches the corpus. What it
measures (also in the file's header row): short-text language quality — can a
model produce natural Hindi (Devanagari) and Hinglish (Latin) sentences of the
kind real users write; used for checkpoint comparison and contamination
control.

**Jev judgment of the eval items** (`jev_judgments.json → eval_quality`):
200 judged, language agreement **98.5%**, mean naturalness **0.710**,
20 items flagged below noul 0.5. Those 20 are the **rejected eval
candidates** — e.g. Sangraha boilerplate fragments
("शॉर्टकटः मतभेद, समानता, समानता गुणांक…"). They stay in the file (they are
legitimate held-out training text) but would be excluded from a hand-curated
eval set. Benchmark B3 over the same 200: mean 0.710, median 0.77, p10 0.42,
15.5% below 0.5 — the tail is real, not a handful of outliers.

**Contamination check** (`contamination.jsonl`), three methods against the
training corpus:
1. *exact* — sha1 of normalized eval text vs normalized train text
2. *normalized* — sha1 of **romanized** text, which catches Devanagari↔Latin
   script-variant copies
3. *near_dup* — LSH + J≥0.75 on romanized shingles

**Result on the final run: 0 leaks.** A zero is only meaningful if the check
works, so I ran a **positive control**: take a real Devanagari corpus doc,
romanize it to make a Latin-script twin, and confirm detection. The romanized
keys are identical and romanized shingle Jaccard = 1.0, so a cross-script twin
*is* caught. The 0 means "no leaks in this eval sample", not "broken check".

An earlier run of the same pipeline (different eval sample, threshold 0.70)
found **2** such cross-script leaks, which were removed from training. So the
mechanism has fired on real data; this sample simply has none.

---

## 6. The `en` scope call

`langid` labels `en`, but the corpus does not emit it (`KEEP_EN = False`).
Reasoning: the deliverable is a Hindi + Hinglish corpus; the `en` bucket was
**2,399 docs (0.6%)** and the Jev benchmark scored it at **60% language
agreement and mean naturalness 0.515** — it was a mislabel/low-quality sink,
not useful data.

**The cost, stated honestly:** the filter audit puts `lang_en_out_of_scope`
at FP 0.4 — 40% of the docs dropped as English were judged keepable. Those
are almost certainly code-mixed Hinglish that my rules still mislabel as
English. So this call trades ~1,000 potentially-usable docs for a clean,
in-scope corpus. I made the call and wrote it down rather than shipping a
bucket I could not defend.

---

## 7. Language ID: three audit rounds, 21 → 1 disagreements

The `en`/`hi-Latn` boundary was the hardest part, and Jev drove every fix.
Benchmark B4 asks Jev to adjudicate every pipeline-vs-Jev disagreement with a
**second, differently-framed question** ("ignore loanwords; what is the
dominant language?") so a single call's noise cannot decide it.

| round | disagreements | pipeline right | Jev right |
|---|---|---|---|
| 1 (before fixes) | 21 | 2 | 19 |
| 2 (postpositions as strong markers) | 21 | 2 | 19 |
| 3 (vocabulary from the adjudicated cases) | **1** | 0 | 1 |

The root cause was that English content words outvoted Hindi *grammar*:
"David **ko** puche how the roads are in Minneapolis" scored `en` because
`how/the/are/in` outnumbered `ko`. Fix: standalone Hindi postpositions and
core verb forms (`ko, ki, ke, ka, se, bhi, hai, hain, tha, thi, gaya, rahi,
kijiye, kesa, agar, jaoon, paida, aati, karden, khud, aap, dubara, dheeli`…)
are single-hit strong markers — English never produces them. I also removed
English-ambiguous words from the Hinglish list (`me, to, is, na, hi, par,
the`), which had been flipping English sentences to Hinglish.

**Residual, honest:** 2 known failure classes remain.
- **Concatenated tokens** — "KumarHum", "HueAap" (missing spaces in the
  source). Jev reads them; my tokenizer cannot.
- **A lone transliterated Hindi word with no function words** — "%s Ashamrth
  to launch". Needs statistical LID, not a wordlist.

Corpus-level agreement (B1, 50 per language): **hi 98%, hi-Latn 100%**.
Naturalness: hi mean 0.667 (24% below 0.5), hi-Latn mean 0.745 (12% below
0.5). Hindi scores lower because Sangraha contains boilerplate and OCR-ish
news fragments; Hinglish is cleaner because it is conversational.

---

## 8. Reproducibility and failure handling

- `download.sh` → fixed URLs, sha256 per file, raw never mutated.
- `run.sh raw out` → deterministic: doc ids = sha1(source|file|row_index),
  fixed hash seeds, sorted file order, first-of-cluster kept. Rerunning on the
  same raw dir reproduces the same corpus **content** (gzip headers carry a
  timestamp, so the compressed bytes differ; the rows do not).
- **Kill/restart-safe**: append-only ledger + per-file `.done` markers; a
  killed run resumes without duplicate rows. A kill can tear the trailing
  gzip/ledger line, so `src/repair.py out` salvages complete rows and
  re-queues half-written docs, rewriting both files atomically (tmp + rename,
  fsync). It is idempotent. This was exercised repeatedly — the machine
  killed long runs many times during development, and every resume was clean.
- **Memory**: the dedup index stores int64 shingle *hashes* rather than
  string sets, and MinHash is vectorized. Measured: ~1,184 bytes/doc of index
  arrays ⇒ ~0.3 GB at 250k docs, versus ~5 GB for the string-set version that
  was dying on this 8 GB machine. Process RSS peaks around 2.6 GB (Python +
  parquet buffers + ledger id set). The vectorized MinHash is bit-identical to
  the reference per-shingle loop, so signatures and LSH bands — and therefore
  every dedup decision — are unchanged by the optimization.
- **PII redaction** verified on the output: 333 `<PHONE>`, 118 `<EMAIL>`,
  22 `<AADHAAR>`, 2 `<PAN>`. Years, prices, pincodes and OTPs survive by
  construction (the regexes require 10-digit Indian mobile shapes, grouped
  4-4-4 Aadhaar, or structured PAN).
- **Unseen files**: readers fall back to a generic extractor (longest string,
  recursing into nested dict/list columns) for unknown schemas, and a
  known-source extractor that misses falls back rather than dropping every
  row. `--text-column NAME` forces a column. Verified on: an unknown source
  with a `content` column, nested JSON (`{"payload":{"body":...}}`), and a
  known source whose column was renamed.

## 9. If the raw dump were 2TB

Same code, three changes:
1. **Shard.** One parquet shard per worker; ledger and clean output are
   append-only JSONL, so N workers write independent shards and manifests
   merge trivially (they are per-shard).
2. **Exact dedup** moves from a dict to RocksDB/DuckDB. **Near-dedup** moves
   from an in-memory LSH to a persistent banding table (parquet keyed by
   band-hash, joined per band). The per-band scan cap (64) already bounds
   verification cost to linear.
3. **Cross-script dedup** becomes a second exact key (romanized sha1) in the
   pipeline itself, not just the contamination pass. It caught 2 real leaks
   here; at 2TB there will be thousands of Devanagari↔Latin mirror pairs.

Not scaled: the LSH scan cap means a duplicate more than 64 entries deep in
all 24 buckets could be missed. That is the documented trade for linear cost.
Jev stays a sampled judgment layer, never a per-doc dependency, so the
pipeline remains offline.

## 10. What I skipped, and time spent

Skipped deliberately:
- **Statistical LID (fastText).** Rules + calibrated wordlists reach 98–100%
  agreement on the benchmark; the residual failure classes are documented
  above. This is the first thing I would add at scale.
- **Sentence-level PII** (names, addresses) — token placeholders only, per
  the brief.
- **Embedding/semantic dedup (FAISS).** MinHash + LSH + exact Jaccard
  verification is the right cost point; embedding dedup is O(n²) unless you
  accept ANN misses anyway.
- **Curating the 20 low-noul eval items out of the eval file** — kept and
  flagged instead, so the eval set stays a faithful held-out sample.

Ambiguities I called and wrote down: whether English belongs in a
"Hindi + Hinglish" corpus (§6, no); whether the eval set should be
hand-curated (§5, no — flagged instead); whether a length filter is
language-neutral (§4, it is not, and that changed the threshold).

**Time spent: ~8h** including debugging. Source verification + download
~45 min; pipeline v1 ~1.5h; eval + contamination ~45 min; Jev judgment layer
and the three audit-driven fix rounds ~3h; the memory-wall rewrite of the
dedup index plus crash-repair tooling (forced by repeated machine kills)
~1.5h; benchmarks and this document ~1h.
