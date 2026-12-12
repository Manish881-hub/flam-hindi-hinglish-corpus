# DECISIONS.md

Hindi + Hinglish corpus pipeline. `run.sh` is offline, deterministic, resumable.
Every number below is reproducible from the committed artifacts.

**How I judged things.** I used TypeSafe AI's model ("Jev") as an independent
LLM judge — the same way a human reviewer would sample outputs and score them.
It is *not* in `run.sh` and never runs offline; it only produced the audit
numbers quoted here. All 2,459 judgments are stored in
`judgments/jev_state.jsonl` (content-addressed, append-only), so every claim
can be replayed with `src/jev_judge.py --offline` and no network.

**What the 200-item eval set measures:** whether a model can produce natural
Hindi (Devanagari) and Hinglish (Latin) sentences of the kind real users
write — used for checkpoint comparison and contamination control.

---

## 1. Sources

| source | what | license | docs |
|---|---|---|---|
| `ai4bharat/sangraha` (verified Hindi, 1 shard) | Hindi news/wiki, Devanagari | CC-BY-4.0 | 174,763 |
| `rvv-karma/English-Hinglish` | Hinglish utterances | Apache-2.0 | 189,102 |
| `festvox/cmu_hinglish_dog` | conversational Hinglish | CC-BY-SA-3.0 | 9,020 |

URLs + sha256 per file in `raw/SOURCES.json`; `download.sh` re-verifies. Raw
data is never modified.

## 2. Funnel (per language, from `out/ledger.jsonl`)

```
372,885 in
 -7,611  langid: not hi/hi-Latn/en
 -2,399  langid: English (labelled, out of scope — §6)
 -7,977  filter: too_short
 -320    filter: too_few_words
 -268    filter: high_word_repetition
 -25     filter: too_long
 -5      filter: garbled_encoding
 -2      filter: low_alpha_ratio
-35,853  dedup_exact
 -4,473  dedup_near (J >= 0.75, exact-Jaccard verified)
=313,952 kept
```

Eval holdout removes 200 → **`clean/corpus.jsonl.gz` = 313,752 docs:
171,121 hi + 142,631 hi-Latn.** (Ledger `kept` minus corpus rows = the holdout.)

## 3. Near-dup: method and threshold

Word 5-gram shingles (lowercased), MinHash 96 perms, LSH 24 bands × 4 rows,
candidates verified with exact Jaccard. First doc of a cluster is kept.

**Threshold J ≥ 0.75 — and the evidence is mixed, so I'll state it plainly.**
I sampled pairs straddling the threshold and asked the judge whether each pair
was the same content. Three borderline pairs:

| J | A | B | judge |
|---|---|---|---|
| 0.750 | "5 pm aur 6 pm ke liye alarm set kare" | "**Tuesday ke** 5 pm aur 6 pm ke liye alarm set kare" | duplicates |
| 0.800 | "doctor ke appointment ke liye reminder set karen" | "**mere** doctor ke appointment ke liye reminder set karen" | duplicates |
| 0.833 | "har Tuesday dopahar 2 baje ke liye alarm set kare" | "Tuesday dopahar 2 baje ke liye alarm set kare" | duplicates |

All 6 audited pairs at J≥0.75 were judged duplicates. But in the **0.70–0.75**
band (what 0.70 would merge and 0.75 keeps) the judge split 1 duplicate / 1
distinct, and an earlier round found 2 clearly distinct pairs there —
"**15 minutes** ke liye har minute bajne ke liye alarm" vs "**8 minutes**…"
(different duration) and "7 aur 8 am…" vs "**Friday ko** 7 aur 8 am…"
(one-off vs recurring).

So 0.70–0.75 is a **plateau, not a sharp optimum**. I chose 0.75 to avoid
merging docs that differ by one meaning-bearing token (day, duration, entity),
accepting that a few true near-copies survive. The judge is also imperfect
here — it called "**Summer** ne message bheje" vs "**Ruby** ne message bheje"
duplicates, which is wrong. Impact either way is ~0.02% of docs.

**Cross-script duplicates are invisible to this stage** (a Devanagari doc and
its romanized twin share no shingles); §5 catches them.

## 4. Three false-positive filter drops (measured)

The judge audited dropped docs per reason. **n=10 per reason, so each doc is
10 points — coarse, but enough to rank problems.** Three real ones:

1. **`too_short` (FP 0.9).** "Prague me kitni thand hai" (26 chars) is exactly
   the user-style text this corpus wants. Fix: MIN_CHARS 30→20. This exposed
   a **language bias**: of the 30,155 docs in the 20–29 char band, **30,935
   were Hinglish vs 1,735 other (~18:1)** — a length filter silently deletes
   one language, because Hinglish is short commands and Hindi is long prose.
2. **`lang_other` (FP 1.0).** "sabhi alarms dikhao", "Sabse best route dhundh
   do" were dropped as non-Hindi. Fix: Hindi postpositions and core verb forms
   (`ko, ki, ke, ka, se, bhi, hai, dikhao, kijiye, kesa, agar, jaoon, paida,
   karden, khud, aap, dubara, dheeli`…) are single-hit markers, since English
   never produces them. Also removed English-ambiguous words (`me, to, is, na,
   hi, par, the`) that were flipping English sentences to Hinglish.
3. **`high_word_repetition` (FP 0.8).** Hindi function words (hai/ke/ki)
   repeat naturally, so legit news was flagged. Fix: measure repetition over
   *content* words only (stopwords excluded).

**Honest residual:** `lang_other` is still FP 1.0 at n=10 — wordlist LID is
whack-a-mole. At scale I'd use statistical LID (fastText) with these rules as
backoff.

## 5. Contamination

Three methods against training: **exact** (sha1 of normalized text),
**normalized** (sha1 of *romanized* text — catches Devanagari↔Latin copies),
**near_dup** (LSH + J≥0.75 on romanized shingles).

**Result: 0 leaks.** A zero is only meaningful if the check works, so I ran a
positive control: take a real Devanagari doc, romanize it into a Latin twin,
and confirm detection — romanized keys identical, shingle Jaccard 1.0, so a
cross-script twin *is* caught. An earlier run of the same pipeline found **2**
such leaks, which were removed from training.

**One rejected candidate match.** Romanization is a lossy consonant skeleton,
so it can collide on distinct text. I checked the collisions it produced:
"Kya tumne ye movie dekhi hai?" vs "kya tumne ye movie dekhi hai?" — same
sentence, different case, so a genuine duplicate, not a false positive. That
check surfaced a real bug: near-dup shingling was case-sensitive, so **1,174
case-only duplicate docs** had survived. Fixed (shingles now lowercase), which
raised near-dup drops from 2,234 to 4,473.

## 6. The English scope call

`langid` labels `en` but the corpus does not emit it. The `en` bucket was
2,399 docs (0.6%) and the judge scored it at **60% language agreement, mean
naturalness 0.515** — a mislabel/low-quality sink. Cost, stated: the filter
audit puts `lang_en_out_of_scope` at FP 0.4, so ~40% of those docs were judged
keepable (almost certainly code-mixed Hinglish my rules still miss). I traded
~1,000 possibly-usable docs for a clean, in-scope corpus.

## 7. Reproducibility — will this still work in 6 months?

- Pinned inputs: `download.sh` fetches fixed URLs and verifies sha256 per file
  (`raw/SOURCES.json`), so a changed upstream file fails loudly instead of
  silently changing the corpus.
- Deterministic: doc ids = sha1(source|file|row_index), fixed hash seeds,
  sorted file order, first-of-cluster kept. Verified: two independent runs over
  198,122 docs produced **byte-identical corpus content (same sha256) and
  identical ledgers**.
- Kill/restart-safe: append-only ledger + per-file `.done` markers. `run.sh`
  now **auto-repairs** an interrupted run (detects ledger-without-manifest,
  salvages the torn gzip/ledger atomically, re-queues half-written docs), so a
  plain kill-and-restart works with no manual step. Verified: kill mid-run then
  restart → corpus byte-identical to the uninterrupted run, **0 duplicate ids**.
  (Ledger row *order* differs on resume because it is an append-only log; the
  row set is identical.)
- Dependencies pinned in `requirements.txt`; `run.sh` falls back to `python3`
  if `.venv` is absent, so a fresh clone runs in the reviewer's environment.
- Risk in 6 months: the three HuggingFace datasets could be revised or gated.
  sha256 pinning turns that into a clear failure, not a silent drift.

## 8. What breaks first at 2 TB on object storage

**The in-memory LSH index breaks first.** It holds every doc's signature and
shingle hashes in RAM (~1.2 KB/doc measured ⇒ ~2.4 GB at 2M docs, ~2.4 TB at
2B) — it cannot live in memory, and object storage has no random-write, so you
cannot append to a bucket index in place.

Order of failure and fix:
1. **LSH index** → write band-hash → doc-id pairs to parquet partitioned by
   band, and join per band (a shuffle, not a dict). This is the first thing to
   break and the first to rewrite.
2. **Exact dedup dict** → RocksDB/DuckDB on local NVMe (object storage is too
   slow for per-doc point lookups).
3. **Single-writer ledger** → shard by input file; each worker writes its own
   append-only shard, manifests merge per shard.
4. **Cross-script dedup** → add romanized sha1 as a second exact key in the
   pipeline itself (it caught 2 real leaks here; at 2 TB there will be many).
5. **Per-doc LLM judging** → already sampled, never per-doc; stays that way.

## 9. Next steps, in priority order

1. **Statistical LID (fastText)** — `lang_other` FP is still 1.0; this is the
   biggest remaining quality hole and the cheapest fix.
2. **Sentence-level PII** (names/addresses). Token-level is done and audited at
   **100% recall on 120 sampled docs** (0 residual phone/email/Aadhaar/PAN;
   the one earlier flag was a person name, outside the brief's scope).
3. **Persistent banded LSH** — required before 2 TB, not before.
4. **Curate the 20 low-naturalness eval items** out of the eval set (currently
   kept and flagged, so the set stays a faithful held-out sample).
5. **Semantic dedup (embeddings)** — only if paraphrase-level dupes prove to
   matter; MinHash+Jaccard is the right cost point today.

## 10. Time spent

**~9h** total: source verification + download 45 min; pipeline v1 1.5h; eval +
contamination 45 min; the LLM-judge audit loop and the fixes it drove (three
langid rounds, MIN_CHARS, threshold, case-insensitive dedup) 3.5h; memory-wall
rewrite of the dedup index + crash-repair tooling 1.5h; benchmarks and this
document 1h.

## Appendix — audit numbers (all from `judgments/`)

| check | result |
|---|---|
| corpus quality, 50/language | hi 98% lang agreement, naturalness 0.697; hi-Latn 100%, 0.762 |
| eval set, 200 items | 99% lang agreement, naturalness 0.757, 20 flagged weak |
| langid disagreements (adjudicated) | 1 (was 21 before the fixes) |
| MIN_CHARS 30→20 A/B, 60/band | recovered 93.3% keepable vs 96.7% control (Δ inside ±5.6pp noise) |
| PII recall, 120 docs | 100% (0 residual identifiers) |
| PII redactions in corpus | 340 `<PHONE>`, 118 `<EMAIL>`, 4 `<AADHAAR>`, 1 `<PAN>` |
| contamination | 0 leaks (positive control passes) |
