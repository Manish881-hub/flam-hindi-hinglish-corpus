"""Exact + near-duplicate detection.

Exact: sha1 of fully normalized text.
Near: MinHash over word 5-gram shingles, LSH banding to find candidate
pairs, then exact Jaccard verification of candidates.

Parameters (justified in DECISIONS.md against this corpus):
  NUM_PERM=96, BANDS=24, ROWS=4  -> candidate recall ~0.999 at J=0.75
  NEAR_THRESHOLD=0.75            -> set from Jev evidence, not intuition:
      of 6 audited borderline pairs, both pairs at J=0.714 were judged
      DISTINCT ("Wednesdays ko subah 9..." vs "Tuesdays ko subah 9..." -
      one token carries the meaning), while all four pairs at J>=0.75
      were judged DUPLICATES (additive refinements like "mere doctor ke
      appointment"). 0.75 is the observed split point.

Deterministic: fixed hash seeds, candidates processed in sorted order,
first document (in input order) is kept.
"""
import hashlib
import struct

import numpy as np

NUM_PERM = 96
BANDS = 24
ROWS = 4
NEAR_THRESHOLD = 0.75
SHINGLE_K = 5

_MERSENNE = (1 << 61) - 1

def _init_hashes(seed=1234):
    rng = np.random.RandomState(seed)
    a = rng.randint(1, _MERSENNE, size=NUM_PERM, dtype=np.uint64)
    b = rng.randint(0, _MERSENNE, size=NUM_PERM, dtype=np.uint64)
    return a, b


_A, _B = _init_hashes()


def shingles(text, k=SHINGLE_K):
    """Word k-gram shingles, LOWERCASED.

    Case-insensitivity is required: without it "Kya tumne ye movie dekhi
    hai?" and "kya tumne ye movie dekhi hai?" score J=0.33 and both survive
    dedup (1,174 such case-only duplicate docs were found in the corpus).
    Lowercasing is standard for near-dup detection and does not merge
    meaningfully different text.
    """
    words = text.lower().split()
    if len(words) < k:
        if len(words) >= 2:
            return {" ".join(words)}
        return set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def minhash(sh):
    """Return the 96-perm MinHash signature for a set of shingles.
    Vectorized over shingles; uint64 wraparound arithmetic is identical to
    the original per-shingle loop, so signatures (and therefore LSH bands)
    are unchanged - prior dedup decisions stay deterministic."""
    if not sh:
        return np.full(NUM_PERM, np.uint64(_MERSENNE), dtype=np.uint64)
    hs = shingle_hashes(sh)
    m = (hs[:, None] * _A[None, :] + _B[None, :]) % np.uint64(_MERSENNE)
    return m.min(axis=0)


def shingle_hashes(sh):
    """64-bit hashes of the shingle strings (sorted, unique). Storing
    int64 arrays instead of string sets cuts index memory ~10x; 64-bit
    collisions across ~50M shingles are ~1e-9 - negligible."""
    hs = np.fromiter(
        (int.from_bytes(hashlib.sha1(s.encode("utf-8")).digest()[:8],
                         "little") for s in sh),
        dtype=np.uint64, count=len(sh))
    return np.unique(hs)


def jaccard64(a, b):
    """Jaccard over sorted-unique int64 shingle-hash arrays."""
    if a.size == 0 or b.size == 0:
        return 0.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    return inter / (a.size + b.size - inter)


def bands_of(sig):
    """LSH bucket keys for the signature."""
    return [hashlib.sha1(sig[b * ROWS:(b + 1) * ROWS].tobytes()
                         ).digest()[:8] for b in range(BANDS)]


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def sha1_hex(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


class NearDupIndex:
    """LSH index with insertion-order preference: the first doc in a
    duplicate cluster is the one kept.

    Buckets store only doc ids (signatures live once in seen_sigs) and each
    bucket scan is capped at the SCAN_CAP most recent ids. Without the cap,
    boilerplate-heavy news creates giant buckets and every new doc
    re-verifies thousands of candidates (O(n^2) on pathological inputs).
    The cap is deterministic (fixed slice of insertion order)."""

    SCAN_CAP = 64

    def __init__(self, threshold=NEAR_THRESHOLD):
        self.threshold = threshold
        self.buckets = {}       # band_key -> [doc_id, ...] (insertion order)
        self.seen_sigs = {}     # doc_id -> (sig, int64 shingle-hash array)

    def check(self, doc_id, sig, sh):
        """Return dup_of id if this doc is a near-dup of an earlier one."""
        q = shingle_hashes(sh)
        cands = set()
        for key in bands_of(sig):
            bucket = self.buckets.get(key)
            if bucket:
                cands.update(bucket[-self.SCAN_CAP:])
        for cid in sorted(cands):
            if cid == doc_id:
                continue
            csig, csh = self.seen_sigs[cid]
            est = float(np.mean(sig == csig))
            if est >= 0.5 and jaccard64(q, csh) >= self.threshold:
                return cid
        return None

    def add(self, doc_id, sig, sh):
        self.seen_sigs[doc_id] = (sig, shingle_hashes(sh))
        for key in bands_of(sig):
            self.buckets.setdefault(key, []).append(doc_id)
