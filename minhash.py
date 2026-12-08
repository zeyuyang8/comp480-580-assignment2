"""MinHash signatures over three-word shingles, plus banded LSH.

The signature of a set S under k hash functions h_1..h_k is
    sig_i(S) = min_{x in S} h_i(x),
with h_i(x) = (a_i * x + b_i) mod p, a universal family over a 31-bit
fingerprint x of each shingle. For two sets A, B (and an ideal min-wise
family) Pr[sig_i(A) = sig_i(B)] = J(A, B), so the fraction of agreeing
components is an unbiased estimate of the Jaccard similarity, with standard
deviation sqrt(J(1-J)/k) ~ 0.044 at k = 128.

LSH splits the k components into b bands of r rows (k = b*r). Two sets
become candidates if any band agrees exactly, which happens with
probability 1 - (1 - J^r)^b: an S-curve with threshold ~ (1/b)^(1/r).
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

import numpy as np

NUM_PERM = 128
SHINGLE_WORDS = 3
_PRIME = (1 << 31) - 1          # Mersenne prime; a*x + b < 2^62 fits in uint64
_EMPTY = np.full(NUM_PERM, _PRIME, dtype=np.uint64)
_WORD = re.compile(r"[a-z0-9]+(?:[._/:@-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lower-cased words; identifiers like 'E-1100' or 'src/a.py' stay whole."""
    return _WORD.findall(text.lower())


def shingles(text: str, k: int = SHINGLE_WORDS) -> set[str]:
    """Set of contiguous k-word shingles (the whole text if shorter than k)."""
    words = tokenize(text)
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _fingerprint(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") % _PRIME


class MinHasher:
    """Fixed family of NUM_PERM hash functions, drawn from a seeded RNG."""

    def __init__(self, num_perm: int = NUM_PERM, seed: int = 480):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, _PRIME, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _PRIME, size=num_perm, dtype=np.uint64)

    def signature_of_set(self, items: set[str]) -> np.ndarray:
        if not items:
            return _EMPTY[: self.num_perm].copy()
        x = np.fromiter((_fingerprint(s) for s in items), dtype=np.uint64, count=len(items))
        hashed = (self.a[:, None] * x[None, :] + self.b[:, None]) % _PRIME
        return hashed.min(axis=1)

    def signature(self, text: str) -> np.ndarray:
        return self.signature_of_set(shingles(text))


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Fraction of agreeing signature components."""
    return float(np.mean(sig_a == sig_b))


def exact_jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class LSHIndex:
    """Banded LSH over MinHash signatures; query returns (key, estimated J)."""

    def __init__(self, bands: int = 32, rows: int = 4, hasher: MinHasher | None = None):
        self.hasher = hasher or MinHasher()
        assert bands * rows == self.hasher.num_perm, "bands * rows must equal num_perm"
        self.bands, self.rows = bands, rows
        self.buckets: list[dict[bytes, list]] = [defaultdict(list) for _ in range(bands)]
        self.sigs: dict = {}

    def _band_keys(self, sig: np.ndarray):
        for i in range(self.bands):
            yield i, sig[i * self.rows:(i + 1) * self.rows].tobytes()

    def insert(self, key, sig: np.ndarray) -> None:
        if key in self.sigs:
            return
        self.sigs[key] = sig
        for i, band in self._band_keys(sig):
            self.buckets[i][band].append(key)

    def query(self, sig: np.ndarray, min_sim: float = 0.0) -> list[tuple[object, float]]:
        """Candidates sharing at least one band, ranked by estimated Jaccard."""
        cands = {k for i, band in self._band_keys(sig) for k in self.buckets[i].get(band, ())}
        scored = [(k, estimate_jaccard(sig, self.sigs[k])) for k in cands]
        return sorted((s for s in scored if s[1] >= min_sim), key=lambda s: -s[1])

    def __len__(self) -> int:
        return len(self.sigs)
