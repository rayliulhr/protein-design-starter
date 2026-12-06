"""Sequence-level metrics."""
from __future__ import annotations

import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices

from .structure import AA

HYDROPHOBIC = set("AVILMFWC")


def recovery(a: str, b: str) -> float:
    """Fraction of positions with the same residue (sequences must be equal length: fixed backbone)."""
    assert len(a) == len(b)
    return float(np.mean([x == y for x, y in zip(a, b)]))


_aligner = Align.PairwiseAligner()
_aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
_aligner.open_gap_score = -11
_aligner.extend_gap_score = -1
_aligner.mode = "global"


def identity(a: str, b: str) -> float:
    """Global-alignment sequence identity: matches / length of the shorter sequence."""
    aln = _aligner.align(a, b)[0]
    matches = sum(1 for (s1, e1), (s2, e2) in zip(*aln.aligned) for x, y in zip(a[s1:e1], b[s2:e2]) if x == y)
    return matches / min(len(a), len(b))


def composition(seq: str) -> np.ndarray:
    c = np.array([seq.count(a) for a in AA], dtype=float)
    return c / c.sum()


def hydrophobic_fraction(seq: str, mask: np.ndarray | None = None) -> float:
    idx = range(len(seq)) if mask is None else np.where(mask)[0]
    return float(np.mean([seq[i] in HYDROPHOBIC for i in idx]))
