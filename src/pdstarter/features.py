"""Per-residue structural environment features computed from backbone coordinates only.

The design baseline conditions each position on (burial, secondary structure) and scores
pairs of spatial neighbours. Everything is derived from N/CA/C/CB, so it works on a design
*backbone* with no side chains, which is the setting of fixed-backbone design.
"""
from __future__ import annotations

import numpy as np

from .structure import Backbone

SS_CLASSES = "HELP"      # helix, strand, loop, positive-phi (left-handed) region
BURIAL_RADIUS = 10.0     # A, CB-CB neighbour count
CONTACT_CUTOFF = 8.0     # A, CB-CB contact for pair terms
MIN_SEQ_SEP = 3          # ignore i,i+1,i+2 for pair terms (dominated by chain connectivity)


def burial_counts(bb: Backbone, radius: float = BURIAL_RADIUS) -> np.ndarray:
    """Number of other CB atoms within `radius` (a simple, robust proxy for solvent exposure)."""
    d = np.linalg.norm(bb.CB[:, None] - bb.CB[None], axis=-1)
    return ((d < radius).sum(1) - 1).astype(int)


def secondary_structure(bb: Backbone) -> str:
    """Crude 4-state assignment from phi/psi windows (not DSSP; no H-bond energies).

    H: phi in [-100,-30] and psi in [-70,-5], kept only in runs of >= 3
    E: phi in [-180,-45] and psi in [90,180] or <= -150, kept only in runs of >= 2
    P: phi > 20 (left-handed region: Gly/Asn/Asp-rich)
    L: everything else, including termini
    """
    L = len(bb)
    raw = ["L"] * L
    for i in range(L):
        f, p = bb.phi[i], bb.psi[i]
        if np.isnan(f) or np.isnan(p):
            continue
        if -100 <= f <= -30 and -70 <= p <= -5:
            raw[i] = "H"
        elif -180 <= f <= -45 and (p >= 90 or p <= -150):
            raw[i] = "E"
        elif f > 20:
            raw[i] = "P"

    def prune(state: str, min_run: int) -> None:
        i = 0
        while i < L:
            if raw[i] == state:
                j = i
                while j < L and raw[j] == state:
                    j += 1
                if j - i < min_run:
                    for k in range(i, j):
                        raw[k] = "L"
                i = j
            else:
                i += 1

    prune("H", 3)
    prune("E", 2)
    return "".join(raw)


def contact_pairs(bb: Backbone, cutoff: float = CONTACT_CUTOFF, min_sep: int = MIN_SEQ_SEP) -> np.ndarray:
    """(n_pairs, 2) array of residue index pairs i<j in CB contact with |i-j| >= min_sep."""
    d = np.linalg.norm(bb.CB[:, None] - bb.CB[None], axis=-1)
    i, j = np.where(np.triu(d < cutoff, k=min_sep))
    return np.stack([i, j], axis=1)


def burial_bin_edges(counts_all: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """Quantile edges (n_bins-1 values) fitted on the training set."""
    return np.quantile(counts_all, np.linspace(0, 1, n_bins + 1)[1:-1])


def environment(bb: Backbone, edges: np.ndarray):
    """Return (burial_bin[L], ss_idx[L], pairs[P,2])."""
    b = np.digitize(burial_counts(bb), edges)
    ss = np.array([SS_CLASSES.index(c) for c in secondary_structure(bb)])
    return b, ss, contact_pairs(bb)
