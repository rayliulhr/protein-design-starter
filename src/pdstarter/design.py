"""Fixed-backbone sequence design by annealed heat-bath Monte Carlo on the knowledge-based potential."""
from __future__ import annotations

import numpy as np

from .features import environment
from .potential import Potential, NAA
from .structure import AA, Backbone


def neighbour_lists(pairs: np.ndarray, L: int) -> list[np.ndarray]:
    nb = [[] for _ in range(L)]
    for i, j in pairs:
        nb[i].append(j)
        nb[j].append(i)
    return [np.array(x, dtype=int) for x in nb]


def design(bb: Backbone, pot: Potential, n_sweeps: int = 30, t_start: float = 1.0, t_end: float = 0.1,
           rng: np.random.Generator | None = None, init: np.ndarray | None = None):
    """Sample a sequence for `bb`. Returns (seq_idx, final_energy, energy_trace).

    Each step picks a position, computes the energy of all 20 residues given the current neighbours
    and samples one from the Boltzmann distribution at temperature T (geometric cooling).
    """
    rng = rng or np.random.default_rng(0)
    L = len(bb)
    b, ss, pairs = environment(bb, pot.edges)
    nbrs = neighbour_lists(pairs, L)
    seq = rng.integers(0, NAA, L) if init is None else init.copy()
    temps = np.geomspace(t_start, t_end, n_sweeps)
    trace = []
    for T in temps:
        for i in rng.permutation(L):
            e = -pot.single[b[i], ss[i]]                                  # (20,)
            if len(nbrs[i]):
                e = e - pot.lam * pot.pair[:, seq[nbrs[i]]].sum(1)
            p = np.exp(-(e - e.min()) / T)
            seq[i] = rng.choice(NAA, p=p / p.sum())
        trace.append(pot.energy(bb, seq))
    return seq, trace[-1], np.array(trace)


def env_mode_sequence(bb: Backbone, pot: Potential) -> np.ndarray:
    """Baseline: most likely residue for each position from burial + secondary structure alone."""
    b, ss, _ = environment(bb, pot.edges)
    return pot.single[b, ss].argmax(-1)


def to_str(seq_idx: np.ndarray) -> str:
    return "".join(AA[i] for i in seq_idx)
