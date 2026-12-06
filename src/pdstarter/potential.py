"""A small knowledge-based potential for fixed-backbone design.

E(seq | backbone) = - sum_i log P(a_i | burial_i, ss_i)  -  lam * sum_{(i,j) in contacts} eps(a_i, a_j)

* P(a | burial, ss): smoothed residue frequencies per environment (single-site term)
* eps(a, b): log-odds of observed residue-pair contact counts over the counts the single-site
  model already predicts for the same contacts (an excess-contact pair term in the spirit of
  Miyazawa-Jernigan potentials, corrected so burial is not counted twice)

Both are estimated by counting over training structures, which is the same idea as the early
statistical inverse-folding methods; it is a teaching baseline, not a state-of-the-art model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import burial_counts, burial_bin_edges, environment
from .structure import AA, Backbone

NAA = len(AA)


@dataclass
class Potential:
    edges: np.ndarray            # burial quantile edges
    single: np.ndarray           # (n_burial, n_ss, 20) log P(a | env)
    pair: np.ndarray             # (20, 20) symmetric log-odds
    lam: float = 1.0

    def energy_terms(self, bb: Backbone, seq_idx: np.ndarray):
        b, ss, pairs = environment(bb, self.edges)
        e1 = -self.single[b, ss, seq_idx].sum()
        e2 = -self.lam * self.pair[seq_idx[pairs[:, 0]], seq_idx[pairs[:, 1]]].sum()
        return float(e1), float(e2)

    def energy(self, bb: Backbone, seq_idx: np.ndarray) -> float:
        return sum(self.energy_terms(bb, seq_idx))


def fit(backbones: list[Backbone], lam: float = 1.0, n_bins: int = 5, alpha: float = 5.0,
        beta: float = 50.0) -> Potential:
    """Estimate the potential by counting over `backbones`.

    alpha: pseudocount weight (in residues) pulling each environment toward the global composition.
    beta : additive pseudocount (contacts) added to observed and expected pair counts, shrinking rare pairs to 0.
    """
    edges = burial_bin_edges(np.concatenate([burial_counts(b) for b in backbones]), n_bins)
    n_ss = 4
    counts = np.zeros((n_bins, n_ss, NAA))
    pair_counts = np.zeros((NAA, NAA))
    for bb in backbones:
        b, ss, pairs = environment(bb, edges)
        s = bb.seq_idx
        np.add.at(counts, (b, ss, s), 1)
        np.add.at(pair_counts, (s[pairs[:, 0]], s[pairs[:, 1]]), 1)
    pair_counts = pair_counts + pair_counts.T
    background = counts.sum((0, 1)) + 1.0
    background /= background.sum()
    smoothed = counts + alpha * background
    single = np.log(smoothed / smoothed.sum(-1, keepdims=True))
    # Pair term = excess of observed contact pairs over what the single-site (environment) model already predicts,
    # so burial/secondary-structure effects are not counted twice.
    prob = np.exp(single)
    expected = np.zeros((NAA, NAA))
    for bb in backbones:
        b, ss, pairs = environment(bb, edges)
        pi, pj = prob[b[pairs[:, 0]], ss[pairs[:, 0]]], prob[b[pairs[:, 1]], ss[pairs[:, 1]]]
        expected += pi.T @ pj
    expected = expected + expected.T
    expected *= pair_counts.sum() / expected.sum()
    pair = np.log((pair_counts + beta) / (expected + beta))
    return Potential(edges, single, pair, lam)
