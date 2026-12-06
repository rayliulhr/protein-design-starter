"""Minimal backbone/side-chain structure handling (single chain, standard residues).

Only what the design baseline needs: sequence, N/CA/C/CB coordinates, phi/psi.
Parsing uses Biopython's PDB parser.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import three_to_index, index_to_one

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}


@dataclass
class Backbone:
    name: str
    seq: str            # one-letter, length L
    N: np.ndarray       # (L, 3)
    CA: np.ndarray
    C: np.ndarray
    CB: np.ndarray      # real CB, virtual CB for Gly
    phi: np.ndarray     # degrees, nan at termini
    psi: np.ndarray

    def __len__(self) -> int:
        return len(self.seq)

    @property
    def seq_idx(self) -> np.ndarray:
        return np.array([AA_INDEX[a] for a in self.seq])


def virtual_cb(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Ideal CB position from backbone atoms (same construction as used by ProteinMPNN-style code)."""
    b = ca - n
    cc = c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def dihedral(p0, p1, p2, p3) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def load_backbone(path: str | Path, chain: str | None = None) -> Backbone:
    path = Path(path)
    structure = PDBParser(QUIET=True).get_structure(path.stem, str(path))
    model = next(structure.get_models())
    ch = model[chain] if chain else next(model.get_chains())
    seq, N, CA, C, CB = [], [], [], [], []
    for res in ch:
        if res.id[0] != " ":
            continue
        try:
            idx = three_to_index(res.get_resname())
        except KeyError:
            continue
        if not all(a in res for a in ("N", "CA", "C")):
            continue
        n, ca, c = (res[a].coord.astype(float) for a in ("N", "CA", "C"))
        seq.append(index_to_one(idx))
        N.append(n); CA.append(ca); C.append(c)
        CB.append(res["CB"].coord.astype(float) if "CB" in res else virtual_cb(n, ca, c))
    N, CA, C, CB = map(np.array, (N, CA, C, CB))
    L = len(seq)
    phi = np.full(L, np.nan)
    psi = np.full(L, np.nan)
    for i in range(L):
        # only compute across peptide bonds that are actually bonded (C-N < 2 A)
        if i > 0 and np.linalg.norm(C[i - 1] - N[i]) < 2.0:
            phi[i] = dihedral(C[i - 1], N[i], CA[i], C[i])
        if i < L - 1 and np.linalg.norm(C[i] - N[i + 1]) < 2.0:
            psi[i] = dihedral(N[i], CA[i], C[i], N[i + 1])
    return Backbone(path.stem, "".join(seq), N, CA, C, CB, phi, psi)


def is_continuous(bb: Backbone, max_gap: float = 4.2) -> bool:
    d = np.linalg.norm(np.diff(bb.CA, axis=0), axis=1)
    return bool((d < max_gap).all())
