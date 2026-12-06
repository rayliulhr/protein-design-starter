"""Self-consistency check: predict a designed sequence with ESMFold and compare to the target backbone.

Uses the free ESM Atlas API (https://esmatlas.com). Predictions are cached on disk so reruns and
the tests never need the network.
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import numpy as np

API = "https://api.esmatlas.com/foldSequence/v1/pdb/"


def fold(seq: str, cache: Path, retries: int = 4) -> Path:
    cache = Path(cache)
    if cache.exists() and cache.stat().st_size > 0:
        return cache
    for k in range(retries):
        try:
            req = urllib.request.Request(API, seq.encode(), {"Content-Type": "text/plain"})
            pdb = urllib.request.urlopen(req, timeout=180).read().decode()
            if "ATOM" in pdb:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(pdb)
                return cache
        except Exception:
            time.sleep(5 * (k + 1))
    raise RuntimeError("ESMFold API failed for " + seq[:20])


def read_ca_plddt(pdb_path: Path):
    """CA coordinates (L,3) and per-residue pLDDT (0-100) from an ESMFold PDB (B-factor column)."""
    ca, pl = [], []
    for ln in Path(pdb_path).read_text().splitlines():
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
            ca.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            pl.append(float(ln[60:66]))
    pl = np.array(pl)
    if pl.max() <= 1.0:
        pl = pl * 100
    return np.array(ca), pl


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """CA RMSD after optimal superposition (equal-length, residue-matched coordinates)."""
    P = P - P.mean(0)
    Q = Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    R = U @ D @ Vt
    return float(np.sqrt(((P @ R - Q) ** 2).sum(1).mean()))
