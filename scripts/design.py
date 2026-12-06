"""Design sequences for a backbone with the trained potential.

    python scripts/design.py data/pdb/7DES.pdb -n 4 --seed 1

Prints FASTA (energy in the header; lower is better) and, because these example structures are native
proteins, the recovery of the native sequence.
"""
import argparse, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdstarter import design, load_backbone, recovery, to_str  # noqa: E402
from pdstarter.potential import Potential  # noqa: E402


def load_potential(lam=None):
    z = np.load(ROOT / "results" / "potential.npz")
    return Potential(z["edges"], z["single"], z["pair"], float(z["lam"]) if lam is None else lam)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdb"); ap.add_argument("-n", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam", type=float, default=None, help="pair-term weight (default: value chosen by CV)")
    a = ap.parse_args()
    bb, pot, rng = load_backbone(a.pdb), load_potential(a.lam), np.random.default_rng(a.seed)
    print(f">native {bb.name}\n{bb.seq}")
    for k in range(a.n):
        s, e, _ = design(bb, pot, rng=rng)
        seq = to_str(s)
        print(f">design_{k + 1} energy={e:.2f} native_recovery={recovery(seq, bb.seq):.3f}\n{seq}")


if __name__ == "__main__":
    main()
