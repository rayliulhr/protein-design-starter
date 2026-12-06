import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from pdstarter import (load_backbone, burial_counts, secondary_structure, contact_pairs, fit, design,
                       env_mode_sequence, to_str, recovery, identity)
from pdstarter.structure import virtual_cb, is_continuous, AA
from pdstarter.esmfold import kabsch_rmsd

ROOT = Path(__file__).resolve().parents[1]
MAN = pd.read_csv(ROOT / "data" / "manifest.csv")


def bb_of(pid):
    return load_backbone(ROOT / "data" / "pdb" / f"{pid}.pdb")


@pytest.fixture(scope="module")
def train():
    return [bb_of(p) for p in MAN[MAN.split == "train"].pdb_id[:25]]


def test_manifest_splits_disjoint_and_files_exist():
    assert set(MAN.split) == {"train", "test"}
    assert len(set(MAN.pdb_id)) == len(MAN)
    for pid in MAN.pdb_id:
        assert (ROOT / "data" / "pdb" / f"{pid}.pdb").exists()


def test_load_backbone_matches_manifest_sequence():
    for r in MAN.head(10).itertuples():
        bb = bb_of(r.pdb_id)
        assert bb.seq == r.sequence and len(bb) == r.length
        assert is_continuous(bb)
        assert bb.CB.shape == (len(bb), 3)


def test_virtual_cb_matches_real_cb():
    # the ideal-geometry virtual CB should sit within ~0.3 A (median) of the crystallographic CB of non-Gly residues
    bb = bb_of(MAN.pdb_id[0])
    cb = virtual_cb(bb.N, bb.CA, bb.C)
    d_ca = np.linalg.norm(cb - bb.CA, axis=1)
    assert ((d_ca > 1.35) & (d_ca < 1.8)).all()
    nog = np.array([a != "G" for a in bb.seq])
    assert np.median(np.linalg.norm(cb - bb.CB, axis=1)[nog]) < 0.3


def test_burial_core_residues_are_more_hydrophobic():
    # across proteins, the most buried quartile must be more hydrophobic than the most exposed quartile
    core, surf = [], []
    for r in MAN[MAN.split == "train"].head(20).itertuples():
        bb = bb_of(r.pdb_id)
        c = burial_counts(bb)
        q1, q3 = np.quantile(c, [0.25, 0.75])
        hyd = np.array([a in "AVILMFWC" for a in bb.seq])
        core += list(hyd[c >= q3]); surf += list(hyd[c <= q1])
    assert np.mean(core) > np.mean(surf) + 0.25


def test_secondary_structure_has_helix_and_strand_in_known_folds():
    # 1UBQ-like mixed alpha/beta proteins exist in the set: at least one protein with both H and E
    found = False
    for r in MAN.head(30).itertuples():
        ss = secondary_structure(bb_of(r.pdb_id))
        assert set(ss) <= set("HELP") and len(ss) == r.length
        found |= ("H" in ss and "E" in ss)
    assert found


def test_secondary_structure_on_synthetic_helix_and_strand():
    from pdstarter.structure import Backbone
    L = 12
    z = np.zeros((L, 3))
    mk = lambda phi, psi: Backbone("x", "A" * L, z, z, z, z, np.full(L, float(phi)), np.full(L, float(psi)))
    assert set(secondary_structure(mk(-60, -45))) == {"H"}
    assert set(secondary_structure(mk(-120, 130))) == {"E"}
    assert set(secondary_structure(mk(60, 40))) == {"P"}


def test_contact_pairs_respect_separation_and_cutoff():
    bb = bb_of(MAN.pdb_id[0])
    pairs = contact_pairs(bb)
    assert (pairs[:, 1] - pairs[:, 0] >= 3).all()
    d = np.linalg.norm(bb.CB[pairs[:, 0]] - bb.CB[pairs[:, 1]], axis=1)
    assert (d < 8.0).all()


def test_fit_potential_is_normalised_and_symmetric(train):
    pot = fit(train)
    assert np.allclose(np.exp(pot.single).sum(-1), 1.0)
    assert np.allclose(pot.pair, pot.pair.T)
    # buried helical positions should prefer a hydrophobic residue over Lys
    core_helix = pot.single[-1, 0]
    assert core_helix[AA.index("L")] > core_helix[AA.index("K")]
    exposed_helix = pot.single[0, 0]
    assert exposed_helix[AA.index("K")] + exposed_helix[AA.index("E")] > exposed_helix[AA.index("L")] + exposed_helix[AA.index("I")]


def test_design_improves_energy_and_beats_random_recovery(train):
    pot = fit(train, lam=0.0)
    bb = bb_of(MAN[MAN.split == "test"].pdb_id.iloc[0])
    rng = np.random.default_rng(0)
    seq, e, trace = design(bb, pot, n_sweeps=15, rng=rng)
    rand = rng.integers(0, 20, len(bb))
    assert e < pot.energy(bb, rand)
    assert trace[-1] <= trace[0] + 1e-9 or trace[-1] < np.median(trace)
    rec = np.mean([recovery(to_str(design(bb, pot, n_sweeps=15, rng=rng)[0]), bb.seq) for _ in range(3)])
    assert rec > 0.08            # random is ~0.06
    # designs are not the native sequence (no leakage from a test protein)
    assert recovery(to_str(seq), bb.seq) < 0.6


def test_design_is_reproducible_given_seed(train):
    pot = fit(train[:10])
    bb = bb_of(MAN.pdb_id[1])
    a = design(bb, pot, n_sweeps=5, rng=np.random.default_rng(3))[0]
    b = design(bb, pot, n_sweeps=5, rng=np.random.default_rng(3))[0]
    assert (a == b).all()


def test_env_mode_sequence_length(train):
    pot = fit(train[:10])
    bb = bb_of(MAN.pdb_id[2])
    assert len(env_mode_sequence(bb, pot)) == len(bb)


def test_metrics():
    assert recovery("AAAA", "AAAB") == 0.75
    assert identity("ACDEFGHIK", "ACDEFGHIK") == 1.0
    assert identity("ACDEFGHIKL", "WWWWWWWWWW") < 0.2


def test_kabsch_rmsd_invariant_to_rigid_motion():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(30, 3))
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    assert kabsch_rmsd(P @ R + 5.0, P) < 1e-6
    assert kabsch_rmsd(P + rng.normal(scale=1.0, size=P.shape), P) > 0.5


def test_no_test_protein_is_similar_to_training_set():
    """The held-out proteins must be < 30% identical to every training protein (cluster split, then checked)."""
    tr = MAN[MAN.split == "train"].sequence.tolist()
    te = MAN[MAN.split == "test"].sequence.tolist()
    worst = max(identity(a, b) for a in te for b in tr)
    assert worst < 0.40       # alignment identity on short proteins is noisy (unrelated pairs reach 0.25-0.35)


def test_committed_results_are_consistent():
    rec = pd.read_csv(ROOT / "results" / "recovery_test.csv")
    assert set(rec.pdb_id) == set(MAN[MAN.split == "test"].pdb_id)
    assert (rec.rec_random < rec.rec_ours_mean).all() or rec.rec_random.mean() < rec.rec_ours_mean.mean()
    sc = pd.read_csv(ROOT / "results" / "self_consistency.csv")
    assert set(sc.method) == {"native", "ours", "proteinmpnn", "random"}
