"""Full analysis: cross-validate the potential, design the held-out test set, compare with ProteinMPNN,
and run the ESMFold self-consistency check. Writes results/*.csv. Figures: scripts/make_figures.py.

ESMFold calls are cached in results/esmfold/ (committed), so a rerun is offline and fast.
"""
import hashlib, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdstarter import fit, design, env_mode_sequence, to_str, load_backbone, recovery, identity  # noqa: E402
from pdstarter.esmfold import fold, read_ca_plddt, kabsch_rmsd  # noqa: E402
from pdstarter.structure import AA_INDEX  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
N_DESIGNS = 8
SEED = 2026


def load(split):
    man = pd.read_csv(ROOT / "data" / "manifest.csv")
    man = man[man.split == split]
    return {r.pdb_id: load_backbone(ROOT / "data" / "pdb" / f"{r.pdb_id}.pdb") for r in man.itertuples()}


def rand_baseline(bb, bg, rng):
    return rng.choice(20, len(bb), p=bg)


def run_designs(bb, pot, n, rng):
    out = []
    for _ in range(n):
        s, e, _ = design(bb, pot, rng=rng)
        out.append((to_str(s), e))
    return out


def main():
    rng = np.random.default_rng(SEED)
    train, test = load("train"), load("test")
    tr_ids = sorted(train)
    print(len(train), "train,", len(test), "test")

    # ---- 1. cross-validation on the training set: does the pair term help? lam=None means single-site only
    folds = np.array_split(rng.permutation(tr_ids), 5)
    rows = []
    for lam in [0.0, 0.1, 0.25, 0.5, 1.0]:
        for k, held in enumerate(folds):
            fit_ids = [i for i in tr_ids if i not in set(held)]
            pot = fit([train[i] for i in fit_ids], lam=lam)
            for pid in held:
                bb = train[pid]
                recs = [recovery(to_str(design(bb, pot, rng=rng)[0]), bb.seq) for _ in range(3)]
                rows.append(dict(lam=lam, fold=k, pdb_id=pid, recovery=float(np.mean(recs))))
        print("cv lam", lam, np.mean([r["recovery"] for r in rows if r["lam"] == lam]))
    cv = pd.DataFrame(rows)
    cv.to_csv(RES / "cv_lambda.csv", index=False)
    best_lam = float(cv.groupby("lam").recovery.mean().idxmax())
    print("best lam", best_lam)

    # ---- 2. final potential on all training structures; design the held-out test set
    pot = fit(list(train.values()), lam=best_lam)
    bg = np.exp(pot.single).mean((0, 1)); bg /= bg.sum()
    train_seqs = [b.seq for b in train.values()]
    rows, designs = [], []
    for pid, bb in test.items():
        ds = run_designs(bb, pot, N_DESIGNS, rng)
        ds.sort(key=lambda x: x[1])
        mode = to_str(env_mode_sequence(bb, pot))
        mpnn = parse_mpnn(ROOT / "results" / "proteinmpnn" / f"{pid}.fa")
        assert mpnn["native"] == bb.seq, pid
        rnd = [recovery(to_str(rand_baseline(bb, bg, rng)), bb.seq) for _ in range(N_DESIGNS)]
        rows.append(dict(
            pdb_id=pid, length=len(bb),
            rec_random=np.mean(rnd), rec_env_mode=recovery(mode, bb.seq),
            rec_ours_mean=np.mean([recovery(s, bb.seq) for s, _ in ds]), rec_ours_best_energy=recovery(ds[0][0], bb.seq),
            rec_mpnn_mean=np.mean([recovery(s, bb.seq) for s, _ in mpnn["designs"]]),
            max_identity_to_train_native=max(identity(bb.seq, t) for t in train_seqs),
            max_identity_ours_to_train=max(identity(ds[0][0], t) for t in train_seqs)))
        for k, (s, e) in enumerate(ds):
            designs.append(dict(pdb_id=pid, method="ours", rank=k, energy=e, sequence=s))
        for k, (s, sc) in enumerate(sorted(mpnn["designs"], key=lambda x: x[1])):
            designs.append(dict(pdb_id=pid, method="proteinmpnn", rank=k, energy=sc, sequence=s))
    rec = pd.DataFrame(rows)
    rec.to_csv(RES / "recovery_test.csv", index=False)
    pd.DataFrame(designs).to_csv(RES / "designed_sequences.csv", index=False)
    print(rec.drop(columns="pdb_id").mean().round(3))

    # ---- 3. self-consistency: ESMFold the native, our best design and ProteinMPNN's best design
    des = pd.DataFrame(designs)
    sc = []
    for pid, bb in test.items():
        entries = {"native": bb.seq,
                   "ours": des[(des.pdb_id == pid) & (des.method == "ours") & (des["rank"] == 0)].sequence.iloc[0],
                   "proteinmpnn": des[(des.pdb_id == pid) & (des.method == "proteinmpnn") & (des["rank"] == 0)].sequence.iloc[0],
                   "random": to_str(rand_baseline(bb, bg, rng))}
        for method, seq in entries.items():
            p = fold(seq, RES / "esmfold" / f"{pid}_{method}_{hashlib.md5(seq.encode()).hexdigest()[:8]}.pdb")  # keyed by sequence
            ca, pl = read_ca_plddt(p)
            sc.append(dict(pdb_id=pid, method=method, rmsd=kabsch_rmsd(ca, bb.CA), plddt=pl.mean(),
                           recovery=recovery(seq, bb.seq)))
        print(pid, [round(x["rmsd"], 1) for x in sc[-4:]])
    sc = pd.DataFrame(sc)
    sc.to_csv(RES / "self_consistency.csv", index=False)
    summ = sc.groupby("method").agg(n=("rmsd", "size"), median_rmsd=("rmsd", "median"), mean_plddt=("plddt", "mean"),
                                    frac_rmsd_lt2=("rmsd", lambda x: (x < 2).mean()),
                                    frac_success=("rmsd", "size"))
    summ["frac_success"] = sc.assign(ok=(sc.rmsd < 2) & (sc.plddt > 70)).groupby("method").ok.mean()
    summ.to_csv(RES / "self_consistency_summary.csv")
    print(summ)
    np.savez(RES / "potential.npz", edges=pot.edges, single=pot.single, pair=pot.pair, lam=pot.lam)


def parse_mpnn(path):
    recs = re.findall(r">([^\n]*)\n([^\n]*)", Path(path).read_text())
    native = recs[0][1]
    designs = []
    for h, s in recs[1:]:
        sc = float(re.search(r"score=([\d.]+)", h).group(1))
        designs.append((s, sc))
    return dict(native=native, designs=designs)


if __name__ == "__main__":
    main()
