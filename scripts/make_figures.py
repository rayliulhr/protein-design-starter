"""Figures and headline numbers from the CSVs written by run_analysis.py."""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pdstarter.structure import AA  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
COL = {"random": "#bbbbbb", "env_mode": "#8da0cb", "ours": "#fc8d62", "mpnn": "#66c2a5", "native": "#444444"}


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def main():
    rec = pd.read_csv(RES / "recovery_test.csv")
    cv = pd.read_csv(RES / "cv_lambda.csv")
    sc = pd.read_csv(RES / "self_consistency.csv")
    from pdstarter.potential import Potential  # noqa: E402
    z = np.load(RES / "potential.npz")
    pot = Potential(z["edges"], z["single"], z["pair"], float(z["lam"]))
    summary = {}

    # Fig 1: recovery on held-out proteins
    fig, ax = plt.subplots(figsize=(8, 3.2))
    cols = [("rec_random", "random (composition-matched)", "random"), ("rec_env_mode", "environment mode (no MC)", "env_mode"),
            ("rec_ours_mean", "this repo: MC on potential", "ours"), ("rec_mpnn_mean", "ProteinMPNN (T=0.1)", "mpnn")]
    order = rec.sort_values("rec_mpnn_mean").pdb_id.tolist()
    r = rec.set_index("pdb_id").loc[order]
    w = 0.2
    for k, (c, lab, key) in enumerate(cols):
        ax.bar(np.arange(len(r)) + (k - 1.5) * w, r[c], w, label=lab, color=COL[key])
    ax.set_xticks(range(len(r))); ax.set_xticklabels(order, rotation=60, fontsize=7)
    ax.set_ylabel("native sequence recovery"); ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.set_title("Held-out proteins (released 2022+, 16 single-chain X-ray structures)")
    fig.tight_layout(); fig.savefig(FIG / "01_sequence_recovery.png"); plt.close(fig)
    for c, _, key in cols:
        summary[f"recovery_{key}"] = dict(mean=float(rec[c].mean()), ci95=[float(v) for v in boot_ci(rec[c])])
    summary["wilcoxon_ours_vs_random_p"] = float(wilcoxon(rec.rec_ours_mean, rec.rec_random).pvalue)
    summary["wilcoxon_ours_vs_envmode_p"] = float(wilcoxon(rec.rec_ours_mean, rec.rec_env_mode).pvalue)
    summary["wilcoxon_ours_vs_mpnn_p"] = float(wilcoxon(rec.rec_ours_mean, rec.rec_mpnn_mean).pvalue)
    summary["max_identity_test_to_train"] = float(rec.max_identity_to_train_native.max())

    # Fig 2: CV over lambda
    g = cv.groupby("lam").recovery
    m, se = g.mean(), g.std() / np.sqrt(g.size())
    fig, ax = plt.subplots(figsize=(3.6, 3))
    ax.errorbar(m.index, m.values, yerr=se.values, marker="o", color=COL["ours"], capsize=3)
    ax.axhline(0.056, ls=":", color="grey"); ax.text(m.index.max(), 0.06, "random", ha="right", fontsize=7, color="grey")
    ax.set_xlabel(r"pair-term weight $\lambda$"); ax.set_ylabel("5-fold CV recovery (60 train proteins)")
    ax.set_ylim(0, 0.2)
    fig.tight_layout(); fig.savefig(FIG / "02_cv_pair_weight.png"); plt.close(fig)
    summary["cv_by_lambda"] = {str(k): float(v) for k, v in m.items()}
    summary["chosen_lambda"] = float(pot.lam)

    # Fig 3: self-consistency
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for method, key in [("random", "random"), ("ours", "ours"), ("proteinmpnn", "mpnn"), ("native", "native")]:
        d = sc[sc.method == method]
        ax.scatter(d.rmsd, d.plddt, s=22, color=COL[key], label=f"{method} (n={len(d)})", edgecolor="white", linewidth=0.4)
    ax.axvline(2, ls="--", color="k", lw=0.6); ax.axhline(70, ls="--", color="k", lw=0.6)
    ax.text(2.3, 25, "success: RMSD < 2 A\nand pLDDT > 70 (top left)", fontsize=7)
    ax.set_xlabel("Calpha RMSD of ESMFold prediction to target backbone (A)"); ax.set_ylabel("ESMFold mean pLDDT")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "03_self_consistency.png"); plt.close(fig)
    ok = sc.assign(ok=(sc.rmsd < 2) & (sc.plddt > 70)).groupby("method").ok.agg(["sum", "size"])
    summary["self_consistency"] = {m: dict(success=int(r["sum"]), n=int(r["size"]),
                                           median_rmsd=float(sc[sc.method == m].rmsd.median()),
                                           mean_plddt=float(sc[sc.method == m].plddt.mean())) for m, r in ok.iterrows()}

    # Fig 4: what the potential learned
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    order_aa = list("AVILMFWYCGPSTNQDEKRH")
    ix = [AA.index(a) for a in order_aa]
    bg = np.exp(pot.single).mean((0, 1))
    rel = (pot.single[:, 0, :] - np.log(bg))[:, ix]
    im = axs[0].imshow(rel, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    axs[0].set_xticks(range(20)); axs[0].set_xticklabels(order_aa)
    axs[0].set_yticks(range(5)); axs[0].set_yticklabels(["most exposed", "", "", "", "most buried"])
    axs[0].set_title("Helix positions: log P(aa | burial) / background")
    plt.colorbar(im, ax=axs[0], shrink=0.8)
    P = pot.pair[np.ix_(ix, ix)]
    im2 = axs[1].imshow(P, cmap="PuOr_r", vmin=-0.8, vmax=0.8)
    axs[1].set_xticks(range(20)); axs[1].set_xticklabels(order_aa, fontsize=6)
    axs[1].set_yticks(range(20)); axs[1].set_yticklabels(order_aa, fontsize=6)
    axs[1].set_title("Pair term: contact excess over single-site model")
    plt.colorbar(im2, ax=axs[1], shrink=0.8)
    fig.tight_layout(); fig.savefig(FIG / "04_learned_potential.png"); plt.close(fig)

    # composition entropy (bits): low values flag low-complexity designs
    from pdstarter.metrics import composition
    sh = lambda q: float(-(q[q > 0] * np.log2(q[q > 0])).sum())
    des = pd.read_csv(RES / "designed_sequences.csv")
    man = pd.read_csv(ROOT / "data" / "manifest.csv").set_index("pdb_id")
    summary["composition_entropy_bits"] = dict(
        native=float(np.mean([sh(composition(s)) for s in man[man.split == "test"].sequence])),
        ours=float(np.mean([sh(composition(s)) for s in des[des.method == "ours"].sequence])),
        proteinmpnn=float(np.mean([sh(composition(s)) for s in des[des.method == "proteinmpnn"].sequence])))
    summary["most_common_residue_fraction"] = {m: float(np.mean([max(composition(s)) for s in des[des.method == m].sequence]))
        for m in ("ours", "proteinmpnn")}
    summary["most_common_residue_fraction"]["native"] = float(np.mean([max(composition(s)) for s in man[man.split == "test"].sequence]))
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
