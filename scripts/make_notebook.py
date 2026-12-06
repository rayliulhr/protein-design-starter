"""Build notebooks/walkthrough.ipynb (executed afterwards with nbconvert)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# Fixed-backbone design walkthrough\n\nOne held-out protein, step by step: environment features, the learned potential, a design, and how it compares to ProteinMPNN and to the native sequence. Everything runs offline from the committed files."),
    code("import sys; sys.path.insert(0, '../src')\nimport numpy as np, pandas as pd\nfrom pathlib import Path\nfrom pdstarter import *\nfrom pdstarter.potential import Potential\nROOT = Path('..')\nman = pd.read_csv(ROOT/'data/manifest.csv')\npid = '7DES'                      # a 2022+ structure, not in the training set\nbb = load_backbone(ROOT/f'data/pdb/{pid}.pdb')\nprint(pid, len(bb), 'residues'); print(bb.seq)"),
    md("## 1. Environment features from backbone coordinates\nBurial = number of CB atoms within 10 A. Secondary structure is a crude phi/psi assignment (H helix, E strand, L loop, P positive phi)."),
    code("z = np.load(ROOT/'results/potential.npz')\npot = Potential(z['edges'], z['single'], z['pair'], float(z['lam']))\nb, ss, pairs = environment(bb, pot.edges)\nprint('burial bin edges:', np.round(pot.edges, 1))\nprint(secondary_structure(bb))\nprint('burial bins :', ''.join(map(str, b)))\nprint(len(pairs), 'residue pairs in contact')"),
    md("## 2. Design with Monte Carlo on the potential\nHeat-bath sampling with cooling from T=1 to T=0.1."),
    code("rng = np.random.default_rng(0)\nseq, e, trace = design(bb, pot, rng=rng)\nprint('native:', bb.seq); print('design:', to_str(seq))\nprint(f'energy {e:.1f} (native sequence: {pot.energy(bb, bb.seq_idx):.1f}, random: {pot.energy(bb, rng.integers(0,20,len(bb))):.1f})')\nprint('native recovery:', round(recovery(to_str(seq), bb.seq), 3))"),
    md("## 3. Compare with ProteinMPNN and the ESMFold self-consistency check (cached results)"),
    code("d = pd.read_csv(ROOT/'results/designed_sequences.csv'); sc = pd.read_csv(ROOT/'results/self_consistency.csv')\nbest = d[(d.pdb_id==pid)&(d['rank']==0)]\nfor r in best.itertuples(): print(f'{r.method:12s} recovery={recovery(r.sequence, bb.seq):.2f}  {r.sequence}')\nsc[sc.pdb_id==pid][['method','recovery','rmsd','plddt']].round(2)"),
    md("A design counts as self-consistent if ESMFold predicts it with Calpha RMSD < 2 A to the target backbone and mean pLDDT > 70. The ProteinMPNN design passes; the statistical baseline does not. See the README for all 16 proteins."),
]
Path("notebooks").mkdir(exist_ok=True)
nbf.write(nb, "notebooks/walkthrough.ipynb")
