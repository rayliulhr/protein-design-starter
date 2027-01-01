# protein-design-starter: a fixed-backbone sequence-design baseline, benchmarked against ProteinMPNN

**[Try the interactive demo on Hugging Face](https://huggingface.co/spaces/rayliulhr/protein-evidence?project=protein-design-starter).** Switch between benchmark metrics to compare the baseline with ProteinMPNN. [Project entry on my website](https://hongruiliu.org/code.html#project-protein-design-starter)

A small, tested Python project that walks through the full loop of **structure-based protein sequence design** (inverse folding) on public structures: take a backbone, design a sequence for it, then ask whether the sequence recovers the native one and whether an independent structure predictor folds it back onto the target.

I am a protein biochemist (binding assays, biophysics, purification) learning computational design, and this is a starter project: a deliberately simple statistical design method written from scratch, evaluated honestly next to the state-of-the-art tool (ProteinMPNN) so that the gap is visible. It is not a production design tool and nothing here was tested in the lab.

![Sequence recovery](figures/01_sequence_recovery.png)

## Question

How far does a transparent, count-based design model (burial + secondary structure + residue-pair contacts, optimized by Monte Carlo) get on held-out backbones, and what does the standard *self-consistency* check (predict the designed sequence with ESMFold and compare to the target backbone) say about designs that look plausible by composition alone?

## Data (all public)

| Source | Use |
|---|---|
| [RCSB PDB](https://www.rcsb.org/) X-ray entries, resolution <= 1.8 A, one protein chain, 60-130 residues | 60 training and 16 held-out test backbones ([data/manifest.csv](data/manifest.csv)) |
| ProteinMPNN (Dauparas et al., *Science* 2022; MIT) | reference design method, run unmodified at a pinned commit |
| ESMFold (Lin et al., *Science* 2023) via the public ESM Atlas API | self-consistency structure prediction (cached in `results/esmfold/`) |

`scripts/fetch_data.py` picks one representative per 30% sequence-identity cluster (RCSB search). **Training pool:** released before 2020. **Test pool:** released 2022 or later, i.e. after ProteinMPNN's training cut-off (2021), and any test protein with 40% or more alignment identity to a training protein is dropped (largest remaining: 38%). Cleaned chains (first altloc, residues renumbered 1..N) are committed in `data/pdb/` (about 4 MB), so everything runs offline. No unpublished or lab data is used; only public PDB entries, public method code, and sequences generated here.

## Methods

- **Features** (`features.py`): burial = number of CB atoms within 10 A (virtual CB for Gly), binned into 5 training-set quantiles; 4-state secondary structure from phi/psi (helix, strand, loop, positive-phi; a crude assignment, not DSSP); residue pairs with CB-CB < 8 A and sequence separation >= 3.
- **Potential** (`potential.py`): `E(seq) = - sum_i log P(a_i | burial_i, ss_i) - lambda * sum_(i,j in contact) eps(a_i, a_j)`. The single-site term is smoothed residue frequencies per environment. The pair term is the log of observed over expected pair counts, where *expected* comes from the single-site model itself, so burial is not counted twice (an excess-contact term in the spirit of Miyazawa-Jernigan potentials). Both are fitted by counting on the 60 training structures.
- **Design** (`design.py`): heat-bath Monte Carlo over sequences, 30 sweeps, temperature cooled geometrically from 1.0 to 0.1; 8 designs per test backbone. Baselines: composition-matched random sequences, and the single most likely residue per environment (no sampling).
- **Reference** : ProteinMPNN `v_48_020`, T = 0.1, 8 sequences per backbone, seed 37 (`scripts/run_proteinmpnn.sh`).
- **Metrics** (`metrics.py`, `esmfold.py`): native sequence recovery; self-consistency = ESMFold prediction of the best-ranked design (lowest energy for this repo, best score for ProteinMPNN), Calpha RMSD to the target after superposition, mean pLDDT. A design is called *self-consistent* if RMSD < 2 A and pLDDT > 70. The pair-term weight lambda is chosen by 5-fold cross-validation over the training proteins, never on the test set.

## Results

**1. Sequence recovery on 16 held-out backbones** (mean over proteins, bootstrap 95% CI):

| Method | Recovery |
|---|---:|
| random, composition-matched | 5.8% (5.4-6.1) |
| most likely residue per environment | 17.4% (15.3-19.9) |
| **this repo, Monte Carlo on the potential** | **17.5% (15.6-19.7)** |
| ProteinMPNN, T = 0.1 | 46.3% (39.9-51.7) |

The baseline is clearly better than random (paired Wilcoxon p = 3e-5) and far below ProteinMPNN (p = 6e-5). It is *not* better than simply taking the most likely residue per environment (p = 0.67).

**2. The pair term did not help.** In cross-validation over lambda (0, 0.1, 0.25, 0.5, 1), recovery is flat at about 15.4-15.7% for lambda <= 0.25 and drops to 12.9% at lambda = 1 ([figure](figures/02_cv_pair_weight.png)). The argmax (lambda = 0.1) was used, which is effectively a single-site model. With 60 training proteins the pair statistics are too noisy to add information beyond burial and secondary structure, and a strong pair weight lets the optimizer exploit rare pairs such as Cys-Cys (the largest entry in the learned matrix, which reflects disulfides and metal sites in the training set).

![Learned potential](figures/04_learned_potential.png)

**3. Self-consistency exposes what recovery hides** (ESMFold, one design per protein, n = 16 per row):

| Sequence | Median RMSD to target | Mean pLDDT | RMSD < 2 A and pLDDT > 70 |
|---|---:|---:|---:|
| native (positive control) | 0.8 A | 90 | 14 / 16 |
| ProteinMPNN design | 0.8 A | 88 | 14 / 16 |
| **this repo's design** | 12.9 A | 53 | **0 / 16** |
| random, composition-matched | 16.6 A | 35 | 0 / 16 |

![Self-consistency](figures/03_self_consistency.png)

Even native sequences do not always pass (two of 16 fail, so 14/16 is the ceiling of this check), and ProteinMPNN matches it. The baseline's designs are somewhat more confident than random ones (pLDDT 53 vs 35) but none is predicted to fold onto the target.

**4. Why the baseline fails: low-complexity sequences.** The most common residue makes up 36% of the baseline's designs, versus 17% in native sequences and 21% in ProteinMPNN designs; composition entropy is 2.7 bits versus 3.8 (native) and 3.5 (ProteinMPNN). Sampling each position from environment-conditioned frequencies, with little context from neighbours, collapses toward Leu/Glu/Val-rich helical-looking sequences. Learned inverse-folding models avoid this because they condition each residue on the 3D neighbourhood and on residues already placed.

## Limitations

- **Small, single-run benchmark.** 16 test proteins, 8 designs each, one ESMFold prediction per method and protein, one ProteinMPNN seed. Confidence intervals are wide and ESMFold is a predictor, not an experiment.
- **ProteinMPNN and ESMFold may have seen related proteins in training.** The test structures were released after ProteinMPNN's cut-off and clustered at 30% identity, but homologs of the test proteins can still be in their training data, so their numbers are probably optimistic. The comparison to my baseline is therefore an upper bound on the gap.
- **Crude features.** Secondary structure comes from phi/psi windows, not DSSP; the potential has no side-chain packing, no solvation or electrostatics, no Rosetta-style energy, no explicit handling of Gly/Pro backbone constraints, and no multi-chain, ligand or interface design.
- **Single-domain, single-chain, X-ray, <= 1.8 A, 60-130 residues only.** Nothing here speaks to binder design, antibodies, membrane proteins or disordered proteins.
- **No wet-lab validation.** "Self-consistent" means a predicted structure matches the target, not that the protein expresses, folds or binds.

## Reproduce

```bash
git clone https://github.com/rayliulhr/protein-design-starter && cd protein-design-starter
pip install -r requirements.txt
python -m pytest -q                      # 15 tests, about 2 s, offline
python scripts/design.py data/pdb/7DES.pdb -n 4 --seed 1     # design 4 sequences for one backbone (offline)
```

Rebuilding the results (all steps are optional; committed outputs are already in `results/`):

```bash
make data        # re-download and re-select structures from RCSB (network)
make mpnn        # run upstream ProteinMPNN at the pinned commit (needs torch; CPU is fine)
make analysis    # cross-validation, design, ESMFold check (cached), figures -> results/, figures/
```

The walk-through notebook [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) steps through one held-out protein and is executed with committed outputs.

## Layout

```
src/pdstarter/   structure.py features.py potential.py design.py metrics.py esmfold.py
scripts/         fetch_data.py run_proteinmpnn.sh run_analysis.py make_figures.py design.py
data/            manifest.csv, pdb/ (cleaned chains)
results/         recovery_test.csv, self_consistency.csv, cv_lambda.csv, designed_sequences.csv,
                 summary.json, proteinmpnn/*.fa, esmfold/*.pdb, potential.npz
tests/           15 pytest tests: geometry, features, potential, design, metrics, split sanity, results
```

## Where this could go next

Planned extensions, none of which is done here: score designs with a physics-based energy (for example PyRosetta relax and interface metrics), use ProteinMPNN with fixed positions for a real redesign task, and learn backbone generation workflows (RFdiffusion) for binder design.

## Citation and licences

Code: MIT (see [LICENSE](LICENSE)). Structures: RCSB PDB (CC0). ProteinMPNN: Dauparas et al., *Science* 378:49 (2022), MIT. ESMFold: Lin et al., *Science* 379:1123 (2023).
