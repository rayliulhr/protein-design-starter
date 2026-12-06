#!/usr/bin/env bash
# Run upstream ProteinMPNN (MIT, https://github.com/dauparas/ProteinMPNN) on the held-out test structures.
# Needs torch (CPU is fine). Pinned commit for reproducibility. Outputs: results/proteinmpnn/<PDB>.fa
# Usage: bash scripts/run_proteinmpnn.sh   (set JOBS=n for parallel runs; existing outputs are skipped)
set -euo pipefail
cd "$(dirname "$0")/.."
PIN=8907e6671bfbfc92303b5f79c4b5e6ce47cdef57
[ -d external/ProteinMPNN ] || { mkdir -p external; git clone -q https://github.com/dauparas/ProteinMPNN external/ProteinMPNN; }
git -C external/ProteinMPNN checkout -q "$PIN"
mkdir -p results/proteinmpnn
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
run_one() {
  id=$1
  [ -s "results/proteinmpnn/$id.fa" ] && return 0
  tmp=$(mktemp -d)
  python external/ProteinMPNN/protein_mpnn_run.py --pdb_path "data/pdb/$id.pdb" --out_folder "$tmp" \
    --num_seq_per_target 8 --sampling_temp 0.1 --seed 37 --batch_size 1 --model_name v_48_020 > /dev/null
  cp "$tmp/seqs/$id.fa" "results/proteinmpnn/$id.fa"; rm -rf "$tmp"
}
export -f run_one
awk -F, 'NR>1 && $2=="test"{print $1}' data/manifest.csv | xargs -P "${JOBS:-1}" -I{} bash -c 'run_one {}'
echo done
