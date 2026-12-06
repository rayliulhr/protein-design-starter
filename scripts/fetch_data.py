"""Build the public structure set (RCSB PDB) used by the project.

Two non-overlapping pools of single-chain, X-ray, <=1.8 A, 60-130 residue proteins, one representative
per 30% sequence-identity cluster (RCSB search 'group_by'):
  train pool: initial release before 2020-01-01
  test  pool: initial release on/after 2022-01-01 (after ProteinMPNN's training-data cut-off, 2021-08);
test entries with >= 40% alignment identity to any training protein are dropped
Cleaned chains (ATOM records, first altloc, standard residues) are written to data/pdb/.
Needs network; the cleaned files are already committed, so you only run this to rebuild the set.
"""
import csv, json, random, sys, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pdstarter.structure import load_backbone, is_continuous  # noqa: E402
from pdstarter.metrics import identity  # noqa: E402

MAX_TEST_TRAIN_IDENTITY = 0.40   # alignment identity (matches / shorter length); short unrelated proteins reach ~0.25-0.35

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "pdb"
OUT.mkdir(parents=True, exist_ok=True)


def search(date_op: str, date: str, seed: int):
    t = lambda a, op, v: {"type": "terminal", "service": "text", "parameters": {"attribute": a, "operator": op, "value": v}}
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        t("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        t("rcsb_entry_info.resolution_combined", "less_or_equal", 1.8),
        t("rcsb_entry_info.polymer_entity_count_protein", "equals", 1),
        t("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 1),
        t("entity_poly.rcsb_sample_sequence_length", "range", {"from": 60, "to": 130, "include_lower": True, "include_upper": True}),
        t("rcsb_entry_info.nonpolymer_entity_count", "less_or_equal", 3),
        t("rcsb_accession_info.initial_release_date", date_op, date)]},
        "request_options": {"group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30},
                            "group_by_return_type": "representatives", "paginate": {"start": 0, "rows": 1000}},
        "return_type": "polymer_entity"}
    req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", json.dumps(q).encode(),
                                 {"Content-Type": "application/json"})
    ids = sorted({r["identifier"].split("_")[0] for r in json.load(urllib.request.urlopen(req))["result_set"]})
    random.Random(seed).shuffle(ids)
    return ids


def clean(pdb_id: str) -> Path | None:
    raw = urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb_id}.pdb").read().decode()
    lines, chain, last, n = [], None, None, 0
    for ln in raw.splitlines():
        if ln.startswith("ATOM") and ln[16] in " A":
            chain = chain or ln[21]
            if ln[21] == chain and ln[76:78].strip() != "H":
                if ln[22:27] != last:          # renumber residues 1..N (drops numbering gaps and insertion codes)
                    last, n = ln[22:27], n + 1
                lines.append(ln[:16] + " " + ln[17:22] + f"{n:4d} " + ln[27:])
    p = OUT / f"{pdb_id}.pdb"
    p.write_text("\n".join(lines) + "\nEND\n")
    bb = load_backbone(p)
    ok = 60 <= len(bb) <= 130 and is_continuous(bb) and len(set(bb.seq)) >= 14
    if not ok:
        p.unlink()
        return None
    return p


def main(n_train=60, n_test=16):
    rows = []
    for split, op, date, n, seed in [("train", "less", "2020-01-01", n_train, 0), ("test", "greater_or_equal", "2022-01-01", n_test, 1)]:
        got = 0
        for pid in search(op, date, seed):
            if got >= n:
                break
            try:
                p = clean(pid)
            except Exception as e:  # network / parse problems: skip entry
                print("skip", pid, e); continue
            if p:
                bb = load_backbone(p)
                if split == "test" and max(identity(bb.seq, r["sequence"]) for r in rows if r["split"] == "train") >= MAX_TEST_TRAIN_IDENTITY:
                    p.unlink(); print("drop (similar to a training protein)", pid); continue
                rows.append(dict(pdb_id=pid, split=split, length=len(bb), sequence=bb.seq))
                got += 1
        print(split, got)
    with open(ROOT / "data" / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pdb_id", "split", "length", "sequence"])
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
