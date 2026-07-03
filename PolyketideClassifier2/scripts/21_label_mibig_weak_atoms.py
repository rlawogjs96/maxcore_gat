"""
Weak atom labels for Type I PKS finals in raw_set.csv.

For each BGC final product, align the last module intermediate (max module_num)
to the final SMILES via MCS (krswaps.pks_precursor_atoms). Mapped final atoms = PKS (1);
unmapped = post-PKS tailoring (0).

Outputs under data/labels/:
  mibig_weak_atom_labels.parquet
  mibig_weak_bgc_summary.csv
  manifest.json

Usage:
  export PYTHONPATH="/path/to/max_subset/RetroTideV2:$PYTHONPATH"
  cd PolyketideClassifier/scripts
  python 21_label_mibig_weak_atoms.py
  python 21_label_mibig_weak_atoms.py --bgc BGC0000040
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from rdkit import Chem

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
RETROTIDE_ROOT = ROOT / "RetroTideV2"
sys.path.insert(0, str(RETROTIDE_ROOT))

from krswaps.krswaps import mcs_search, pks_precursor_atoms  # noqa: E402

DEFAULT_RAW = ROOT / "raw_set.csv"
OUTPUT_DIR = SCRIPT_DIR.parent / "data" / "labels"
PARQUET_OUT = OUTPUT_DIR / "mibig_weak_atom_labels.parquet"
SUMMARY_OUT = OUTPUT_DIR / "mibig_weak_bgc_summary.csv"
MANIFEST_OUT = OUTPUT_DIR / "mibig_weak_manifest.json"


def mol_from_smiles(smiles: str) -> Optional[Chem.Mol]:
    if not smiles or not str(smiles).strip():
        return None
    try:
        mol = Chem.MolFromSmiles(str(smiles).strip())
        if mol is None:
            return None
        return Chem.RemoveHs(mol)
    except Exception:
        return None


def pick_core_smiles(bgc_df: pd.DataFrame) -> Tuple[Optional[str], int]:
    """Last module row (max module_num) with parseable intermediate_smiles."""
    mods = bgc_df[bgc_df["module_num"] >= 0].copy()
    if mods.empty:
        return None, -1
    mods = mods.sort_values("module_num")
    for module_num in reversed(mods["module_num"].tolist()):
        row = mods[mods["module_num"] == module_num].iloc[-1]
        smi = row.get("intermediate_smiles", "")
        if mol_from_smiles(smi) is not None:
            return str(smi).strip(), int(module_num)
    return None, -1


def label_final_vs_core(
    final_smiles: str,
    core_smiles: str,
) -> Tuple[Optional[List[int]], Dict[str, float]]:
    """
    Returns per-atom labels on final mol (1=PKS, 0=tailoring) and summary metrics.
    """
    final_mol = mol_from_smiles(final_smiles)
    core_mol = mol_from_smiles(core_smiles)
    if final_mol is None or core_mol is None:
        return None, {"error": 1.0}

    n_atoms = final_mol.GetNumAtoms()
    if n_atoms == 0:
        return None, {"error": 1.0}

    pks_atoms = pks_precursor_atoms(core_mol, final_mol)
    mcs_atoms, _ = mcs_search(core_mol, final_mol, chiral=False)
    mcs_frac = (mcs_atoms / n_atoms) if n_atoms else 0.0

    labels = [1 if i in pks_atoms else 0 for i in range(n_atoms)]
    n_pks = sum(labels)
    n_tailor = n_atoms - n_pks
    heavy_pks = sum(
        1 for i in pks_atoms if final_mol.GetAtomWithIdx(i).GetAtomicNum() > 1
    )
    n_heavy = sum(1 for a in final_mol.GetAtoms() if a.GetAtomicNum() > 1)

    stats = {
        "n_atoms": float(n_atoms),
        "n_pks_atoms": float(n_pks),
        "n_tailoring_atoms": float(n_tailor),
        "pks_atom_fraction": n_pks / n_atoms,
        "tailoring_atom_fraction": n_tailor / n_atoms,
        "mcs_atom_count": float(mcs_atoms),
        "mcs_fraction_of_final": mcs_frac,
        "pks_heavy_fraction": (heavy_pks / n_heavy) if n_heavy else 0.0,
        "error": 0.0,
    }
    return labels, stats


def process_bgc(bgc_id: str, bgc_df: pd.DataFrame) -> Tuple[List[dict], Optional[dict]]:
    final_rows = bgc_df[bgc_df["module_num"] == -1]
    if final_rows.empty:
        return [], None
    final_smiles = str(final_rows.iloc[0]["intermediate_smiles"]).strip()
    cluster_name = str(final_rows.iloc[0]["cluster_name"])
    core_smiles, core_module = pick_core_smiles(bgc_df)
    if not core_smiles:
        return [], {
            "bgc_id": bgc_id,
            "cluster_name": cluster_name,
            "status": "no_parseable_core",
            "core_module_num": core_module,
        }

    labels, stats = label_final_vs_core(final_smiles, core_smiles)
    if labels is None:
        return [], {
            "bgc_id": bgc_id,
            "cluster_name": cluster_name,
            "status": "labeling_failed",
            "core_module_num": core_module,
        }

    records = []
    for atom_idx, label in enumerate(labels):
        records.append({
            "bgc_id": bgc_id,
            "cluster_name": cluster_name,
            "final_smiles": final_smiles,
            "core_smiles": core_smiles,
            "core_module_num": core_module,
            "atom_idx": atom_idx,
            "label": label,
            "label_meaning": "pks" if label == 1 else "tailoring",
        })

    summary = {
        "bgc_id": bgc_id,
        "cluster_name": cluster_name,
        "status": "ok",
        "final_smiles": final_smiles,
        "core_smiles": core_smiles,
        "core_module_num": core_module,
        **{k: v for k, v in stats.items()},
    }
    return records, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="MIBiG weak atom labels via MCS")
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--bgc", type=str, default=None, help="Single BGC id")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    bgc_ids = [args.bgc] if args.bgc else sorted(df["bgc_id"].unique())
    all_records: List[dict] = []
    summaries: List[dict] = []

    for bgc_id in bgc_ids:
        bgc_df = df[df["bgc_id"] == bgc_id]
        recs, summary = process_bgc(bgc_id, bgc_df)
        all_records.extend(recs)
        if summary is not None:
            summaries.append(summary)

    if all_records:
        out_df = pd.DataFrame(all_records)
        out_df.to_parquet(PARQUET_OUT, index=False)
        print(f"Wrote {len(out_df)} atom rows -> {PARQUET_OUT}")
    else:
        print("No atom labels produced.")

    sum_df = pd.DataFrame(summaries)
    sum_df.to_csv(SUMMARY_OUT, index=False)
    print(f"Wrote {len(sum_df)} BGC summaries -> {SUMMARY_OUT}")

    ok = sum_df[sum_df["status"] == "ok"] if not sum_df.empty else sum_df
    if not ok.empty:
        print("\nPKS atom fraction (final) — distribution:")
        print(ok["pks_atom_fraction"].describe().to_string())
        print(f"\nMedian MCS fraction of final: {ok['mcs_fraction_of_final'].median():.3f}")
        low = ok.nsmallest(5, "pks_atom_fraction")[
            ["bgc_id", "cluster_name", "pks_atom_fraction", "core_module_num"]
        ]
        high = ok.nlargest(5, "pks_atom_fraction")[
            ["bgc_id", "cluster_name", "pks_atom_fraction", "core_module_num"]
        ]
        print("\nMost tailoring-heavy (lowest PKS atom fraction):")
        print(low.to_string(index=False))
        print("\nMost PKS-dominated:")
        print(high.to_string(index=False))

    manifest = {
        "label_convention": {"1": "pks", "0": "tailoring"},
        "method": "MCS map last module intermediate -> final (krswaps.pks_precursor_atoms)",
        "n_bgcs": len(bgc_ids),
        "n_ok": int((sum_df["status"] == "ok").sum()) if not sum_df.empty else 0,
        "input": str(args.input),
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
