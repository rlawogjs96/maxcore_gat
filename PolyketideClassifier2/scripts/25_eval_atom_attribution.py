#!/usr/bin/env python3
"""
Evaluate atom-level GAT on held-out triplet test split.

Usage:
  python 25_eval_atom_attribution.py --checkpoint ../models/atom_gat/best_atom_gat.pt
  python 25_eval_atom_attribution.py --predict-smiles "CCO" --subset-threshold 0.5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from gnn_graph_utils import collate_atom_graphs, smiles_to_graph

import importlib.util
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data" / "atom_attribution"
DEFAULT_CKPT = SCRIPT_DIR.parent / "models" / "atom_gat" / "best_atom_gat.pt"
DEFAULT_MIBIG_LABELS = (
    SCRIPT_DIR.parent / "data" / "labels" / "mibig_weak_atom_labels.parquet"
)
DEFAULT_RAW_SET = SCRIPT_DIR.parents[1] / "raw_set.csv"
DEFAULT_POLYETHER_CLUSTERS = (
    "Lasalocid",
    "Monensin",
    "Nanchangmycin",
    "Nigericin",
    "Salinomycin",
)

_train_spec = importlib.util.spec_from_file_location(
    "train_atom_gat", SCRIPT_DIR / "24_train_atom_gat.py"
)
train_mod = importlib.util.module_from_spec(_train_spec)
assert _train_spec.loader is not None
_train_spec.loader.exec_module(train_mod)
AtomLevelGAT = train_mod.AtomLevelGAT
AtomGraphDataset = train_mod.AtomGraphDataset


def mol_from_smiles(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return mol


def connected_components(
    atom_ids: Set[int],
    mol: Chem.Mol,
) -> List[List[int]]:
    """Connected components induced by bonds with both ends in atom_ids."""
    if not atom_ids:
        return []
    adj: Dict[int, List[int]] = {i: [] for i in atom_ids}
    for bond in mol.GetBonds():
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()
        if a in atom_ids and b in atom_ids:
            adj[a].append(b)
            adj[b].append(a)

    components: List[List[int]] = []
    seen: Set[int] = set()
    for start in sorted(atom_ids):
        if start in seen:
            continue
        stack = [start]
        comp: List[int] = []
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            comp.append(v)
            for nb in adj[v]:
                if nb not in seen:
                    stack.append(nb)
        components.append(sorted(comp))
    return components


def largest_connected_component(atom_ids: Set[int], mol: Chem.Mol) -> List[int]:
    comps = connected_components(atom_ids, mol)
    if not comps:
        return []
    return max(comps, key=len)


def extract_pks_subset_smiles(
    mol: Chem.Mol,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[Optional[str], Dict[str, int]]:
    """
    Largest connected subgraph of atoms with pred >= threshold, as canonical SMILES.
    """
    n = mol.GetNumAtoms()
    if probs.shape[0] != n:
        raise ValueError(
            f"prob length {probs.shape[0]} != mol atoms {n}")

    pks_atoms = {i for i in range(n) if float(probs[i]) >= threshold}
    n_pks = len(pks_atoms)
    comps = connected_components(pks_atoms, mol)
    n_comp = len(comps)
    lcc = largest_connected_component(pks_atoms, mol)
    n_lcc = len(lcc)

    meta = {
        "n_atoms": n,
        "n_pks_atoms": n_pks,
        "n_pks_components": n_comp,
        "n_lcc_atoms": n_lcc,
    }
    if n_lcc == 0:
        return None, meta

    subset_smiles = Chem.MolFragmentToSmiles(
        mol,
        atomsToUse=lcc,
        canonical=True,
        isomericSmiles=True,
    )
    return subset_smiles, meta


@torch.no_grad()
def predict_atom_probs(
    model: nn.Module,
    device: torch.device,
    smiles: str,
) -> Tuple[np.ndarray, Chem.Mol]:
    mol = mol_from_smiles(smiles)
    nf, ei, ea = smiles_to_graph(smiles)
    if nf.shape[0] != mol.GetNumAtoms():
        raise RuntimeError("Graph atom count mismatch with RDKit mol")
    logits = model(
        torch.from_numpy(nf).to(device),
        torch.from_numpy(ei).to(device),
        torch.from_numpy(ea).to(device),
    ).squeeze(-1)
    return torch.sigmoid(logits).cpu().numpy(), mol


def evaluate_mibig_finals(
    model: nn.Module,
    device: torch.device,
    labels_path: Path,
    threshold: float = 0.5,
    out_csv: Optional[Path] = None,
) -> None:
    """
    Treat each MIBiG BGC final product (one SMILES per unique BGC, extracted from
    raw_set.csv by 21_label_mibig_weak_atoms.py) as a test molecule. Ground truth is
    the weak MCS atom labels (1=PKS core, 0=post-PKS tailoring). This is an
    out-of-distribution check vs a heuristic labeler, NOT a gold benchmark.
    """
    df = pd.read_parquet(labels_path)
    needed = {"bgc_id", "final_smiles", "atom_idx", "label"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{labels_path} missing columns: {sorted(missing)}")

    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    per_bgc: List[Dict[str, object]] = []
    n_mismatch = 0
    n_failed = 0

    for bgc_id, grp in df.groupby("bgc_id", sort=True):
        grp = grp.sort_values("atom_idx")
        final_smiles = str(grp["final_smiles"].iloc[0])
        cluster = str(grp.get("cluster_name", pd.Series([""])).iloc[0])
        gt = grp["label"].to_numpy().astype(np.int64)

        try:
            probs, mol = predict_atom_probs(model, device, final_smiles)
        except Exception as exc:  # invalid SMILES / featurization failure
            n_failed += 1
            per_bgc.append({"bgc_id": bgc_id, "cluster_name": cluster,
                            "status": f"predict_failed: {exc}"})
            continue

        if probs.shape[0] != gt.shape[0]:
            n_mismatch += 1
            per_bgc.append({
                "bgc_id": bgc_id, "cluster_name": cluster,
                "status": f"atom_count_mismatch model={probs.shape[0]} labels={gt.shape[0]}",
            })
            continue

        all_probs.append(probs)
        all_labels.append(gt)

        preds = (probs >= threshold).astype(np.int64)
        pred_frac = float(preds.mean())
        weak_frac = float(gt.mean())
        acc = float((preds == gt).mean())
        bgc_auprc = (
            float(average_precision_score(gt, probs))
            if 0 < gt.sum() < gt.shape[0] else float("nan")
        )
        per_bgc.append({
            "bgc_id": bgc_id,
            "cluster_name": cluster,
            "status": "ok",
            "n_atoms": int(gt.shape[0]),
            "weak_pks_fraction": weak_frac,
            "pred_pks_fraction": pred_frac,
            "abs_fraction_error": abs(pred_frac - weak_frac),
            "atom_accuracy": acc,
            "bgc_auprc": bgc_auprc,
        })

    if not all_probs:
        print("No BGCs could be evaluated (all failed or mismatched).")
        return

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    n_bgc_ok = sum(1 for r in per_bgc if r.get("status") == "ok")

    print("=== MIBiG final-product test (weak MCS labels) ===")
    print(f"Checkpoint atoms evaluated: {len(probs)} across {n_bgc_ok} BGCs")
    print(f"Skipped: {n_mismatch} atom-count mismatch, {n_failed} predict-failed")
    print(f"Weak-label PKS rate: {labels.mean():.3f}")
    print()
    print(f"Atom AUPRC:   {average_precision_score(labels, probs):.4f}")
    if 0 < labels.sum() < labels.shape[0]:
        print(f"Atom ROC-AUC: {roc_auc_score(labels, probs):.4f}")
    preds = (probs >= threshold).astype(np.int64)
    print(f"Atom F1 ({threshold}):  {f1_score(labels, preds):.4f}")
    print(f"Atom accuracy: {(preds == labels).mean():.4f}")

    # Per-BGC: does predicted PKS fraction track the weak PKS fraction?
    ok_rows = [r for r in per_bgc if r.get("status") == "ok"]
    weak_fracs = np.array([r["weak_pks_fraction"] for r in ok_rows])
    pred_fracs = np.array([r["pred_pks_fraction"] for r in ok_rows])
    if len(ok_rows) >= 2 and weak_fracs.std() > 0 and pred_fracs.std() > 0:
        pearson = float(np.corrcoef(weak_fracs, pred_fracs)[0, 1])
        print(f"\nPer-BGC PKS-fraction Pearson r (pred vs weak): {pearson:.3f}")
    mae = float(np.mean(np.abs(pred_fracs - weak_fracs)))
    print(f"Per-BGC PKS-fraction MAE: {mae:.3f}")

    ok_sorted = sorted(ok_rows, key=lambda r: r["abs_fraction_error"])
    print("\nClosest agreement (BGC):")
    for r in ok_sorted[:5]:
        print(f"  {r['bgc_id']} {r['cluster_name'][:24]:24s} "
              f"weak={r['weak_pks_fraction']:.2f} pred={r['pred_pks_fraction']:.2f} "
              f"acc={r['atom_accuracy']:.2f}")
    print("Largest disagreement (BGC):")
    for r in ok_sorted[-5:]:
        print(f"  {r['bgc_id']} {r['cluster_name'][:24]:24s} "
              f"weak={r['weak_pks_fraction']:.2f} pred={r['pred_pks_fraction']:.2f} "
              f"acc={r['atom_accuracy']:.2f}")

    if out_csv is not None:
        pd.DataFrame(per_bgc).to_csv(out_csv, index=False)
        print(f"\nWrote per-BGC results -> {out_csv}")


def _load_atom_label_io():
    spec = importlib.util.spec_from_file_location(
        "atom_label_io", SCRIPT_DIR / "atom_label_io.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _mean_or_nan(values: List[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _median_or_nan(values: List[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def _fmt(value: object) -> str:
    if isinstance(value, float):
        if np.isnan(value):
            return "nan"
        return f"{value:.3f}"
    return str(value)


def _pick_last_intermediate(bgc_df: pd.DataFrame) -> Optional[pd.Series]:
    mods = bgc_df[pd.to_numeric(bgc_df["module_num"], errors="coerce") >= 0].copy()
    if mods.empty:
        return None
    mods["_module_num"] = pd.to_numeric(mods["module_num"], errors="coerce")
    mods = mods.sort_values("_module_num")
    for _, row in mods.iloc[::-1].iterrows():
        smiles = str(row.get("intermediate_smiles", "")).strip()
        if smiles and Chem.MolFromSmiles(smiles) is not None:
            return row
    return None


def _prob_category_summary(mol: Chem.Mol, probs: np.ndarray) -> Dict[str, float]:
    ring_atoms = set()
    for ring in mol.GetRingInfo().AtomRings():
        ring_atoms.update(ring)

    categories: Dict[str, List[float]] = {
        "carbon_mean": [],
        "carbon_median": [],
        "hetero_mean": [],
        "ring_carbon_mean": [],
        "ring_carbon_median": [],
        "acyclic_carbon_mean": [],
        "oxygen_attached_carbon_mean": [],
        "terminal_methyl_mean": [],
        "carbonyl_carbon_mean": [],
        "ether_oxygen_mean": [],
        "hydroxyl_like_oxygen_mean": [],
    }

    carbon_probs: List[float] = []
    hetero_probs: List[float] = []
    ring_carbon_probs: List[float] = []
    acyclic_carbon_probs: List[float] = []
    oxygen_attached_carbon_probs: List[float] = []
    terminal_methyl_probs: List[float] = []
    carbonyl_probs: List[float] = []
    ether_oxygen_probs: List[float] = []
    hydroxyl_like_oxygen_probs: List[float] = []

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        p = float(probs[idx])
        if atom.GetAtomicNum() == 6:
            carbon_probs.append(p)
            if idx in ring_atoms:
                ring_carbon_probs.append(p)
            else:
                acyclic_carbon_probs.append(p)
            if any(nb.GetAtomicNum() == 8 for nb in atom.GetNeighbors()):
                oxygen_attached_carbon_probs.append(p)
            if atom.GetDegree() == 1 and atom.GetTotalNumHs() == 3:
                terminal_methyl_probs.append(p)
            if any(
                bond.GetBondTypeAsDouble() == 2.0
                and bond.GetOtherAtom(atom).GetAtomicNum() == 8
                for bond in atom.GetBonds()
            ):
                carbonyl_probs.append(p)
        else:
            hetero_probs.append(p)
            if atom.GetAtomicNum() == 8:
                carbon_neighbors = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 6)
                if carbon_neighbors >= 2:
                    ether_oxygen_probs.append(p)
                else:
                    hydroxyl_like_oxygen_probs.append(p)

    return {
        "carbon_mean": _mean_or_nan(carbon_probs),
        "carbon_median": _median_or_nan(carbon_probs),
        "hetero_mean": _mean_or_nan(hetero_probs),
        "ring_carbon_mean": _mean_or_nan(ring_carbon_probs),
        "ring_carbon_median": _median_or_nan(ring_carbon_probs),
        "acyclic_carbon_mean": _mean_or_nan(acyclic_carbon_probs),
        "oxygen_attached_carbon_mean": _mean_or_nan(oxygen_attached_carbon_probs),
        "terminal_methyl_mean": _mean_or_nan(terminal_methyl_probs),
        "carbonyl_carbon_mean": _mean_or_nan(carbonyl_probs),
        "ether_oxygen_mean": _mean_or_nan(ether_oxygen_probs),
        "hydroxyl_like_oxygen_mean": _mean_or_nan(hydroxyl_like_oxygen_probs),
    }


def _ring_score_rows(
    cluster: str,
    mol: Chem.Mol,
    probs: np.ndarray,
    threshold: float,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for ring_idx, ring in enumerate(mol.GetRingInfo().AtomRings(), start=1):
        ring_set = set(ring)
        ring_probs = [float(probs[i]) for i in ring]
        carbon_probs = [
            float(probs[i])
            for i in ring
            if mol.GetAtomWithIdx(i).GetAtomicNum() == 6
        ]
        exocyclic_o = 0
        for atom_idx in ring:
            atom = mol.GetAtomWithIdx(atom_idx)
            for nb in atom.GetNeighbors():
                if nb.GetIdx() not in ring_set and nb.GetAtomicNum() == 8:
                    exocyclic_o += 1
        rows.append({
            "cluster": cluster,
            "ring_idx": ring_idx,
            "ring_size": len(ring),
            "o_in_ring": sum(
                1 for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() == 8
            ),
            "c_in_ring": sum(
                1 for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() == 6
            ),
            "exocyclic_o_neighbors": exocyclic_o,
            "ring_mean": _mean_or_nan(ring_probs),
            "ring_carbon_mean": _mean_or_nan(carbon_probs),
            "ring_carbon_median": _median_or_nan(carbon_probs),
            "n_ring_atoms_pred_pks": sum(1 for i in ring if float(probs[i]) >= threshold),
        })
    return rows


def evaluate_polyether_raw_set(
    model: nn.Module,
    device: torch.device,
    raw_set: Path,
    clusters: List[str],
    threshold: float = 0.5,
) -> None:
    """
    Focused pure-GAT report for polyether ionophore finals.

    This deliberately reports atom probabilities and weak MCS label agreement only;
    it does not call deterministic_stage backbone search.
    """
    raw = pd.read_csv(raw_set)
    label_io = _load_atom_label_io()

    comparison_rows: List[Dict[str, object]] = []
    partial_rows: List[Dict[str, object]] = []
    category_rows: List[Dict[str, object]] = []
    ring_rows: List[Dict[str, object]] = []

    for cluster in clusters:
        cluster_df = raw[raw["cluster_name"].eq(cluster)]
        if cluster_df.empty:
            comparison_rows.append({"cluster": cluster, "status": "missing_cluster"})
            continue

        # One representative BGC per cluster avoids double-counting duplicated systems.
        bgc_id = str(cluster_df["bgc_id"].iloc[0])
        bgc_df = cluster_df[cluster_df["bgc_id"].eq(bgc_id)]
        final_rows = bgc_df[bgc_df["module"].eq("final product")]
        last_row = _pick_last_intermediate(bgc_df)
        if final_rows.empty or last_row is None:
            comparison_rows.append({"cluster": cluster, "bgc_id": bgc_id, "status": "missing_final_or_core"})
            continue

        final_smiles = str(final_rows.iloc[0]["intermediate_smiles"]).strip()
        last_smiles = str(last_row["intermediate_smiles"]).strip()
        last_module = int(pd.to_numeric(last_row["module_num"], errors="coerce"))

        final_probs, final_mol = predict_atom_probs(model, device, final_smiles)
        last_probs, last_mol = predict_atom_probs(model, device, last_smiles)

        for input_kind, mol, probs, module_num in (
            ("final_product", final_mol, final_probs, -1),
            ("last_intermediate", last_mol, last_probs, last_module),
        ):
            _, meta = extract_pks_subset_smiles(mol, probs, threshold=threshold)
            carbon_probs = [
                float(probs[a.GetIdx()]) for a in mol.GetAtoms() if a.GetAtomicNum() == 6
            ]
            hetero_probs = [
                float(probs[a.GetIdx()]) for a in mol.GetAtoms() if a.GetAtomicNum() != 6
            ]
            comparison_rows.append({
                "cluster": cluster,
                "bgc_id": bgc_id,
                "input_kind": input_kind,
                "module_num": module_num,
                "n_atoms": mol.GetNumAtoms(),
                "n_pks": meta["n_pks_atoms"],
                "pks_frac": meta["n_pks_atoms"] / mol.GetNumAtoms(),
                "n_components": meta["n_pks_components"],
                "lcc_atoms": meta["n_lcc_atoms"],
                "mean_prob": float(np.mean(probs)),
                "median_prob": float(np.median(probs)),
                "carbon_mean": _mean_or_nan(carbon_probs),
                "carbon_median": _median_or_nan(carbon_probs),
                "hetero_mean": _mean_or_nan(hetero_probs),
            })

        core_mol = Chem.MolFromSmiles(last_smiles)
        weak_pks_atoms = label_io.pks_precursor_atoms(core_mol, final_mol)
        weak_labels = np.array(
            [1 if i in weak_pks_atoms else 0 for i in range(final_mol.GetNumAtoms())],
            dtype=np.int64,
        )
        preds = (final_probs >= threshold).astype(np.int64)
        pks_mask = weak_labels == 1
        tail_mask = weak_labels == 0
        partial_rows.append({
            "cluster": cluster,
            "bgc_id": bgc_id,
            "weak_pks_frac": float(weak_labels.mean()),
            "pred_pks_frac": float(preds.mean()),
            "pks_recall": float((preds[pks_mask] == 1).mean()) if pks_mask.any() else float("nan"),
            "tailoring_recall": float((preds[tail_mask] == 0).mean()) if tail_mask.any() else float("nan"),
            "weak_pks_mean_prob": _mean_or_nan([float(final_probs[i]) for i in np.where(pks_mask)[0]]),
            "weak_tail_mean_prob": _mean_or_nan([float(final_probs[i]) for i in np.where(tail_mask)[0]]),
            "bgc_auprc": (
                float(average_precision_score(weak_labels, final_probs))
                if 0 < weak_labels.sum() < weak_labels.shape[0] else float("nan")
            ),
        })

        category = {"cluster": cluster}
        category.update(_prob_category_summary(final_mol, final_probs))
        category_rows.append(category)
        ring_rows.extend(_ring_score_rows(cluster, final_mol, final_probs, threshold))

    def print_table(title: str, rows: List[Dict[str, object]]) -> None:
        print(f"\n=== {title} ===")
        if not rows:
            print("(none)")
            return
        cols = list(rows[0].keys())
        print(",".join(cols))
        for row in rows:
            print(",".join(_fmt(row.get(c, "")) for c in cols))

    print("=== Polyether pure-GAT report ===")
    print(f"raw_set={raw_set}")
    print(f"threshold={threshold}")
    print(f"clusters={','.join(clusters)}")
    print_table("Final vs last-intermediate GAT probabilities", comparison_rows)
    print_table("Partial weak-label agreement on final products", partial_rows)
    print_table("Final-product category score summary", category_rows)
    print_table("Final-product ring score summary", ring_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--predict-smiles", type=str, default=None)
    parser.add_argument(
        "--mibig-eval",
        action="store_true",
        help="Evaluate on MIBiG BGC final products (raw_set.csv) vs weak MCS labels.",
    )
    parser.add_argument(
        "--mibig-labels",
        type=Path,
        default=DEFAULT_MIBIG_LABELS,
        help="Weak MIBiG atom-label parquet (from 21_label_mibig_weak_atoms.py).",
    )
    parser.add_argument(
        "--mibig-out-csv",
        type=Path,
        default=None,
        help="Optional path to write per-BGC MIBiG eval results.",
    )
    parser.add_argument(
        "--subset-threshold",
        type=float,
        default=0.5,
        help="Atom prob >= this value is included in the PKS mask before LCC extraction.",
    )
    parser.add_argument(
        "--no-pks-subset-smiles",
        action="store_true",
        help="With --predict-smiles, skip maximum-PKS-subset SMILES extraction.",
    )
    parser.add_argument(
        "--polyether-report",
        action="store_true",
        help="Print focused pure-GAT diagnostics for representative polyether BGCs in raw_set.csv.",
    )
    parser.add_argument(
        "--raw-set",
        type=Path,
        default=DEFAULT_RAW_SET,
        help="raw_set.csv path used by --polyether-report.",
    )
    parser.add_argument(
        "--polyether-clusters",
        default=",".join(DEFAULT_POLYETHER_CLUSTERS),
        help="Comma-separated cluster names used by --polyether-report.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if args.polyether_report:
        clusters = [c.strip() for c in args.polyether_clusters.split(",") if c.strip()]
        evaluate_polyether_raw_set(
            model,
            device,
            args.raw_set,
            clusters,
            threshold=args.subset_threshold,
        )
        return

    if args.mibig_eval:
        evaluate_mibig_finals(
            model,
            device,
            args.mibig_labels,
            threshold=args.subset_threshold,
            out_csv=args.mibig_out_csv,
        )
        return

    if args.predict_smiles:
        probs, mol = predict_atom_probs(model, device, args.predict_smiles)
        thr = args.subset_threshold
        pks_frac = float((probs >= thr).mean())
        print(f"Input SMILES: {args.predict_smiles}")
        print(f"Atoms: {mol.GetNumAtoms()}")
        print(f"PKS atom fraction (pred>={thr}): {pks_frac:.3f}")
        if not args.no_pks_subset_smiles:
            subset_smiles, meta = extract_pks_subset_smiles(mol, probs, threshold=thr)
            print(
                f"PKS atoms (pred>={thr}): {meta['n_pks_atoms']}/{meta['n_atoms']} "
                f"in {meta['n_pks_components']} connected component(s)"
            )
            print(
                f"Largest connected PKS component: {meta['n_lcc_atoms']} atoms"
            )
            if subset_smiles is None:
                print("Maximum PKS subset SMILES: (none — empty mask)")
            else:
                print(f"Maximum PKS subset SMILES: {subset_smiles}")
        return

    test_ds = AtomGraphDataset(args.data_dir / "test.parquet")
    loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_atom_graphs,
    )
    criterion = nn.BCEWithLogitsLoss()

    all_probs = []
    all_labels = []
    total_loss = 0.0
    n = 0

    with torch.no_grad():
        for batch in loader:
            node_feat = batch["node_feat"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_attr = batch["edge_attr"].to(device)
            y = batch["node_labels"].to(device)
            logits = model(node_feat, edge_index, edge_attr).squeeze(-1)
            loss = criterion(logits, y)
            total_loss += loss.item()
            n += 1
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(y.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    print(f"Test molecules: {len(test_ds)}")
    print(f"Test loss: {total_loss / max(n, 1):.4f}")
    print(f"Test AUPRC: {average_precision_score(labels, probs):.4f}")
    print(f"Test ROC-AUC: {roc_auc_score(labels, probs):.4f}")
    print(f"Test F1 (0.5): {f1_score(labels, probs >= 0.5):.4f}")
    print(f"Label PKS rate: {labels.mean():.3f}")


if __name__ == "__main__":
    main()
