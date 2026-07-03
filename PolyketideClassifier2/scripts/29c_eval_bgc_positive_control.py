#!/usr/bin/env python3
"""
Evaluate atom-GAT on all Type I BGC finals in raw_set.csv.

Ground truth (positive control): atoms on the **final product** that MCS-map to
the **last module intermediate** (max ``module_num``), i.e. the maximum PKS subset
before post-PKS tailoring — same definition as ``21_label_mibig_weak_atoms.py``.

The model sees only the final-product SMILES and predicts per-atom P(PKS).

Usage:
  python 29c_eval_bgc_positive_control.py
  python 29c_eval_bgc_positive_control.py --checkpoint ../models/maxcore_gat/best_atom_gat.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFMCS
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

# A polyether/internal-cyclization final product is assembled by the PKS as a
# (near) full-length chain and then internally cyclized post-PKS. Almost no atoms
# are *appended*; instead C-C/C=C bonds become C-O-C ether/ring bonds. Strict
# (bond-order-exact) MCS to the offloaded chain therefore drops most backbone
# atoms, while a bond-order-relaxed MCS recovers them. The gap between the two
# is a topology-shift signal: ~0 for additive tailoring, large for polyethers.
TOPOLOGICAL_GAP_THRESHOLD = 0.15

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
DEFAULT_RAW = ROOT / "raw_set.csv"
DEFAULT_CKPT = SCRIPT_DIR.parent / "models" / "maxcore_gat" / "best_atom_gat.pt"
DEFAULT_OUT = SCRIPT_DIR.parent / "data" / "case_study" / "mibig"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eval_mod = _load_module("eval_atom", SCRIPT_DIR / "25_eval_atom_attribution.py")
label_io = _load_module("atom_label_io", SCRIPT_DIR / "atom_label_io.py")


def mol_from_smiles(smiles: str):
    if not smiles or not str(smiles).strip():
        return None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    return Chem.RemoveHs(mol) if mol is not None else None


def offloaded_core_mol(smiles: str):
    """Sanitized, chain-released reference core from a raw module intermediate.

    Module intermediates in raw_set.csv are ACP/thioester-bound and contain
    dummy sulfur (``C(=O)[S]``) plus underspecified radical carbons (``[CH]``,
    ``[C]``) from KR/DH/ER steps. ``Chem.MolFromSmiles`` succeeds on some of
    these only with sanitize disabled, and the raw form is not a real molecule.
    This releases the thioester to a carboxylic acid (S dummy -> O) and clears
    radicals so downstream MCS runs on a valid offloaded product, not a dummy.
    """
    if not smiles or not str(smiles).strip():
        return None
    m = Chem.MolFromSmiles(str(smiles).strip(), sanitize=False)
    if m is None:
        return None
    for atom in m.GetAtoms():
        if atom.GetSymbol() == "S" and atom.GetDegree() == 1:
            atom.SetAtomicNum(8)  # thioester dummy S -> hydroxyl O (offloaded acid)
    for atom in m.GetAtoms():
        atom.SetNumRadicalElectrons(0)
        atom.SetNoImplicit(False)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return m


def _heavy(mol) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)


def _mcs_coverage(final_mol, core_mol, bond_compare) -> float:
    """Fraction of final-product heavy atoms covered by MCS to core_mol."""
    n_final = _heavy(final_mol)
    if n_final == 0 or core_mol is None:
        return 0.0
    res = rdFMCS.FindMCS(
        [final_mol, core_mol],
        timeout=20,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=bond_compare,
        ringMatchesRingOnly=False,
        completeRingsOnly=False,
    )
    return res.numAtoms / n_final


def structure_recovery_metrics(final_mol, core_mol) -> Dict[str, float]:
    """Structure-level agreement between the final product and the offloaded core.

    Reports strict (bond-order-exact) and relaxed (bond-order-agnostic, i.e.
    ring open/close tolerant) MCS coverage of the final product, plus their gap.
    A large gap flags topological (internal-cyclization) tailoring, where per-atom
    "appended tailoring" labeling is ill-posed.
    """
    strict = _mcs_coverage(final_mol, core_mol, rdFMCS.BondCompare.CompareOrderExact)
    relaxed = _mcs_coverage(final_mol, core_mol, rdFMCS.BondCompare.CompareAny)
    gap = relaxed - strict
    return {
        "strict_mcs_coverage": strict,
        "relaxed_mcs_coverage": relaxed,
        "topological_gap": gap,
        "tailoring_regime": (
            "topological" if gap >= TOPOLOGICAL_GAP_THRESHOLD else "additive"
        ),
    }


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
    final_mol = mol_from_smiles(final_smiles)
    core_mol = mol_from_smiles(core_smiles)
    if final_mol is None or core_mol is None:
        return None, {"error": 1.0}

    n_atoms = final_mol.GetNumAtoms()
    if n_atoms == 0:
        return None, {"error": 1.0}

    pks_atoms = label_io.pks_precursor_atoms(core_mol, final_mol)
    mcs_atoms, _ = label_io.mcs_search(core_mol, final_mol, chiral=False)
    mcs_frac = (mcs_atoms / n_atoms) if n_atoms else 0.0

    labels = [1 if i in pks_atoms else 0 for i in range(n_atoms)]
    n_pks = sum(labels)
    n_tailor = n_atoms - n_pks

    stats = {
        "n_atoms": float(n_atoms),
        "n_pks_atoms": float(n_pks),
        "n_tailoring_atoms": float(n_tailor),
        "pks_atom_fraction": n_pks / n_atoms,
        "tailoring_atom_fraction": n_tailor / n_atoms,
        "mcs_atom_count": float(mcs_atoms),
        "mcs_fraction_of_final": mcs_frac,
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


def load_model(checkpoint: Path, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = eval_mod.AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    meta = {
        "checkpoint": str(checkpoint),
        "epoch": ckpt.get("epoch"),
        "val_auprc": ckpt.get("val_auprc"),
    }
    return model, meta


def labels_from_raw_set(
    raw_path: Path,
    bgc_ids: Optional[set] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (atom_label_rows, bgc_summary_rows) built from raw_set.csv."""
    raw = pd.read_csv(raw_path)
    if bgc_ids is not None:
        raw = raw[raw["bgc_id"].astype(str).isin(bgc_ids)].copy()
    atom_rows: List[dict] = []
    summaries: List[dict] = []
    for bgc_id, bgc_df in raw.groupby("bgc_id", sort=True):
        records, summary = process_bgc(str(bgc_id), bgc_df)
        if summary is not None:
            summaries.append(summary)
        atom_rows.extend(records)
    return pd.DataFrame(atom_rows), pd.DataFrame(summaries)


def mibig_aggregate_metrics(
    model,
    device: torch.device,
    label_df: pd.DataFrame,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Pooled MIBiG positive-control metrics (raw_set.csv finals)."""
    _, summary = evaluate_checkpoint(model, device, label_df, threshold, "eval")
    return summary


def evaluate_checkpoint(
    model,
    device: torch.device,
    label_df: pd.DataFrame,
    threshold: float,
    model_tag: str,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    per_bgc: List[dict] = []
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    for bgc_id, grp in label_df.groupby("bgc_id", sort=True):
        grp = grp.sort_values("atom_idx")
        final_smiles = str(grp["final_smiles"].iloc[0])
        cluster = str(grp["cluster_name"].iloc[0])
        core_smiles = str(grp["core_smiles"].iloc[0])
        core_module = int(grp["core_module_num"].iloc[0])
        gt = grp["label"].to_numpy().astype(np.int64)

        try:
            probs, mol = eval_mod.predict_atom_probs(model, device, final_smiles)
        except Exception as exc:
            per_bgc.append({
                "model": model_tag,
                "bgc_id": bgc_id,
                "cluster_name": cluster,
                "status": f"predict_failed: {exc}",
            })
            continue

        if probs.shape[0] != gt.shape[0]:
            per_bgc.append({
                "model": model_tag,
                "bgc_id": bgc_id,
                "cluster_name": cluster,
                "status": f"atom_count_mismatch model={probs.shape[0]} labels={gt.shape[0]}",
            })
            continue

        preds = (probs >= threshold).astype(np.int64)
        pred_frac = float(preds.mean())
        pos_frac = float(gt.mean())
        pks_mask = gt == 1
        tail_mask = gt == 0
        pks_recall = float((preds[pks_mask] == 1).mean()) if pks_mask.any() else float("nan")
        tail_recall = float((preds[tail_mask] == 0).mean()) if tail_mask.any() else float("nan")
        core_smiles_extracted, core_meta = eval_mod.extract_pks_subset_smiles(
            mol, probs, threshold=threshold)

        # Structure-level layer: offload the raw thioester intermediate to a real
        # molecule and measure (a) reference quality / tailoring regime for this
        # BGC and (b) whether the model-recovered subset structurally agrees with
        # that offloaded module-derived reference.
        offloaded_core = offloaded_core_mol(core_smiles)
        ref = structure_recovery_metrics(mol, offloaded_core) if offloaded_core else {
            "strict_mcs_coverage": float("nan"),
            "relaxed_mcs_coverage": float("nan"),
            "topological_gap": float("nan"),
            "tailoring_regime": "unknown",
        }
        # Subset-recovery agreement, reported as precision (MCS / recovered),
        # recall (MCS / reference core) and their F1. Precision alone is
        # degenerate: a 1-atom recovery scores 1.0, so recall/F1 are the honest
        # signals for whether the recovered subset spans the module-derived core.
        recovered_precision = float("nan")
        recovered_recall = float("nan")
        recovered_f1 = float("nan")
        recovered_mol = mol_from_smiles(core_smiles_extracted) if core_smiles_extracted else None
        if recovered_mol is not None and offloaded_core is not None and _heavy(recovered_mol) > 0:
            res = rdFMCS.FindMCS(
                [recovered_mol, offloaded_core],
                timeout=20,
                atomCompare=rdFMCS.AtomCompare.CompareElements,
                bondCompare=rdFMCS.BondCompare.CompareAny,
                ringMatchesRingOnly=False,
                completeRingsOnly=False,
            )
            n_shared = res.numAtoms
            recovered_precision = n_shared / _heavy(recovered_mol)
            recovered_recall = n_shared / max(_heavy(offloaded_core), 1)
            denom = recovered_precision + recovered_recall
            recovered_f1 = (2 * recovered_precision * recovered_recall / denom) if denom > 0 else 0.0

        all_probs.append(probs)
        all_labels.append(gt)

        per_bgc.append({
            "model": model_tag,
            "bgc_id": bgc_id,
            "cluster_name": cluster,
            "status": "ok",
            "n_atoms": int(gt.shape[0]),
            "core_module_num": core_module,
            "positive_control_pks_fraction": pos_frac,
            "pred_pks_fraction": pred_frac,
            "abs_fraction_error": abs(pred_frac - pos_frac),
            "atom_accuracy": float((preds == gt).mean()),
            "pks_recall": pks_recall,
            "tailoring_recall": tail_recall,
            "bgc_auprc": (
                float(average_precision_score(gt, probs))
                if 0 < gt.sum() < gt.shape[0]
                else float("nan")
            ),
            "tailoring_regime": ref["tailoring_regime"],
            "ref_strict_mcs_coverage": ref["strict_mcs_coverage"],
            "ref_relaxed_mcs_coverage": ref["relaxed_mcs_coverage"],
            "ref_topological_gap": ref["topological_gap"],
            "recovered_subset_precision": recovered_precision,
            "recovered_subset_recall": recovered_recall,
            "recovered_subset_f1": recovered_f1,
            "final_smiles": final_smiles,
            "positive_control_core_smiles": core_smiles,
            "offloaded_core_smiles": (
                Chem.MolToSmiles(offloaded_core) if offloaded_core else ""),
            "extracted_core_smiles": core_smiles_extracted,
            "extracted_core_atoms": core_meta.get("n_lcc_atoms"),
            "n_pks_components": core_meta.get("n_pks_components"),
        })

    if not all_probs:
        return pd.DataFrame(per_bgc), {}

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = (probs >= threshold).astype(np.int64)
    ok = [r for r in per_bgc if r.get("status") == "ok"]
    pos_fracs = np.array([r["positive_control_pks_fraction"] for r in ok])
    pred_fracs = np.array([r["pred_pks_fraction"] for r in ok])

    summary = {
        "model": model_tag,
        "n_bgc_ok": len(ok),
        "n_bgc_total_attempted": len(per_bgc),
        "n_atoms_evaluated": int(labels.shape[0]),
        "positive_control_pks_rate": float(labels.mean()),
        "pred_pks_rate": float(preds.mean()),
        "atom_auprc": float(average_precision_score(labels, probs)),
        "atom_f1": float(f1_score(labels, preds)),
        "atom_accuracy": float((preds == labels).mean()),
        "pks_recall_mean": float(np.nanmean([r["pks_recall"] for r in ok])),
        "tailoring_recall_mean": float(np.nanmean([r["tailoring_recall"] for r in ok])),
        "pks_fraction_mae": float(np.mean(np.abs(pred_fracs - pos_fracs))),
    }
    if len(ok) >= 2 and pos_fracs.std() > 0 and pred_fracs.std() > 0:
        summary["pks_fraction_pearson_r"] = float(np.corrcoef(pos_fracs, pred_fracs)[0, 1])
    if 0 < labels.sum() < labels.shape[0]:
        summary["atom_roc_auc"] = float(roc_auc_score(labels, probs))

    # Split the pooled metrics by tailoring regime. Additive (macrolide/glycoside)
    # and topological (polyether/internal-cyclization) BGCs are different tasks;
    # pooling them averages opposite error directions and hides both. Reference
    # quality (strict MCS coverage of the final by the offloaded core) is reported
    # per regime so model failure can be separated from label degeneracy.
    by_regime: Dict[str, Dict[str, float]] = {}
    for regime in ("additive", "topological", "unknown"):
        grp_bgc = [r for r in ok if r.get("tailoring_regime") == regime]
        if not grp_bgc:
            continue
        idxs = [i for i, r in enumerate(ok) if r.get("tailoring_regime") == regime]
        g_probs = np.concatenate([all_probs[i] for i in idxs])
        g_labels = np.concatenate([all_labels[i] for i in idxs])
        g_preds = (g_probs >= threshold).astype(np.int64)
        entry = {
            "n_bgc": len(grp_bgc),
            "n_atoms": int(g_labels.shape[0]),
            "positive_control_pks_rate": float(g_labels.mean()),
            "pred_pks_rate": float(g_preds.mean()),
            "atom_accuracy": float((g_preds == g_labels).mean()),
            "pks_recall_mean": float(np.nanmean([r["pks_recall"] for r in grp_bgc])),
            "tailoring_recall_mean": float(np.nanmean([r["tailoring_recall"] for r in grp_bgc])),
            "ref_strict_mcs_coverage_mean": float(
                np.nanmean([r["ref_strict_mcs_coverage"] for r in grp_bgc])),
            "ref_relaxed_mcs_coverage_mean": float(
                np.nanmean([r["ref_relaxed_mcs_coverage"] for r in grp_bgc])),
            "recovered_subset_precision_mean": float(
                np.nanmean([r["recovered_subset_precision"] for r in grp_bgc])),
            "recovered_subset_recall_mean": float(
                np.nanmean([r["recovered_subset_recall"] for r in grp_bgc])),
            "recovered_subset_f1_mean": float(
                np.nanmean([r["recovered_subset_f1"] for r in grp_bgc])),
        }
        if 0 < g_labels.sum() < g_labels.shape[0]:
            entry["atom_auprc"] = float(average_precision_score(g_labels, g_probs))
        by_regime[regime] = entry
    summary["by_tailoring_regime"] = by_regime

    return pd.DataFrame(per_bgc), summary


def print_summary(summary: Dict[str, float]) -> None:
    if not summary:
        print("(no successful BGC evaluations)")
        return
    print(f"\n=== {summary['model']} on raw_set.csv positive-control labels ===")
    print(
        f"BGCs ok: {summary['n_bgc_ok']}/{summary['n_bgc_total_attempted']} | "
        f"atoms: {summary['n_atoms_evaluated']:,}"
    )
    print(f"Positive-control PKS rate: {summary['positive_control_pks_rate']:.3f}")
    print(f"Atom AUPRC: {summary['atom_auprc']:.4f} | accuracy: {summary['atom_accuracy']:.4f}")
    print(
        f"PKS recall (mean): {summary['pks_recall_mean']:.3f} | "
        f"tailoring recall (mean): {summary['tailoring_recall_mean']:.3f}"
    )
    print(f"PKS-fraction MAE: {summary['pks_fraction_mae']:.3f}")
    if "pks_fraction_pearson_r" in summary:
        print(f"PKS-fraction Pearson r: {summary['pks_fraction_pearson_r']:.3f}")

    by_regime = summary.get("by_tailoring_regime") or {}
    if by_regime:
        print("\n  by tailoring regime (additive vs topological/polyether):")
        header = (
            f"    {'regime':12s} {'nBGC':>4s} {'pcPKS':>6s} {'predPKS':>7s} "
            f"{'acc':>5s} {'pksRec':>6s} {'tailRec':>7s} "
            f"{'refStrict':>9s} {'refRelax':>8s} {'subRec':>6s} {'subF1':>6s}"
        )
        print(header)
        for regime, e in by_regime.items():
            print(
                f"    {regime:12s} {e['n_bgc']:4d} "
                f"{e['positive_control_pks_rate']:6.2f} {e['pred_pks_rate']:7.2f} "
                f"{e['atom_accuracy']:5.2f} {e['pks_recall_mean']:6.2f} "
                f"{e['tailoring_recall_mean']:7.2f} "
                f"{e['ref_strict_mcs_coverage_mean']:9.2f} "
                f"{e['ref_relaxed_mcs_coverage_mean']:8.2f} "
                f"{e['recovered_subset_recall_mean']:6.2f} "
                f"{e['recovered_subset_f1_mean']:6.2f}"
            )
        print(
            "    refStrict = strict-MCS coverage of final by offloaded core "
            "(low => degenerate label reference, not model error);"
        )
        print(
            "    subRec = recovered-subset recall of the offloaded core; "
            "subF1 = precision/recall F1 (guards against tiny recoveries)"
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="BGC final vs last-module positive-control eval (raw_set.csv)"
    )
    ap.add_argument("--raw-set", type=Path, default=DEFAULT_RAW)
    ap.add_argument(
        "--test-set",
        type=Path,
        default=None,
        help="If set, restrict eval to BGC ids listed in this CSV (e.g. deterministic_stage/test_set.csv)",
    )
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    if not args.raw_set.is_file():
        raise FileNotFoundError(args.raw_set)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint missing: {args.checkpoint} "
            "(train with 24_train_atom_gat.py --profile maxcore first)"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bgc_filter: Optional[set] = None
    if args.test_set is not None:
        if not args.test_set.is_file():
            raise FileNotFoundError(args.test_set)
        bgc_filter = set(pd.read_csv(args.test_set)["bgc_id"].astype(str))
        print(f"Restricting to {len(bgc_filter)} BGCs from {args.test_set}")

    print(f"Building positive-control labels from {args.raw_set} ...")
    label_df, bgc_summary = labels_from_raw_set(args.raw_set, bgc_ids=bgc_filter)
    n_ok = (bgc_summary["status"] == "ok").sum() if not bgc_summary.empty else 0
    print(f"  {len(bgc_summary)} BGCs | {n_ok} with parseable last-module core")

    checkpoints: List[Tuple[str, Path]] = [("atom_gat", args.checkpoint)]

    all_rows: List[pd.DataFrame] = []
    manifest: Dict[str, object] = {
        "raw_set": str(args.raw_set),
        "threshold": args.threshold,
        "positive_control_definition": (
            "MCS map last module intermediate (max module_num) -> final product; "
            "mapped atoms = PKS (1), unmapped = tailoring (0)"
        ),
        "n_bgc_labeled_ok": int(n_ok),
        "models": {},
    }

    for tag, ckpt_path in checkpoints:
        model, ckpt_meta = load_model(ckpt_path, device)
        df, summary = evaluate_checkpoint(
            model, device, label_df, args.threshold, tag)
        all_rows.append(df)
        summary.update(ckpt_meta)
        manifest["models"][tag] = summary
        print_summary(summary)

        worst = df[df["status"] == "ok"].sort_values(
            "abs_fraction_error", ascending=False).head(8)
        if not worst.empty:
            print(f"\nWorst PKS-fraction error ({tag}):")
            for _, r in worst.iterrows():
                print(
                    f"  {r['bgc_id']} {str(r['cluster_name'])[:22]:22s} "
                    f"pos={r['positive_control_pks_fraction']:.2f} "
                    f"pred={r['pred_pks_fraction']:.2f} "
                    f"pks_rec={r['pks_recall']:.2f} tail_rec={r['tailoring_recall']:.2f}"
                )

    out_csv = args.out_dir / "bgc_positive_control_eval.csv"
    pd.concat(all_rows, ignore_index=True).to_csv(out_csv, index=False)
    manifest_path = args.out_dir / "bgc_positive_control_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {out_csv}")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
