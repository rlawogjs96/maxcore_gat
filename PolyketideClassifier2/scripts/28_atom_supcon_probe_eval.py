#!/usr/bin/env python3
"""
Evaluate the atom-level SupCon encoder (from 27_train_atom_supcon.py) for PKS vs
post-PKS tailoring attribution, and compare it against the supervised atom-GAT
baseline (24/25).

Pipeline:
  1. Load frozen SupCon encoder; extract per-node embeddings on a train subset.
  2. Fit a logistic-regression probe (PKS vs tailoring) on those embeddings.
  3. Evaluate the probe on the held-out test split (node AUPRC/ROC-AUC/F1).
  4. Optionally evaluate on MIBiG weak labels and/or attribute a single SMILES
     (probe -> per-atom prob -> largest connected PKS subgraph = the max subset),
     reusing extract_pks_subset_smiles from 25.
  5. If a supervised atom-GAT checkpoint exists, score the same test split with it
     for a side-by-side comparison table (the paper's methods comparison).

Usage:
  python 28_atom_supcon_probe_eval.py \
      --checkpoint ../models/atom_supcon/best_atom_supcon.pt \
      --probe-train-molecules 5000 --max-test-molecules 5000
  python 28_atom_supcon_probe_eval.py --predict-smiles "CCO"
  python 28_atom_supcon_probe_eval.py --mibig-eval
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from gnn_graph_utils import collate_atom_graphs, smiles_to_graph

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data" / "atom_attribution"
DEFAULT_CKPT = SCRIPT_DIR.parent / "models" / "atom_supcon" / "best_atom_supcon.pt"
DEFAULT_GAT_CKPT = SCRIPT_DIR.parent / "models" / "atom_gat" / "best_atom_gat.pt"
DEFAULT_MIBIG_LABELS = (
    SCRIPT_DIR.parent / "data" / "labels" / "mibig_weak_atom_labels.parquet"
)
DEFAULT_OUT_JSON = SCRIPT_DIR.parent / "models" / "atom_supcon" / "eval_results.json"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


supcon_mod = _load_module("train_atom_supcon", "27_train_atom_supcon.py")
eval_mod = _load_module("eval_atom_attribution", "25_eval_atom_attribution.py")
AtomSupConEncoder = supcon_mod.AtomSupConEncoder
AtomGraphDataset = eval_mod.AtomGraphDataset
AtomLevelGAT = eval_mod.AtomLevelGAT
extract_pks_subset_smiles = eval_mod.extract_pks_subset_smiles


def _install_pathlib_shim() -> None:
    """Allow loading checkpoints pickled under Python >=3.13 (pathlib._local)."""
    import sys
    import pathlib
    import types

    if "pathlib._local" in sys.modules:
        return
    shim = types.ModuleType("pathlib._local")
    for name in ("Path", "PosixPath", "WindowsPath",
                 "PurePath", "PurePosixPath", "PureWindowsPath"):
        if hasattr(pathlib, name):
            setattr(shim, name, getattr(pathlib, name))
    sys.modules["pathlib._local"] = shim


def load_encoder(ckpt_path: Path, device: torch.device) -> AtomSupConEncoder:
    _install_pathlib_shim()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("encoder_config", {})
    model = AtomSupConEncoder(**cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(
        f"Loaded SupCon encoder from {ckpt_path.name} "
        f"(epoch {ckpt.get('epoch')}, val_centroid_auprc={ckpt.get('val_centroid_auprc')})"
    )
    return model


@torch.no_grad()
def extract_embeddings(
    model: AtomSupConEncoder,
    dataset,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_atom_graphs
    )
    embeds: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    for batch in loader:
        node_feat = batch["node_feat"].to(device)
        edge_index = batch["edge_index"].to(device)
        edge_attr = batch["edge_attr"].to(device)
        g = model.embed(node_feat, edge_index, edge_attr)
        embeds.append(g.cpu().numpy())
        labels.append(batch["node_labels"].numpy())
    return np.concatenate(embeds), np.concatenate(labels)


def fit_probe(g: np.ndarray, y: np.ndarray, max_iter: int) -> LogisticRegression:
    probe = LogisticRegression(
        max_iter=max_iter, class_weight="balanced", n_jobs=-1
    )
    probe.fit(g, y)
    return probe


def metrics(y: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    out = {
        "auprc": float(average_precision_score(y, probs)),
        "f1": float(f1_score(y, probs >= threshold)),
        "pks_rate": float(y.mean()),
    }
    if 0 < y.sum() < y.shape[0]:
        out["roc_auc"] = float(roc_auc_score(y, probs))
    return out


@torch.no_grad()
def gat_test_probs(
    gat_ckpt: Path, dataset, device: torch.device, batch_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    _install_pathlib_shim()
    ckpt = torch.load(gat_ckpt, map_location=device, weights_only=False)
    model = AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_atom_graphs
    )
    probs: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    for batch in loader:
        logits = model(
            batch["node_feat"].to(device),
            batch["edge_index"].to(device),
            batch["edge_attr"].to(device),
        ).squeeze(-1)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(batch["node_labels"].numpy())
    return np.concatenate(probs), np.concatenate(labels)


@torch.no_grad()
def head_test_probs(
    model: AtomSupConEncoder, dataset, device: torch.device, batch_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_atom_graphs
    )
    probs: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    for batch in loader:
        logits = model.attribution_logits(
            batch["node_feat"].to(device),
            batch["edge_index"].to(device),
            batch["edge_attr"].to(device),
        )
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(batch["node_labels"].numpy())
    return np.concatenate(probs), np.concatenate(labels)


@torch.no_grad()
def predict_atom_probs_head(
    model: AtomSupConEncoder, device: torch.device, smiles: str
) -> Tuple[np.ndarray, Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    nf, ei, ea = smiles_to_graph(smiles)
    logits = model.attribution_logits(
        torch.from_numpy(nf).to(device),
        torch.from_numpy(ei).to(device),
        torch.from_numpy(ea).to(device),
    )
    return torch.sigmoid(logits).cpu().numpy(), mol


@torch.no_grad()
def predict_atom_probs_supcon(
    model: AtomSupConEncoder,
    probe: LogisticRegression,
    device: torch.device,
    smiles: str,
) -> Tuple[np.ndarray, Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    nf, ei, ea = smiles_to_graph(smiles)
    g = model.embed(
        torch.from_numpy(nf).to(device),
        torch.from_numpy(ei).to(device),
        torch.from_numpy(ea).to(device),
    ).cpu().numpy()
    probs = probe.predict_proba(g)[:, 1]
    return probs, mol


def evaluate_mibig(
    model: AtomSupConEncoder,
    device: torch.device,
    labels_path: Path,
    threshold: float,
) -> Dict[str, float]:
    import pandas as pd

    df = pd.read_parquet(labels_path)
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    weak_fracs: List[float] = []
    pred_fracs: List[float] = []
    for _bgc_id, grp in df.groupby("bgc_id", sort=True):
        grp = grp.sort_values("atom_idx")
        final_smiles = str(grp["final_smiles"].iloc[0])
        gt = grp["label"].to_numpy().astype(np.int64)
        try:
            probs, _mol = predict_atom_probs_head(model, device, final_smiles)
        except Exception:
            continue
        if probs.shape[0] != gt.shape[0]:
            continue
        all_probs.append(probs)
        all_labels.append(gt)
        weak_fracs.append(float(gt.mean()))
        pred_fracs.append(float((probs >= threshold).mean()))

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    res = metrics(labels, probs, threshold)
    res["n_bgcs"] = len(weak_fracs)
    wf, pf = np.array(weak_fracs), np.array(pred_fracs)
    if len(wf) >= 2 and wf.std() > 0 and pf.std() > 0:
        res["per_bgc_fraction_pearson"] = float(np.corrcoef(wf, pf)[0, 1])
    res["per_bgc_fraction_mae"] = float(np.mean(np.abs(pf - wf)))
    return res


def _source_per_atom(test_ds, test_parquet: Path):
    """Per-atom source vector aligned to ``test_ds`` iteration order.

    Rebuilds the graph atom count per molecule with the same featurizer the
    dataset uses, so the vector lines up 1:1 with concatenated head/GAT probs.
    """
    import pandas as pd

    df = pd.read_parquet(test_parquet, columns=["smiles", "source"]).drop_duplicates("smiles")
    s2src = dict(zip(df["smiles"], df["source"]))
    chunks: List[np.ndarray] = []
    for smiles, _idx, _lab in test_ds.molecules:
        try:
            n = smiles_to_graph(smiles)[0].shape[0]
        except Exception:
            return None
        chunks.append(np.full(n, s2src.get(smiles, "unknown"), dtype=object))
    return np.concatenate(chunks) if chunks else None


def _stratified(y: np.ndarray, probs: np.ndarray, src: np.ndarray, thr: float) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for s in sorted(set(src.tolist())):
        m = src == s
        ys, ps = y[m], probs[m]
        both = 0 < ys.sum() < ys.shape[0]
        out[str(s)] = {
            "n_atoms": int(m.sum()),
            "pks_rate": float(ys.mean()) if ys.size else 0.0,
            "auprc": float(average_precision_score(ys, ps)) if both else None,
            "roc_auc": float(roc_auc_score(ys, ps)) if both else None,
            "f1": float(f1_score(ys, ps >= thr)) if ys.size else 0.0,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--gat-checkpoint", type=Path, default=DEFAULT_GAT_CKPT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--probe-train-molecules", type=int, default=5000)
    parser.add_argument("--stratify-source", action="store_true",
                        help="Report held-out test metrics broken down by augmentation source.")
    parser.add_argument("--max-test-molecules", type=int, default=None)
    parser.add_argument("--probe-max-iter", type=int, default=2000)
    parser.add_argument("--subset-threshold", type=float, default=0.5)
    parser.add_argument("--predict-smiles", type=str, default=None)
    parser.add_argument("--mibig-eval", action="store_true")
    parser.add_argument("--mibig-labels", type=Path, default=DEFAULT_MIBIG_LABELS)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = load_encoder(args.checkpoint, device)
    results: Dict[str, object] = {"checkpoint": str(args.checkpoint)}

    # Head-only paths (no probe needed).
    if args.predict_smiles:
        probs, mol = predict_atom_probs_head(model, device, args.predict_smiles)
        thr = args.subset_threshold
        subset_smiles, meta = extract_pks_subset_smiles(mol, probs, threshold=thr)
        print(f"Input SMILES: {args.predict_smiles}")
        print(f"Atoms: {mol.GetNumAtoms()}  PKS fraction (pred>={thr}): {(probs >= thr).mean():.3f}")
        print(f"PKS atoms: {meta['n_pks_atoms']}/{meta['n_atoms']} in {meta['n_pks_components']} component(s)")
        print(f"Largest connected PKS component: {meta['n_lcc_atoms']} atoms")
        print(f"Maximum PKS subset SMILES: {subset_smiles}")
        return

    if args.mibig_eval:
        mibig_res = evaluate_mibig(model, device, args.mibig_labels, args.subset_threshold)
        print("=== MIBiG weak-label eval (SupCon head) ===")
        print(json.dumps(mibig_res, indent=2))
        results["mibig"] = mibig_res

    # Fit the frozen-embedding probe (representation-quality measure).
    print(f"Extracting train embeddings ({args.probe_train_molecules} molecules) for probe...")
    train_ds = AtomGraphDataset(args.data_dir / "train.parquet", args.probe_train_molecules)
    g_train, y_train = extract_embeddings(model, train_ds, device, args.batch_size)
    print(f"Probe training rows: {g_train.shape[0]} atoms ({y_train.mean():.3f} PKS)")
    probe = fit_probe(g_train, y_train, args.probe_max_iter)

    # Held-out test split: SupCon attribution head (primary) + frozen-probe.
    print("Evaluating on test split...")
    test_ds = AtomGraphDataset(args.data_dir / "test.parquet", args.max_test_molecules)
    g_test, y_test = extract_embeddings(model, test_ds, device, args.batch_size)
    supcon_probs = probe.predict_proba(g_test)[:, 1]
    supcon_res = metrics(y_test, supcon_probs, args.subset_threshold)
    results["supcon_frozen_probe_test"] = supcon_res
    print(f"SupCon frozen-probe test: {json.dumps(supcon_res)}")

    head_probs, head_y = head_test_probs(model, test_ds, device, args.batch_size)
    head_res = metrics(head_y, head_probs, args.subset_threshold)
    results["supcon_head_test"] = head_res
    print(f"SupCon head test:         {json.dumps(head_res)}")

    # Baseline supervised atom-GAT on the same test split, if available.
    gat_probs = gat_y = None
    if args.gat_checkpoint.exists():
        gat_probs, gat_y = gat_test_probs(args.gat_checkpoint, test_ds, device, args.batch_size)
        gat_res = metrics(gat_y, gat_probs, args.subset_threshold)
        results["gat_baseline_test"] = gat_res
        print(f"GAT baseline test:  {json.dumps(gat_res)}")
        print("\n=== Comparison (test AUPRC / ROC-AUC / F1) ===")
        print(f"  SupCon head        : {head_res.get('auprc', 0):.4f} / "
              f"{head_res.get('roc_auc', float('nan')):.4f} / {head_res.get('f1', 0):.4f}")
        print(f"  SupCon frozen-probe: {supcon_res.get('auprc', 0):.4f} / "
              f"{supcon_res.get('roc_auc', float('nan')):.4f} / {supcon_res.get('f1', 0):.4f}")
        print(f"  GAT baseline       : {gat_res.get('auprc', 0):.4f} / "
              f"{gat_res.get('roc_auc', float('nan')):.4f} / {gat_res.get('f1', 0):.4f}")
    else:
        print(f"(no GAT baseline checkpoint at {args.gat_checkpoint}; skipping comparison)")

    if args.stratify_source:
        src_atom = _source_per_atom(test_ds, args.data_dir / "test.parquet")
        if src_atom is not None and len(src_atom) == len(head_y):
            results["head_test_by_source"] = _stratified(head_y, head_probs, src_atom, args.subset_threshold)
            print("\n=== SupCon head test by source (auprc / roc_auc / f1 / n_atoms) ===")
            for s, d in results["head_test_by_source"].items():
                print(f"  {s:18s}: {d['auprc']} / {d['roc_auc']} / {d['f1']:.4f} / {d['n_atoms']}")
            if gat_probs is not None:
                results["gat_test_by_source"] = _stratified(gat_y, gat_probs, src_atom, args.subset_threshold)
                print("=== GAT test by source ===")
                for s, d in results["gat_test_by_source"].items():
                    print(f"  {s:18s}: {d['auprc']} / {d['roc_auc']} / {d['f1']:.4f} / {d['n_atoms']}")
        else:
            print("WARNING: source/atom alignment failed; skipping stratified report")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2))
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
