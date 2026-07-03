#!/usr/bin/env python3
"""
Create MaxCore-GAT atom-probability performance figures.

The figures visualize P(PKS backbone) atom masks only. They do not assign or
validate post-PKS tailoring enzymes.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gnn_graph_utils import smiles_to_graph  # noqa: E402

TRAIN_SPEC = importlib.util.spec_from_file_location(
    "train_atom_gat", SCRIPT_DIR / "24_train_atom_gat.py"
)
train_mod = importlib.util.module_from_spec(TRAIN_SPEC)
assert TRAIN_SPEC.loader is not None
TRAIN_SPEC.loader.exec_module(train_mod)
AtomLevelGAT = train_mod.AtomLevelGAT

LABEL_SPEC = importlib.util.spec_from_file_location(
    "atom_label_io", SCRIPT_DIR / "atom_label_io.py"
)
label_io = importlib.util.module_from_spec(LABEL_SPEC)
assert LABEL_SPEC.loader is not None
LABEL_SPEC.loader.exec_module(label_io)

DEFAULT_RAW_SET = ROOT / "raw_set.csv"
DEFAULT_OUT = SCRIPT_DIR.parent / "figures" / "maxcore_gat_performance"
CHECKPOINTS = {
    "base": SCRIPT_DIR.parent
    / "models"
    / "maxcore_gat_library_a_jn_whitelist_bulk_v1"
    / "best_atom_gat.pt",
    "polyether_finetune": SCRIPT_DIR.parent
    / "models"
    / "maxcore_gat_polyether_finetune_v1"
    / "best_atom_gat.pt",
    "node_supcon": SCRIPT_DIR.parent
    / "models"
    / "maxcore_gat_polyether_node_supcon_v1"
    / "best_atom_gat.pt",
}
POLYETHER_CLUSTERS = [
    "Lasalocid",
    "Monensin",
    "Nanchangmycin",
    "Nigericin",
    "Salinomycin",
]
CONTROL_CLUSTERS = ["Erythromycin"]
ORANGE = np.array([1.0, 0.50, 0.10])
GREEN = np.array([0.10, 0.78, 0.22])
PROB_CMAP = LinearSegmentedColormap.from_list("orange_green", [ORANGE, GREEN])


def prepare_2d_coords(mol: Chem.Mol) -> None:
    rdDepictor.SetPreferCoordGen(True)
    try:
        rdDepictor.Compute2DCoords(
            mol,
            canonOrient=True,
            useRingTemplateCoordGenForMacrocycles=True,
        )
    except TypeError:
        AllChem.Compute2DCoords(mol, canonOrient=True)


def prob_to_color(prob: float) -> Tuple[float, float, float]:
    p = float(np.clip(prob, 0.0, 1.0))
    return tuple((ORANGE * (1.0 - p) + GREEN * p).tolist())


def load_model(checkpoint: Path, device: torch.device) -> AtomLevelGAT:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_probs(model: AtomLevelGAT, device: torch.device, smiles: str) -> Tuple[np.ndarray, Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    nf, ei, ea = smiles_to_graph(smiles)
    logits = model(
        torch.from_numpy(nf).to(device),
        torch.from_numpy(ei).to(device),
        torch.from_numpy(ea).to(device),
    ).squeeze(-1)
    return torch.sigmoid(logits).cpu().numpy(), mol


def representative_rows(raw_set: Path, clusters: List[str]) -> Dict[str, Dict[str, object]]:
    raw = pd.read_csv(raw_set)
    out: Dict[str, Dict[str, object]] = {}
    for cluster in clusters:
        cluster_df = raw[raw["cluster_name"].eq(cluster)]
        if cluster_df.empty:
            continue
        bgc_id = str(cluster_df["bgc_id"].iloc[0])
        bgc_df = cluster_df[cluster_df["bgc_id"].eq(bgc_id)]
        final = bgc_df[bgc_df["module"].eq("final product")]
        last = bgc_df[pd.to_numeric(bgc_df["module_num"], errors="coerce") >= 0].copy()
        if final.empty or last.empty:
            continue
        last["_module_num"] = pd.to_numeric(last["module_num"], errors="coerce")
        last = last.sort_values("_module_num")
        last_row = None
        for _, row in last.iloc[::-1].iterrows():
            smi = str(row.get("intermediate_smiles", "")).strip()
            if smi and Chem.MolFromSmiles(smi) is not None:
                last_row = row
                break
        if last_row is None:
            continue
        out[cluster] = {
            "cluster": cluster,
            "bgc_id": bgc_id,
            "final_smiles": str(final.iloc[0]["intermediate_smiles"]).strip(),
            "last_smiles": str(last_row["intermediate_smiles"]).strip(),
        }
    return out


def weak_labels_for_final(final_mol: Chem.Mol, last_smiles: str) -> Optional[np.ndarray]:
    core_mol = Chem.MolFromSmiles(last_smiles)
    if core_mol is None:
        return None
    try:
        pks_atoms = set(label_io.pks_precursor_atoms(core_mol, final_mol))
    except Exception:
        return None
    return np.array(
        [1 if i in pks_atoms else 0 for i in range(final_mol.GetNumAtoms())],
        dtype=np.int64,
    )


def ring_carbon_mean(mol: Chem.Mol, probs: np.ndarray) -> float:
    ring_atoms = {idx for ring in mol.GetRingInfo().AtomRings() for idx in ring}
    vals = [
        float(probs[atom.GetIdx()])
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 6 and atom.GetIdx() in ring_atoms
    ]
    return float(np.mean(vals)) if vals else float("nan")


def oxygen_ring_carbon_mean(mol: Chem.Mol, probs: np.ndarray) -> float:
    vals: List[float] = []
    for ring in mol.GetRingInfo().AtomRings():
        if not any(mol.GetAtomWithIdx(i).GetAtomicNum() == 8 for i in ring):
            continue
        vals.extend(
            float(probs[i])
            for i in ring
            if mol.GetAtomWithIdx(i).GetAtomicNum() == 6
        )
    return float(np.mean(vals)) if vals else float("nan")


def draw_molecule_image(mol: Chem.Mol, probs: np.ndarray, size: Tuple[int, int] = (700, 520)) -> Image.Image:
    draw_mol = Chem.Mol(mol)
    prepare_2d_coords(draw_mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.continuousHighlight = True
    opts.fillHighlights = True
    opts.highlightBondWidthMultiplier = 12
    opts.padding = 0.06
    atom_colors = {i: prob_to_color(probs[i]) for i in range(draw_mol.GetNumAtoms())}
    bond_colors = {}
    for bond in draw_mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_colors[bond.GetIdx()] = prob_to_color((float(probs[i]) + float(probs[j])) / 2.0)
    drawer.DrawMolecule(
        draw_mol,
        highlightAtoms=list(atom_colors),
        highlightAtomColors=atom_colors,
        highlightBonds=list(bond_colors),
        highlightBondColors=bond_colors,
        highlightAtomRadii={i: 0.33 for i in atom_colors},
    )
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB")


def draw_prob_strip(ax: plt.Axes, mol: Chem.Mol, probs: np.ndarray, weak_labels: Optional[np.ndarray]) -> None:
    n = mol.GetNumAtoms()
    cols = 18
    rows = int(np.ceil(n / cols))
    grid = np.full((rows, cols), np.nan)
    for idx, prob in enumerate(probs):
        grid[idx // cols, idx % cols] = prob
    ax.imshow(grid, cmap=PROB_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Per-atom P(PKS), RDKit atom order", fontsize=10)
    for idx in range(n):
        r, c = divmod(idx, cols)
        atom = mol.GetAtomWithIdx(idx)
        label = atom.GetSymbol()
        if atom.GetAtomicNum() == 6:
            label = "C"
        text_color = "black"
        if weak_labels is not None:
            text_color = "white" if int(weak_labels[idx]) == 1 else "black"
        ax.text(c, r, f"{idx}\n{label}", ha="center", va="center", fontsize=6, color=text_color)
    for idx in range(n, rows * cols):
        r, c = divmod(idx, cols)
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="white", edgecolor="white"))
    for r in range(rows + 1):
        ax.axhline(r - 0.5, color="white", lw=0.8)
    for c in range(cols + 1):
        ax.axvline(c - 0.5, color="white", lw=0.8)


def molecule_metrics(mol: Chem.Mol, probs: np.ndarray, weak_labels: Optional[np.ndarray], threshold: float) -> Dict[str, float]:
    pred = probs >= threshold
    metrics: Dict[str, float] = {
        "n_atoms": float(mol.GetNumAtoms()),
        "pred_pks_frac": float(pred.mean()),
        "mean_prob": float(np.mean(probs)),
        "median_prob": float(np.median(probs)),
        "carbon_mean": float(np.mean([probs[a.GetIdx()] for a in mol.GetAtoms() if a.GetAtomicNum() == 6])),
        "ring_carbon_mean": ring_carbon_mean(mol, probs),
        "oxygen_ring_carbon_mean": oxygen_ring_carbon_mean(mol, probs),
    }
    if weak_labels is not None:
        pks = weak_labels == 1
        tail = weak_labels == 0
        metrics["weak_pks_frac"] = float(weak_labels.mean())
        metrics["weak_pks_recall"] = float(pred[pks].mean()) if pks.any() else float("nan")
        metrics["weak_tailoring_recall"] = float((~pred[tail]).mean()) if tail.any() else float("nan")
    return metrics


def save_case_figure(
    cluster: str,
    bgc_id: str,
    smiles: str,
    last_smiles: str,
    model_probs: Dict[str, Tuple[np.ndarray, Chem.Mol]],
    out_path: Path,
    threshold: float,
) -> List[Dict[str, object]]:
    n_models = len(model_probs)
    fig, axes = plt.subplots(
        n_models,
        2,
        figsize=(13, 4.2 * n_models),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )
    if n_models == 1:
        axes = np.array([axes])
    rows: List[Dict[str, object]] = []
    weak_labels = None
    first_mol = next(iter(model_probs.values()))[1]
    weak_labels = weak_labels_for_final(first_mol, last_smiles)

    for row_idx, (model_name, (probs, mol)) in enumerate(model_probs.items()):
        img = draw_molecule_image(mol, probs)
        axes[row_idx, 0].imshow(img)
        axes[row_idx, 0].axis("off")
        metrics = molecule_metrics(mol, probs, weak_labels, threshold)
        axes[row_idx, 0].set_title(
            f"{cluster} ({bgc_id}) - {model_name}\n"
            f"P(PKS)>=0.5: {int(metrics['pred_pks_frac'] * metrics['n_atoms'])}/{int(metrics['n_atoms'])} atoms, "
            f"mean P={metrics['mean_prob']:.2f}, O-ring C mean={metrics['oxygen_ring_carbon_mean']:.2f}",
            fontsize=11,
        )
        draw_prob_strip(axes[row_idx, 1], mol, probs, weak_labels)
        rows.append(
            {
                "cluster": cluster,
                "bgc_id": bgc_id,
                "model": model_name,
                **metrics,
            }
        )

    sm = plt.cm.ScalarMappable(cmap=PROB_CMAP, norm=plt.Normalize(0.0, 1.0))
    cbar_ax = fig.add_axes([0.965, 0.16, 0.012, 0.68])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("P(PKS backbone)")
    fig.suptitle(
        "MaxCore_GAT atom-level PKS backbone probability\n"
        "Green = high P(PKS), orange = low P(PKS); weak MCS labels are used only for partial agreement metrics.",
        fontsize=14,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 0.98, 0.965))
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return rows


def save_metric_heatmap(df: pd.DataFrame, out_path: Path, metric: str, title: str) -> None:
    pivot = df.pivot(index="cluster", columns="model", values=metric)
    pivot = pivot[[c for c in CHECKPOINTS if c in pivot.columns]]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    im = ax.imshow(pivot.to_numpy(dtype=float), cmap=PROB_CMAP, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=10)
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(metric)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_pks_fraction_bars(df: pd.DataFrame, out_path: Path) -> None:
    models = [m for m in CHECKPOINTS if m in set(df["model"])]
    clusters = [c for c in POLYETHER_CLUSTERS if c in set(df["cluster"])]
    x = np.arange(len(clusters))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for i, model_name in enumerate(models):
        values = [
            float(df[(df["cluster"].eq(cluster)) & (df["model"].eq(model_name))]["pred_pks_frac"].iloc[0])
            for cluster in clusters
        ]
        ax.bar(x + (i - 1) * width, values, width=width, label=model_name)
    ax.set_xticks(x, clusters, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Predicted PKS atom fraction")
    ax.set_title("MaxCore_GAT polyether final-product PKS mask size")
    ax.legend(frameon=False)
    ax.axhline(0.5, color="gray", lw=1, ls="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-set", type=Path, default=DEFAULT_RAW_SET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    models = {name: load_model(path, device) for name, path in CHECKPOINTS.items()}
    reps = representative_rows(args.raw_set, CONTROL_CLUSTERS + POLYETHER_CLUSTERS)
    all_rows: List[Dict[str, object]] = []

    for cluster in CONTROL_CLUSTERS:
        if cluster not in reps:
            print(f"WARNING: missing cluster {cluster}")
            continue
        rep = reps[cluster]
        base_probs, base_mol = predict_probs(models["base"], device, str(rep["final_smiles"]))
        rows = save_case_figure(
            cluster,
            str(rep["bgc_id"]),
            str(rep["final_smiles"]),
            str(rep["last_smiles"]),
            {"base": (base_probs, base_mol)},
            args.out_dir / "case_erythromycin_base.png",
            args.threshold,
        )
        all_rows.extend(rows)
        print(f"Wrote {args.out_dir / 'case_erythromycin_base.png'}")

    for cluster in POLYETHER_CLUSTERS:
        if cluster not in reps:
            print(f"WARNING: missing cluster {cluster}")
            continue
        rep = reps[cluster]
        model_probs = {
            name: predict_probs(model, device, str(rep["final_smiles"]))
            for name, model in models.items()
        }
        out_path = args.out_dir / f"case_{cluster.lower()}_model_comparison.png"
        rows = save_case_figure(
            cluster,
            str(rep["bgc_id"]),
            str(rep["final_smiles"]),
            str(rep["last_smiles"]),
            model_probs,
            out_path,
            args.threshold,
        )
        all_rows.extend(rows)
        print(f"Wrote {out_path}")

    df = pd.DataFrame(all_rows)
    metrics_csv = args.out_dir / "maxcore_gat_visual_metrics.csv"
    df.to_csv(metrics_csv, index=False)
    print(f"Wrote {metrics_csv}")

    poly_df = df[df["cluster"].isin(POLYETHER_CLUSTERS)].copy()
    save_pks_fraction_bars(poly_df, args.out_dir / "summary_polyether_predicted_pks_fraction.png")
    save_metric_heatmap(
        poly_df,
        args.out_dir / "summary_polyether_oxygen_ring_carbon_mean.png",
        "oxygen_ring_carbon_mean",
        "Polyether oxygen-ring carbon P(PKS) by checkpoint",
    )
    save_metric_heatmap(
        poly_df,
        args.out_dir / "summary_polyether_weak_tailoring_recall.png",
        "weak_tailoring_recall",
        "Weak-label tailoring recall by checkpoint",
    )
    print("Done.")


if __name__ == "__main__":
    main()
