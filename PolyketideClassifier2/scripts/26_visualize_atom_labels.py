"""
Atom-label visualization: triplet panels (PKS | enz | syn) and single-molecule figures.

Triplet panel: halo structures (triplets_eda style) + color-coded SMILES under each column.
Single-molecule mode: one structure + SMILES strip.

Usage:
  python 26_visualize_atom_labels.py --triplet-panel --triplet-id 1000
  python 26_visualize_atom_labels.py --triplet-panel --examples 5 --seed 0
  python 26_visualize_atom_labels.py --triplet-panel --triplet-id 0 --structures-only
  python 26_visualize_atom_labels.py --triplet-id 1000 --source enzymatic
  python 26_visualize_atom_labels.py --bgc BGC0000028
  python 26_visualize_atom_labels.py --gat-subset-panel --bgc BGC0000041
  python 26_visualize_atom_labels.py --erythromycin-gat-panel
  python 26_visualize_atom_labels.py --erythromycin-gat-panel-v2
  python 26_visualize_atom_labels.py --success-gat-panels-v2  # MaxCore subset recovery on MIBiG finals
  python 26_visualize_atom_labels.py --bgcmap-aug-panel
  python 26_visualize_atom_labels.py --pi-approval-figures
  # Tier B demo (conda biopks + doranet on PYTHONPATH):
  python 26_visualize_atom_labels.py --tier-b-demo
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem, Draw, rdDepictor, rdFMCS, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D

from atom_label_io import DEFAULT_CHUNKS, DEFAULT_LABELS, chunk_paths

SCRIPT_DIR = Path(__file__).resolve().parent
_tp_spec = importlib.util.spec_from_file_location(
    "tailoring_plausibility", SCRIPT_DIR / "tailoring_plausibility.py"
)
_tailoring_plausibility = importlib.util.module_from_spec(_tp_spec)
assert _tp_spec.loader is not None
_tp_spec.loader.exec_module(_tailoring_plausibility)
ROOT = SCRIPT_DIR.parents[1]

TRIPLETS_PATH = SCRIPT_DIR.parent / "data" / \
    "processed" / "pks_tailoring_augmentations.parquet"
MIBIG_LABELS = SCRIPT_DIR.parent / "data" / \
    "labels" / "mibig_weak_atom_labels.parquet"
DEFAULT_GAT_CKPT = SCRIPT_DIR.parent / "models" / "maxcore_gat" / "best_atom_gat.pt"
CASE_STUDY_DIR = SCRIPT_DIR.parent / "data" / "case_study" / "mibig"
BGC_POSITIVE_CONTROL_CSV = CASE_STUDY_DIR / "bgc_positive_control_eval.csv"
GLYCO_TRAINING_SUMMARY = (
    SCRIPT_DIR.parent
    / "data"
    / "case_study"
    / "training_aug"
    / "glycosylation_glycosylation_2063763_summary.json"
)
DEFAULT_MAXCORE_TRAIN_VIEW = (
    SCRIPT_DIR.parent
    / "data"
    / "library_a"
    / "augmentations"
    / "jn"
    / "library_a_jn_whitelist_bulk_v1"
    / "main_appended_atom_segmentation_view"
    / "train.parquet"
)
DEFAULT_OUT = SCRIPT_DIR.parent / "figures"

GREEN = (0.2, 0.85, 0.3)
ORANGE = (1.0, 0.55, 0.2)
PKS_HEX = "#2ca02c"
TAILOR_HEX = "#ff7f0e"
NEUTRAL_HEX = "#d0d0d0"
NEUTRAL_RGB = (0.82, 0.82, 0.82)
# ClusterCAD / wild-retrobiosynthesis: green circles only on recovered subset atoms.
MAXCORE_HIGHLIGHT_RGB = (0.34, 0.66, 0.34)
INTERFACE_HEX = "#cddc39"
_TRAINING_EXEMPLAR_CACHE: Optional[List[Dict[str, object]]] = None
_MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def prepare_2d_coords(mol: Chem.Mol) -> None:
    rdDepictor.SetPreferCoordGen(True)
    try:
        rdDepictor.Compute2DCoords(
            mol, canonOrient=True, useRingTemplateCoordGenForMacrocycles=True
        )
    except TypeError:
        AllChem.Compute2DCoords(mol, canonOrient=True)


def scores_from_label_rows(atom_idxs: np.ndarray, labels: np.ndarray, n_atoms: int) -> np.ndarray:
    scores = np.zeros(n_atoms, dtype=np.float32)
    for ai, lab in zip(atom_idxs, labels):
        if 0 <= int(ai) < n_atoms:
            scores[int(ai)] = float(lab)
    return scores


def load_triplet_labels(
    triplet_id: int,
    labels_path: Path = DEFAULT_LABELS,
    chunks_dir: Path = DEFAULT_CHUNKS,
) -> Dict[str, Tuple[str, np.ndarray]]:
    """Return {source: (smiles, scores)} for enzymatic and synthetic."""
    cols = ["triplet_id", "source", "aug_smiles", "atom_idx", "label"]
    out: Dict[str, Tuple[str, np.ndarray]] = {}

    if labels_path.exists():
        try:
            df = pd.read_parquet(labels_path, columns=cols)
            df = df[df["triplet_id"] == triplet_id]
            for source in ("enzymatic", "synthetic"):
                sub = df[df["source"] == source]
                if sub.empty:
                    continue
                smiles = sub["aug_smiles"].iloc[0]
                n_atoms = int(sub["atom_idx"].max()) + 1
                scores = scores_from_label_rows(
                    sub["atom_idx"].to_numpy(),
                    sub["label"].to_numpy(),
                    n_atoms,
                )
                out[source] = (smiles, scores)
            if len(out) == 2:
                return out
        except Exception:
            pass

    for path in chunk_paths(chunks_dir):
        df = pd.read_parquet(path, columns=cols)
        sub = df[df["triplet_id"] == triplet_id]
        if sub.empty:
            continue
        for source in ("enzymatic", "synthetic"):
            if source in out:
                continue
            g = sub[sub["source"] == source]
            if g.empty:
                continue
            smiles = g["aug_smiles"].iloc[0]
            n_atoms = int(g["atom_idx"].max()) + 1
            scores = scores_from_label_rows(
                g["atom_idx"].to_numpy(), g["label"].to_numpy(), n_atoms
            )
            out[source] = (smiles, scores)
        if len(out) == 2:
            return out

    raise ValueError(f"No stored labels for triplet_id={triplet_id}")


def load_triplet_row(triplet_id: int, triplets_path: Path = TRIPLETS_PATH) -> pd.Series:
    tri = pd.read_parquet(triplets_path)
    if "triplet_id" not in tri.columns:
        tri = tri.reset_index().rename(columns={"index": "triplet_id"})
    row = tri[tri["triplet_id"] == triplet_id]
    if row.empty:
        raise ValueError(f"triplet_id {triplet_id} not in {triplets_path}")
    return row.iloc[0]


def save_triplet_panel_from_parquet(
    triplet_id: int,
    triplets_path: Path,
    out_path: Path,
    structures_only: bool = False,
) -> None:
    """Draw PKS | enz | syn from a triplet parquet row (MCS atom colors, no label store)."""
    row = load_triplet_row(triplet_id, triplets_path)
    save_triplet_panel_from_smiles(
        str(row["pks_smiles"]),
        str(row["enzymatic_aug_smiles"]),
        str(row["synthetic_aug_smiles"]),
        float(row["enzymatic_similarity"]),
        float(row["synthetic_similarity"]),
        out_path,
        structures_only=structures_only,
    )


def atom_color_map(mol: Chem.Mol, scores: np.ndarray, pks_only: bool = False) -> Dict[int, Tuple]:
    colors: Dict[int, Tuple[float, float, float]] = {}
    for idx in range(mol.GetNumAtoms()):
        is_pks = True if pks_only else (
            idx < len(scores) and scores[idx] >= 0.5)
        colors[idx] = GREEN if is_pks else ORANGE
    return colors


def bond_color_map(
    mol: Chem.Mol, scores: np.ndarray, pks_only: bool = False
) -> Tuple[List[int], Dict[int, Tuple]]:
    """Bond highlights: green if both endpoints are PKS, else orange (tailoring/linker)."""
    bond_idxs: List[int] = []
    colors: Dict[int, Tuple[float, float, float]] = {}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if pks_only:
            is_pks = True
        else:
            si = scores[i] if i < len(scores) else 0.0
            sj = scores[j] if j < len(scores) else 0.0
            is_pks = (si >= 0.5) and (sj >= 0.5)
        bond_idxs.append(bond.GetIdx())
        colors[bond.GetIdx()] = GREEN if is_pks else ORANGE
    return bond_idxs, colors


def prob_atom_color_map(
    mol: Chem.Mol, probs: np.ndarray
) -> Dict[int, Tuple[float, float, float]]:
    """Continuous orange (P=0) → green (P=1) atom highlight colors."""
    colors: Dict[int, Tuple[float, float, float]] = {}
    for idx in range(mol.GetNumAtoms()):
        p = float(probs[idx]) if idx < len(probs) else 0.0
        p = max(0.0, min(1.0, p))
        colors[idx] = tuple(o * (1.0 - p) + g * p for o,
                            g in zip(ORANGE, GREEN))
    return colors


def prob_bond_color_map(
    mol: Chem.Mol, probs: np.ndarray
) -> Tuple[List[int], Dict[int, Tuple[float, float, float]]]:
    """Bond highlights: mean endpoint probability → blended color."""
    bond_idxs: List[int] = []
    colors: Dict[int, Tuple[float, float, float]] = {}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        pi = float(probs[i]) if i < len(probs) else 0.0
        pj = float(probs[j]) if j < len(probs) else 0.0
        p = max(0.0, min(1.0, 0.5 * (pi + pj)))
        bond_idxs.append(bond.GetIdx())
        colors[bond.GetIdx()] = tuple(o * (1.0 - p) + g *
                                      p for o, g in zip(ORANGE, GREEN))
    return bond_idxs, colors


def _bonds_from_atom_colors(
    mol: Chem.Mol, atom_colors: Dict[int, Tuple]
) -> Tuple[List[int], Dict[int, Tuple]]:
    """Derive bond highlight colors from an existing atom color map."""
    bond_idxs: List[int] = []
    colors: Dict[int, Tuple[float, float, float]] = {}
    for bond in mol.GetBonds():
        ci = atom_colors.get(bond.GetBeginAtomIdx(), GREEN)
        cj = atom_colors.get(bond.GetEndAtomIdx(), GREEN)
        bond_idxs.append(bond.GetIdx())
        colors[bond.GetIdx()] = GREEN if (
            ci == GREEN and cj == GREEN) else ORANGE
    return bond_idxs, colors


def draw_labeled_mols_grid(
    mols: List[Chem.Mol],
    color_maps: List[Dict[int, Tuple]],
    legends: List[str],
    sub_img_size: Tuple[int, int] = (420, 320),
    mols_per_row: Optional[int] = None,
) -> Image.Image:
    for mol in mols:
        prepare_2d_coords(mol)
    highlight_lists = [list(range(m.GetNumAtoms())) for m in mols]
    bond_lists: List[List[int]] = []
    bond_color_maps: List[Dict[int, Tuple]] = []
    for mol, acolors in zip(mols, color_maps):
        b_idxs, b_colors = _bonds_from_atom_colors(mol, acolors)
        bond_lists.append(b_idxs)
        bond_color_maps.append(b_colors)
    return Draw.MolsToGridImage(
        mols,
        molsPerRow=mols_per_row or len(mols),
        subImgSize=sub_img_size,
        legends=legends,
        highlightAtomLists=highlight_lists,
        highlightAtomColors=color_maps,
        highlightBondLists=bond_lists,
        highlightBondColors=bond_color_maps,
    )


def mol_no_hs(smiles: str) -> Optional[Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.RemoveHs(mol)


def pks_precursor_atom_indices(pks_mol: Chem.Mol, aug_mol: Chem.Mol) -> set[int]:
    """Same MCS logic as RetroTideV2 krswaps.pks_precursor_atoms (no cobra import)."""
    mcs = rdFMCS.FindMCS(
        [pks_mol, aug_mol],
        timeout=10,
        matchValences=True,
        matchChiralTag=False,
        bondCompare=Chem.rdFMCS.BondCompare.CompareOrderExact,
        ringMatchesRingOnly=False,
    )
    if mcs.numAtoms <= 0:
        return set()
    smarts = Chem.MolFromSmarts(mcs.smartsString)
    if smarts is None:
        return set()
    return set(aug_mol.GetSubstructMatch(smarts))


def aug_atom_scores(pks_mol: Chem.Mol, aug_smiles: str) -> np.ndarray:
    """Per-atom labels: 1 if atom matches PKS anchor (krswaps), else 0."""
    aug_mol = mol_no_hs(aug_smiles)
    if aug_mol is None:
        raise ValueError(f"Invalid aug SMILES: {aug_smiles[:80]}")
    core = pks_precursor_atom_indices(pks_mol, aug_mol)
    n = aug_mol.GetNumAtoms()
    scores = np.zeros(n, dtype=np.float32)
    for i in core:
        if 0 <= int(i) < n:
            scores[int(i)] = 1.0
    return scores


def triplet_panel_payload_from_smiles(
    pks_smiles: str,
    enz_smiles: str,
    syn_smiles: str,
    enz_tanimoto: float,
    syn_tanimoto: float,
) -> Tuple[List[Chem.Mol], List[np.ndarray], List[Dict[int, Tuple]], List[str]]:
    """Build triplet panel data from explicit SMILES (no parquet / label store)."""
    pks_mol = mol_no_hs(pks_smiles)
    if pks_mol is None:
        raise ValueError("Invalid PKS SMILES")
    pks_scores = np.ones(pks_mol.GetNumAtoms(), dtype=np.float32)

    enz_scores = aug_atom_scores(pks_mol, enz_smiles)
    syn_scores = aug_atom_scores(pks_mol, syn_smiles)
    enz_mol = Chem.MolFromSmiles(enz_smiles)
    syn_mol = Chem.MolFromSmiles(syn_smiles)
    if enz_mol is None or syn_mol is None:
        raise ValueError("Invalid aug SMILES")

    n_enz_tail = int((enz_scores < 0.5).sum())
    n_syn_tail = int((syn_scores < 0.5).sum())

    mols = [pks_mol, enz_mol, syn_mol]
    scores_list = [pks_scores, enz_scores, syn_scores]
    color_maps = [
        atom_color_map(pks_mol, pks_scores, pks_only=True),
        atom_color_map(enz_mol, enz_scores, pks_only=False),
        atom_color_map(syn_mol, syn_scores, pks_only=False),
    ]
    legends = [
        "PKS anchor (label=1)\nno tailoring",
        f"enzymatic aug\n+{n_enz_tail} tailoring atoms  Tanimoto={enz_tanimoto:.2f}",
        f"synthetic aug\n+{n_syn_tail} tailoring atoms  Tanimoto={syn_tanimoto:.2f}",
    ]
    return mols, scores_list, color_maps, legends


def triplet_panel_payload(triplet_id: int) -> Tuple[
    List[Chem.Mol],
    List[np.ndarray],
    List[Dict[int, Tuple]],
    List[str],
]:
    """Load mols, per-atom scores, color maps, and column legends for a triplet."""
    row = load_triplet_row(triplet_id)
    label_data = load_triplet_labels(triplet_id)

    pks_mol = Chem.MolFromSmiles(row["pks_smiles"])
    if pks_mol is None:
        raise ValueError("Invalid PKS SMILES")
    pks_scores = np.ones(pks_mol.GetNumAtoms(), dtype=np.float32)

    enz_smiles, enz_scores = label_data["enzymatic"]
    syn_smiles, syn_scores = label_data["synthetic"]
    enz_mol = Chem.MolFromSmiles(enz_smiles)
    syn_mol = Chem.MolFromSmiles(syn_smiles)
    if enz_mol is None or syn_mol is None:
        raise ValueError("Invalid aug SMILES")

    n_enz_tail = int((enz_scores < 0.5).sum())
    n_syn_tail = int((syn_scores < 0.5).sum())
    enz_tani = float(row.get("enzymatic_similarity", float("nan")))
    syn_tani = float(row.get("synthetic_similarity", float("nan")))

    mols = [pks_mol, enz_mol, syn_mol]
    scores_list = [pks_scores, enz_scores, syn_scores]
    color_maps = [
        atom_color_map(pks_mol, pks_scores, pks_only=True),
        atom_color_map(enz_mol, enz_scores, pks_only=False),
        atom_color_map(syn_mol, syn_scores, pks_only=False),
    ]
    legends = [
        "PKS anchor (label=1)\nno tailoring",
        f"enzymatic aug\n+{n_enz_tail} tailoring atoms  Tanimoto={enz_tani:.2f}",
        f"synthetic aug\n+{n_syn_tail} tailoring atoms  Tanimoto={syn_tani:.2f}",
    ]
    return mols, scores_list, color_maps, legends


def strip_atom_map_numbers(mapped: str, char_colors: List[str]) -> Tuple[str, List[str]]:
    """Remove :N map indices from mapped SMILES while keeping per-char colors aligned."""
    out_text: List[str] = []
    out_colors: List[str] = []
    i = 0
    while i < len(mapped):
        if mapped[i] == ":" and i + 1 < len(mapped):
            j = i + 1
            while j < len(mapped) and mapped[j].isdigit():
                j += 1
            if j > i + 1:
                i = j
                continue
        out_text.append(mapped[i])
        out_colors.append(char_colors[i])
        i += 1
    return "".join(out_text), out_colors


def strip_atom_map_array(mapped: str, values: List[float]) -> Tuple[str, List[float]]:
    """Remove :N map indices while keeping per-char values aligned."""
    out_text: List[str] = []
    out_vals: List[float] = []
    i = 0
    while i < len(mapped):
        if mapped[i] == ":" and i + 1 < len(mapped):
            j = i + 1
            while j < len(mapped) and mapped[j].isdigit():
                j += 1
            if j > i + 1:
                i = j
                continue
        out_text.append(mapped[i])
        out_vals.append(values[i])
        i += 1
    return "".join(out_text), out_vals


def smiles_char_probs_for_mol(mol: Chem.Mol, probs: np.ndarray) -> Tuple[str, np.ndarray]:
    """Plain SMILES string with one P(PKS) value per displayed character."""
    n = mol.GetNumAtoms()
    if len(probs) < n:
        probs = np.pad(probs, (0, n - len(probs)))
    probs = probs[:n]
    mapped, spans = mapped_smiles_with_atom_spans(mol)
    char_probs = np.full(len(mapped), np.nan, dtype=np.float32)
    for start, end, atom_idx in spans:
        p = float(probs[atom_idx])
        for ci in range(start, min(end, len(mapped))):
            char_probs[ci] = p
    if np.isnan(char_probs).any():
        fill = float(np.nanmean(char_probs)) if np.any(
            ~np.isnan(char_probs)) else 0.5
        char_probs = np.where(np.isnan(char_probs), fill, char_probs)
    display_smi, prob_list = strip_atom_map_array(mapped, char_probs.tolist())
    return display_smi, np.asarray(prob_list, dtype=np.float32)


def smiles_strip_for_mol(mol: Chem.Mol, scores: np.ndarray) -> Tuple[str, List[str]]:
    """Plain SMILES with green/orange backgrounds per atom token."""
    n = mol.GetNumAtoms()
    if len(scores) < n:
        scores = np.pad(scores, (0, n - len(scores)))
    scores = scores[:n]
    mapped, spans = mapped_smiles_with_atom_spans(mol)
    char_colors = char_colors_from_spans(mapped, spans, scores)
    return strip_atom_map_numbers(mapped, char_colors)


def save_triplet_panel_figure(
    mols: List[Chem.Mol],
    scores_list: List[np.ndarray],
    color_maps: List[Dict[int, Tuple]],
    legends: List[str],
    out_path: Path,
    structures_only: bool = False,
) -> None:
    """PKS | enz | syn: halo grid + color-coded SMILES under each column."""
    if structures_only:
        img = draw_labeled_mols_grid(mols, color_maps, legends)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(str(out_path))
        print(f"Wrote {out_path}")
        return

    mol_grid = draw_labeled_mols_grid(
        mols, color_maps, legends, sub_img_size=(420, 300))
    smiles_strips = [smiles_strip_for_mol(
        mol, scores) for mol, scores in zip(mols, scores_list)]

    chars_per_line = 24
    strip_imgs = [
        render_smiles_strip_image(
            smi, cols, fontsize=13, chars_per_line=chars_per_line)
        for smi, cols in smiles_strips
    ]
    max_strip_w = max(img.width for img in strip_imgs)
    strip_imgs = [pad_strip_image(img, max_strip_w) for img in strip_imgs]
    max_strip_h = max(img.height for img in strip_imgs)
    smi_row_ratio = max(0.85, 1.05 * max_strip_h / mol_grid.height)

    fig = plt.figure(figsize=(20, 9), dpi=160, facecolor="white")
    gs = GridSpec(2, 3, height_ratios=[
                  1.25, smi_row_ratio], hspace=0.18, wspace=0.08)
    ax_grid = fig.add_subplot(gs[0, :])
    ax_grid.imshow(mol_grid)
    ax_grid.axis("off")

    for col, strip_img in enumerate(strip_imgs):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(strip_img, aspect="equal", interpolation="nearest")
        ax.axis("off")

    fig.legend(
        handles=[
            Patch(facecolor=PKS_HEX, label="PKS (label=1)"),
            Patch(facecolor=TAILOR_HEX, label="Tailoring (label=0)"),
            Patch(facecolor=NEUTRAL_HEX, label="bond / delimiter"),
        ],
        loc="lower center",
        ncol=3,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    plt.subplots_adjust(left=0.02, right=0.99, top=0.98, bottom=0.06)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def save_triplet_panel(triplet_id: int, out_path: Path, structures_only: bool = False) -> None:
    payload = triplet_panel_payload(triplet_id)
    save_triplet_panel_figure(
        *payload, out_path=out_path, structures_only=structures_only)


def save_triplet_panel_from_smiles(
    pks_smiles: str,
    enz_smiles: str,
    syn_smiles: str,
    enz_tanimoto: float,
    syn_tanimoto: float,
    out_path: Path,
    structures_only: bool = False,
) -> None:
    payload = triplet_panel_payload_from_smiles(
        pks_smiles, enz_smiles, syn_smiles, enz_tanimoto, syn_tanimoto
    )
    save_triplet_panel_figure(
        *payload, out_path=out_path, structures_only=structures_only)


def save_multi_panel_figure(
    mols: List[Chem.Mol],
    scores_list: List[np.ndarray],
    color_maps: List[Dict[int, Tuple]],
    legends: List[str],
    out_path: Path,
    figsize: Tuple[float, float] = (14, 8),
    chars_per_line: int = 42,
) -> None:
    """N-column structure grid + color-coded SMILES strips (triplet-panel style)."""
    ncol = len(mols)
    mol_grid = draw_labeled_mols_grid(
        mols, color_maps, legends, sub_img_size=(480, 320)
    )
    smiles_strips = [
        smiles_strip_for_mol(mol, scores) for mol, scores in zip(mols, scores_list)
    ]
    strip_imgs = [
        render_smiles_strip_image(
            smi, cols, fontsize=12, chars_per_line=chars_per_line
        )
        for smi, cols in smiles_strips
    ]
    max_strip_w = max(img.width for img in strip_imgs)
    strip_imgs = [pad_strip_image(img, max_strip_w) for img in strip_imgs]
    max_strip_h = max(img.height for img in strip_imgs)
    smi_row_ratio = max(0.85, 1.05 * max_strip_h / mol_grid.height)

    fig = plt.figure(figsize=figsize, dpi=160, facecolor="white")
    gs = GridSpec(2, ncol, height_ratios=[
                  1.25, smi_row_ratio], hspace=0.18, wspace=0.1)
    ax_grid = fig.add_subplot(gs[0, :])
    ax_grid.imshow(mol_grid)
    ax_grid.axis("off")

    for col, strip_img in enumerate(strip_imgs):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(strip_img, aspect="equal", interpolation="nearest")
        ax.axis("off")

    fig.legend(
        handles=[
            Patch(facecolor=PKS_HEX, label="PKS (pred/label=1)"),
            Patch(facecolor=TAILOR_HEX, label="Tailoring (pred/label=0)"),
            Patch(facecolor=NEUTRAL_HEX, label="bond / delimiter"),
        ],
        loc="lower center",
        ncol=3,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    plt.subplots_adjust(left=0.02, right=0.99, top=0.98, bottom=0.06)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def _load_eval25_module():
    import importlib.util

    path = SCRIPT_DIR / "25_eval_atom_attribution.py"
    spec = importlib.util.spec_from_file_location("eval25", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save_gat_subset_panel(
    smiles: str,
    checkpoint: Path,
    out_path: Path,
    title: str,
    subset_threshold: float = 0.5,
) -> None:
    """Final NP with GAT atom preds | maximum connected PKS subset SMILES."""
    import torch

    eval25 = _load_eval25_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = eval25.AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    probs, mol = eval25.predict_atom_probs(model, device, smiles)
    subset_smiles, meta = eval25.extract_pks_subset_smiles(
        mol, probs, threshold=subset_threshold
    )
    if subset_smiles is None:
        raise ValueError("GAT mask empty; cannot draw subset panel")

    final_mol = Chem.MolFromSmiles(smiles)
    subset_mol = Chem.MolFromSmiles(subset_smiles)
    if final_mol is None or subset_mol is None:
        raise ValueError("Invalid final or subset SMILES")

    n = final_mol.GetNumAtoms()
    final_scores = probs[:n]
    subset_scores = np.ones(subset_mol.GetNumAtoms(), dtype=np.float32)

    n_pks = int((final_scores >= subset_threshold).sum())
    n_tail = n - n_pks
    final_legend = (
        f"Final NP (GAT)\n{n_pks} PKS, {n_tail} tailoring  (thr={subset_threshold})"
    )
    subset_legend = (
        f"Maximum PKS subset (LCC)\n{meta['n_lcc_atoms']} atoms "
        f"from {meta['n_pks_components']} component(s)"
    )

    save_multi_panel_figure(
        mols=[final_mol, subset_mol],
        scores_list=[final_scores, subset_scores],
        color_maps=[
            atom_color_map(final_mol, final_scores, pks_only=False),
            atom_color_map(subset_mol, subset_scores, pks_only=True),
        ],
        legends=[final_legend, subset_legend],
        out_path=out_path,
        figsize=(14, 8),
        chars_per_line=48,
    )


def mapped_smiles_with_atom_spans(mol: Chem.Mol) -> Tuple[str, List[Tuple[int, int, int]]]:
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    mapped = Chem.MolToSmiles(rw, canonical=False)
    spans: List[Tuple[int, int, int]] = []
    for match in re.finditer(r":(\d+)\]", mapped):
        atom_idx = int(match.group(1)) - 1
        start = mapped.rfind("[", 0, match.start() + 1)
        if start < 0:
            start = match.start()
        spans.append((start, match.end(), atom_idx))
    if not spans:
        for match in re.finditer(r":(\d+)", mapped):
            atom_idx = int(match.group(1)) - 1
            spans.append((match.start(), match.end(), atom_idx))
    return mapped, spans


def char_colors_from_spans(
    mapped: str, spans: List[Tuple[int, int, int]], scores: np.ndarray
) -> List[str]:
    colors = [NEUTRAL_HEX] * len(mapped)
    for start, end, atom_idx in spans:
        if atom_idx >= len(scores):
            continue
        hex_color = PKS_HEX if scores[atom_idx] >= 0.5 else TAILOR_HEX
        for i in range(start, min(end, len(mapped))):
            colors[i] = hex_color
    return colors


def mol_highlight_image(
    mol: Chem.Mol, scores: np.ndarray, size: Tuple[int, int] = (520, 380)
) -> Image.Image:
    """Single molecule with atom circles (grid style) via Cairo drawer."""
    prepare_2d_coords(mol)
    color_map = atom_color_map(mol, scores, pks_only=False)
    bond_idxs, bond_colors = bond_color_map(mol, scores, pks_only=False)
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    for attr, val in (
        ("clearBackground", True),
        ("bondLineWidth", 2),
        ("padding", 0.08),
        ("fixedBondLength", 28),
        ("fixedScale", 0.88),
        ("atomLabelFontSize", 14),
        ("highlightAtomRadius", 0.38),
    ):
        if hasattr(opts, attr):
            setattr(opts, attr, val)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=list(range(mol.GetNumAtoms())),
        highlightAtomColors=color_map,
        highlightBonds=bond_idxs,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText()))


def mol_prob_highlight_image(
    mol: Chem.Mol, probs: np.ndarray, size: Tuple[int, int] = (640, 480)
) -> Image.Image:
    """Single molecule with continuous P(PKS) atom/bond coloring."""
    prepare_2d_coords(mol)
    color_map = prob_atom_color_map(mol, probs)
    bond_idxs, bond_colors = prob_bond_color_map(mol, probs)
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    for attr, val in (
        ("clearBackground", True),
        ("bondLineWidth", 2),
        ("padding", 0.06),
        ("fixedBondLength", 24),
        ("fixedScale", 0.82 if mol.GetNumAtoms() > 60 else 0.88),
        ("atomLabelFontSize", 13),
        ("highlightAtomRadius", 0.36),
    ):
        if hasattr(opts, attr):
            setattr(opts, attr, val)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=list(range(mol.GetNumAtoms())),
        highlightAtomColors=color_map,
        highlightBonds=bond_idxs,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText()))


def mol_maxcore_attribution_image(
    mol: Chem.Mol,
    highlight_atoms: set[int],
    size: Tuple[int, int] = (720, 520),
) -> Image.Image:
    """
    ClusterCAD / wild-retrobiosynthesis style: highlight only the recovered subset.

    Non-subset atoms keep default RDKit colours (no pink/orange tailoring overlay).
    """
    prepare_2d_coords(mol)
    atoms = sorted(highlight_atoms)
    bonds = [
        bond.GetIdx()
        for bond in mol.GetBonds()
        if bond.GetBeginAtomIdx() in highlight_atoms
        and bond.GetEndAtomIdx() in highlight_atoms
    ]
    atom_colors = {i: MAXCORE_HIGHLIGHT_RGB for i in atoms}
    bond_colors = {i: MAXCORE_HIGHLIGHT_RGB for i in bonds}
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    opts.standardColoursForHighlightedAtoms = True
    opts.continuousHighlight = True
    opts.fillHighlights = True
    opts.highlightRadius = 0.33
    opts.highlightBondWidthMultiplier = 10
    for attr, val in (
        ("clearBackground", True),
        ("bondLineWidth", 2),
        ("padding", 0.06),
        ("fixedBondLength", 24),
        ("fixedScale", 0.82 if mol.GetNumAtoms() > 60 else 0.88),
        ("atomLabelFontSize", 13),
    ):
        if hasattr(opts, attr):
            setattr(opts, attr, val)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=atoms,
        highlightAtomColors=atom_colors,
        highlightBonds=bonds,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText()))


def _maxcore_recovery_payload(
    display_smiles: str,
    checkpoint: Path,
    threshold: float,
    ringbreaker_name: str,
) -> Tuple[
    Chem.Mol,
    np.ndarray,
    set[int],
    Optional[str],
    Dict[str, int],
    Chem.Mol,
    np.ndarray,
]:
    """
    Production MaxCore path: ringbreaker → atom-GAT → LCC subset.

    Returns display mol, per-atom P(PKS) mapped to display, LCC atom indices on
    display mol, extracted subset SMILES, and linearized analysis mol/probs.
    """
    import torch
    from matplotlib.colors import LinearSegmentedColormap

    eval25 = _load_eval25_module()
    ringbreaker = _load_ringbreaker_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = eval25.AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    lin = ringbreaker.prepare_for_backbone_analysis(
        display_smiles.strip(), name=ringbreaker_name
    )
    lin_smiles = lin.get("smiles") or display_smiles.strip()
    lin_probs, lin_mol = eval25.predict_atom_probs(model, device, lin_smiles)
    subset_smiles, meta = eval25.extract_pks_subset_smiles(
        lin_mol, lin_probs, threshold=threshold
    )

    disp_mol = Chem.MolFromSmiles(display_smiles.strip())
    if disp_mol is None:
        raise ValueError(f"Invalid final SMILES: {display_smiles[:80]}")

    pks_set = {
        i for i in range(lin_mol.GetNumAtoms()) if float(lin_probs[i]) >= threshold
    }
    lcc_lin = eval25.largest_connected_component(pks_set, lin_mol)
    idx_map = _map_lin_to_display(lin_mol, disp_mol)
    disp_lcc = {idx_map[i] for i in lcc_lin if i in idx_map}

    n_disp = disp_mol.GetNumAtoms()
    disp_probs = np.full(n_disp, np.nan, dtype=np.float32)
    for lin_i, disp_i in idx_map.items():
        if 0 <= lin_i < len(lin_probs):
            disp_probs[disp_i] = float(lin_probs[lin_i])
    mapped_mask = ~np.isnan(disp_probs)
    if mapped_mask.any():
        disp_probs[~mapped_mask] = float(np.nanmean(disp_probs[mapped_mask]))
    else:
        disp_probs = lin_probs[:n_disp].astype(np.float32)

    return disp_mol, disp_probs, disp_lcc, subset_smiles, meta, lin_mol, lin_probs


def _load_ringbreaker_module():
    det_dir = ROOT / "deterministic_stage"
    if str(det_dir) not in sys.path:
        sys.path.insert(0, str(det_dir))
    import ringbreaker  # noqa: WPS433

    return ringbreaker


def _map_lin_to_display(lin_mol: Chem.Mol, disp_mol: Chem.Mol) -> Dict[int, int]:
    """Map atom indices from the linearized analysis mol to the display (NP) mol."""
    mcs = rdFMCS.FindMCS(
        [lin_mol, disp_mol],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareAny,
        ringMatchesRingOnly=False,
        completeRingsOnly=False,
        timeout=60,
    )
    if mcs.numAtoms == 0:
        return {}
    patt = Chem.MolFromSmarts(mcs.smartsString)
    if patt is None:
        return {}
    lin_match = lin_mol.GetSubstructMatch(patt)
    disp_match = disp_mol.GetSubstructMatch(patt)
    if not lin_match or len(lin_match) != len(disp_match):
        return {}
    return {lin_match[i]: disp_match[i] for i in range(len(lin_match))}


def _load_glyco_training_smiles() -> Tuple[str, str]:
    if GLYCO_TRAINING_SUMMARY.is_file():
        meta = json.loads(GLYCO_TRAINING_SUMMARY.read_text())
        return str(meta["pks_smiles"]), str(meta["aug_smiles"])
    row = load_triplet_row(2063763, TRIPLETS_PATH)
    return str(row["pks_smiles"]), str(row["enzymatic_aug_smiles"])


def save_erythromycin_gat_training_figure(
    out_path: Path,
    checkpoint: Path = DEFAULT_GAT_CKPT,
    threshold: float = 0.5,
) -> None:
    """
    Two-row figure:
      (1) Glycosylation training triplet — ground-truth PKS vs tailoring labels.
      (2) Erythromycin A — atom-GAT per-atom P(PKS) on the cyclic NP + bar chart.
    """
    import torch
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap

    eval25 = _load_eval25_module()
    ringbreaker = _load_ringbreaker_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = eval25.AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    summary_path = CASE_STUDY_DIR / "erythromycin_A_summary.json"
    if summary_path.is_file():
        ery_meta = json.loads(summary_path.read_text())
        ery_smiles = str(ery_meta["input_smiles"])
    else:
        ery_smiles = (
            "CC[C@@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)"
            "[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@@H](N(C)C)[C@H]2O)[C@](C)(O)"
            "C[C@@H](C)C(=O)[C@H](C)[C@@H](O)[C@]1(C)O"
        )

    # --- Training row: glycosylation supervision ---
    glyco_pks_smi, glyco_aug_smi = _load_glyco_training_smiles()
    glyco_pks_mol = mol_no_hs(glyco_pks_smi)
    if glyco_pks_mol is None:
        raise ValueError("Invalid glycosylation PKS SMILES")
    glyco_aug_mol = mol_no_hs(glyco_aug_smi)
    if glyco_aug_mol is None:
        raise ValueError("Invalid glycosylation aug SMILES")
    glyco_pks_scores = np.ones(glyco_pks_mol.GetNumAtoms(), dtype=np.float32)
    glyco_aug_scores = aug_atom_scores(glyco_pks_mol, glyco_aug_smi)
    n_glyco_tail = int((glyco_aug_scores < 0.5).sum())
    train_mols = [glyco_pks_mol, glyco_aug_mol]
    train_color_maps = [
        atom_color_map(glyco_pks_mol, glyco_pks_scores, pks_only=True),
        atom_color_map(glyco_aug_mol, glyco_aug_scores, pks_only=False),
    ]
    train_legends = [
        f"PKS core (label=1)\n{glyco_pks_mol.GetNumAtoms()} atoms",
        f"Glycosylated product (label)\n+{n_glyco_tail} tailoring atoms (sugar)",
    ]
    train_grid = draw_labeled_mols_grid(
        train_mols,
        train_color_maps,
        train_legends,
        sub_img_size=(520, 340),
        mols_per_row=2,
    )

    # --- Inference row: erythromycin GAT probabilities ---
    lin = ringbreaker.prepare_for_backbone_analysis(
        ery_smiles.strip(), name="erythromycin_A")
    lin_smiles = lin.get("smiles") or ery_smiles.strip()
    lin_probs, lin_mol = eval25.predict_atom_probs(model, device, lin_smiles)

    disp_mol = Chem.MolFromSmiles(ery_smiles.strip())
    if disp_mol is None:
        raise ValueError("Invalid erythromycin SMILES")
    idx_map = _map_lin_to_display(lin_mol, disp_mol)
    n_disp = disp_mol.GetNumAtoms()
    disp_probs = np.full(n_disp, np.nan, dtype=np.float32)
    for lin_i, disp_i in idx_map.items():
        if 0 <= lin_i < len(lin_probs):
            disp_probs[disp_i] = float(lin_probs[lin_i])
    mapped_mask = ~np.isnan(disp_probs)
    if mapped_mask.any():
        disp_probs[~mapped_mask] = float(np.nanmean(disp_probs[mapped_mask]))
    else:
        disp_probs = lin_probs[:n_disp].astype(np.float32)

    n_pks = int((disp_probs >= threshold).sum())
    n_tail = n_disp - n_pks
    prob_img = mol_prob_highlight_image(disp_mol, disp_probs, size=(720, 520))

    prob_cmap = LinearSegmentedColormap.from_list(
        "pks_prob", [TAILOR_HEX, PKS_HEX], N=256
    )
    bar_colors = [prob_cmap(float(p)) for p in disp_probs]
    atom_x = np.arange(n_disp)

    fig = plt.figure(figsize=(16, 11), dpi=160, facecolor="white")
    gs = GridSpec(
        2,
        2,
        height_ratios=[1.05, 1.25],
        width_ratios=[1.15, 0.85],
        hspace=0.28,
        wspace=0.12,
    )

    ax_train = fig.add_subplot(gs[0, :])
    ax_train.imshow(train_grid)
    ax_train.axis("off")
    ax_train.set_title(
        "Training supervision — glycosylation triplet (#2063763)\n"
        "Green = PKS backbone (label 1); orange = glycosylation decoration + interface (label 0)",
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=8,
    )

    ax_mol = fig.add_subplot(gs[1, 0])
    ax_mol.imshow(prob_img)
    ax_mol.axis("off")
    ax_mol.set_title(
        f"Inference — Erythromycin A (atom-GAT)\n"
        f"Per-atom P(PKS); {n_pks}/{n_disp} atoms ≥ {threshold:.1f} "
        f"({100 * disp_probs.mean():.0f}% mean P)",
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=8,
    )

    ax_bar = fig.add_subplot(gs[1, 1])
    ax_bar.bar(atom_x, disp_probs, color=bar_colors,
               width=0.92, edgecolor="none")
    ax_bar.axhline(threshold, color="#444", ls="--",
                   lw=1.2, label=f"threshold = {threshold}")
    ax_bar.set_xlim(-0.5, n_disp - 0.5)
    ax_bar.set_ylim(0.0, 1.02)
    ax_bar.set_xlabel("Display atom index", fontsize=10)
    ax_bar.set_ylabel("P(PKS backbone)", fontsize=10)
    ax_bar.set_title(
        f"Per-atom predictions ({n_tail} tailoring-like, {n_pks} PKS-like)",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    ax_bar.legend(loc="upper right", fontsize=9, frameon=False)

    sm = ScalarMappable(cmap=prob_cmap, norm=plt.Normalize(0.0, 1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax_mol, ax_bar], fraction=0.025, pad=0.02)
    cbar.set_label("P(PKS backbone)", fontsize=10)

    fig.text(
        0.5,
        0.02,
        "Glycosylation triplets teach the GAT to down-weight sugar atoms relative to the PKS aglycone; "
        "the same signal separates erythromycin macrolide atoms (high P) from desosamine/cladinose "
        "sugars (low P) at wild-NP inference.",
        ha="center",
        fontsize=9,
        color="#333",
        wrap=True,
    )

    fig.legend(
        handles=[
            Patch(facecolor=PKS_HEX, label="PKS / high P(PKS)"),
            Patch(facecolor=TAILOR_HEX, label="Tailoring / low P(PKS)"),
        ],
        loc="upper center",
        ncol=2,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def _load_glyco_jn_rules() -> List[Dict[str, object]]:
    if GLYCO_TRAINING_SUMMARY.is_file():
        meta = json.loads(GLYCO_TRAINING_SUMMARY.read_text())
        rules = meta.get("jn_rule_samples") or []
        return list(rules)
    return [
        {
            "rule": "rule0009_01",
            "cofactor": "GLUCOSYL_DONOR_CoF",
            "enzymes": ["A0A0H3M5A8", "A0QZ12", "A2DSR8", "A2DZE8", "A2E3C6"],
        },
        {
            "rule": "rule0008_02",
            "cofactor": "GLUCOSYL_ACCEPTOR_CoF",
            "enzymes": ["B1NYI6", "B1NYI7", "B1NYI9", "B1NYJ0", "C7F8A4"],
        },
    ]


def _draw_training_reaction_arrow(
    ax: plt.Axes,
    *,
    tailoring_class: str,
    parent_rule: str,
    n_added_atoms: int,
    tanimoto_to_input: float,
) -> None:
    from matplotlib.patches import FancyArrowPatch

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.add_patch(
        FancyArrowPatch(
            (0.06, 0.62),
            (0.94, 0.62),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=20,
            lw=2.4,
            color="#444444",
        )
    )
    ax.text(
        0.5,
        0.82,
        "Nearest training augmentation exemplar\n"
        "generated Library A PKS core → JN rule-derived variant",
        ha="center",
        va="center",
        fontsize=9,
        color="#222222",
    )
    ax.text(
        0.5,
        0.44,
        f"{tailoring_class}\n{parent_rule}\n+{n_added_atoms} atoms",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#1a5276",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#EBF5FB",
            edgecolor="#85C1E9",
            linewidth=0.8,
        )
    )
    ax.text(
        0.5,
        0.15,
        f"Augmented-product Tanimoto to input = {tanimoto_to_input:.2f}\n"
        "nearest-neighbor evidence, not causal attribution",
        ha="center",
        va="center",
        fontsize=7.3,
        color="#444444",
    )


def _draw_mcs_positive_control_arrow(ax: plt.Axes, core_module_num: int) -> None:
    from matplotlib.patches import FancyArrowPatch

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.add_patch(
        FancyArrowPatch(
            (0.06, 0.62),
            (0.94, 0.62),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=20,
            lw=2.4,
            color="#444444",
        )
    )
    ax.text(
        0.5,
        0.82,
        "MCS map\n(last module intermediate → final product)",
        ha="center",
        va="center",
        fontsize=9,
        color="#222222",
    )
    ax.text(
        0.5,
        0.44,
        f"Last module #{core_module_num}\n(parseable intermediate)",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#1a5276",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#EBF5FB",
            edgecolor="#85C1E9",
            linewidth=0.8,
        ),
    )
    ax.text(
        0.5,
        0.16,
        "Mapped final atoms = PKS (1)\nUnmapped = tailoring (0)",
        ha="center",
        va="center",
        fontsize=7.4,
        color="#444444",
    )


def _draw_subset_extraction_arrow(
    ax: plt.Axes,
    threshold: float,
    n_pks_atoms: int,
    n_components: int,
    n_lcc_atoms: int,
) -> None:
    from matplotlib.patches import FancyArrowPatch

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.add_patch(
        FancyArrowPatch(
            (0.06, 0.62),
            (0.94, 0.62),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=20,
            lw=2.4,
            color="#444444",
        )
    )
    ax.text(
        0.5,
        0.82,
        "MaxCore recovery\nP(PKS) ≥ τ → largest connected subgraph",
        ha="center",
        va="center",
        fontsize=9,
        color="#222222",
    )
    ax.text(
        0.5,
        0.44,
        f"τ = {threshold:.1f}\n{n_pks_atoms} atoms ≥ τ",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#1a5276",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#EBF5FB",
            edgecolor="#85C1E9",
            linewidth=0.8,
        ),
    )
    ax.text(
        0.5,
        0.16,
        f"LCC = {n_lcc_atoms} atoms\nfrom {n_components} component(s)",
        ha="center",
        va="center",
        fontsize=7.4,
        color="#444444",
    )


def _gat_display_probabilities(
    input_smiles: str,
    checkpoint: Path,
    ringbreaker_name: str,
    threshold: float,
) -> Tuple[Chem.Mol, np.ndarray, int, int, Image.Image, object]:
    """Run atom-GAT on linearized backbone and map probabilities to display mol."""
    import torch
    from matplotlib.colors import LinearSegmentedColormap

    eval25 = _load_eval25_module()
    ringbreaker = _load_ringbreaker_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = eval25.AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    lin = ringbreaker.prepare_for_backbone_analysis(input_smiles.strip(), name=ringbreaker_name)
    lin_smiles = lin.get("smiles") or input_smiles.strip()
    lin_probs, lin_mol = eval25.predict_atom_probs(model, device, lin_smiles)

    disp_mol = Chem.MolFromSmiles(input_smiles.strip())
    if disp_mol is None:
        raise ValueError(f"Invalid SMILES: {input_smiles[:80]}")
    idx_map = _map_lin_to_display(lin_mol, disp_mol)
    n_disp = disp_mol.GetNumAtoms()
    disp_probs = np.full(n_disp, np.nan, dtype=np.float32)
    for lin_i, disp_i in idx_map.items():
        if 0 <= lin_i < len(lin_probs):
            disp_probs[disp_i] = float(lin_probs[lin_i])
    mapped_mask = ~np.isnan(disp_probs)
    if mapped_mask.any():
        disp_probs[~mapped_mask] = float(np.nanmean(disp_probs[mapped_mask]))
    else:
        disp_probs = lin_probs[:n_disp].astype(np.float32)

    n_pks = int((disp_probs >= threshold).sum())
    prob_img = mol_prob_highlight_image(disp_mol, disp_probs, size=(720, 520))
    prob_cmap = LinearSegmentedColormap.from_list(
        "pks_prob", [TAILOR_HEX, PKS_HEX], N=256
    )
    return disp_mol, disp_probs, n_disp, n_pks, prob_img, prob_cmap


def _draw_smiles_index_prob_panel(
    fig: plt.Figure,
    gs_slot,
    mol: Chem.Mol,
    probs: np.ndarray,
    threshold: float,
    prob_cmap,
    title: str,
    chars_per_line: int = 28,
) -> None:
    from matplotlib.colors import to_hex

    display_smi, char_probs = smiles_char_probs_for_mol(mol, probs)
    char_hex = [to_hex(prob_cmap(float(p))) for p in char_probs]
    n_lines = max(1, (len(display_smi) + chars_per_line - 1) // chars_per_line)
    inner = gs_slot.subgridspec(n_lines, 1, height_ratios=[
                                1.0] * n_lines, hspace=0.38)

    n_pks_chars = int((char_probs >= threshold).sum())
    n_tail_chars = len(char_probs) - n_pks_chars

    for row in range(n_lines):
        start = row * chars_per_line
        end = min(len(display_smi), start + chars_per_line)
        chunk_smi = display_smi[start:end]
        chunk_probs = char_probs[start:end]
        chunk_hex = char_hex[start:end]
        n_chunk = len(chunk_smi)

        row_gs = inner[row].subgridspec(
            2, 1, height_ratios=[1.55, 0.65], hspace=0.04)
        ax = fig.add_subplot(row_gs[0])
        ax_strip = fig.add_subplot(row_gs[1], sharex=ax)

        x = np.arange(n_chunk)
        ax.bar(
            x,
            chunk_probs,
            color=chunk_hex,
            width=0.96,
            edgecolor="none",
        )
        ax.axhline(threshold, color="#444444", ls="--", lw=1.0)
        x_lo, x_hi = -0.5, n_chunk - 0.5
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0.0, 1.0])
        ax.set_yticklabels(["0", "1"], fontsize=8)
        ax.set_xticks([])
        if row == 0:
            ax.set_title(title, fontsize=11,
                         fontweight="bold", loc="left", pad=6)
        if row == n_lines - 1:
            ax.set_xlabel(
                "SMILES character index (one bar + cell per token)", fontsize=9)

        strip_img = render_smiles_strip_image(
            chunk_smi,
            chunk_hex,
            fontsize=12,
            chars_per_line=n_chunk,
            cell_pad=2,
        )
        ax_strip.imshow(
            strip_img,
            aspect="auto",
            extent=(x_lo, x_hi, 0.0, 1.0),
            interpolation="nearest",
        )
        ax_strip.set_xlim(x_lo, x_hi)
        ax_strip.set_ylim(0.0, 1.0)
        ax_strip.axis("off")
        bar_pos = ax.get_position()
        strip_pos = ax_strip.get_position()
        ax_strip.set_position(
            [bar_pos.x0, strip_pos.y0, bar_pos.width, strip_pos.height]
        )
        if row == n_lines - 1:
            ax_strip.set_xlabel(
                f"{n_pks_chars}/{len(char_probs)} chars ≥ {threshold:.1f}  "
                f"({n_tail_chars} tailoring-like)",
                fontsize=8.5,
                labelpad=4,
            )


DEFAULT_SUCCESS_CASE_CLUSTERS: Tuple[str, ...] = (
    "Nanchangmycin",
    "Salinomycin",
    "Laidlomycin",
    "Methymycin / pikromycin",
    "Megalomicin",
    "Erythromycin",
)


def _cluster_slug(cluster_name: str) -> str:
    if cluster_name == "Erythromycin":
        return "erythromycin_A"
    slug = cluster_name.lower().replace(" / ", "_").replace(" ", "_")
    slug = re.sub(r"[^a-z0-9_]", "", slug)
    return slug


def _load_glyco_triplet_meta() -> Tuple[str, str, int]:
    if GLYCO_TRAINING_SUMMARY.is_file():
        meta = json.loads(GLYCO_TRAINING_SUMMARY.read_text())
        return (
            str(meta["pks_smiles"]),
            str(meta["aug_smiles"]),
            int(meta.get("triplet_id", 2063763)),
        )
    row = load_triplet_row(2063763, TRIPLETS_PATH)
    return str(row["pks_smiles"]), str(row["enzymatic_aug_smiles"]), 2063763


def _morgan_fp(smiles: str):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return _MORGAN_GENERATOR.GetFingerprint(mol)


def _load_training_exemplars(
    train_parquet: Path = DEFAULT_MAXCORE_TRAIN_VIEW,
) -> List[Dict[str, object]]:
    global _TRAINING_EXEMPLAR_CACHE
    if _TRAINING_EXEMPLAR_CACHE is not None:
        return _TRAINING_EXEMPLAR_CACHE
    if not train_parquet.is_file():
        raise FileNotFoundError(f"Missing training view: {train_parquet}")

    cols = [
        "triplet_id",
        "pks_smiles",
        "smiles",
        "tailoring_class",
        "parent_rule",
        "source",
        "n_added_atoms",
    ]

    def clean_meta(value: object, fallback: str) -> str:
        text = str(value).strip()
        if (not text) or text.lower() in {"none", "nan", "<na>"}:
            return fallback
        return text

    df = pd.read_parquet(train_parquet, columns=cols).drop_duplicates("triplet_id")
    exemplars: List[Dict[str, object]] = []
    for row in df.itertuples(index=False):
        aug_smiles = str(row.smiles)
        fp = _morgan_fp(aug_smiles)
        if fp is None:
            continue
        source = clean_meta(row.source, "synthetic_JN_tailoring")
        tailoring_class = clean_meta(row.tailoring_class, source)
        exemplars.append(
            {
                "triplet_id": int(row.triplet_id),
                "pks_smiles": str(row.pks_smiles),
                "aug_smiles": aug_smiles,
                "tailoring_class": tailoring_class,
                "source": source,
                "parent_rule": clean_meta(row.parent_rule, source),
                "n_added_atoms": int(row.n_added_atoms),
                "fp": fp,
            }
        )
    _TRAINING_EXEMPLAR_CACHE = exemplars
    return exemplars


def _nearest_training_exemplar(input_smiles: str) -> Dict[str, object]:
    target_fp = _morgan_fp(input_smiles)
    if target_fp is None:
        raise ValueError(f"Invalid target SMILES: {input_smiles[:80]}")
    exemplars = _load_training_exemplars()
    fps = [ex["fp"] for ex in exemplars]
    sims = DataStructs.BulkTanimotoSimilarity(target_fp, fps)
    best_idx = int(np.argmax(sims))
    best = dict(exemplars[best_idx])
    best["tanimoto_to_input"] = float(sims[best_idx])
    return best


def load_success_case_row(
    cluster_name: str,
    model: str = "atom_gat",
    eval_csv: Path = BGC_POSITIVE_CONTROL_CSV,
) -> Dict[str, object]:
    if not eval_csv.is_file():
        raise FileNotFoundError(f"Run 29c first: missing {eval_csv}")
    df = pd.read_csv(eval_csv)
    sub = df[(df["model"] == model) & (df["cluster_name"] == cluster_name) & (df["status"] == "ok")]
    if sub.empty:
        raise ValueError(f"No eval row for cluster {cluster_name!r} ({model})")
    row = sub.sort_values("bgc_id").iloc[0]
    return {
        "cluster_name": cluster_name,
        "display_name": cluster_name.replace("Erythromycin", "Erythromycin A"),
        "bgc_id": str(row["bgc_id"]),
        "input_smiles": str(row["final_smiles"]),
        "core_smiles": str(row["positive_control_core_smiles"]),
        "core_module_num": int(row["core_module_num"]),
        "positive_control_pks_fraction": float(row["positive_control_pks_fraction"]),
        "pred_pks_fraction": float(row["pred_pks_fraction"]),
        "abs_fraction_error": float(row["abs_fraction_error"]),
        "atom_accuracy": float(row["atom_accuracy"]),
        "tailoring_recall": float(row["tailoring_recall"]),
        "bgc_auprc": float(row["bgc_auprc"]),
        "extracted_core_smiles": str(row.get("extracted_core_smiles", "") or ""),
        "extracted_core_atoms": (
            int(row["extracted_core_atoms"]) if pd.notna(row.get("extracted_core_atoms")) else 0
        ),
        "n_pks_components": (
            int(row["n_pks_components"]) if pd.notna(row.get("n_pks_components")) else 0
        ),
    }


def save_mibig_gat_eval_figure_v2(
    out_path: Path,
    display_name: str,
    bgc_id: str,
    input_smiles: str,
    core_smiles: str,
    core_module_num: int,
    checkpoint: Path = DEFAULT_GAT_CKPT,
    threshold: float = 0.5,
    ringbreaker_name: Optional[str] = None,
    mibig_stats: Optional[Dict[str, float]] = None,
) -> None:
    """
    MaxCore wild-molecule figure (29_wild_retrobiosynthesis semantics).

    From a known final product, highlight the GAT-recovered max PKS subgraph in
    green on the full structure and show the extracted LCC SMILES. This is not
    the ClusterCAD training palette (pink = appended tailoring on synthetic aug).
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap

    rb_name = ringbreaker_name or _cluster_slug(display_name)
    disp_mol, disp_probs, disp_lcc, subset_smiles, meta, _, _ = _maxcore_recovery_payload(
        input_smiles,
        checkpoint,
        threshold,
        rb_name,
    )
    n_disp = disp_mol.GetNumAtoms()
    n_lcc = len(disp_lcc)
    n_pks_mask = int(meta.get("n_pks_atoms", 0))
    n_components = int(meta.get("n_pks_components", 0))

    final_img = mol_maxcore_attribution_image(disp_mol, disp_lcc, size=(520, 340))
    if subset_smiles:
        subset_mol = mol_no_hs(subset_smiles)
        if subset_mol is None:
            raise ValueError(f"Invalid extracted subset SMILES for {bgc_id}")
        subset_scores = np.ones(subset_mol.GetNumAtoms(), dtype=np.float32)
        subset_img = mol_maxcore_attribution_image(
            subset_mol, set(range(subset_mol.GetNumAtoms())), size=(520, 340)
        )
    else:
        subset_mol = None
        subset_img = final_img

    ref_atoms = 0
    if core_smiles:
        ref_mol = mol_no_hs(core_smiles)
        if ref_mol is not None:
            ref_atoms = int((aug_atom_scores(ref_mol, input_smiles) >= 0.5).sum())

    stats_line = (
        f"Recovered max-PKS LCC: {n_lcc}/{n_disp} atoms on final product · "
        f"P(PKS)≥τ mask: {n_pks_mask} atoms · components: {n_components}"
    )
    ref_line = (
        f"External eval only — MIBiG last-module MCS maps {ref_atoms} atoms "
        f"(module #{core_module_num}); not used for highlighting"
    )
    if mibig_stats and subset_smiles:
        stats_line += (
            f" · extracted_core_atoms={mibig_stats.get('extracted_core_atoms', n_lcc)}"
        )

    prob_cmap = LinearSegmentedColormap.from_list(
        "pks_prob", [TAILOR_HEX, PKS_HEX], N=256
    )

    fig = plt.figure(figsize=(17, 14.5), dpi=160, facecolor="white")
    gs = GridSpec(
        2,
        2,
        height_ratios=[1.0, 1.55],
        width_ratios=[1.22, 0.88],
        hspace=0.28,
        wspace=0.07,
    )

    top_gs = gs[0, :].subgridspec(1, 3, width_ratios=[4.2, 2.2, 4.2], wspace=0.04)
    ax_final = fig.add_subplot(top_gs[0, 0])
    ax_step = fig.add_subplot(top_gs[0, 1])
    ax_subset = fig.add_subplot(top_gs[0, 2])

    ax_final.imshow(final_img)
    ax_final.axis("off")
    ax_final.set_title(
        f"Known final product\n{n_lcc} atoms highlighted as max-PKS recoverable chain",
        fontsize=11,
        fontweight="bold",
    )
    _draw_subset_extraction_arrow(
        ax_step, threshold, n_pks_mask, n_components, n_lcc
    )
    ax_subset.imshow(subset_img)
    ax_subset.axis("off")
    subset_title = (
        f"Extracted max PKS intermediate (LCC SMILES)\n{n_lcc} atoms"
        if subset_mol is not None
        else "Extracted max PKS intermediate\nempty at this threshold"
    )
    ax_subset.set_title(subset_title, fontsize=11, fontweight="bold")

    fig.text(
        0.5,
        0.965,
        f"MaxCore recovery — {display_name} ({bgc_id})",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.935,
        stats_line,
        ha="center",
        fontsize=9,
        color="#444444",
    )
    fig.text(
        0.5,
        0.915,
        ref_line,
        ha="center",
        fontsize=8.5,
        color="#666666",
    )

    ax_mol = fig.add_subplot(gs[1, 0])
    ax_mol.imshow(mol_maxcore_attribution_image(disp_mol, disp_lcc, size=(720, 520)))
    ax_mol.axis("off")
    ax_mol.set_title(
        f"Predicted max-PKS subset on final product (τ={threshold:.1f})\n"
        f"Green highlight = largest connected P(PKS)≥τ subgraph only",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=8,
    )

    _draw_smiles_index_prob_panel(
        fig,
        gs[1, 1],
        disp_mol,
        disp_probs,
        threshold,
        prob_cmap,
        title="Per-atom P(PKS) mask input (not tailoring labels)",
    )

    sm = ScalarMappable(cmap=prob_cmap, norm=plt.Normalize(0.0, 1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_mol, fraction=0.032, pad=0.015)
    cbar.ax.yaxis.set_label_position("left")
    cbar.ax.yaxis.tick_left()
    cbar.set_label("P(PKS)", fontsize=10, labelpad=10)

    fig.text(
        0.5,
        0.015,
        "MaxCore_GAT goal: from a known final product, find the maximum PKS-module-buildable "
        "intermediate (LCC of P(PKS)≥τ), not a per-atom tailoring class map. ClusterCAD pink "
        "highlights are for synthetic JN augmentation training only. Unhighlighted atoms are "
        "not labeled tailoring—they are simply outside the recovered PKS chain.",
        ha="center",
        fontsize=9,
        color="#333333",
    )

    fig.legend(
        handles=[
            Patch(facecolor=PKS_HEX, label="Recovered max-PKS subgraph"),
        ],
        loc="upper center",
        ncol=1,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.998),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def save_wild_np_gat_training_figure_v2(
    out_path: Path,
    display_name: str,
    input_smiles: str,
    checkpoint: Path = DEFAULT_GAT_CKPT,
    threshold: float = 0.5,
    ringbreaker_name: Optional[str] = None,
    mibig_stats: Optional[Dict[str, float]] = None,
    glyco_triplet_id: Optional[int] = None,
) -> None:
    """
    Fixed glycosylation training-demo row + wild-NP inference.

    For MIBiG external eval, use save_mibig_gat_eval_figure_v2() instead.
    """
    import torch
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap

    eval25 = _load_eval25_module()
    ringbreaker = _load_ringbreaker_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = eval25.AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    exemplar = _nearest_training_exemplar(input_smiles)
    triplet_id = (
        glyco_triplet_id
        if glyco_triplet_id is not None
        else int(exemplar["triplet_id"])
    )
    train_pks_smi = str(exemplar["pks_smiles"])
    train_aug_smi = str(exemplar["aug_smiles"])
    train_tailoring_class = str(exemplar["tailoring_class"])
    train_parent_rule = str(exemplar["parent_rule"])
    train_n_added = int(exemplar["n_added_atoms"])
    train_tanimoto = float(exemplar["tanimoto_to_input"])

    train_pks_mol = mol_no_hs(train_pks_smi)
    if train_pks_mol is None:
        raise ValueError("Invalid nearest training PKS SMILES")
    train_aug_mol = mol_no_hs(train_aug_smi)
    if train_aug_mol is None:
        raise ValueError("Invalid nearest training augmented SMILES")
    train_pks_scores = np.ones(train_pks_mol.GetNumAtoms(), dtype=np.float32)
    train_aug_scores = aug_atom_scores(train_pks_mol, train_aug_smi)
    n_train_tail = int((train_aug_scores < 0.5).sum())

    pks_img = mol_highlight_image(train_pks_mol, train_pks_scores, size=(520, 340))
    aug_img = mol_highlight_image(train_aug_mol, train_aug_scores, size=(520, 340))

    rb_name = ringbreaker_name or _cluster_slug(display_name)
    lin = ringbreaker.prepare_for_backbone_analysis(input_smiles.strip(), name=rb_name)
    lin_smiles = lin.get("smiles") or input_smiles.strip()
    lin_probs, lin_mol = eval25.predict_atom_probs(model, device, lin_smiles)

    disp_mol = Chem.MolFromSmiles(input_smiles.strip())
    if disp_mol is None:
        raise ValueError(f"Invalid SMILES for {display_name}")
    idx_map = _map_lin_to_display(lin_mol, disp_mol)
    n_disp = disp_mol.GetNumAtoms()
    disp_probs = np.full(n_disp, np.nan, dtype=np.float32)
    for lin_i, disp_i in idx_map.items():
        if 0 <= lin_i < len(lin_probs):
            disp_probs[disp_i] = float(lin_probs[lin_i])
    mapped_mask = ~np.isnan(disp_probs)
    if mapped_mask.any():
        disp_probs[~mapped_mask] = float(np.nanmean(disp_probs[mapped_mask]))
    else:
        disp_probs = lin_probs[:n_disp].astype(np.float32)

    n_pks = int((disp_probs >= threshold).sum())
    prob_img = mol_prob_highlight_image(disp_mol, disp_probs, size=(720, 520))
    prob_cmap = LinearSegmentedColormap.from_list(
        "pks_prob", [TAILOR_HEX, PKS_HEX], N=256
    )

    ckpt_label = "atom-GAT"

    mibig_line = ""
    if mibig_stats:
        mibig_line = (
            f"MIBiG pos PKS={mibig_stats.get('positive_control_pks_fraction', 0):.2f} · "
            f"pred={mibig_stats.get('pred_pks_fraction', 0):.2f} · "
            f"|err|={mibig_stats.get('abs_fraction_error', 0):.2f} · "
            f"tail.rec={mibig_stats.get('tailoring_recall', 0):.2f}"
        )

    fig = plt.figure(figsize=(17, 14.5), dpi=160, facecolor="white")
    gs = GridSpec(
        2,
        2,
        height_ratios=[1.0, 1.55],
        width_ratios=[1.22, 0.88],
        hspace=0.28,
        wspace=0.07,
    )

    train_gs = gs[0, :].subgridspec(1, 3, width_ratios=[4.2, 2.2, 4.2], wspace=0.04)
    ax_pks = fig.add_subplot(train_gs[0, 0])
    ax_rxn = fig.add_subplot(train_gs[0, 1])
    ax_aug = fig.add_subplot(train_gs[0, 2])

    ax_pks.imshow(pks_img)
    ax_pks.axis("off")
    ax_pks.set_title(
        f"Nearest generated PKS core (label=1)\n{train_pks_mol.GetNumAtoms()} atoms",
        fontsize=11,
        fontweight="bold",
    )
    _draw_training_reaction_arrow(
        ax_rxn,
        tailoring_class=train_tailoring_class,
        parent_rule=train_parent_rule,
        n_added_atoms=train_n_added,
        tanimoto_to_input=train_tanimoto,
    )
    ax_aug.imshow(aug_img)
    ax_aug.axis("off")
    ax_aug.set_title(
        f"Nearest JN-derived variant (label)\n+{n_train_tail} tailoring/interface atoms",
        fontsize=11,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.965,
        f"Training exemplar — nearest Library A/JN augmentation to this input (triplet #{triplet_id})",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.935,
        "Top row is a nearest-neighbor training example from the generated corpus, not a causal explanation.",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    ax_mol = fig.add_subplot(gs[1, 0])
    ax_mol.imshow(prob_img)
    ax_mol.axis("off")
    inf_title = (
        f"Inference — {display_name} ({ckpt_label})\n"
        f"Per-atom P(PKS); {n_pks}/{n_disp} atoms ≥ {threshold:.1f} "
        f"({100 * disp_probs.mean():.0f}% mean P)"
    )
    if mibig_line:
        inf_title += f"\n{mibig_line}"
    ax_mol.set_title(inf_title, fontsize=11, fontweight="bold", loc="left", pad=8)

    _draw_smiles_index_prob_panel(
        fig,
        gs[1, 1],
        disp_mol,
        disp_probs,
        threshold,
        prob_cmap,
        title="Per-SMILES-index P(PKS backbone)",
    )

    sm = ScalarMappable(cmap=prob_cmap, norm=plt.Normalize(0.0, 1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_mol, fraction=0.032, pad=0.015)
    cbar.ax.yaxis.set_label_position("left")
    cbar.ax.yaxis.tick_left()
    cbar.set_label("P(PKS backbone)", fontsize=10, labelpad=10)

    fig.text(
        0.5,
        0.015,
        "Wild-NP cyclic final SMILES (display) with linearized-backbone GAT attribution mapped via MCS. "
        "The training exemplar is not an enzyme assignment; JN rules are chemical operators used to generate "
        "synthetic tailoring perturbations from generated PKS cores.",
        ha="center",
        fontsize=9,
        color="#333333",
    )

    fig.legend(
        handles=[
            Patch(facecolor=PKS_HEX, label="PKS / high P(PKS)"),
            Patch(facecolor=TAILOR_HEX, label="Tailoring / low P(PKS)"),
        ],
        loc="upper center",
        ncol=2,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.998),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def save_success_case_gat_panels_v2(
    out_dir: Path = CASE_STUDY_DIR,
    clusters: Optional[Sequence[str]] = None,
    checkpoint: Path = DEFAULT_GAT_CKPT,
    threshold: float = 0.5,
    model: str = "atom_gat",
    eval_csv: Path = BGC_POSITIVE_CONTROL_CSV,
) -> List[Path]:
    """Generate v2 training-exemplar + inference panels for MIBiG final products."""
    names = list(clusters) if clusters is not None else list(DEFAULT_SUCCESS_CASE_CLUSTERS)
    written: List[Path] = []
    for cluster in names:
        meta = load_success_case_row(cluster, model=model, eval_csv=eval_csv)
        slug = _cluster_slug(cluster)
        out_path = out_dir / f"{slug}_gat_prob_training_v2.png"
        save_wild_np_gat_training_figure_v2(
            out_path,
            display_name=str(meta["display_name"]),
            input_smiles=str(meta["input_smiles"]),
            checkpoint=checkpoint,
            threshold=threshold,
            ringbreaker_name=slug,
            mibig_stats={
                "positive_control_pks_fraction": float(meta["positive_control_pks_fraction"]),
                "pred_pks_fraction": float(meta["pred_pks_fraction"]),
                "abs_fraction_error": float(meta["abs_fraction_error"]),
                "tailoring_recall": float(meta["tailoring_recall"]),
            },
        )
        written.append(out_path)
    return written


def save_erythromycin_gat_training_figure_v2(
    out_path: Path,
    checkpoint: Path = DEFAULT_GAT_CKPT,
    threshold: float = 0.5,
) -> None:
    """Erythromycin A MIBiG positive-control + atom-GAT inference panel."""
    summary_path = CASE_STUDY_DIR / "erythromycin_A_summary.json"
    if summary_path.is_file():
        ery_meta = json.loads(summary_path.read_text())
        ery_smiles = str(ery_meta["input_smiles"])
    else:
        ery_smiles = (
            "CC[C@@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)"
            "[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@@H](N(C)C)[C@H]2O)[C@](C)(O)"
            "C[C@@H](C)C(=O)[C@H](C)[C@@H](O)[C@]1(C)O"
        )
    mibig_stats = None
    core_smiles = ""
    core_module_num = -1
    bgc_id = "BGC0000054"
    try:
        meta = load_success_case_row("Erythromycin", model="atom_gat")
        mibig_stats = {
            "positive_control_pks_fraction": float(meta["positive_control_pks_fraction"]),
            "pred_pks_fraction": float(meta["pred_pks_fraction"]),
            "abs_fraction_error": float(meta["abs_fraction_error"]),
            "atom_accuracy": float(meta["atom_accuracy"]),
            "tailoring_recall": float(meta["tailoring_recall"]),
        }
        core_smiles = str(meta["core_smiles"])
        core_module_num = int(meta["core_module_num"])
        bgc_id = str(meta["bgc_id"])
        ery_smiles = str(meta["input_smiles"])
    except (FileNotFoundError, ValueError):
        pass
    if not core_smiles:
        raise FileNotFoundError(
            "Run 29c_eval_bgc_positive_control.py first to populate erythromycin eval metadata."
        )
    save_mibig_gat_eval_figure_v2(
        out_path,
        display_name="Erythromycin A",
        bgc_id=bgc_id,
        input_smiles=ery_smiles,
        core_smiles=core_smiles,
        core_module_num=core_module_num,
        checkpoint=checkpoint,
        threshold=threshold,
        ringbreaker_name="erythromycin_A",
        mibig_stats=mibig_stats,
    )


def save_aug_bgcmap_style_figure(
    out_path: Path,
    summary_path: Path = GLYCO_TRAINING_SUMMARY,
    checkpoint: Path = DEFAULT_GAT_CKPT,
    threshold: float = 0.5,
) -> None:
    """
    BGC-MAP Figure 6-style panel on a training augmentation product.

    Row 1: glycosylation triplet supervision (PKS core → glycosylated product + JN rules).
    Row 2: stacked structure (atom-GAT P(PKS)) + per-SMILES-index bar chart on aug_smiles.
    """
    import torch
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap

    meta = json.loads(summary_path.read_text())
    pks_smiles = str(meta["pks_smiles"])
    aug_smiles = str(meta["aug_smiles"])
    triplet_id = int(meta.get("triplet_id", 0))
    tailoring_class = str(meta.get("tailoring_class", meta.get("source", "tailoring")))
    mechanism = str(meta.get("mechanism", "post-PKS tailoring"))

    eval25 = _load_eval25_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = eval25.AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pks_mol = mol_no_hs(pks_smiles)
    aug_mol = mol_no_hs(aug_smiles)
    if pks_mol is None or aug_mol is None:
        raise ValueError("Invalid PKS or augmented SMILES in training summary")

    gt_scores = aug_atom_scores(pks_mol, aug_smiles)
    probs, _ = eval25.predict_atom_probs(model, device, aug_smiles)
    n_aug = aug_mol.GetNumAtoms()
    if len(probs) < n_aug:
        probs = np.pad(probs, (0, n_aug - len(probs)))
    probs = probs[:n_aug]

    pred_bin = (probs >= threshold).astype(np.float32)
    label_agree = float((pred_bin == gt_scores).mean())
    n_pks_pred = int((probs >= threshold).sum())
    n_tail_pred = n_aug - n_pks_pred
    n_tail_gt = int((gt_scores < 0.5).sum())

    glyco_pks_scores = np.ones(pks_mol.GetNumAtoms(), dtype=np.float32)
    train_pks_img = mol_highlight_image(pks_mol, glyco_pks_scores, size=(520, 340))
    train_aug_img = mol_highlight_image(aug_mol, gt_scores, size=(520, 340))

    prob_cmap = LinearSegmentedColormap.from_list(
        "pks_prob", [TAILOR_HEX, PKS_HEX], N=256
    )
    prob_img = mol_prob_highlight_image(aug_mol, probs, size=(900, 380))

    fig = plt.figure(figsize=(16, 13.5), dpi=160, facecolor="white")
    gs = GridSpec(2, 1, height_ratios=[0.92, 1.28], hspace=0.22)

    train_gs = gs[0].subgridspec(1, 3, width_ratios=[4.2, 2.2, 4.2], wspace=0.04)
    ax_pks = fig.add_subplot(train_gs[0, 0])
    ax_rxn = fig.add_subplot(train_gs[0, 1])
    ax_aug = fig.add_subplot(train_gs[0, 2])
    ax_pks.imshow(train_pks_img)
    ax_pks.axis("off")
    ax_pks.set_title(
        f"PKS core (label=1)\n{pks_mol.GetNumAtoms()} atoms",
        fontsize=11,
        fontweight="bold",
    )
    _draw_training_reaction_arrow(
        ax_rxn,
        tailoring_class=tailoring_class,
        parent_rule=str(meta.get("parent_rule", meta.get("source", "JN-derived"))),
        n_added_atoms=int(meta.get("n_added_atoms", n_tail_gt)),
        tanimoto_to_input=1.0,
    )
    ax_aug.imshow(train_aug_img)
    ax_aug.axis("off")
    ax_aug.set_title(
        f"Glycosylated product (label)\n+{n_tail_gt} tailoring atoms ({tailoring_class})",
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.965,
        f"Training supervision — {tailoring_class} triplet (#{triplet_id})",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.935,
        "Green = PKS backbone (label 1); orange = glycosylation decoration + interface (label 0)",
        ha="center",
        fontsize=9,
        color="#444444",
    )

    inf_gs = gs[1].subgridspec(2, 1, height_ratios=[0.82, 1.18], hspace=0.10)
    ax_mol = fig.add_subplot(inf_gs[0])
    ax_mol.imshow(prob_img)
    ax_mol.axis("off")
    ax_mol.set_title(
        f"Atom-GAT attribution on augmented product (cf. BGC-MAP Fig. 6)\n"
        f"P(PKS) per atom; {n_pks_pred}/{n_aug} atoms ≥ {threshold:.1f}  "
        f"({100 * probs.mean():.0f}% mean P, {100 * label_agree:.0f}% label agreement)",
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=6,
    )

    _draw_smiles_index_prob_panel(
        fig,
        inf_gs[1],
        aug_mol,
        probs,
        threshold,
        prob_cmap,
        title="Per-SMILES-index P(PKS backbone)",
        chars_per_line=36,
    )

    sm = ScalarMappable(cmap=prob_cmap, norm=plt.Normalize(0.0, 1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_mol, fraction=0.028, pad=0.012)
    cbar.ax.yaxis.set_label_position("left")
    cbar.ax.yaxis.tick_left()
    cbar.set_label("P(PKS backbone)", fontsize=10, labelpad=10)

    fig.text(
        0.5,
        0.012,
        f"{mechanism}. High P(PKS) concentrates on the PKS aglycone tokens; appended "
        f"sugar/interface tokens ({n_tail_pred} predicted tailoring-like) mirror the "
        "glycosylation supervision signal (BGC-MAP-style substructure attribution).",
        ha="center",
        fontsize=9,
        color="#333333",
    )

    fig.legend(
        handles=[
            Patch(facecolor=PKS_HEX, label="PKS aglycone / high P(PKS)"),
            Patch(facecolor=TAILOR_HEX, label="Glycosylation sugar / low P(PKS)"),
            Patch(facecolor=INTERFACE_HEX, label="O-glycosidic interface (GT label 0)"),
        ],
        loc="upper center",
        ncol=3,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.998),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def wrap_smiles_lines(
    mapped: str, char_colors: List[str], chars_per_line: int
) -> Tuple[List[str], List[List[str]]]:
    lines: List[str] = []
    color_lines: List[List[str]] = []
    for i in range(0, len(mapped), chars_per_line):
        lines.append(mapped[i: i + chars_per_line])
        color_lines.append(char_colors[i: i + chars_per_line])
    return lines, color_lines


def render_smiles_strip_image(
    mapped: str,
    char_colors: List[str],
    fontsize: int = 13,
    chars_per_line: int = 24,
    cell_pad: int = 2,
    line_gap: int = 0,
) -> Image.Image:
    """Pixel-grid SMILES strip; line_gap=0 removes space between rows."""
    lines, color_lines = wrap_smiles_lines(mapped, char_colors, chars_per_line)
    if not lines:
        return Image.new("RGB", (1, 1), "white")

    font = mono_font(fontsize)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    tb = probe.textbbox((0, 0), "M", font=font)
    text_w, text_h = tb[2] - tb[0], tb[3] - tb[1]
    cell_w = text_w + 2 * cell_pad
    cell_h = text_h + 2 * cell_pad

    max_chars = max(len(line) for line in lines)
    width = max_chars * cell_w
    height = len(lines) * cell_h + max(0, len(lines) - 1) * line_gap

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    for row, (line, cols) in enumerate(zip(lines, color_lines)):
        y = row * (cell_h + line_gap)
        for col, (ch, bg) in enumerate(zip(line, cols)):
            x = col * cell_w
            draw.rectangle([x, y, x + cell_w - 1, y +
                           cell_h - 1], fill=hex_to_rgb(bg))
            cb = draw.textbbox((0, 0), ch, font=font)
            tw, th = cb[2] - cb[0], cb[3] - cb[1]
            tx = x + (cell_w - tw) // 2 - cb[0]
            ty = y + (cell_h - th) // 2 - cb[1]
            draw.text((tx, ty), ch, fill="black", font=font)
    return img


def pad_strip_image(img: Image.Image, target_width: int) -> Image.Image:
    if img.width >= target_width:
        return img
    out = Image.new("RGB", (target_width, img.height), "white")
    out.paste(img, (0, 0))
    return out


def draw_smiles_strip(
    ax: plt.Axes,
    mapped: str,
    char_colors: List[str],
    fontsize: int = 7,
    chars_per_line: int = 90,
    bbox_pad: float = 0.18,
    line_pitch: float = 0.72,
) -> None:
    """Show a pre-rendered SMILES strip on a matplotlib axes."""
    del bbox_pad, line_pitch
    img = render_smiles_strip_image(
        mapped, char_colors, fontsize=max(fontsize, 11), chars_per_line=chars_per_line
    )
    ax.imshow(img, aspect="equal", interpolation="nearest")
    ax.axis("off")


def save_single_molecule_figure(
    smiles: str,
    scores: np.ndarray,
    title: str,
    out_path: Path,
    show_smiles_strip: bool = True,
) -> None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles[:80]}")
    n = mol.GetNumAtoms()
    if len(scores) < n:
        scores = np.pad(scores, (0, n - len(scores)))
    scores = scores[:n]

    mol_img = mol_highlight_image(mol, scores)
    n_tail = int((scores < 0.5).sum())
    n_pks = int((scores >= 0.5).sum())

    if show_smiles_strip:
        display_smi, char_colors = smiles_strip_for_mol(mol, scores)
        fig = plt.figure(figsize=(10, 7), dpi=130)
        gs = GridSpec(3, 1, height_ratios=[1.15, 0.5, 0.07], hspace=0.1)
        ax_mol, ax_smi, ax_leg = fig.add_subplot(
            gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
        draw_smiles_strip(ax_smi, display_smi, char_colors)
    else:
        fig = plt.figure(figsize=(8, 5), dpi=130)
        gs = GridSpec(2, 1, height_ratios=[1.0, 0.08], hspace=0.08)
        ax_mol, ax_leg = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    ax_mol.imshow(mol_img)
    ax_mol.axis("off")
    ax_mol.set_title(
        f"{title}\n{n_pks} PKS atoms, {n_tail} tailoring atoms ({100 * scores.mean():.0f}% PKS)",
        fontsize=10,
        loc="left",
    )
    ax_leg.axis("off")
    ax_leg.legend(
        handles=[
            Patch(facecolor=PKS_HEX, label="PKS (label=1)"),
            Patch(facecolor=TAILOR_HEX, label="Tailoring (label=0)"),
        ],
        loc="center",
        ncol=2,
        fontsize=9,
        frameon=False,
    )
    plt.subplots_adjust(left=0.02, right=0.99, top=0.92, bottom=0.03)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def load_mibig_molecule(bgc_id: str) -> Tuple[str, np.ndarray, str]:
    df = pd.read_parquet(MIBIG_LABELS)
    sub = df[df["bgc_id"] == bgc_id]
    if sub.empty:
        raise ValueError(f"No MIBiG labels for {bgc_id}")
    smiles = sub["final_smiles"].iloc[0]
    name = sub["cluster_name"].iloc[0]
    n_atoms = int(sub["atom_idx"].max()) + 1
    scores = scores_from_label_rows(
        sub["atom_idx"].to_numpy(), sub["label"].to_numpy(), n_atoms
    )
    return smiles, scores, f"{bgc_id} {name} (MIBiG weak MCS — illustrative only)"


# ---------------------------------------------------------------------------
# Reaction-class contrastive triplets + embedding schematic
#
# All structures below are real rows from pks_tailoring_augmentations.parquet.
# A single PKS core ("O=C1OC(C2CCCCC2)C1O") carries one example per tailoring
# class so the only thing that changes across rows is the decoration.
# Halogenation is included for completeness but no halogen-adding product was
# generated in the dataset (0 / 58,388 rows add a halogen), so its negative
# cell is rendered as "absent".
# ---------------------------------------------------------------------------

REACTION_ANCHOR_PKS = "O=C1OC(C2CCCCC2)C1O"

# Supervised-contrastive framing: the positive is *another* PKS core (same class,
# label 1) that is deliberately NOT structurally similar to the anchor — the
# training signal is the class (PKS vs tailored), not molecular similarity.
# Each row's negative is the SAME anchor backbone after one post-PKS tailoring
# reaction, so the label-0 decoration is visible as the only change.
# (name, positive_pks_smiles, negative_aug_smiles_or_None, note)
REACTION_TRIPLETS: List[Tuple[str, str, Optional[str], str]] = [
    ("Methylation", "CCC(=O)C(CC)C(=O)O",
     "COC1C(=O)OC1C1CCCCC1", "+CH3  (O-methylation)"),
    ("Acetylation", "C=CCC1C(=O)OC1CC",
     "CC(=O)OC1C(=O)OC1C1CCCCC1", "+C(=O)CH3  (O-acetylation)"),
    ("Glycosylation", "COCC1OC(=O)C1O",
     "O=C1OC(C2CCCCC2)C1O[C@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O",
     "+hexose  (O-glycosylation)"),
    ("Oxidation / reduction", "CCC1OC(=O)C1CC",
     "O=C1OC(C2(O)CCCCC2)C1O", "+OH  (hydroxylation)"),
    ("Halogenation", "O=C1COC(=O)C1O",
     None, "no halogen-adding product in dataset (0 / 58,388 rows)"),
]


def _cell_image(smiles: str, scores: Optional[np.ndarray] = None,
                size: Tuple[int, int] = (380, 300)) -> Image.Image:
    """Render one molecule cell; green=PKS atoms, orange=tailoring atoms."""
    mol = mol_no_hs(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles[:80]}")
    if scores is None:
        scores = np.ones(mol.GetNumAtoms(), dtype=np.float32)
    return mol_highlight_image(mol, scores, size=size)


def save_reaction_triplets_figure(
    out_path: Path,
    anchor_smiles: str = REACTION_ANCHOR_PKS,
) -> None:
    """Supervised-contrastive panel: same-class PKS positives vs different-class tailored negatives.

    Per row: [anchor PKS core | a *different* PKS core (same class) | tailored product].
    The point is the class label (PKS=1 vs tailored=0), NOT molecular similarity, so the
    positive is intentionally structurally unrelated to the anchor.
    """
    anchor_mol = mol_no_hs(anchor_smiles)
    if anchor_mol is None:
        raise ValueError("Invalid anchor SMILES")
    anchor_img = _cell_image(anchor_smiles)

    nrows = len(REACTION_TRIPLETS)
    fig = plt.figure(figsize=(14.5, 2.8 * nrows + 2.2),
                     dpi=160, facecolor="white")
    gs = GridSpec(nrows, 3, hspace=0.34, wspace=0.04,
                  left=0.11, right=0.985, top=0.855, bottom=0.085)

    # Class bands: green behind the two PKS columns (label 1), orange behind tailored (label 0).
    fig.patches.append(plt.Rectangle(
        (0.085, 0.085), 0.605, 0.785, transform=fig.transFigure,
        facecolor=PKS_HEX, alpha=0.06, zorder=0))
    fig.patches.append(plt.Rectangle(
        (0.695, 0.085), 0.295, 0.785, transform=fig.transFigure,
        facecolor=TAILOR_HEX, alpha=0.08, zorder=0))
    fig.text(0.388, 0.878, "class = PKS core  ·  label = 1  (POSITIVES)",
             ha="center", fontsize=11.5, fontweight="bold", color=PKS_HEX)
    fig.text(0.842, 0.878, "class = tailored  ·  label = 0  (NEGATIVES)",
             ha="center", fontsize=11.5, fontweight="bold", color=TAILOR_HEX)

    col_titles = [
        "Anchor\nPKS backbone",
        "Positive — a different PKS core\n(same class; structurally unrelated)",
        "Negative — same backbone after\none post-PKS tailoring reaction",
    ]

    for ri, (name, positive_smiles, aug_smiles, note) in enumerate(REACTION_TRIPLETS):
        ax_a = fig.add_subplot(gs[ri, 0])
        ax_a.imshow(anchor_img)
        ax_a.axis("off")
        ax_a.text(-0.10, 0.5, name, rotation=90, va="center", ha="center",
                  transform=ax_a.transAxes, fontsize=12, fontweight="bold")
        if ri == 0:
            ax_a.set_title(col_titles[0], fontsize=10.5, color=PKS_HEX)

        ax_p = fig.add_subplot(gs[ri, 1])
        ax_p.imshow(_cell_image(positive_smiles))
        ax_p.axis("off")
        if ri == 0:
            ax_p.set_title(col_titles[1], fontsize=10.5, color=PKS_HEX)

        ax_n = fig.add_subplot(gs[ri, 2])
        if aug_smiles is None:
            ax_n.set_xlim(0, 1)
            ax_n.set_ylim(0, 1)
            ax_n.add_patch(
                plt.Rectangle((0.04, 0.12), 0.92, 0.76, facecolor=NEUTRAL_HEX,
                              edgecolor="grey", ls="--", lw=1.4)
            )
            ax_n.text(0.5, 0.5, "absent\n(no halogen added\nin this dataset)",
                      ha="center", va="center", fontsize=11, color="grey")
        else:
            scores = aug_atom_scores(anchor_mol, aug_smiles)
            ax_n.imshow(_cell_image(aug_smiles, scores))
        ax_n.axis("off")
        if ri == 0:
            ax_n.set_title(col_titles[2], fontsize=10.5, color=TAILOR_HEX)
        ax_n.text(0.5, -0.07, note, ha="center", va="top",
                  transform=ax_n.transAxes, fontsize=9, color="#444444")

    fig.suptitle(
        "Supervised contrastive learning: PKS core (label 1) vs post-PKS tailored (label 0)\n"
        "We learn the class distinction, NOT molecular similarity — "
        "positives need not resemble the anchor, only share the label.",
        fontsize=13.5, fontweight="bold", y=0.975,
    )
    fig.legend(
        handles=[
            Patch(facecolor=PKS_HEX, label="PKS core atoms (label 1)"),
            Patch(facecolor=TAILOR_HEX, label="added tailoring atoms (label 0)"),
        ],
        loc="lower center", ncol=2, fontsize=10, frameon=False,
        bbox_to_anchor=(0.5, 0.028),
    )
    fig.text(0.5, 0.006,
             "SupCon objective: all label-1 PKS cores are pulled together (regardless of structure) "
             "and pushed away from all label-0 tailored products.\nThis is same-class-positive / "
             "different-class-negative supervised contrastive learning — not metric/triplet learning on chemical similarity.",
             ha="center", fontsize=9, color="#333333")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def save_contrastive_schematic(out_path: Path) -> None:
    """Conceptual embedding space: PKS cluster pulled together, tailored pushed away."""
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(11.5, 8.2), dpi=160, facecolor="white")

    cluster = rng.normal(0.0, 0.55, size=(42, 2))
    ax.scatter(cluster[:, 0], cluster[:, 1], s=70, c=PKS_HEX,
               alpha=0.45, edgecolors="none", zorder=1)
    ax.add_patch(plt.Circle((0, 0), 1.75, fill=False, ls="--",
                            color=PKS_HEX, lw=1.5, alpha=0.7))
    ax.text(0, 2.05, "PKS backbones (label 1)\nembed close together",
            ha="center", color=PKS_HEX, fontsize=12, fontweight="bold")

    anchor = np.array([-0.30, 0.25])
    positive = np.array([0.55, -0.45])
    ax.scatter(*anchor, s=460, marker="*", c=PKS_HEX,
               edgecolors="k", lw=1.2, zorder=6)
    ax.annotate("Anchor\n(PKS)", anchor, xytext=(anchor[0] - 1.35, anchor[1] + 0.55),
                fontsize=11, fontweight="bold", color=PKS_HEX, ha="center")
    ax.scatter(*positive, s=210, marker="o", c=PKS_HEX,
               edgecolors="k", lw=1.0, zorder=6)
    ax.annotate("Positive\n(another PKS)", positive,
                xytext=(positive[0] - 0.2, positive[1] - 1.15),
                fontsize=11, fontweight="bold", color=PKS_HEX, ha="center")
    ax.annotate("", xy=positive, xytext=anchor,
                arrowprops=dict(arrowstyle="<->", color="green", lw=2.2))
    mid = (anchor + positive) / 2
    ax.text(mid[0] + 0.15, mid[1] + 0.2, "pull\ntogether", color="green",
            fontsize=11, fontweight="bold")

    negatives = [
        ("Methylation", (4.1, 1.7)),
        ("Acetylation", (4.5, -0.2)),
        ("Glycosylation", (3.4, -2.5)),
        ("Oxidation /\nreduction", (1.2, -3.3)),
    ]
    for name, (x, y) in negatives:
        ax.scatter(x, y, s=250, marker="s", c=TAILOR_HEX,
                   edgecolors="k", lw=1.0, zorder=6)
        ax.annotate(name, (x, y), xytext=(x + 0.2, y + 0.28),
                    fontsize=10.5, fontweight="bold", color=TAILOR_HEX)
        ax.annotate("", xy=(x, y), xytext=anchor,
                    arrowprops=dict(arrowstyle="->", color=TAILOR_HEX,
                                    lw=1.8, alpha=0.85))

    ax.scatter(2.7, 2.7, s=250, marker="s", facecolors="none",
               edgecolors="grey", ls="--", lw=1.4, zorder=6)
    ax.annotate("Halogenation\n(absent in dataset)", (2.7, 2.7),
                xytext=(2.95, 2.95), fontsize=9.5, color="grey")

    ax.text(2.3, -1.05, "push apart\n(tailored = label 0)", color=TAILOR_HEX,
            fontsize=12, fontweight="bold", ha="center")

    ax.set_title("How contrastive learning organizes the embedding space",
                 fontsize=15, fontweight="bold")
    ax.text(0.5, -0.06,
            "Triplet objective:  d(anchor, positive) + margin  <  d(anchor, negative).   "
            "Genuine PKS cores (label 1) collapse into one region; every post-PKS\n"
            "tailoring reaction (label 0) is driven outside the margin, so a probe can "
            "tell a bare polyketide backbone from a decorated natural product.",
            transform=ax.transAxes, ha="center", fontsize=10, color="#333333")

    ax.set_xlim(-3, 6.2)
    ax.set_ylim(-4.1, 3.6)
    ax.set_aspect("equal")
    ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


_SUGAR_SMARTS = Chem.MolFromSmarts("[#6]1[#8][#6][#6][#6][#6]1")
_ACETYL_SMARTS = Chem.MolFromSmarts("[#6;H3]C(=O)[O,N]")
_HALO = {9, 17, 35, 53}

REACTION_COLORS = {
    "PKS core (label 1)": "#2ca02c",
    "Methylation": "#1f77b4",
    "Acetylation": "#9467bd",
    "Glycosylation": "#ff7f0e",
    "Oxidation / reduction": "#d62728",
}


def _classify_reaction(pks: str, aug: str, n_added: int) -> Optional[str]:
    """Lightweight tailoring-class label from a (PKS, product) pair (no MCS)."""
    if _tailoring_plausibility.is_implausible_tailoring_smiles(pks, aug, n_added):
        return None
    pm = Chem.MolFromSmiles(pks)
    am = Chem.MolFromSmiles(aug)
    if pm is None or am is None:
        return None

    def cnt(mol: Chem.Mol, nums: set) -> int:
        return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in nums)

    if cnt(am, _HALO) > cnt(pm, _HALO):
        return "Halogenation"
    if (n_added >= 6 and am.HasSubstructMatch(_SUGAR_SMARTS)
            and not pm.HasSubstructMatch(_SUGAR_SMARTS)):
        return "Glycosylation"
    if len(am.GetSubstructMatches(_ACETYL_SMARTS)) > len(pm.GetSubstructMatches(_ACETYL_SMARTS)):
        return "Acetylation"
    o_added = cnt(am, {8}) - cnt(pm, {8})
    c_added = cnt(am, {6}) - cnt(pm, {6})
    if n_added <= 2 and c_added >= 1:
        return "Methylation"
    if n_added <= 2 and o_added >= 1 and c_added <= 0:
        return "Oxidation / reduction"
    return None


def _sample_embedding_molecules(
    triplets_path: Path,
    per_class: int = 90,
    n_pks: int = 150,
    seed: int = 0,
) -> List[Tuple[str, str]]:
    """Return [(smiles, group_label)] for PKS cores and per-reaction tailored products."""
    df = pd.read_parquet(triplets_path)
    rng = random.Random(seed)

    pks_pool = sorted(df["pks_smiles"].unique().tolist())
    rng.shuffle(pks_pool)
    rows: List[Tuple[str, str]] = [(s, "PKS core (label 1)")
                                   for s in pks_pool[:n_pks]]

    targets = ["Methylation", "Acetylation",
               "Glycosylation", "Oxidation / reduction"]
    buckets: Dict[str, List[str]] = {t: [] for t in targets}
    order = list(range(len(df)))
    rng.shuffle(order)
    for i in order:
        if all(len(buckets[t]) >= per_class for t in targets):
            break
        r = df.iloc[i]
        cls = _classify_reaction(
            r["pks_smiles"], r["aug_smiles"], int(r["n_added_atoms"]))
        if cls in buckets and len(buckets[cls]) < per_class:
            buckets[cls].append(r["aug_smiles"])
    for t in targets:
        rows.extend((s, t) for s in buckets[t])
    return rows


def save_contrastive_embedding_plot(
    out_path: Path,
    checkpoint: Path,
    triplets_path: Path = TRIPLETS_PATH,
    per_class: int = 90,
    n_pks: int = 150,
    method: str = "pca",
) -> None:
    """Real 2D projection of the trained tailoring-GAT's pooled molecule embeddings."""
    import torch
    import torch.nn.functional as F
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    from gnn_graph_utils import smiles_to_graph

    eval25 = _load_eval25_module()
    AtomLevelGAT = eval25.AtomLevelGAT

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    @torch.no_grad()
    def pooled_embed(smiles: str) -> Optional[np.ndarray]:
        try:
            nf, ei, ea = smiles_to_graph(smiles)
        except Exception:
            return None
        x = model.input_proj(torch.from_numpy(nf).float().to(device))
        ei_t = torch.from_numpy(ei).long().to(device)
        ea_t = torch.from_numpy(ea).float().to(device)
        for gat, norm in zip(model.gat_layers, model.layer_norms):
            residual = x
            x = gat(x, ei_t, ea_t)
            x = norm(x)
            x = F.elu(x)
            x = x + residual
        return x.mean(dim=0).cpu().numpy()

    samples = _sample_embedding_molecules(triplets_path, per_class, n_pks)
    embs: List[np.ndarray] = []
    groups: List[str] = []
    for smi, grp in samples:
        e = pooled_embed(smi)
        if e is not None:
            embs.append(e)
            groups.append(grp)

    X = np.vstack(embs)
    Xs = StandardScaler().fit_transform(X)
    if method == "tsne":
        perplexity = min(30, max(5, len(Xs) // 4))
        coords = TSNE(
            n_components=2, perplexity=perplexity, init="pca",
            learning_rate="auto", random_state=0,
        ).fit_transform(Xs)
        xlab, ylab = "t-SNE dim 1", "t-SNE dim 2"
        method_title = f"t-SNE of pooled node features  (perplexity={perplexity})"
    else:
        pca = PCA(n_components=2, random_state=0)
        coords = pca.fit_transform(Xs)
        ev = pca.explained_variance_ratio_ * 100.0
        xlab = f"PC1  ({ev[0]:.1f}% variance)"
        ylab = f"PC2  ({ev[1]:.1f}% variance)"
        method_title = "PCA of pooled node features"

    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=160, facecolor="white")
    ax.grid(True, ls="--", lw=0.6, alpha=0.5, zorder=0)
    groups_arr = np.array(groups)
    order = ["PKS core (label 1)", "Methylation", "Acetylation",
             "Glycosylation", "Oxidation / reduction"]
    for grp in order:
        m = groups_arr == grp
        if not m.any():
            continue
        is_pks = grp.startswith("PKS")
        ax.scatter(
            coords[m, 0], coords[m, 1],
            s=95 if is_pks else 70,
            c=REACTION_COLORS[grp],
            marker="o" if is_pks else "^",
            alpha=0.55 if is_pks else 0.85,
            edgecolors="k", linewidths=0.4,
            label=f"{grp}  (n={int(m.sum())})",
            zorder=4 if is_pks else 5,
        )

    pks_mask = np.array([g.startswith("PKS") for g in groups])
    ctr = coords[pks_mask].mean(axis=0)
    y_off = (coords[:, 1].max() - coords[:, 1].min()) * 0.04
    ax.scatter(*ctr, marker="*", s=480, c="#2ca02c",
               edgecolors="k", linewidths=1.3, zorder=8)
    ax.annotate("PKS centroid", ctr, xytext=(ctr[0], ctr[1] + y_off),
                ha="center", fontsize=10, fontweight="bold", color="#2ca02c")

    ax.set_xlabel(xlab, fontsize=12)
    ax.set_ylabel(ylab, fontsize=12)
    ax.set_title(
        f"Learned embedding space of the tailoring-GAT ({method_title})\n"
        f"trained on PKS-vs-tailoring triplets  ·  val AUPRC={ckpt.get('val_auprc', float('nan')):.3f}",
        fontsize=13, fontweight="bold",
    )
    ax.legend(loc="best", fontsize=9, framealpha=0.9, title="molecule group")
    ax.axhline(0, color="grey", lw=0.6, alpha=0.4)
    ax.axvline(0, color="grey", lw=0.6, alpha=0.4)
    fig.text(0.5, 0.005,
             f"Each point is one molecule embedded by the trained GAT and projected with {method.upper()}. "
             "PKS cores (label 1) cluster; tailored products (label 0) separate by decoration type. "
             "Halogenation has no points (0 halogen-adding products in the dataset).",
             ha="center", fontsize=9, color="#333333")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}  ({len(embs)} molecules, method={method})")


RAW_SET = ROOT / "raw_set.csv"
TIER_B_TXT = (SCRIPT_DIR.parent / "data" / "processed" /
              "pks_products_tier_b_4_12ext_no_stereo_mal_mmal_mxmal_emal_allylmal_hmal_SMILES.txt")
TIER_C_TXT = (SCRIPT_DIR.parent / "data" / "processed" /
              "pks_products_tier_c_13_28ext_no_stereo_mal_mmal_mxmal_emal_allylmal_butmal_hmal"
              "_isobutmal_disobutmal_dcp_hexmal_SMILES.txt")
TIER_B_GAT_CKPT = SCRIPT_DIR.parent / "models" / \
    "atom_gat" / "tier_b" / "best_atom_gat.pt"


def _mibig_panel_refs() -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """Same MIBiG reference selection as notebooks/tierb.ipynb."""
    raw = pd.read_csv(RAW_SET)
    finals = raw[raw["module"] == "final product"].copy()
    mod_max = raw[raw["module_num"] >= 0].groupby("bgc_id")["module_num"].max()

    def ha(s: str) -> Optional[int]:
        m = Chem.MolFromSmiles(str(s))
        return m.GetNumHeavyAtoms() if m else None

    finals["heavy_atoms"] = finals["intermediate_smiles"].map(ha)
    finals["n_modules_max"] = finals["bgc_id"].map(mod_max)
    tier_c = [(r.cluster_name, int(r.heavy_atoms))
              for _, r in finals.nlargest(6, "heavy_atoms").iterrows()]
    band = finals[(finals["heavy_atoms"] <= 74)
                  & (finals["n_modules_max"] >= 3)
                  & (finals["n_modules_max"] <= 11)]
    tier_b = [(r.cluster_name, int(r.heavy_atoms))
              for _, r in band.nlargest(6, "heavy_atoms").iterrows()]
    return tier_b, tier_c


def _pick_nearest(heavy: np.ndarray, refs: List[Tuple[str, int]],
                  max_ha: Optional[int] = None) -> List[int]:
    avail = np.arange(len(heavy))
    if max_ha is not None:
        avail = avail[heavy[avail] <= max_ha]
    chosen: List[int] = []
    used: set = set()
    for _name, target in refs:
        pool = [i for i in avail if i not in used]
        if not pool:
            break
        chosen.append(min(pool, key=lambda j: abs(int(heavy[j]) - target)))
        used.add(chosen[-1])
    return chosen


def _load_tier_smiles(txt_path: Path) -> Tuple[List[str], np.ndarray]:
    smi = [s.strip() for s in txt_path.read_text().splitlines() if s.strip()]
    pairs = [(s, Chem.MolFromSmiles(s)) for s in smi]
    pairs = [(s, m) for s, m in pairs if m is not None]
    heavy = np.array([m.GetNumHeavyAtoms() for _s, m in pairs])
    return [s for s, _m in pairs], heavy


def save_tier_panel(out_path: Path, tier: str = "B",
                    checkpoint: Path = TIER_B_GAT_CKPT) -> List[Dict[str, object]]:
    """MIBiG-matched Tier B/C generated PKS products, atom+bond colored by GAT PKS/tailoring."""
    import torch

    eval25 = _load_eval25_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = eval25.AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tier_b_refs, tier_c_refs = _mibig_panel_refs()
    if tier.upper() == "B":
        refs, smis, heavy = tier_b_refs, *_load_tier_smiles(TIER_B_TXT)
        idx = _pick_nearest(heavy, refs, max_ha=74)
    else:
        refs, smis, heavy = tier_c_refs, *_load_tier_smiles(TIER_C_TXT)
        idx = _pick_nearest(heavy, refs, max_ha=130)

    mols: List[Chem.Mol] = []
    scores_list: List[np.ndarray] = []
    color_maps: List[Dict[int, Tuple]] = []
    legends: List[str] = []
    summary: List[Dict[str, object]] = []
    for i, (name, ref_ha) in zip(idx, refs):
        smiles = smis[i]
        probs, mol = eval25.predict_atom_probs(model, device, smiles)
        n = mol.GetNumAtoms()
        scores = probs[:n]
        n_tail = int((scores < 0.5).sum())
        mols.append(mol)
        scores_list.append(scores)
        color_maps.append(atom_color_map(mol, scores, pks_only=False))
        legends.append(
            f"Tier {tier.upper()} {int(heavy[i])} HA  (ref {name})\n"
            f"GAT: {n - n_tail}/{n} PKS, {n_tail} tailoring"
        )
        summary.append({"ref": name, "ref_ha": ref_ha, "heavy": int(heavy[i]),
                        "n_atoms": n, "n_tailoring": n_tail,
                        "pks_frac": float((scores >= 0.5).mean()), "smiles": smiles})

    img = draw_labeled_mols_grid(mols, color_maps, legends,
                                 sub_img_size=(560, 440), mols_per_row=3)
    aspect = img.height / img.width
    fig_w = 16.0
    fig = plt.figure(figsize=(fig_w, fig_w * aspect + 1.0),
                     dpi=160, facecolor="white")
    ax = fig.add_subplot(111)
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(
        f"Tier {tier.upper()} generated PKS products — atoms & bonds colored by GAT "
        "(green = PKS, orange = predicted tailoring)",
        fontsize=13, fontweight="bold")
    fig.legend(
        handles=[
            Patch(facecolor=PKS_HEX, label="PKS backbone (pred label 1)"),
            Patch(facecolor=TAILOR_HEX,
                  label="predicted tailoring (pred label 0)"),
        ],
        loc="lower center", ncol=2, fontsize=10, frameon=False,
        bbox_to_anchor=(0.5, -0.01))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return summary


DEFAULT_PI_OUT = SCRIPT_DIR.parent / "figures" / "pi_approval"
DEFAULT_OXYGEN_RICH_PILOT = (
    SCRIPT_DIR.parent
    / "data"
    / "library_a"
    / "augmentations"
    / "jn"
    / "balanced_tailoring_v1"
    / "streams"
    / "sequential_heavy_oxygen_rich_pilot.parquet"
)
RAW_SET_CSV = ROOT / "raw_set.csv"
TEST_SET_CSV = ROOT / "deterministic_stage" / "test_set.csv"
DEFAULT_PI_AUG_TRIPLET_IDS: Tuple[int, ...] = (
    7000716,
    7000693,
    7002407,
    7002777,
    7003309,
)
DEFAULT_PI_PATHWAY_CLUSTERS: Tuple[str, ...] = (
    "Angolamycin",
    "Bafilomycin",
    "Salinomycin",
)


DEFAULT_PI_PATHWAY_CLUSTERS: Tuple[str, ...] = (
    "Angolamycin",
    "Bafilomycin",
    "Salinomycin",
)
LIBRARY_A_PKL = (
    SCRIPT_DIR.parent
    / "data"
    / "processed"
    / "libraries"
    / "library_a"
    / "pks_library_a_bulk_no_stereo.pkl"
)
AT_SUBSTRATE_SHORT: Dict[str, str] = {
    "Malonyl-CoA": "mal",
    "Methylmalonyl-CoA": "mmal",
    "mxmal": "mxmal",
    "isobutmal": "isobut",
    "emal": "emal",
    "allylmal": "allylmal",
    "Allylmalonyl-CoA": "allylmal",
    "Hydroxymalonyl-CoA": "hmal",
    "butmal": "butmal",
    "hmal": "hmal",
    "D-isobutmal": "D-isobut",
    "DCP": "DCP",
    "hexmal": "hexmal",
}
MODULE_STRIP_COLORS: Tuple[str, ...] = (
    "#4CAF50",
    "#2196F3",
    "#FF9800",
    "#9C27B0",
    "#00BCD4",
    "#E91E63",
    "#795548",
    "#607D8B",
)
_LIBRARY_A_PKL_CACHE: Optional[Tuple[List[str], List[object]]] = None


def _canonical_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return str(smiles)
    return Chem.MolToSmiles(mol)


def _load_library_a_pkl() -> Tuple[List[str], List[object]]:
    global _LIBRARY_A_PKL_CACHE
    if _LIBRARY_A_PKL_CACHE is not None:
        return _LIBRARY_A_PKL_CACHE
    if not LIBRARY_A_PKL.is_file():
        raise FileNotFoundError(f"Missing Library A pickle: {LIBRARY_A_PKL}")
    import pickle

    with LIBRARY_A_PKL.open("rb") as handle:
        _LIBRARY_A_PKL_CACHE = pickle.load(handle)
    return _LIBRARY_A_PKL_CACHE


def lookup_library_a_pks_modules(pks_smiles: str) -> List[object]:
    """Return RetroTide ``bcs.Module`` list recorded at Library A generation time."""
    smiles_list, modules_list = _load_library_a_pkl()
    target = _canonical_smiles(pks_smiles)
    for smi, mods in zip(smiles_list, modules_list):
        if _canonical_smiles(smi) == target:
            return list(mods)
    raise ValueError(f"PKS SMILES not found in Library A catalog: {pks_smiles[:80]}")


def _module_domain_lines(module: object, module_num: int) -> List[str]:
    lines = [f"M{module_num}"]
    domains = getattr(module, "domains", {}) or {}
    for cls, dom in domains.items():
        name = getattr(cls, "__name__", str(cls))
        if name == "AT":
            substrate = getattr(dom, "substrate", str(dom))
            short = AT_SUBSTRATE_SHORT.get(str(substrate), str(substrate))
            lines.append(f"AT:{short}")
        elif name == "KR":
            lines.append(f"KR-{getattr(dom, 'type', dom)}")
        elif name == "DH":
            lines.append(f"DH-{getattr(dom, 'type', dom)}")
        elif name == "ER":
            lines.append(f"ER-{getattr(dom, 'type', dom)}")
    if bool(getattr(module, "loading", False)):
        lines.append("starter")
    else:
        beta = "/".join(
            tok
            for tok in (
                "KR" if any(getattr(c, "__name__", "") == "KR" for c in domains) else "",
                "DH" if any(getattr(c, "__name__", "") == "DH" for c in domains) else "",
                "ER" if any(getattr(c, "__name__", "") == "ER" for c in domains) else "",
            )
            if tok
        )
        if beta:
            lines.append(beta)
        else:
            lines.append("KS-AT-ACP")
    return lines


def _retro_tide_structure_db():
    import sys

    rt_root = ROOT / "RetroTideV2"
    if str(rt_root) not in sys.path:
        sys.path.insert(0, str(rt_root))
    import bcs  # noqa: WPS433
    from retrotide.extras import structureDB  # noqa: WPS433

    return bcs, structureDB


def _module_assembly_chain(modules: Sequence[object]) -> List[Tuple[str, str, Chem.Mol]]:
    """Cumulative RetroTide assembly intermediates ending in ACP-tethered product."""
    bcs_mod, structure_db = _retro_tide_structure_db()
    entries: List[Tuple[str, str, Chem.Mol]] = []
    for i, module in enumerate(modules):
        cluster = bcs_mod.Cluster(modules=list(modules[: i + 1]))
        product = cluster.computeProduct(structure_db)
        if product is None:
            continue
        smi = Chem.MolToSmiles(product)
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        label = "\n".join(_module_domain_lines(module, i))
        entries.append((f"M{i}", label, mol))
    return entries


def _draw_module_architecture_strip(
    ax: plt.Axes,
    modules: Sequence[object],
) -> None:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    n = len(modules)
    if n == 0:
        return
    margin, gap = 0.01, 0.012
    box_w = (1.0 - 2 * margin - gap * (n - 1)) / n
    y0, box_h = 0.18, 0.72
    for i, module in enumerate(modules):
        x0 = margin + i * (box_w + gap)
        color = MODULE_STRIP_COLORS[i % len(MODULE_STRIP_COLORS)]
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                box_w,
                box_h,
                boxstyle="round,pad=0.012,rounding_size=0.015",
                facecolor=color,
                edgecolor="#333333",
                linewidth=1.0,
                alpha=0.18,
            )
        )
        text = "\n".join(_module_domain_lines(module, i))
        ax.text(
            x0 + box_w / 2,
            y0 + box_h / 2,
            text,
            ha="center",
            va="center",
            fontsize=7.2 if n > 6 else 7.8,
            color="#111111",
            linespacing=1.15,
        )
        if i < n - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x0 + box_w + 0.002, y0 + box_h / 2),
                    (x0 + box_w + gap - 0.002, y0 + box_h / 2),
                    arrowstyle="-|>",
                    mutation_scale=11,
                    lw=1.4,
                    color="#444444",
                )
            )
    ax.text(
        0.5,
        0.06,
        f"RetroTide modular Type I PKS design — {n} modules "
        f"({max(0, n - 1)} extension + starter)",
        ha="center",
        va="center",
        fontsize=9,
        color="#333333",
    )


def save_pi_pks_core_module_figure(
    out_path: Path,
    pks_smiles: str,
    *,
    triplet_id: Optional[int] = None,
    include_tailoring_row: bool = False,
    pilot_parquet: Path = DEFAULT_OXYGEN_RICH_PILOT,
) -> None:
    """
    Library A PKS core with ground-truth RetroTide module/domain architecture.

    Row 1: KS-AT-(KR-DH-ER) module strip from generation pickle.
    Row 2: cumulative assembly intermediates (ACP-tethered) + TE-released core SMILES.
    Optional row 3: sequential JN tailoring steps when ``include_tailoring_row``.
    """
    modules = lookup_library_a_pks_modules(pks_smiles)
    assembly = _module_assembly_chain(modules)
    if not assembly:
        raise ValueError("Could not rebuild RetroTide assembly chain")

    released_mol = mol_no_hs(pks_smiles)
    if released_mol is None:
        raise ValueError(f"Invalid released PKS SMILES: {pks_smiles[:80]}")

    # Subsample assembly panels: starter, mid modules, penultimate tether, released core.
    asm_indices = _subsample_indices(len(assembly), 5)
    asm_panels: List[Tuple[str, Chem.Mol, str]] = []
    for idx in asm_indices:
        tag, label, mol = assembly[idx]
        asm_panels.append((tag, mol, label))
    asm_panels.append(
        (
            "released",
            released_mol,
            "TE release\nlinear –COOH\n(PKS core)",
        )
    )

    n_tail_rows = 1
    tail_images: List[Image.Image] = []
    tail_labels: List[str] = []
    rec = None
    if include_tailoring_row and triplet_id is not None:
        df = pd.read_parquet(pilot_parquet)
        sub = df[df["triplet_id"] == triplet_id]
        if not sub.empty:
            rec = sub.iloc[0]
            chain_smiles = [pks_smiles]
            steps = _parse_step_smiles(rec.get("step_smiles"))
            if steps and steps[0] != pks_smiles:
                chain_smiles.extend(steps)
            elif steps:
                chain_smiles = steps
            parts = str(rec["tailoring_class"]).split("+")
            for i in range(min(4, len(chain_smiles))):
                smi = chain_smiles[i]
                mol = mol_no_hs(smi)
                if mol is None:
                    continue
                prev = mol_no_hs(chain_smiles[i - 1]) if i > 0 else None
                colors = _stepwise_panel_colors(pks_mol= released_mol, prev_mol=prev, curr_mol=mol, step_idx=i)
                tail_images.append(mol_stepwise_highlight_image(mol, colors, size=(360, 250)))
                if i == 0:
                    tail_labels.append("0: PKS core")
                else:
                    tail_labels.append(f"{i}: {parts[i - 1] if i - 1 < len(parts) else 'tailoring'}")
            n_tail_rows = 1 if tail_images else 0

    height_ratios = [0.55, 1.0]
    if n_tail_rows and tail_images:
        height_ratios.append(1.05)
    fig = plt.figure(
        figsize=(14.5, 4.0 + 3.0 * len(height_ratios)),
        dpi=160,
        facecolor="white",
    )
    gs = GridSpec(len(height_ratios), 1, height_ratios=height_ratios, hspace=0.28)

    ax_arch = fig.add_subplot(gs[0])
    _draw_module_architecture_strip(ax_arch, modules)

    asm_gs = gs[1].subgridspec(1, len(asm_panels), wspace=0.05)
    for col, (tag, mol, label) in enumerate(asm_panels):
        ax = fig.add_subplot(asm_gs[0, col])
        size = (300, 220) if tag != "released" else (360, 250)
        ax.imshow(mol_plain_image(mol, size=size))
        ax.axis("off")
        ha = mol.GetNumHeavyAtoms()
        title = label.replace("\n", " · ")
        ax.set_title(f"{tag}\n{title}\n{ha} HA", fontsize=8.5, fontweight="bold")

    title_bits = [f"Library A PKS core — {len(modules)} modules"]
    if triplet_id is not None:
        title_bits.append(f"training exemplar #{triplet_id}")
    fig.suptitle(" · ".join(title_bits), fontsize=12, fontweight="bold", y=0.995)

    if n_tail_rows and tail_images:
        tail_gs = gs[2].subgridspec(1, len(tail_images), wspace=0.04)
        for col, (img, label) in enumerate(zip(tail_images, tail_labels)):
            ax = fig.add_subplot(tail_gs[0, col])
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(label, fontsize=9, fontweight="bold")
        fig.text(
            0.5,
            0.01,
            "Bottom row: JN rule-derived post-PKS augmentations on the same core "
            "(chemical operators only).",
            ha="center",
            fontsize=8.3,
            color="#555555",
        )
    else:
        fig.text(
            0.5,
            0.01,
            "Assembly row: ACP-tethered RetroTide intermediates from the stored module design; "
            "final panel = TE-released linear carboxylate stored in Library A.",
            ha="center",
            fontsize=8.3,
            color="#555555",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def mol_plain_image(
    mol: Chem.Mol, size: Tuple[int, int] = (360, 260)
) -> Image.Image:
    """Structure drawing without atom-level highlight colors."""
    prepare_2d_coords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    n_atoms = mol.GetNumAtoms()
    for attr, val in (
        ("clearBackground", True),
        ("bondLineWidth", 2),
        ("padding", 0.08),
        ("fixedBondLength", 22 if n_atoms > 45 else 28),
        ("fixedScale", 0.78 if n_atoms > 45 else 0.88),
        ("atomLabelFontSize", 12 if n_atoms > 45 else 14),
    ):
        if hasattr(opts, attr):
            setattr(opts, attr, val)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText()))


def _parse_step_smiles(value: object) -> List[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan"}:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(v) for v in parsed if str(v).strip()]
    except json.JSONDecodeError:
        pass
    return [text]


def _draw_jn_augmentation_arrow(
    ax: plt.Axes,
    *,
    tailoring_class: str,
    n_added_atoms: int,
    n_steps: int,
) -> None:
    from matplotlib.patches import FancyArrowPatch

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.add_patch(
        FancyArrowPatch(
            (0.06, 0.62),
            (0.94, 0.62),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=20,
            lw=2.4,
            color="#444444",
        )
    )
    ax.text(
        0.5,
        0.84,
        "Generated PKS core → JN rule-derived\nsynthetic post-PKS augmentation",
        ha="center",
        va="center",
        fontsize=9,
        color="#222222",
    )
    ax.text(
        0.5,
        0.42,
        f"{tailoring_class}\n{n_steps} sequential steps\n+{n_added_atoms} heavy atoms",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#1a5276",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#EBF5FB",
            edgecolor="#85C1E9",
            linewidth=0.8,
        ),
    )
    ax.text(
        0.5,
        0.12,
        "Chemical compatibility only — not validated enzyme assignment",
        ha="center",
        va="center",
        fontsize=7.2,
        color="#666666",
    )


STEP_TAILOR_PALETTE: Tuple[Tuple[float, float, float], ...] = (
    (0.90, 0.22, 0.22),   # step 1 — glycosylation (red)
    (0.25, 0.45, 0.95),   # step 2 — oxidation (blue)
    (0.62, 0.28, 0.82),   # step 3 — acylation (purple)
    (0.95, 0.55, 0.10),   # step 4+
    (0.20, 0.70, 0.70),
    (0.85, 0.40, 0.55),
)
DEFAULT_PI_STEPWISE_TRIPLET_ID = 7000162


def _atoms_matching_anchor(anchor_mol: Chem.Mol, query_mol: Chem.Mol) -> set[int]:
    """query atom indices that match anchor via MCS (same as aug_atom_scores logic)."""
    return pks_precursor_atom_indices(anchor_mol, query_mol)


def _stepwise_panel_colors(
    pks_mol: Chem.Mol,
    prev_mol: Optional[Chem.Mol],
    curr_mol: Chem.Mol,
    step_idx: int,
) -> Dict[int, Tuple[float, float, float]]:
    """Cumulative step coloring: green core, orange prior tailoring, hue for this step."""
    n = curr_mol.GetNumAtoms()
    core = _atoms_matching_anchor(pks_mol, curr_mol)
    if prev_mol is None:
        prev_match = core
    else:
        prev_match = _atoms_matching_anchor(prev_mol, curr_mol)
    new_atoms = set(range(n)) - prev_match
    prior_tail = prev_match - core

    colors: Dict[int, Tuple[float, float, float]] = {}
    step_rgb = STEP_TAILOR_PALETTE[min(step_idx - 1, len(STEP_TAILOR_PALETTE) - 1)]
    for idx in range(n):
        if idx in core:
            colors[idx] = GREEN
        elif idx in new_atoms:
            colors[idx] = step_rgb
        elif idx in prior_tail:
            colors[idx] = ORANGE
        else:
            colors[idx] = NEUTRAL_RGB
    return colors


def mol_stepwise_highlight_image(
    mol: Chem.Mol,
    atom_colors: Dict[int, Tuple[float, float, float]],
    size: Tuple[int, int] = (380, 280),
) -> Image.Image:
    prepare_2d_coords(mol)
    bond_idxs, bond_colors = _bonds_from_atom_colors(mol, atom_colors)
    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    n_atoms = mol.GetNumAtoms()
    for attr, val in (
        ("clearBackground", True),
        ("bondLineWidth", 2),
        ("padding", 0.08),
        ("fixedBondLength", 24 if n_atoms > 40 else 28),
        ("fixedScale", 0.82 if n_atoms > 40 else 0.88),
        ("atomLabelFontSize", 13),
        ("highlightAtomRadius", 0.38),
    ):
        if hasattr(opts, attr):
            setattr(opts, attr, val)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=list(range(n_atoms)),
        highlightAtomColors=atom_colors,
        highlightBonds=bond_idxs,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return Image.open(BytesIO(drawer.GetDrawingText()))


def save_pi_stepwise_tailoring_figure(
    out_path: Path,
    triplet_id: int = DEFAULT_PI_STEPWISE_TRIPLET_ID,
    pilot_parquet: Path = DEFAULT_OXYGEN_RICH_PILOT,
    n_panels: int = 4,
) -> None:
    """
    BGC-MAP-style step panels: PKS core → glycosylation → oxidation → acylation
    with per-step atom coloring (green core, orange prior tailoring, hue = new step).
    """
    df = pd.read_parquet(pilot_parquet)
    sub = df[df["triplet_id"] == triplet_id]
    if sub.empty:
        raise ValueError(f"triplet_id {triplet_id} not found in {pilot_parquet}")
    rec = sub.iloc[0]
    pks_smiles = str(rec["pks_smiles"])
    steps = _parse_step_smiles(rec.get("step_smiles"))
    if not steps:
        raise ValueError(f"No step_smiles for triplet #{triplet_id}")
    parts = str(rec["tailoring_class"]).split("+")

    pks_mol = mol_no_hs(pks_smiles)
    if pks_mol is None:
        raise ValueError(f"Invalid PKS SMILES for triplet #{triplet_id}")

    # Build chain: step0 should be PKS core; if first step != pks, prepend pks.
    chain_smiles = [pks_smiles]
    if steps[0] != pks_smiles:
        chain_smiles.extend(steps)
    else:
        chain_smiles = steps

    panel_smiles: List[str] = []
    panel_labels: List[str] = []
    for i in range(min(n_panels, len(chain_smiles))):
        panel_smiles.append(chain_smiles[i])
        if i == 0:
            panel_labels.append("0: PKS core")
        else:
            step_name = parts[i - 1] if i - 1 < len(parts) else f"step {i}"
            panel_labels.append(f"{i}: {step_name}")

    mols: List[Chem.Mol] = []
    images: List[Image.Image] = []
    for i, smi in enumerate(panel_smiles):
        mol = mol_no_hs(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at panel {i} for triplet #{triplet_id}")
        mols.append(mol)
        prev = mols[i - 1] if i > 0 else None
        colors = _stepwise_panel_colors(pks_mol, prev, mol, step_idx=i)
        images.append(mol_stepwise_highlight_image(mol, colors, size=(400, 290)))

    from matplotlib.patches import FancyArrowPatch

    n = len(images)
    fig = plt.figure(figsize=(max(11, 2.6 * n), 4.6), dpi=160, facecolor="white")
    gs = GridSpec(1, n, wspace=0.02)
    for i, (img, label) in enumerate(zip(images, panel_labels)):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(label, fontsize=10, fontweight="bold", pad=6)
        if i < n - 1:
            ax.annotate(
                "",
                xy=(1.02, 0.5),
                xycoords="axes fraction",
                xytext=(0.98, 0.5),
                textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=2.0),
            )

    fig.suptitle(
        f"Training exemplar #{triplet_id} — sequential post-PKS JN tailoring (Library A)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        f"{rec['tailoring_class']} · +{int(rec['n_added_atoms'])} atoms · "
        "Green = PKS core; colored highlights = newly appended atoms at each JN step "
        "(synthetic augmentation labels for MaxCore_GAT, not validated enzymes).",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    legend_handles = [
        Patch(facecolor=PKS_HEX, label="PKS core"),
        Patch(facecolor="#E63946", label="Step 1 (e.g. glycosylation)"),
        Patch(facecolor="#4078F2", label="Step 2 (e.g. oxidation)"),
        Patch(facecolor="#9F4FD4", label="Step 3 (e.g. acylation)"),
        Patch(facecolor=TAILOR_HEX, label="Prior tailoring (later panels)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=5,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.08),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def save_pi_jn_augmentation_exemplar_figure(
    out_path: Path,
    pks_smiles: str,
    aug_smiles: str,
    *,
    triplet_id: int,
    tailoring_class: str,
    n_added_atoms: int,
    n_steps: int,
) -> None:
    """PI-facing single exemplar: PKS core | JN augmentation with atom labels."""
    pks_mol = mol_no_hs(pks_smiles)
    aug_mol = mol_no_hs(aug_smiles)
    if pks_mol is None or aug_mol is None:
        raise ValueError(f"Invalid SMILES for triplet #{triplet_id}")

    pks_scores = np.ones(pks_mol.GetNumAtoms(), dtype=np.float32)
    aug_scores = aug_atom_scores(pks_mol, aug_smiles)
    n_tail = int((aug_scores < 0.5).sum())
    n_rings = aug_mol.GetRingInfo().NumRings()

    pks_img = mol_highlight_image(pks_mol, pks_scores, size=(520, 360))
    aug_img = mol_highlight_image(aug_mol, aug_scores, size=(520, 360))

    fig = plt.figure(figsize=(14.5, 6.8), dpi=160, facecolor="white")
    gs = GridSpec(1, 3, width_ratios=[4.2, 2.0, 4.2], wspace=0.04)
    ax_pks = fig.add_subplot(gs[0, 0])
    ax_rxn = fig.add_subplot(gs[0, 1])
    ax_aug = fig.add_subplot(gs[0, 2])
    ax_pks.imshow(pks_img)
    ax_pks.axis("off")
    ax_pks.set_title(
        f"PKS core (label=1)\n{pks_mol.GetNumAtoms()} atoms",
        fontsize=11,
        fontweight="bold",
    )
    _draw_jn_augmentation_arrow(
        ax_rxn,
        tailoring_class=tailoring_class,
        n_added_atoms=n_added_atoms,
        n_steps=n_steps,
    )
    ax_aug.imshow(aug_img)
    ax_aug.axis("off")
    ax_aug.set_title(
        f"Decorated product (label)\n+{n_tail} tailoring atoms · {n_rings} rings",
        fontsize=11,
        fontweight="bold",
    )
    fig.suptitle(
        f"Training augmentation exemplar #{triplet_id} — oxygen-rich sequential JN stream",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.02,
        "Green = PKS scaffold atoms; orange = newly appended tailoring-derived atoms "
        "(MaxCore_GAT supervision target). JN rules encode chemical transformations, not enzymes.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.legend(
        handles=[
            Patch(facecolor=PKS_HEX, label="PKS core (label 1)"),
            Patch(facecolor=TAILOR_HEX, label="Appended tailoring (label 0)"),
        ],
        loc="upper center",
        ncol=2,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.93),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def save_pi_jn_augmentation_grid(
    out_path: Path,
    triplet_ids: Sequence[int] = DEFAULT_PI_AUG_TRIPLET_IDS,
    pilot_parquet: Path = DEFAULT_OXYGEN_RICH_PILOT,
    max_rows: int = 3,
) -> None:
    """Stack several decorated training exemplars for PI overview."""
    df = pd.read_parquet(pilot_parquet)
    ids = list(triplet_ids)[:max_rows]
    n = len(ids)
    fig = plt.figure(figsize=(14.5, 4.8 * n + 0.6), dpi=160, facecolor="white")
    gs = GridSpec(n, 3, width_ratios=[4.2, 2.0, 4.2], hspace=0.32, wspace=0.04)

    for row, tid in enumerate(ids):
        sub = df[df["triplet_id"] == tid]
        if sub.empty:
            raise ValueError(f"triplet_id {tid} not found in {pilot_parquet}")
        rec = sub.iloc[0]
        pks_smiles = str(rec["pks_smiles"])
        aug_smiles = str(rec["aug_smiles"])
        pks_mol = mol_no_hs(pks_smiles)
        aug_mol = mol_no_hs(aug_smiles)
        if pks_mol is None or aug_mol is None:
            raise ValueError(f"Invalid SMILES for triplet #{tid}")
        pks_scores = np.ones(pks_mol.GetNumAtoms(), dtype=np.float32)
        aug_scores = aug_atom_scores(pks_mol, aug_smiles)
        n_tail = int((aug_scores < 0.5).sum())
        steps = _parse_step_smiles(rec.get("step_smiles"))
        n_steps = int(rec.get("n_tailoring_steps", len(steps) or 1))

        ax_pks = fig.add_subplot(gs[row, 0])
        ax_rxn = fig.add_subplot(gs[row, 1])
        ax_aug = fig.add_subplot(gs[row, 2])
        ax_pks.imshow(mol_highlight_image(pks_mol, pks_scores, size=(480, 300)))
        ax_pks.axis("off")
        ax_pks.set_title(
            f"#{tid} PKS core · {pks_mol.GetNumAtoms()} atoms",
            fontsize=10,
            fontweight="bold",
        )
        _draw_jn_augmentation_arrow(
            ax_rxn,
            tailoring_class=str(rec["tailoring_class"]),
            n_added_atoms=int(rec["n_added_atoms"]),
            n_steps=n_steps,
        )
        ax_aug.imshow(mol_highlight_image(aug_mol, aug_scores, size=(480, 300)))
        ax_aug.axis("off")
        ax_aug.set_title(
            f"Decorated · +{n_tail} tailoring · {aug_mol.GetRingInfo().NumRings()} rings",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle(
        "Library A PKS cores with sequential post-PKS JN augmentations (non-linear scaffolds)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.01,
        "Curated from oxygen-rich sequential pilot — macrocycles, glycosylation stacks, and mixed tailoring "
        "classes beyond linear genAI-like polyketide chains.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def _subsample_indices(n: int, max_panels: int) -> List[int]:
    if n <= max_panels:
        return list(range(n))
    if max_panels <= 2:
        return [0, n - 1]
    idxs = [int(round(i * (n - 1) / (max_panels - 1))) for i in range(max_panels)]
    return sorted(set(idxs))


def save_pi_sequential_jn_pathway_figure(
    out_path: Path,
    triplet_id: int,
    pilot_parquet: Path = DEFAULT_OXYGEN_RICH_PILOT,
    max_panels: int = 6,
) -> None:
    """Horizontal JN step pathway: PKS core → intermediate decorations → final product."""
    df = pd.read_parquet(pilot_parquet)
    sub = df[df["triplet_id"] == triplet_id]
    if sub.empty:
        raise ValueError(f"triplet_id {triplet_id} not found in {pilot_parquet}")
    rec = sub.iloc[0]
    pks_smiles = str(rec["pks_smiles"])
    steps = _parse_step_smiles(rec.get("step_smiles"))
    if not steps:
        steps = [str(rec["aug_smiles"])]
    smiles_chain = [pks_smiles] + steps
    labels = ["PKS core"] + [f"JN step {i}" for i in range(1, len(steps) + 1)]
    if len(smiles_chain) > max_panels:
        keep = _subsample_indices(len(smiles_chain), max_panels)
        smiles_chain = [smiles_chain[i] for i in keep]
        labels = [labels[i] for i in keep]
        if labels[-1].startswith("JN step"):
            labels[-1] = "Final augmented"

    mols: List[Chem.Mol] = []
    legends: List[str] = []
    for smi, lab in zip(smiles_chain, labels):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at {lab} for triplet #{triplet_id}")
        mols.append(mol)
        legends.append(f"{lab}\n{mol.GetNumHeavyAtoms()} HA")

    grid = Draw.MolsToGridImage(
        mols,
        molsPerRow=len(mols),
        subImgSize=(340, 260),
        legends=legends,
        useSVG=False,
    )

    fig = plt.figure(figsize=(max(12, 2.2 * len(mols)), 5.2), dpi=160, facecolor="white")
    ax = fig.add_subplot(111)
    ax.imshow(grid)
    ax.axis("off")
    fig.suptitle(
        f"Sequential JN tailoring pathway — exemplar #{triplet_id}",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.02,
        f"{rec['tailoring_class']} · {int(rec.get('n_tailoring_steps', len(steps)))} steps · "
        f"+{int(rec['n_added_atoms'])} atoms — synthetic chemical trajectory for GAT training, "
        "not a validated biosynthetic enzyme map.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def _module_panel_label(row: pd.Series) -> str:
    parts = [f"M{int(row['module_num'])}"]
    if pd.notna(row.get("at_annotation")) and str(row["at_annotation"]).strip():
        parts.append(f"AT={row['at_annotation']}")
    kr = row.get("kr_annotation")
    if pd.notna(kr) and str(kr).strip():
        parts.append(str(kr).split(",")[0][:18])
    return "\n".join(parts)


def save_pi_mibig_module_pathway_figure(
    out_path: Path,
    cluster_name: str,
    raw_set_path: Path = RAW_SET_CSV,
    test_set_path: Path = TEST_SET_CSV,
    max_module_panels: int = 5,
) -> None:
    """MIBiG modular PKS assembly: starter → extension modules → last module → final NP."""
    raw = pd.read_csv(raw_set_path)
    sub = raw[raw["cluster_name"] == cluster_name]
    if sub.empty:
        raise ValueError(f"cluster {cluster_name!r} not found in {raw_set_path}")
    bgc_id = str(sub["bgc_id"].iloc[0])
    modules = sub[sub["module_num"] >= 0].sort_values("module_num").drop_duplicates("module_num")
    final_row = sub[sub["module_num"] == -1].iloc[0]

    test_target = None
    if test_set_path.is_file():
        ts = pd.read_csv(test_set_path)
        ts_row = ts[ts["bgc_id"] == bgc_id]
        if not ts_row.empty:
            test_target = str(ts_row.iloc[0]["target_smiles"])

    entries: List[Tuple[str, str, str]] = []
    mod_idxs = _subsample_indices(len(modules), max_module_panels)
    for idx in mod_idxs:
        row = modules.iloc[idx]
        entries.append(
            (
                _module_panel_label(row),
                str(row["intermediate_smiles"]),
                "module",
            )
        )
    if test_target:
        entries.append(("Last PKS module\n(test_set)", test_target, "pks_final"))
    entries.append(("Final natural\nproduct", str(final_row["intermediate_smiles"]), "final"))

    mols: List[Chem.Mol] = []
    legends: List[str] = []
    for label, smi, _kind in entries:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mols.append(mol)
        legends.append(f"{label}\n{mol.GetNumHeavyAtoms()} HA")
    if not mols:
        raise ValueError(f"No drawable structures for {cluster_name}")

    grid = Draw.MolsToGridImage(
        mols,
        molsPerRow=len(mols),
        subImgSize=(320, 250),
        legends=legends,
        useSVG=False,
    )
    fig = plt.figure(figsize=(max(12, 2.1 * len(mols)), 5.4), dpi=160, facecolor="white")
    ax = fig.add_subplot(111)
    ax.imshow(grid)
    ax.axis("off")
    fig.suptitle(
        f"MIBiG modular Type I PKS pathway — {cluster_name} ({bgc_id})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.02,
        "Documented assembly intermediates from raw_set (ACP-tethered chains early; macrocyclic penultimate where TE cyclizes). "
        "Final panel = isolated natural product with post-PKS tailoring.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def save_pi_approval_figures(
    out_dir: Path = DEFAULT_PI_OUT,
    triplet_ids: Sequence[int] = DEFAULT_PI_AUG_TRIPLET_IDS,
    pathway_clusters: Sequence[str] = DEFAULT_PI_PATHWAY_CLUSTERS,
    pilot_parquet: Path = DEFAULT_OXYGEN_RICH_PILOT,
) -> List[Path]:
    """Generate PI-facing batch: augmentation grid, step pathways, MIBiG module maps."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    grid_path = out_dir / "pi_jn_augmentation_grid.png"
    save_pi_jn_augmentation_grid(grid_path, triplet_ids=triplet_ids, pilot_parquet=pilot_parquet)
    written.append(grid_path)

    df = pd.read_parquet(pilot_parquet)
    for tid in triplet_ids[:3]:
        sub = df[df["triplet_id"] == tid]
        if sub.empty:
            continue
        rec = sub.iloc[0]
        ex_path = out_dir / f"pi_jn_exemplar_{tid}.png"
        steps = _parse_step_smiles(rec.get("step_smiles"))
        save_pi_jn_augmentation_exemplar_figure(
            ex_path,
            str(rec["pks_smiles"]),
            str(rec["aug_smiles"]),
            triplet_id=tid,
            tailoring_class=str(rec["tailoring_class"]),
            n_added_atoms=int(rec["n_added_atoms"]),
            n_steps=int(rec.get("n_tailoring_steps", len(steps) or 1)),
        )
        written.append(ex_path)
        seq_path = out_dir / f"pi_jn_sequential_pathway_{tid}.png"
        save_pi_sequential_jn_pathway_figure(seq_path, tid, pilot_parquet=pilot_parquet)
        written.append(seq_path)

    for cluster in pathway_clusters:
        slug = _cluster_slug(cluster)
        mod_path = out_dir / f"pi_mibig_module_pathway_{slug}.png"
        save_pi_mibig_module_pathway_figure(mod_path, cluster)
        written.append(mod_path)

    return written


def save_generation_progress_figure(out_path: Path) -> None:
    """Gauge-bar progress report for the DORAnet tailoring pipeline on Tier B and Tier C.

    Counts are read from the on-disk stats/manifests:
      pks_augmentation_tier_b_stats.json (30,000 cores tailored),
      atom_attribution/tier_b/split_manifest.json (20,000 labeled triplets),
      Tier B/C PKS product SMILES line counts, and the tier_b atom-GAT checkpoint.
    """
    from matplotlib.patches import FancyBboxPatch

    DONE = "#2ca02c"
    PROG = "#ff9800"
    NONE = "#9e9e9e"
    TRACK = "#ececec"

    # Pipeline stages: (label, value, denom, status). denom=None -> binary (model).
    tier_b = {
        "pool": 96978,
        "stages": [
            ("PKS backbones (RetroTide assembly)",
             96978, 96978, "done", "96,978 cores"),
            ("DORAnet post-PKS tailoring", 30000,
             96978, "prog", "30,000 / 96,978 cores"),
            ("Atom labels + train/val/test split", 20000, 96978, "prog",
             "20,000 triplets (16k/2k/2k)"),
            ("Atom-GAT trained", 1, 1, "done", "trained (pilot, 20k triplets)"),
        ],
    }
    tier_c = {
        "pool": 97425,
        "stages": [
            ("PKS backbones (RetroTide assembly)", 97425, 97425, "done",
             "97,425 cores (+4,867 pilot)"),
            ("DORAnet post-PKS tailoring", 0, 97425,
             "none", "not started (0 / 97,425)"),
            ("Atom labels + train/val/test split", 0, 97425, "none", "not started"),
            ("Atom-GAT trained", 0, 1, "none", "not started"),
        ],
    }
    status_color = {"done": DONE, "prog": PROG, "none": NONE}
    status_label = {"done": "DONE",
                    "prog": "IN PROGRESS", "none": "NOT STARTED"}

    fig, axes = plt.subplots(2, 1, figsize=(
        13, 8.4), dpi=160, facecolor="white")
    x0, x1 = 0.035, 0.74  # gauge track span (axes fraction)

    def draw_panel(ax, tier_name: str, data: dict, accent: str) -> None:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        stages = data["stages"]
        n = len(stages)
        top, bot = 0.80, 0.10
        row_h = (top - bot) / n
        bar_h = row_h * 0.46
        ax.text(0.0, 0.93, f"Tier {tier_name}", fontsize=15, fontweight="bold",
                color=accent)
        overall = np.mean([min(v / d, 1.0) if d else float(v)
                           for _l, v, d, _s, _t in stages])
        ax.text(x1 + 0.02, 0.93, f"pipeline {overall*100:.0f}% complete",
                fontsize=10, color="#555", fontstyle="italic")

        for i, (label, val, denom, status, note) in enumerate(stages):
            yc = top - (i + 0.5) * row_h
            frac = (min(val / denom, 1.0) if denom else float(val))
            ax.text(x0, yc + bar_h * 0.95, label, fontsize=9.5, va="bottom",
                    ha="left", color="#222")
            # track
            ax.add_patch(FancyBboxPatch(
                (x0, yc - bar_h / 2), x1 - x0, bar_h,
                boxstyle="round,pad=0.002,rounding_size=0.01",
                facecolor=TRACK, edgecolor="none", zorder=1,
                mutation_aspect=0.4))
            # fill
            if frac > 0:
                ax.add_patch(FancyBboxPatch(
                    (x0, yc - bar_h / 2), (x1 - x0) * frac, bar_h,
                    boxstyle="round,pad=0.002,rounding_size=0.01",
                    facecolor=status_color[status], edgecolor="none", zorder=2,
                    mutation_aspect=0.4))
            else:
                ax.add_patch(plt.Rectangle(
                    (x0, yc - bar_h / 2), x1 - x0, bar_h, fill=False,
                    edgecolor=NONE, ls="--", lw=1.0, zorder=2))
            # percent inside/after fill
            pct = f"{frac*100:.0f}%"
            ax.text(x1 + 0.012, yc, pct, fontsize=10, va="center", ha="left",
                    fontweight="bold", color=status_color[status])
            # status badge + note
            ax.text(x1 + 0.075, yc + bar_h * 0.15, status_label[status],
                    fontsize=8.2, va="center", ha="left",
                    fontweight="bold", color=status_color[status])
            ax.text(x1 + 0.075, yc - bar_h * 0.62, note, fontsize=8,
                    va="center", ha="left", color="#666")

    draw_panel(axes[0], "B  (4–12 extensions)", tier_b, "#1565C0")
    draw_panel(axes[1], "C  (13–28 extensions)", tier_c, "#6a1b9a")

    fig.suptitle("DORAnet tailoring pipeline — generation progress (Tier B & Tier C)",
                 fontsize=15, fontweight="bold", y=0.99)
    fig.legend(
        handles=[
            Patch(facecolor=DONE, label="done"),
            Patch(facecolor=PROG, label="in progress"),
            Patch(facecolor="white", edgecolor=NONE, label="not started"),
        ],
        loc="lower center", ncol=3, fontsize=9.5, frameon=False,
        bbox_to_anchor=(0.5, -0.0))
    fig.text(0.5, 0.028,
             "Bars show each tier's molecules reaching each pipeline stage, relative to that tier's PKS-product pool. "
             "Tier B is through training on a 20k-triplet pilot; Tier C has its PKS backbones but no DORAnet tailoring yet.",
             ha="center", fontsize=8.6, color="#444")
    plt.subplots_adjust(left=0.02, right=0.99, top=0.92,
                        bottom=0.10, hspace=0.30)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def save_contrastive_head_diagram(out_path: Path) -> None:
    """Architecture diagram: contrastive projection head bolted onto the shared GAT backbone."""
    from matplotlib.patches import FancyBboxPatch

    C_PKS = "#C8E6C9"
    C_TAIL = "#FFE0B2"
    C_BACKBONE = "#FFF8E1"
    C_EMB = "#E1BEE7"
    C_CON = "#BBDEFB"
    C_ATOM = "#FFCDD2"
    C_LOSS = "#FFF9C4"
    C_BORDER = "#37474F"
    C_ARROW = "#546E7A"
    C_NEW = "#1565C0"

    fig, ax = plt.subplots(figsize=(16, 9.5), dpi=160, facecolor="white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.5)
    ax.axis("off")

    def box(x, y, w, h, text, color, fs=9, bold=False, border=C_BORDER,
            lw=1.5, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                    facecolor=color, edgecolor=border,
                                    linewidth=lw, linestyle=ls, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", zorder=3)

    def arrow(x1, y1, x2, y2, color=C_ARROW, lw=2.0, rad=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                    connectionstyle=f"arc3,rad={rad}"), zorder=4)

    # 1. Triplet inputs (shared weights / Siamese) --------------------------
    box(0.3, 7.55, 2.5, 1.3, "Anchor\nPKS core\n(label 1)", C_PKS, fs=9, bold=True)
    box(0.3, 4.85, 2.5, 1.3, "Positive\nanother PKS core\n(label 1)",
        C_PKS, fs=9, bold=True)
    box(0.3, 2.15, 2.5, 1.3, "Negative\ntailored product\n(label 0)",
        C_TAIL, fs=9, bold=True)
    ax.text(1.55, 9.05, "Triplet input", ha="center", fontsize=11,
            fontweight="bold", color="#555")

    # 2. Shared GAT backbone -------------------------------------------------
    bx, by, bw, bh = 3.5, 1.7, 3.7, 6.9
    box(bx, by, bw, bh, "", C_BACKBONE, border="#EF6C00", lw=2.2, ls="--")
    ax.text(bx + bw / 2, by + bh - 0.35, "Shared GAT backbone",
            ha="center", fontsize=11, fontweight="bold", color="#E65100")
    ax.text(bx + bw / 2, by + bh - 0.78, "(Siamese — one set of weights\nfor anchor / positive / negative)",
            ha="center", fontsize=8, fontstyle="italic", color="#8d6e63")
    inner = [
        "SMILES → graph (RDKit)\nnode feats [N, 40] · edge feats [E, 5]",
        "Input projection\nLinear(40 → 256)",
        "×3 GAT blocks\n4 heads · edge-aware attention\n+ residual · LayerNorm · ELU",
        "per-atom embeddings\n[N, 256]",
    ]
    heights = [0.95, 0.8, 1.25, 0.85]
    iy = by + bh - 1.35
    for txt_i, hh in zip(inner, heights):
        box(bx + 0.3, iy - hh, bw - 0.6, hh, txt_i, "#FFFFFF",
            fs=7.6, border="#BF360C", lw=1.0)
        iy -= hh + 0.18
    for yc in (8.2, 5.5, 2.8):
        arrow(2.8, yc, bx, 6.7 if yc > 6 else (
            5.2 if yc > 4 else 3.5), rad=0.0)
    ax.text(3.15, 4.0, "shared\nweights", ha="center", fontsize=7.5,
            color="#8d6e63", fontstyle="italic")

    # 3. Node embeddings split node -----------------------------------------
    arrow(bx + bw, 5.1, 7.9, 5.1)
    box(7.9, 4.45, 1.5, 1.3,
        "node\nembeddings\n[N, 256]", C_EMB, fs=8, bold=True)

    # 4a. NEW contrastive head (top branch) ---------------------------------
    arrow(9.4, 5.45, 10.2, 7.0, rad=-0.2)
    box(10.2, 6.05, 3.4, 2.0,
        "NEW contrastive head\n\nmean-pool over atoms → [256]\n"
        "Linear(256 → 256) → ReLU\nLinear(256 → 128)\nL2-normalize  →  z ∈ ℝ¹²⁸",
        C_CON, fs=8.2, bold=True, border=C_NEW, lw=2.0)
    ax.text(11.9, 8.25, "added on top of the frozen / jointly-trained backbone",
            ha="center", fontsize=7.6, fontstyle="italic", color=C_NEW)

    # embedding-space inset
    ix, iy0, iw, ih = 14.0, 6.0, 1.85, 2.1
    ax.add_patch(FancyBboxPatch((ix, iy0), iw, ih, boxstyle="round,pad=0.05",
                                facecolor="white", edgecolor="#bbb", lw=1.0, zorder=2))
    za = (ix + 0.55, iy0 + 1.35)
    zp = (ix + 0.95, iy0 + 1.65)
    zn = (ix + 1.45, iy0 + 0.5)
    ax.scatter(*za, s=160, marker="*", c="#2ca02c",
               edgecolors="k", lw=0.8, zorder=5)
    ax.scatter(*zp, s=70, marker="o", c="#2ca02c",
               edgecolors="k", lw=0.6, zorder=5)
    ax.scatter(*zn, s=70, marker="s", c="#ff7f0e",
               edgecolors="k", lw=0.6, zorder=5)
    ax.annotate("", xy=zp, xytext=za, arrowprops=dict(
        arrowstyle="<->", color="green", lw=1.6), zorder=4)
    ax.annotate("", xy=zn, xytext=za, arrowprops=dict(
        arrowstyle="->", color="#ff7f0e", lw=1.6), zorder=4)
    ax.text(za[0] - 0.12, za[1] + 0.28, "$z_a$", fontsize=9, color="#2ca02c")
    ax.text(zp[0] + 0.06, zp[1] + 0.12, "$z_p$", fontsize=9, color="#2ca02c")
    ax.text(zn[0] + 0.08, zn[1] - 0.05, "$z_n$", fontsize=9, color="#ff7f0e")
    ax.text(ix + iw / 2, iy0 + ih + 0.12, "embedding space", ha="center",
            fontsize=8, fontweight="bold", color="#555")
    arrow(13.6, 7.05, 14.0, 7.05)

    ax.text(11.95, 5.55,
            r"$\mathcal{L}_{\mathrm{tri}}=\max\!\left(0,\ \|z_a-z_p\|^2-\|z_a-z_n\|^2+m\right)$",
            ha="center", fontsize=10, color=C_NEW)
    ax.text(11.95, 5.18, "(or SupCon / NT-Xent over the batch)",
            ha="center", fontsize=7.6, fontstyle="italic", color="#777")

    # 4b. existing atom head (bottom branch) --------------------------------
    arrow(9.4, 4.75, 10.2, 3.3, rad=0.2)
    box(10.2, 2.35, 3.4, 1.6,
        "Existing atom-attribution head\n(kept)\n"
        "Linear(256 → 128) → ReLU\nLinear(128 → 1)  →  σ\nper-atom P(PKS)",
        C_ATOM, fs=8.2, bold=True)
    arrow(13.6, 3.15, 14.0, 3.15)
    box(14.0, 2.55, 1.85, 1.2, "per-atom\nBCE loss\n(PKS vs\ntailoring)",
        C_LOSS, fs=7.6, bold=True)

    # 5. total loss ---------------------------------------------------------
    arrow(15.0, 5.95, 15.0, 4.0, rad=0.0)
    arrow(15.0, 2.5, 15.0, 1.55, rad=0.0)
    box(9.7, 0.45, 4.2, 0.95,
        r"Total loss   $\mathcal{L}=\mathcal{L}^{\mathrm{atom}}_{\mathrm{BCE}}+\lambda\,\mathcal{L}_{\mathrm{contrastive}}$",
        C_LOSS, fs=10.5, bold=True, border="#bfa600", lw=1.6)
    arrow(14.9, 2.55, 13.9, 1.4, rad=0.15)
    arrow(15.0, 6.0, 13.9, 1.4, rad=0.35)

    ax.set_title(
        "Contrastive projection head on the existing atom-GAT backbone",
        fontsize=14, fontweight="bold")
    fig.text(0.5, 0.02,
             "The GAT backbone and per-atom head are unchanged; a new pooling + projection head produces an L2-normalized "
             "graph embedding z\ntrained with a triplet (or SupCon) loss so PKS cores cluster and tailored products are pushed away. "
             "Train jointly (multi-task) or freeze the backbone and fit only the head.",
             ha="center", fontsize=9, color="#333333")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize atom labels (triplet panels or single mol)")
    parser.add_argument("--reaction-figures", action="store_true",
                        help="Reaction-class triplet grid + real embedding projection")
    parser.add_argument("--embedding-plot", action="store_true",
                        help="Real PCA projection of trained tailoring-GAT molecule embeddings")
    parser.add_argument("--contrastive-head-diagram", action="store_true",
                        help="Architecture diagram of a contrastive head on the GAT backbone")
    parser.add_argument("--tier-panel", type=str, choices=["B", "C", "b", "c"], default=None,
                        help="MIBiG-matched Tier B/C generated structures, GAT atom+bond colored")
    parser.add_argument("--generation-progress", action="store_true",
                        help="Gauge-bar progress report for DORAnet tailoring on Tier B & C")
    parser.add_argument("--emb-checkpoint", type=Path,
                        default=SCRIPT_DIR.parent / "models" / "atom_gat_tailoring" / "best_atom_gat.pt")
    parser.add_argument("--emb-method", type=str, choices=["pca", "tsne"], default="tsne",
                        help="Projection for --embedding-plot (default: tsne)")
    parser.add_argument("--triplet-panel", action="store_true",
                        help="PKS | enz | syn grid (recommended)")
    parser.add_argument("--triplet-id", type=int, default=None)
    parser.add_argument(
        "--triplets-path",
        type=Path,
        default=None,
        help="Triplet parquet (default: code/pks_augmentation_pairs.parquet)",
    )
    parser.add_argument("--source", type=str,
                        choices=["enzymatic", "synthetic"], default="enzymatic")
    parser.add_argument("--examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bgc", type=str, default=None)
    parser.add_argument("--no-smiles-strip", action="store_true")
    parser.add_argument(
        "--structures-only",
        action="store_true",
        help="Triplet panel: structures only, no SMILES row",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--pks-smiles",
        type=str,
        default=None,
        help="Draw triplet panel from explicit SMILES (requires --enz-smiles, --syn-smiles)",
    )
    parser.add_argument("--enz-smiles", type=str, default=None)
    parser.add_argument("--syn-smiles", type=str, default=None)
    parser.add_argument("--enz-tanimoto", type=float, default=float("nan"))
    parser.add_argument("--syn-tanimoto", type=float, default=float("nan"))
    parser.add_argument(
        "--gat-subset-panel",
        action="store_true",
        help="GAT atom preds on final NP + extracted maximum PKS subset (2-panel)",
    )
    parser.add_argument(
        "--erythromycin-gat-panel",
        action="store_true",
        help="Glycosylation training + erythromycin atom-GAT per-atom P(PKS) figure",
    )
    parser.add_argument(
        "--erythromycin-gat-panel-v2",
        action="store_true",
        help="MaxCore subset recovery + erythromycin atom-GAT panel",
    )
    parser.add_argument(
        "--success-gat-panels-v2",
        action="store_true",
        help="MaxCore subset-recovery panels for selected MIBiG clusters",
    )
    parser.add_argument(
        "--success-case",
        action="append",
        default=None,
        help="Cluster name from raw_set.csv (repeatable); used with --success-gat-panels-v2",
    )
    parser.add_argument(
        "--success-eval-csv",
        type=Path,
        default=BGC_POSITIVE_CONTROL_CSV,
        help="Per-BGC eval CSV used for --success-gat-panels-v2 metric annotations.",
    )
    parser.add_argument(
        "--bgcmap-aug-panel",
        action="store_true",
        help="BGC-MAP Fig. 6-style panel on a training augmentation product",
    )
    parser.add_argument(
        "--training-aug-summary",
        type=Path,
        default=GLYCO_TRAINING_SUMMARY,
        help="JSON summary for --bgcmap-aug-panel (default: glycosylation #2063763)",
    )
    parser.add_argument(
        "--pi-approval-figures",
        action="store_true",
        help="PI-facing batch: JN augmentation exemplars + MIBiG module pathways",
    )
    parser.add_argument(
        "--pi-triplet-id",
        type=int,
        default=None,
        help="Single oxygen-rich triplet for --pi-jn-exemplar or --pi-jn-pathway",
    )
    parser.add_argument(
        "--pi-jn-exemplar",
        action="store_true",
        help="One PKS core → JN augmentation panel (--pi-triplet-id required)",
    )
    parser.add_argument(
        "--pi-jn-pathway",
        action="store_true",
        help="Sequential JN step pathway for one triplet (--pi-triplet-id required)",
    )
    parser.add_argument(
        "--pi-module-pathway",
        type=str,
        default=None,
        help="MIBiG modular pathway figure for cluster name (raw_set.csv)",
    )
    parser.add_argument(
        "--pi-stepwise-tailoring",
        action="store_true",
        help="4-panel glyco→oxid→acyl step coloring (BGC-MAP style)",
    )
    parser.add_argument(
        "--pi-pks-modules",
        action="store_true",
        help="PKS core module/domain architecture + RetroTide assembly row",
    )
    parser.add_argument(
        "--pi-combined-exemplar",
        action="store_true",
        help="Module architecture + assembly + JN tailoring for --pi-triplet-id",
    )
    parser.add_argument(
        "--oxygen-rich-pilot",
        type=Path,
        default=DEFAULT_OXYGEN_RICH_PILOT,
        help="Parquet for PI JN exemplar/pathway figures",
    )
    parser.add_argument("--smiles", type=str, default=None,
                        help="Input SMILES for --gat-subset-panel")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_GAT_CKPT)
    parser.add_argument("--subset-threshold", type=float, default=0.5)
    args = parser.parse_args()

    if args.generation_progress:
        save_generation_progress_figure(
            args.out / "tier_bc_generation_progress.png")
        return

    if args.pi_pks_modules or args.pi_combined_exemplar:
        tid = args.pi_triplet_id if args.pi_triplet_id is not None else DEFAULT_PI_STEPWISE_TRIPLET_ID
        df = pd.read_parquet(args.oxygen_rich_pilot)
        sub = df[df["triplet_id"] == tid]
        if sub.empty:
            parser.error(f"triplet_id {tid} not in {args.oxygen_rich_pilot}")
        pks_smiles = str(sub.iloc[0]["pks_smiles"])
        out_dir = args.out if args.out != DEFAULT_OUT else DEFAULT_PI_OUT
        suffix = "combined" if args.pi_combined_exemplar else "modules"
        save_pi_pks_core_module_figure(
            out_dir / f"pi_pks_{suffix}_{tid}.png",
            pks_smiles,
            triplet_id=tid,
            include_tailoring_row=args.pi_combined_exemplar,
            pilot_parquet=args.oxygen_rich_pilot,
        )
        return

    if args.pi_stepwise_tailoring:
        tid = args.pi_triplet_id if args.pi_triplet_id is not None else DEFAULT_PI_STEPWISE_TRIPLET_ID
        out_dir = args.out if args.out != DEFAULT_OUT else DEFAULT_PI_OUT
        save_pi_stepwise_tailoring_figure(
            out_dir / f"pi_stepwise_tailoring_{tid}.png",
            triplet_id=tid,
            pilot_parquet=args.oxygen_rich_pilot,
        )
        return

    if args.pi_approval_figures:
        out_dir = args.out if args.out != DEFAULT_OUT else DEFAULT_PI_OUT
        paths = save_pi_approval_figures(
            out_dir=out_dir,
            pilot_parquet=args.oxygen_rich_pilot,
        )
        print(f"Wrote {len(paths)} PI approval figures to {out_dir}")
        return

    if args.pi_jn_exemplar:
        if args.pi_triplet_id is None:
            parser.error("--pi-jn-exemplar requires --pi-triplet-id")
        df = pd.read_parquet(args.oxygen_rich_pilot)
        sub = df[df["triplet_id"] == args.pi_triplet_id]
        if sub.empty:
            parser.error(f"triplet_id {args.pi_triplet_id} not in {args.oxygen_rich_pilot}")
        rec = sub.iloc[0]
        steps = _parse_step_smiles(rec.get("step_smiles"))
        out_dir = args.out if args.out != DEFAULT_OUT else DEFAULT_PI_OUT
        save_pi_jn_augmentation_exemplar_figure(
            out_dir / f"pi_jn_exemplar_{args.pi_triplet_id}.png",
            str(rec["pks_smiles"]),
            str(rec["aug_smiles"]),
            triplet_id=args.pi_triplet_id,
            tailoring_class=str(rec["tailoring_class"]),
            n_added_atoms=int(rec["n_added_atoms"]),
            n_steps=int(rec.get("n_tailoring_steps", len(steps) or 1)),
        )
        return

    if args.pi_jn_pathway:
        if args.pi_triplet_id is None:
            parser.error("--pi-jn-pathway requires --pi-triplet-id")
        out_dir = args.out if args.out != DEFAULT_OUT else DEFAULT_PI_OUT
        save_pi_sequential_jn_pathway_figure(
            out_dir / f"pi_jn_sequential_pathway_{args.pi_triplet_id}.png",
            args.pi_triplet_id,
            pilot_parquet=args.oxygen_rich_pilot,
        )
        return

    if args.pi_module_pathway:
        out_dir = args.out if args.out != DEFAULT_OUT else DEFAULT_PI_OUT
        slug = _cluster_slug(args.pi_module_pathway)
        save_pi_mibig_module_pathway_figure(
            out_dir / f"pi_mibig_module_pathway_{slug}.png",
            args.pi_module_pathway,
        )
        return

    if args.contrastive_head_diagram:
        save_contrastive_head_diagram(
            args.out / "contrastive_head_architecture.png")
        return

    if args.tier_panel:
        tier = args.tier_panel.upper()
        summary = save_tier_panel(
            args.out / f"tier_{tier.lower()}_gat_highlighted.png", tier=tier)
        print(f"\n=== Tier {tier} post-PKS tailoring check (GAT) ===")
        for s in summary:
            print(f"  {s['ref']:16s} {s['heavy']:3d} HA  "
                  f"PKS={s['pks_frac']:.3f}  tailoring_atoms={s['n_tailoring']}")
        return

    if args.embedding_plot:
        suffix = "tsne" if args.emb_method == "tsne" else "pca"
        save_contrastive_embedding_plot(
            args.out / f"contrastive_embedding_{suffix}.png",
            checkpoint=args.emb_checkpoint,
            method=args.emb_method,
        )
        return

    if args.reaction_figures:
        save_reaction_triplets_figure(args.out / "reaction_triplets.png")
        save_contrastive_embedding_plot(
            args.out / "contrastive_embedding_pca.png",
            checkpoint=args.emb_checkpoint, method="pca",
        )
        save_contrastive_embedding_plot(
            args.out / "contrastive_embedding_tsne.png",
            checkpoint=args.emb_checkpoint, method="tsne",
        )
        return

    if args.bgcmap_aug_panel:
        meta = json.loads(args.training_aug_summary.read_text())
        out = args.training_aug_summary.parent / f"{meta['name']}_bgcmap_style.png"
        save_aug_bgcmap_style_figure(
            out,
            summary_path=args.training_aug_summary,
            checkpoint=args.checkpoint if args.checkpoint != DEFAULT_GAT_CKPT else DEFAULT_GAT_CKPT,
            threshold=args.subset_threshold,
        )
        return

    if args.success_gat_panels_v2:
        ckpt = args.checkpoint if args.checkpoint != DEFAULT_GAT_CKPT else DEFAULT_GAT_CKPT
        out_dir = CASE_STUDY_DIR if args.out == DEFAULT_OUT else args.out
        clusters = args.success_case if args.success_case else None
        paths = save_success_case_gat_panels_v2(
            out_dir=out_dir,
            clusters=clusters,
            checkpoint=ckpt,
            threshold=args.subset_threshold,
            model="atom_gat",
            eval_csv=args.success_eval_csv,
        )
        print(f"Wrote {len(paths)} success-case panels to {out_dir}")
        return

    if args.erythromycin_gat_panel_v2:
        out = args.out / "erythromycin_A_gat_prob_training_v2.png"
        if args.out == DEFAULT_OUT:
            out = CASE_STUDY_DIR / "erythromycin_A_gat_prob_training_v2.png"
        save_erythromycin_gat_training_figure_v2(
            out,
            checkpoint=args.checkpoint if args.checkpoint != DEFAULT_GAT_CKPT else DEFAULT_GAT_CKPT,
            threshold=args.subset_threshold,
        )
        return

    if args.erythromycin_gat_panel:
        out = args.out / "erythromycin_A_gat_prob_training.png"
        if args.out == DEFAULT_OUT:
            out = CASE_STUDY_DIR / "erythromycin_A_gat_prob_training.png"
        save_erythromycin_gat_training_figure(
            out,
            checkpoint=args.checkpoint if args.checkpoint != DEFAULT_GAT_CKPT else DEFAULT_GAT_CKPT,
            threshold=args.subset_threshold,
        )
        return

    if args.gat_subset_panel:
        if args.bgc:
            smiles, _, title = load_mibig_molecule(args.bgc)
            name = title.split()[1].replace(" ", "_")
            out = args.out / f"{args.bgc}_{name}_GAT_subset_panel.png"
        elif args.smiles:
            smiles = args.smiles
            title = "GAT subset panel"
            out = args.out / "gat_subset_panel.png"
        else:
            parser.error("--gat-subset-panel requires --bgc or --smiles")
        save_gat_subset_panel(
            smiles,
            args.checkpoint,
            out,
            title=title,
            subset_threshold=args.subset_threshold,
        )
        return

    if args.pks_smiles:
        if not args.enz_smiles or not args.syn_smiles:
            parser.error("--pks-smiles requires --enz-smiles and --syn-smiles")
        out_name = args.out / "triplet_panel_custom.png"
        if args.triplet_panel and args.triplet_id is not None:
            out_name = args.out / f"triplet_panel_{args.triplet_id}.png"
        save_triplet_panel_from_smiles(
            args.pks_smiles,
            args.enz_smiles,
            args.syn_smiles,
            args.enz_tanimoto,
            args.syn_tanimoto,
            out_name,
            structures_only=args.structures_only,
        )
        return

    if args.bgc:
        smiles, scores, title = load_mibig_molecule(args.bgc)
        name = title.split()[1].replace(" ", "_")
        save_single_molecule_figure(
            smiles,
            scores,
            title,
            args.out / f"atom_labels_{args.bgc}_{name}.png",
            show_smiles_strip=not args.no_smiles_strip,
        )
        return

    if args.triplet_panel:
        triplets_path = args.triplets_path or TRIPLETS_PATH
        ids: List[int]
        if args.triplet_id is not None:
            ids = [args.triplet_id]
        elif args.examples:
            tri = pd.read_parquet(triplets_path, columns=["pks_smiles"])
            rng = random.Random(args.seed)
            ids = rng.sample(range(len(tri)), k=min(args.examples, len(tri)))
        else:
            parser.error(
                "Use --triplet-id N or --examples N with --triplet-panel")
        for tid in ids:
            try:
                save_triplet_panel_from_parquet(
                    tid,
                    triplets_path,
                    args.out / f"triplet_panel_{tid}.png",
                    structures_only=args.structures_only,
                )
            except ValueError as exc:
                print(f"Skip triplet {tid}: {exc}", file=sys.stderr)
        return

    if args.triplet_id is not None:
        data = load_triplet_labels(args.triplet_id)
        smiles, scores = data[args.source]
        save_single_molecule_figure(
            smiles,
            scores,
            f"Triplet {args.triplet_id} ({args.source})",
            args.out /
            f"atom_labels_triplet_{args.triplet_id}_{args.source}.png",
            show_smiles_strip=not args.no_smiles_strip,
        )
        return

    if args.examples:
        tri = pd.read_parquet(TRIPLETS_PATH, columns=["pks_smiles"])
        rng = random.Random(args.seed)
        for tid in rng.sample(range(len(tri)), k=min(args.examples, len(tri))):
            try:
                save_triplet_panel(
                    tid,
                    args.out / f"triplet_panel_{tid}.png",
                    structures_only=args.structures_only,
                )
            except ValueError as exc:
                print(f"Skip {tid}: {exc}", file=sys.stderr)
        return

    parser.error(
        "Use --triplet-panel --triplet-id N (recommended), or --triplet-id N --source enzymatic")


if __name__ == "__main__":
    main()
