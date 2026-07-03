#!/usr/bin/env python3
"""
Phase 2 - Wild-molecule retrobiosynthesis case study.

Take a natural-product antibiotic with a PKS core hidden under post-PKS tailoring
(glycosylation, hydroxylation, ...), use the atom-level attribution model to split
PKS-derived from tailoring atoms, extract the maximum connected PKS core, and feed
that clean core into the deterministic retrobiosynthesis stage to propose a PKS
module architecture (starter + AT/KR-DH-ER per module).

Attribution methods:
  --method supcon : 27_train_atom_supcon.py encoder + logistic probe fit on a train subset
  --method gat    : supervised atom-GAT baseline (24/25)

Outputs (under --out-dir):
  <name>_attribution.png   ClusterCAD-style NP (left) + PKS core (right), green highlight
  <name>_modules.csv       proposed module architecture
  <name>_summary.json      core SMILES, atom stats, module count, status

Usage:
  python 29_wild_retrobiosynthesis.py --name erythromycin_A --smiles "CC[C@@H]1OC(=O)..." --method gat
  python 29_wild_retrobiosynthesis.py --name erythromycin_A --smiles "..." --method supcon
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Draw, rdDepictor, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DET_DIR = PROJECT_ROOT / "deterministic_stage"
DATA_DIR = SCRIPT_DIR.parent / "data" / "atom_attribution"
DEFAULT_SUPCON = SCRIPT_DIR.parent / "models" / \
    "atom_supcon" / "best_atom_supcon.pt"
DEFAULT_GAT = SCRIPT_DIR.parent / "models" / "maxcore_gat" / "best_atom_gat.pt"
DEFAULT_OUT = SCRIPT_DIR.parent / "data" / "case_study" / "mibig"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


eval_mod = _load_module("eval_atom_attribution",
                        SCRIPT_DIR / "25_eval_atom_attribution.py")
supcon_mod = _load_module(
    "train_atom_supcon", SCRIPT_DIR / "27_train_atom_supcon.py")
probe_mod = _load_module("atom_supcon_probe_eval",
                         SCRIPT_DIR / "28_atom_supcon_probe_eval.py")

if str(DET_DIR) not in sys.path:
    sys.path.insert(0, str(DET_DIR))
pipe_mod = _load_module("predict_pipeline", DET_DIR / "predict_pipeline.py")
import ringbreaker  # noqa: E402  (from DET_DIR)


def attribute_gat(
    smiles: str, ckpt: Path, device: torch.device
) -> Tuple[np.ndarray, Chem.Mol]:
    pipe_mod._install_pathlib_shim()
    c = torch.load(ckpt, map_location=device, weights_only=False)
    model = eval_mod.AtomLevelGAT().to(device)
    model.load_state_dict(c["model_state_dict"])
    model.eval()
    return eval_mod.predict_atom_probs(model, device, smiles)


def attribute_supcon(
    smiles: str,
    ckpt: Path,
    device: torch.device,
) -> Tuple[np.ndarray, Chem.Mol]:
    model = probe_mod.load_encoder(ckpt, device)
    return probe_mod.predict_atom_probs_head(model, device, smiles)


# Muted green highlight (darker than ClusterCAD's neon #7FFF7F analog).
PKS_HIGHLIGHT_RGB = (0.34, 0.66, 0.34)
# ClusterCAD figure size (700 x 287 px at 1x). Export at DRAW_PIXEL_SCALE by scaling
# subImgSize and fixedBondLength together so RDKit fills each panel without a
# post-hoc raster upscale (which blurs bonds and atom labels).
CLUSTERCAD_WIDTH = 700
CLUSTERCAD_HEIGHT = 287
CLUSTERCAD_PANEL_WIDTH = 350
DRAW_PIXEL_SCALE = 3.0


def _prepare_2d_coords(mol: Chem.Mol) -> None:
    rdDepictor.SetPreferCoordGen(True)
    try:
        rdDepictor.Compute2DCoords(
            mol, canonOrient=True, useRingTemplateCoordGenForMacrocycles=True
        )
    except TypeError:
        rdDepictor.Compute2DCoords(mol, canonOrient=True)


def _pks_bond_indices(mol: Chem.Mol, pks_atoms: set[int]) -> List[int]:
    return [
        bond.GetIdx()
        for bond in mol.GetBonds()
        if bond.GetBeginAtomIdx() in pks_atoms and bond.GetEndAtomIdx() in pks_atoms
    ]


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


def _highlight_style(
    mol: Chem.Mol, atom_ids: set[int]
) -> Tuple[List[int], List[int], Dict[int, Tuple[float, float, float]], Dict[int, Tuple[float, float, float]]]:
    """Highlight every atom in the PKS set; heteroatom labels keep RDKit colours."""
    atoms = sorted(atom_ids)
    bonds = _pks_bond_indices(mol, atom_ids)
    atom_colors = {i: PKS_HIGHLIGHT_RGB for i in atoms}
    bond_colors = {i: PKS_HIGHLIGHT_RGB for i in bonds}
    return atoms, bonds, atom_colors, bond_colors


def _native_panel_size(n_panels: int, n_atoms: int) -> Tuple[int, int]:
    """RDKit subImgSize per panel at 1x ClusterCAD layout."""
    if n_panels >= 2:
        return CLUSTERCAD_PANEL_WIDTH, CLUSTERCAD_HEIGHT
    if n_atoms > 90:
        return CLUSTERCAD_WIDTH, 320
    return 560, 260


def _export_panel_size(n_panels: int, n_atoms: int, scale: float) -> Tuple[int, int]:
    """Panel pixel size for PNG export (layout 1x, pixels scaled)."""
    base_w, base_h = _native_panel_size(n_panels, n_atoms)
    return int(round(base_w * scale)), int(round(base_h * scale))


def _font_limits(n_atoms: int) -> Tuple[float, int, int]:
    """baseFontSize, minFontSize@1x, maxFontSize@1x — smfont labels with OH inside circles."""
    if n_atoms > 90:
        return 0.32, 5, 6
    if n_atoms > 60:
        return 0.34, 5, 7
    return 0.34, 5, 7


# Slightly undershoot nominal min/max at export scale so two-char OH fits in circles.
_SMFONT_MIN_RATIO = 14 / 15.0
_SMFONT_MAX_RATIO = 20 / 21.0


def _configure_draw_style(
    opts: rdMolDraw2D.MolDrawOptions, n_atoms: int, scale: float = 1.0
) -> None:
    """ClusterCAD-like RDKit rendering; scale bond length + pixel fonts with export DPI."""
    base_fs, min_fs, max_fs = _font_limits(n_atoms)
    opts.addStereoAnnotation = False
    opts.useBWAtomPalette = False
    opts.standardColoursForHighlightedAtoms = True
    opts.multiColourHighlightStyle = rdMolDraw2D.MultiColourHighlightStyle.CircleAndLine
    opts.continuousHighlight = True
    opts.bondLineWidth = max(2, int(round(2 * scale)))
    opts.fixedBondLength = int(round(20 * scale))
    opts.fixedScale = 0.72 if n_atoms > 60 else -1
    opts.padding = 0.05
    opts.baseFontSize = base_fs
    opts.minFontSize = max(5, int(round(min_fs * scale * _SMFONT_MIN_RATIO)))
    opts.maxFontSize = max(6, int(round(max_fs * scale * _SMFONT_MAX_RATIO)))
    opts.fillHighlights = True
    opts.atomHighlightsAreCircles = True
    opts.highlightRadius = 0.24
    opts.highlightBondWidthMultiplier = 2
    opts.scaleHighlightBondWidth = True
    opts.circleAtoms = True


def draw_attribution(
    display_smiles: str,
    lin_mol: Chem.Mol,
    probs: np.ndarray,
    threshold: float,
    core_smiles: Optional[str],
    out_png: Path,
) -> None:
    """
    ClusterCAD-style figure: cyclic natural product (left) + PKS core (right).
    Left panel: all atoms with pred >= threshold (mapped linearized → display).
    Right panel: largest connected PKS subset used for retrobiosynthesis.
    """
    n_atoms = lin_mol.GetNumAtoms()
    pks_set = {i for i in range(n_atoms) if float(probs[i]) >= threshold}

    disp_mol = Chem.MolFromSmiles(display_smiles)
    if disp_mol is None:
        disp_mol = Chem.Mol(lin_mol)

    idx_map = _map_lin_to_display(lin_mol, disp_mol)
    disp_pks = {idx_map[i] for i in pks_set if i in idx_map}

    mols: List[Chem.Mol] = []
    highlight_atoms: List[List[int]] = []
    highlight_bonds: List[List[int]] = []
    highlight_atom_colors: List[Dict[int, Tuple[float, float, float]]] = []
    highlight_bond_colors: List[Dict[int, Tuple[float, float, float]]] = []

    _prepare_2d_coords(disp_mol)
    atoms, bonds, acolors, bcolors = _highlight_style(disp_mol, disp_pks)
    mols.append(disp_mol)
    highlight_atoms.append(atoms)
    highlight_bonds.append(bonds)
    highlight_atom_colors.append(acolors)
    highlight_bond_colors.append(bcolors)

    if core_smiles:
        core_mol = Chem.MolFromSmiles(core_smiles)
        if core_mol is not None:
            _prepare_2d_coords(core_mol)
            core_atoms = set(range(core_mol.GetNumAtoms()))
            atoms, bonds, acolors, bcolors = _highlight_style(
                core_mol, core_atoms)
            mols.append(core_mol)
            highlight_atoms.append(atoms)
            highlight_bonds.append(bonds)
            highlight_atom_colors.append(acolors)
            highlight_bond_colors.append(bcolors)

    n_panels = len(mols)
    panel_w, panel_h = _export_panel_size(n_panels, n_atoms, DRAW_PIXEL_SCALE)
    drawer = rdMolDraw2D.MolDraw2DCairo(10, 10)
    _configure_draw_style(drawer.drawOptions(), n_atoms,
                          scale=DRAW_PIXEL_SCALE)

    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=n_panels,
        subImgSize=(panel_w, panel_h),
        highlightAtomLists=highlight_atoms,
        highlightBondLists=highlight_bonds,
        highlightAtomColors=highlight_atom_colors,
        highlightBondColors=highlight_bond_colors,
        drawOptions=drawer.drawOptions(),
        useSVG=False,
    )
    img.save(str(out_png))


def run_case_study(
    *,
    smiles: str,
    name: str,
    method: str = "gat",
    gat_checkpoint: Path = DEFAULT_GAT,
    supcon_checkpoint: Path = DEFAULT_SUPCON,
    threshold: float = 0.5,
    out_dir: Path = DEFAULT_OUT,
    extra_summary: Optional[Dict[str, object]] = None,
    print_modules: bool = True,
) -> Dict[str, object]:
    """Run attribution → core extraction → decompose; write PNG/CSV/JSON under ``out_dir``."""
    import pandas as pd

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    smiles = smiles.strip()

    lin = ringbreaker.prepare_for_backbone_analysis(smiles, name=name)
    lin_smiles = lin.get("smiles") or smiles

    if method == "supcon":
        probs, mol = attribute_supcon(lin_smiles, supcon_checkpoint, device)
    else:
        probs, mol = attribute_gat(lin_smiles, gat_checkpoint, device)

    core_smiles, meta = eval_mod.extract_pks_subset_smiles(
        mol, probs, threshold=threshold)
    pks_frac = float((probs >= threshold).mean())

    rows: List[Dict[str, object]] = []
    decomp_status = "no_core"
    if core_smiles:
        gat_model, gat_device, gat_eval = pipe_mod.load_gat(gat_checkpoint)
        rows, dmeta = pipe_mod.decompose_smiles(
            core_smiles, gat_model, gat_device, gat_eval,
            name=name, threshold=threshold, use_mask=False,
        )
        decomp_status = str(dmeta.get("status"))

    png = out_dir / f"{name}_attribution.png"
    draw_attribution(smiles, mol, probs, threshold, core_smiles, png)

    csv = out_dir / f"{name}_modules.csv"
    if rows:
        pd.DataFrame(rows).sort_values(
            ["module_num"], kind="stable").to_csv(csv, index=False)

    n_modules = max(0, len(rows) - 1)
    summary: Dict[str, object] = {
        "name": name,
        "method": method,
        "input_smiles": smiles,
        "linearized_smiles": lin_smiles,
        "n_atoms": int(mol.GetNumAtoms()),
        "pks_atom_fraction": pks_frac,
        "core_smiles": core_smiles,
        "core_atoms": meta.get("n_lcc_atoms"),
        "n_pks_components": meta.get("n_pks_components"),
        "decompose_status": decomp_status,
        "n_extension_modules": n_modules,
        "figure": str(png),
        "modules_csv": str(csv) if rows else None,
        "gat_checkpoint": str(gat_checkpoint),
    }
    if extra_summary:
        summary.update(extra_summary)
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    if print_modules and rows:
        print("\nProposed module architecture:")
        for r in rows:
            print(
                f"  {r['module']:<20s} AT={r['at_annotation']:<6} {r['domains']}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles", type=str, required=True)
    ap.add_argument("--name", type=str, default="wild_molecule")
    ap.add_argument("--method", choices=["gat", "supcon"], default="gat")
    ap.add_argument("--supcon-checkpoint", type=Path, default=DEFAULT_SUPCON)
    ap.add_argument("--gat-checkpoint", type=Path, default=DEFAULT_GAT)
    ap.add_argument("--probe-train-molecules", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    run_case_study(
        smiles=args.smiles,
        name=args.name,
        method=args.method,
        gat_checkpoint=args.gat_checkpoint,
        supcon_checkpoint=args.supcon_checkpoint,
        threshold=args.threshold,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
