"""
Visualize atom-attribution training augmentations in v1 case-study style.

Each figure is a two-panel ClusterCAD-like render plus a provenance caption:
  left  — PKS core (green = reactive attachment site only)
  right — augmented product (green = tailoring decoration + attachment interface)

Highlights mark atoms/bonds involved in the post-PKS tailoring step, not the
full PKS backbone. Caption records the tailoring sequence, JN3604IMT rule IDs,
and representative UniProt enzyme IDs from the rules TSV Comments column.

Usage:
    python 30_visualize_training_augmentations.py --curated
    python 30_visualize_training_augmentations.py \\
        --parquet ../data/processed/pks_glycosylation_augmentations.parquet \\
        --triplet-id 2063763
    python 30_visualize_training_augmentations.py \\
        --medium-realizability \\
        --parquet ../data/processed/pks_stacked_augmentations.parquet \\
        --n-per-class 2 --out-dir ../data/case_study/realizability_medium
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

from atom_label_io import mcs_search, pks_precursor_atoms
from enzyme_retrieval import (
    load_enzyme_index,
    load_jn_rule_index,
    resolve_jn_refs_for_row,
)
import tailoring_realizability as tr

SCRIPT_DIR = Path(__file__).resolve().parent
_tp_spec = importlib.util.spec_from_file_location(
    "tailoring_plausibility", SCRIPT_DIR / "tailoring_plausibility.py"
)
_tp_mod = importlib.util.module_from_spec(_tp_spec)
assert _tp_spec.loader is not None
_tp_spec.loader.exec_module(_tp_mod)
DATA_DIR = SCRIPT_DIR.parent / "data"
DEFAULT_OUT = DATA_DIR / "case_study" / "training_aug"
JN_TSV = DATA_DIR / "processed" / "JN3604IMT_tailoring_rules.tsv"

JN_COFACTOR_TOKENS = (
    "GLUCOSYL_DONOR_CoF",
    "GLUCOSYL_ACCEPTOR_CoF",
    "METHYL_DONOR_CoF",
    "METHYL_ACCEPTOR_CoF",
    "SULFATE_DONOR_CoF",
    "SULFATE_ACCEPTOR_CoF",
    "PRENYL_DONOR_CoF",
    "PRENYL_ACCEPTOR_CoF",
    "ACETYL-COA",
    "FORMYL_DONOR_CoF",
    "FORMYL_ACCEPTOR_CoF",
    "NAD_CoF",
    "NADH_CoF",
    "FAD_CoF",
    "FADH2_CoF",
    "HBr",
    "HCl",
    "Br",
    "Cl",
)

BIOMIMETIC_PROVENANCE: Dict[str, Dict[str, Any]] = {
    "glycosylation": {
        "generator": "02b_generate_glycosylation_augmentations.py",
        "mechanism": "O-glycosidic condensation (aglycone–O — sugar anomeric C, −H₂O)",
        "enzyme_family": "glycosyltransferases (GT)",
        "jn_cofactors": ["GLUCOSYL_DONOR_CoF", "GLUCOSYL_ACCEPTOR_CoF"],
        "jn_note": (
            "Biomimetic sugar library; JN glucosyl operators are scaffold-locked and "
            "do not fire on novel PKS aglycones"
        ),
    },
    "halogenation": {
        "generator": "02c_generate_halogenation_augmentations.py",
        "mechanism": "C–H halogenation (Cl/Br) at aromatic, α-carbonyl, or allylic sites",
        "enzyme_family": "halogenases (FADH₂-dependent, radical SAM)",
        "jn_cofactors": ["HBr", "HCl"],
        "jn_note": "Biomimetic site SMARTS; JN halogen rules used on the DORAnet path",
    },
    "acylation": {
        "generator": "02e_generate_acylation_augmentations.py",
        "mechanism": "O- or N-acylation with acetate / propionate / malonate fragments",
        "enzyme_family": "acyltransferases (AT)",
        "jn_cofactors": ["ACETYL-COA"],
        "jn_note": "Biomimetic acyl fragments via ACETYL-COA rules on the DORAnet path",
    },
    "stacked": {
        "generator": "02d_generate_stacked_augmentations.py",
        "mechanism": "Sequential post-PKS tailoring (composed single-step edits)",
        "enzyme_family": "multi-enzyme tailoring cascade",
        "jn_cofactors": ["METHYL_DONOR_CoF", "HBr", "GLUCOSYL_DONOR_CoF"],
        "jn_note": "Each step maps to a JN cofactor class; order encoded in tailoring_class",
    },
}

EDIT_CLASS_COFACTORS: Dict[str, List[str]] = {
    "halogenation": ["HBr", "HCl"],
    "glycosylation": ["GLUCOSYL_DONOR_CoF", "GLUCOSYL_ACCEPTOR_CoF"],
    "methylation": ["METHYL_DONOR_CoF"],
    "o_methylation": ["METHYL_DONOR_CoF"],
    "c_methylation": ["METHYL_DONOR_CoF"],
    "acylation": ["ACETYL-COA"],
    "sulfation": ["SULFATE_DONOR_CoF", "SULFATE_ACCEPTOR_CoF"],
    "oxidation": ["NAD_CoF", "FAD_CoF", "O2"],
    "prenylation": ["PRENYL_DONOR_CoF", "PRENYL_ACCEPTOR_CoF"],
    "decoration": ["GLUCOSYL_DONOR_CoF", "PRENYL_DONOR_CoF"],
    "other_medium": ["METHYL_DONOR_CoF", "NAD_CoF"],
    "aromatic": ["HBr", "HCl"],
    "alpha_carbonyl": ["HBr", "HCl"],
    "allylic": ["HBr", "HCl"],
    "acetate": ["ACETYL-COA"],
    "propionate": ["ACETYL-COA"],
    "malonate": ["ACETYL-COA"],
    "maleamate": ["ACETYL-COA"],
    "malonate_methyl": ["ACETYL-COA"],
}

STEP_MECHANISMS: Dict[str, str] = {
    "glycosylation": "O-glycosidic sugar attachment",
    "halogenation": "C–H halogenation",
    "c_methylation": "C-methylation",
    "o_methylation": "O-methylation",
    "methylation": "methylation",
    "acylation": "acyl transfer",
    "oxidation": "oxidation / reduction",
    "sulfation": "sulfate transfer",
    "aromatic": "aromatic halogenation",
    "alpha_carbonyl": "α-carbonyl halogenation",
    "allylic": "allylic halogenation",
    "acetate": "acetate acylation",
    "propionate": "propionate acylation",
    "malonate": "malonate acylation",
}

CURATED_PARQUETS: List[Tuple[str, Path]] = [
    ("glycosylation", DATA_DIR / "processed" / "pks_glycosylation_augmentations.parquet"),
    ("halogenation", DATA_DIR / "processed" / "pks_halogenation_augmentations.parquet"),
    ("acylation", DATA_DIR / "processed" / "pks_acylation_augmentations.parquet"),
    ("stacked", DATA_DIR / "processed" / "pks_stacked_augmentations.parquet"),
    ("sequential", DATA_DIR / "processed" / "pks_sequential_tier_b_natprod_augmentations.parquet"),
    ("enzymatic_tailoring", DATA_DIR / "processed" / "pks_tailoring_augmentations.parquet"),
]


def _load_retro_draw() -> Any:
    spec = importlib.util.spec_from_file_location(
        "retro_viz", SCRIPT_DIR / "29_wild_retrobiosynthesis.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_retro = _load_retro_draw()
_SULFATE_PAT = Chem.MolFromSmarts("OS(=O)(=O)")
_HALOGEN_PAT = Chem.MolFromSmarts("[Cl,Br,I,F]")
_OMETHYL_PAT = Chem.MolFromSmarts("[OX2]([CH3])C")
_AMIDE_ACYL_PAT = Chem.MolFromSmarts("[NX3]C(=O)")
_configure_draw_style = _retro._configure_draw_style
_export_panel_size = _retro._export_panel_size
_prepare_2d_coords = _retro._prepare_2d_coords
_highlight_style = _retro._highlight_style
PKS_HIGHLIGHT_RGB = _retro.PKS_HIGHLIGHT_RGB
DRAW_PIXEL_SCALE = _retro.DRAW_PIXEL_SCALE
TAILORING_HIGHLIGHT_RGB = (0.91, 0.42, 0.64)


def _classify_tailoring_edit(core_mol: Chem.Mol, aug_mol: Chem.Mol, n_added: int) -> str:
    if _HALOGEN_PAT and aug_mol.HasSubstructMatch(_HALOGEN_PAT):
        if not core_mol.HasSubstructMatch(_HALOGEN_PAT):
            return "halogenation"
    if _AMIDE_ACYL_PAT and aug_mol.HasSubstructMatch(_AMIDE_ACYL_PAT):
        if not core_mol.HasSubstructMatch(_AMIDE_ACYL_PAT):
            return "acylation"
    if _OMETHYL_PAT:
        core_om = len(core_mol.GetSubstructMatches(_OMETHYL_PAT))
        aug_om = len(aug_mol.GetSubstructMatches(_OMETHYL_PAT))
        if aug_om > core_om and n_added <= 2:
            return "o_methylation"
    core_o = sum(1 for a in core_mol.GetAtoms() if a.GetAtomicNum() == 8)
    aug_o = sum(1 for a in aug_mol.GetAtoms() if a.GetAtomicNum() == 8)
    if aug_o > core_o and n_added <= 3:
        return "oxidation"
    if n_added <= 2:
        return "methylation"
    if n_added <= 6:
        return "other_medium"
    if _tp_mod.is_new_glycosylation(core_mol, aug_mol):
        return "glycosylation"
    if _tp_mod.is_new_prenylation(core_mol, aug_mol):
        return "prenylation"
    return "decoration"


def _caption_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _core_atom_count(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumAtoms() if mol is not None else 0


def mcs_atom_maps(
    core_mol: Chem.Mol, aug_mol: Chem.Mol
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Return (aug_idx → core_idx, core_idx → aug_idx) via MCS."""
    _, smarts = mcs_search(core_mol, aug_mol, False)
    if smarts is None:
        return {}, {}
    core_match = core_mol.GetSubstructMatch(smarts)
    aug_match = aug_mol.GetSubstructMatch(smarts)
    if not core_match or len(core_match) != len(aug_match):
        return {}, {}
    aug_to_core = {aug_match[i]: core_match[i] for i in range(len(core_match))}
    core_to_aug = {core_match[i]: aug_match[i] for i in range(len(core_match))}
    return aug_to_core, core_to_aug


def tailoring_reaction_sites(
    core_mol: Chem.Mol, aug_mol: Chem.Mol
) -> Tuple[Set[int], Set[int]]:
    """
    Atoms responsible for the tailoring outcome.

    On the augmented product: all tailoring-added atoms plus PKS interface atoms
    that bond to them. On the core: MCS-mapped attachment sites only.
    """
    pks_atoms = pks_precursor_atoms(core_mol, aug_mol)
    tailoring_atoms = set(range(aug_mol.GetNumAtoms())) - pks_atoms

    interface_on_aug: Set[int] = set()
    for bond in aug_mol.GetBonds():
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()
        if (a in pks_atoms) != (b in pks_atoms):
            interface_on_aug.add(a)
            interface_on_aug.add(b)

    aug_highlight = tailoring_atoms | interface_on_aug

    aug_to_core, _ = mcs_atom_maps(core_mol, aug_mol)
    core_highlight: Set[int] = set()
    for idx in interface_on_aug:
        if idx in pks_atoms and idx in aug_to_core:
            core_highlight.add(aug_to_core[idx])

    return core_highlight, aug_highlight


def _stacked_intermediate_smiles(
    core_mol: Chem.Mol,
    aug_mol: Chem.Mol,
    tailoring_class: str,
) -> Optional[str]:
    """Best step-1 intermediate SMILES on the path core → final for stacked rows."""
    if "+" not in tailoring_class:
        return None
    step1_class = tailoring_class.rsplit("+", 1)[0].strip()
    if not step1_class:
        return None
    stacked_spec = importlib.util.spec_from_file_location(
        "stacked_aug", SCRIPT_DIR / "02d_generate_stacked_augmentations.py"
    )
    stacked_mod = importlib.util.module_from_spec(stacked_spec)
    assert stacked_spec.loader is not None
    stacked_spec.loader.exec_module(stacked_mod)
    import random

    rng = random.Random(0)
    core_smiles = Chem.MolToSmiles(core_mol)
    intermediates = stacked_mod.step1_products(core_smiles, step1_class, 24, rng)
    best_inter: Optional[str] = None
    best_n = -1
    for inter_smiles in intermediates:
        inter_mol = Chem.MolFromSmiles(inter_smiles)
        if inter_mol is None:
            continue
        n_mapped = len(pks_precursor_atoms(inter_mol, aug_mol))
        if n_mapped > best_n:
            best_n = n_mapped
            best_inter = inter_smiles
    return best_inter


def _step_tailoring_atoms(
    substrate_mol: Chem.Mol, product_mol: Chem.Mol
) -> Set[int]:
    """Atoms in product that are not part of the PKS substrate scaffold."""
    substrate_atoms = pks_precursor_atoms(substrate_mol, product_mol)
    return set(range(product_mol.GetNumAtoms())) - substrate_atoms


def _last_step_tailoring_atoms(
    core_mol: Chem.Mol,
    aug_mol: Chem.Mol,
    tailoring_class: str,
) -> Optional[Set[int]]:
    """Atoms added in the final step of a stacked tailoring_class (e.g. glycosylation)."""
    inter_smiles = _stacked_intermediate_smiles(core_mol, aug_mol, tailoring_class)
    if inter_smiles is None:
        return None
    inter_mol = Chem.MolFromSmiles(inter_smiles)
    if inter_mol is None:
        return None
    return _step_tailoring_atoms(inter_mol, aug_mol)


def _pks_tailoring_highlight_style(
    mol: Chem.Mol,
    pks_atoms: Set[int],
    tailoring_atoms: Set[int],
) -> Tuple[
    List[int],
    List[int],
    Dict[int, Tuple[float, float, float]],
    Dict[int, Tuple[float, float, float]],
]:
    """Dual-color highlight: PKS core (green) vs post-PKS tailoring (pink) on the product."""
    atom_colors: Dict[int, Tuple[float, float, float]] = {}
    for idx in pks_atoms:
        atom_colors[idx] = PKS_HIGHLIGHT_RGB
    for idx in tailoring_atoms:
        atom_colors[idx] = TAILORING_HIGHLIGHT_RGB
    atoms = sorted(atom_colors)
    bond_idxs: List[int] = []
    bond_colors: Dict[int, Tuple[float, float, float]] = {}
    for bond in mol.GetBonds():
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()
        if a not in atom_colors and b not in atom_colors:
            continue
        bond_idxs.append(bond.GetIdx())
        ca = atom_colors.get(a, TAILORING_HIGHLIGHT_RGB)
        cb = atom_colors.get(b, TAILORING_HIGHLIGHT_RGB)
        bond_colors[bond.GetIdx()] = (
            ca if ca == cb else TAILORING_HIGHLIGHT_RGB
        )
    return atoms, bond_idxs, atom_colors, bond_colors


def _methylation_event_from_smarts(reactants: str, smarts: str) -> Optional[str]:
    """Delegate to enzyme_retrieval for SMARTS-based O/C/N classification."""
    from enzyme_retrieval import _methylation_event_from_smarts as _er_methyl

    return _er_methyl(reactants, smarts)


def _rule_edit_class(reactants: str, smarts: str) -> Optional[str]:
    from enzyme_retrieval import rule_edit_class

    return rule_edit_class(reactants, smarts)


def _resolve_step_edit_class(step: str, row: pd.Series) -> str:
    step = step.strip()
    if step in (
        "c_methylation", "o_methylation", "n_methylation",
        "glycosylation", "halogenation", "acylation", "sulfation", "oxidation",
    ):
        return step
    if step == "methylation":
        inferred = infer_edit_class(
            str(row["pks_smiles"]),
            str(row["aug_smiles"]),
            int(row.get("n_added_atoms", 0)),
        )
        if inferred in ("c_methylation", "o_methylation", "n_methylation"):
            return inferred
    return step



def _sample_jn_refs_for_row(
    row: pd.Series, jn_index: Dict[str, List[Dict[str, Any]]]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    pathway_rules = row.get("pathway_rules")
    if pathway_rules is not None and not isinstance(pathway_rules, list):
        pathway_rules = list(pathway_rules)
    return resolve_jn_refs_for_row(
        str(row["pks_smiles"]),
        str(row["aug_smiles"]),
        str(row.get("tailoring_class", "") or ""),
        jn_index,
        pathway_rules=pathway_rules,
        enzyme_index=load_enzyme_index(),
    )



def infer_edit_class(pks_smiles: str, aug_smiles: str, n_added: int) -> str:
    core = Chem.MolFromSmiles(pks_smiles)
    aug = Chem.MolFromSmiles(aug_smiles)
    if core is None or aug is None:
        return "unknown"
    if _SULFATE_PAT and aug.HasSubstructMatch(_SULFATE_PAT):
        if not core.HasSubstructMatch(_SULFATE_PAT):
            return "sulfation"
    return _classify_tailoring_edit(core, aug, n_added)


def enrich_row(row: pd.Series) -> pd.Series:
    row = row.copy()
    if _tp_mod.is_implausible_tailoring_smiles(
        str(row["pks_smiles"]),
        str(row["aug_smiles"]),
        int(row.get("n_added_atoms", 0)) if pd.notna(row.get("n_added_atoms")) else None,
    ):
        row["_implausible_tailoring"] = True
        return row
    row["_implausible_tailoring"] = False
    source = str(row.get("source", ""))
    if source in BIOMIMETIC_PROVENANCE and source != "stacked":
        if pd.isna(row.get("tailoring_class")) or not str(row.get("tailoring_class", "")).strip():
            row["tailoring_class"] = source
        return row
    if pd.isna(row.get("tailoring_class")) or not str(row.get("tailoring_class", "")).strip():
        row["tailoring_class"] = infer_edit_class(
            str(row["pks_smiles"]),
            str(row["aug_smiles"]),
            int(row.get("n_added_atoms", 0)),
        )
    return row


def provenance_for_row(
    row: pd.Series, jn_index: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, Any]:
    source = str(row.get("source", "unknown"))
    tailoring_class = str(row.get("tailoring_class", "") or "")
    n_added = int(row.get("n_added_atoms", 0))

    out: Dict[str, Any] = {
        "source": source,
        "tailoring_class": tailoring_class or None,
        "n_added_atoms": n_added,
        "triplet_id": (
            int(row["triplet_id"])
            if "triplet_id" in row and pd.notna(row["triplet_id"])
            else None
        ),
        "labeling": (
            "Green = tailoring decoration + PKS attachment site "
            "(not full PKS backbone)"
        ),
    }

    if source in BIOMIMETIC_PROVENANCE:
        bio = BIOMIMETIC_PROVENANCE[source]
        out["generator"] = bio["generator"]
        out["mechanism"] = bio["mechanism"]
        out["enzyme_family"] = bio["enzyme_family"]
        out["jn_note"] = bio["jn_note"]
        cofactors = list(bio["jn_cofactors"])
        if tailoring_class and tailoring_class in EDIT_CLASS_COFACTORS:
            cofactors = EDIT_CLASS_COFACTORS[tailoring_class]
        elif "+" in tailoring_class:
            cofactors = []
            for step in tailoring_class.split("+"):
                cofactors.extend(EDIT_CLASS_COFACTORS.get(step.strip(), []))
        out["jn_cofactor_analog"] = list(dict.fromkeys(cofactors))
        refs, retrieval = _sample_jn_refs_for_row(row, jn_index)
        out["jn_rule_samples"] = refs
        out["enzyme_retrieval"] = retrieval
    elif source == "enzymatic_tailoring":
        out["generator"] = "02_generate_PKS_augmentations.py"
        out["mechanism"] = (
            f"DORAnet forward expansion on JN3604IMT tailoring ruleset "
            f"({tailoring_class or 'unknown'} edit)"
        )
        cofactors = EDIT_CLASS_COFACTORS.get(
            tailoring_class, ["METHYL_DONOR_CoF", "NAD_CoF"]
        )
        out["jn_ruleset"] = "JN3604IMT_tailoring_rules.tsv (PKS_TAILORING cofactor filter)"
        out["jn_cofactors"] = cofactors
        refs, retrieval = _sample_jn_refs_for_row(row, jn_index)
        out["jn_rule_samples"] = refs
        out["enzyme_retrieval"] = retrieval
    else:
        out["generator"] = None
        out["mechanism"] = "unknown augmentation source"

    enzymes: List[str] = []
    for ref in out.get("jn_rule_samples", []):
        enzymes.extend(ref.get("enzymes", []))
    out["sample_uniprot_ids"] = enzymes[:10]
    return out


def _humanize(label: str) -> str:
    return label.replace("_", " ").replace("+", " → ")


def _step_mechanism(step: str) -> str:
    return STEP_MECHANISMS.get(step, step.replace("_", " "))


def build_caption_lines(
    prov: Dict[str, Any],
    tclass: str,
    source: str,
    n_core: int,
    n_tailoring: int,
    n_highlight_core: int,
    n_highlight_aug: int,
    product_decomposition: bool = False,
    n_pks_on_product: int = 0,
    n_tailor_on_product: int = 0,
    tailoring_scope: str = "all",
) -> List[str]:
    label = tclass if tclass not in ("", "example", "nan", "None") else source
    if source == "stacked" and "+" in tclass:
        highlight_line = (
            "Highlight: 3-panel cascade — green = PKS core; "
            "pink = step-1 tailoring (panel 2) then step-2 tailoring (panel 3)"
        )
    elif product_decomposition:
        scope_note = (
            "glycosylation step"
            if tailoring_scope == "last_step"
            else "post-PKS tailoring"
        )
        highlight_line = (
            f"Highlight: product — {n_pks_on_product} PKS core atom(s) (green); "
            f"{n_tailor_on_product} {scope_note} atom(s) (pink)"
        )
    else:
        highlight_line = (
            f"Highlight: {n_highlight_core} core attachment site(s) | "
            f"{n_highlight_aug} product atom(s) in tailoring decoration + interface"
        )
    lines: List[str] = [
        f"Post-PKS tailoring: {_humanize(label)}",
        highlight_line,
        "",
        "Sequence:",
        f"  (1) PKS core — {n_core} heavy atoms; green = reactive site for tailoring",
    ]

    if source == "stacked" and "+" in tclass:
        steps = [s.strip() for s in tclass.split("+") if s.strip()]
        for i, step in enumerate(steps, start=2):
            lines.append(f"  ({i}) {_step_mechanism(step)} — see panel {i}")
        lines.append(
            f"  ({len(steps) + 2}) final product (+{n_tailoring} tailoring atoms vs core)"
        )
    else:
        mech = prov.get("mechanism", "")
        lines.append(f"  (2) {mech}")
        lines.append(
            f"  → product (+{n_tailoring} tailoring atoms); "
            "green = added decoration + bond to core"
        )

    lines.append("")
    lines.append(f"Training generator: {prov.get('generator', 'N/A')}")
    if prov.get("enzyme_family"):
        lines.append(f"Enzyme family: {prov['enzyme_family']}")

    rules = prov.get("jn_rule_samples", [])
    if rules:
        lines.append(
            "JN3604IMT rule origin (scaffold-ranked from tailoring rules TSV):"
        )
        for ref in rules:
            cof = ref.get("cofactor", "")
            rule = ref["rule"]
            enzymes = ", ".join(ref.get("enzymes", [])[:5])
            step = ref.get("step", ref.get("edit_class", ""))
            step_note = f" [{step}]" if step else ""
            suffix = f", cofactor {cof}" if cof else ""
            rscaf = ref.get("rule_scaffold")
            if rscaf:
                suffix += f", rule scaffold {rscaf}"
            lines.append(f"  • {rule}{step_note}{suffix} — enzymes: {enzymes}")
            tiers = ref.get("retrieval_tiers", {})
            level = tiers.get("retrieval_level")
            if level is not None:
                lines.append(f"      retrieval level L{level}/3")
            for note in tiers.get("notes", []):
                lines.append(f"      note: {note}")
    elif prov.get("jn_ruleset"):
        lines.append(f"Ruleset: {prov['jn_ruleset']}")

    retrieval = prov.get("enzyme_retrieval", {})
    overall = retrieval.get("overall_retrieval_level")
    if overall is not None:
        lines.append(
            f"Overall enzyme retrieval: L{overall}/3 "
            "(L1=cofactor, L2=reaction center, L3=scaffold-aware)"
        )

    if prov.get("jn_note"):
        lines.append(f"Note: {prov['jn_note']}")

    return lines


def append_realizability_caption_lines(
    lines: List[str],
    report: Dict[str, Any],
) -> List[str]:
    """Append chemistry-first realizability audit (independent of JN enzyme lists)."""
    out = list(lines)
    out.append("")
    out.append("Biological realizability audit (chemistry-first, not JN enzyme IDs):")
    out.append(f"  Verdict: {report['verdict']}")
    out.append(f"  {report['verdict_reason']}")
    cascade = report.get("cascade", {})
    out.append(
        f"  Cascade precedent: {cascade.get('sequence_precedent', '—')} · "
        f"scaffold: {cascade.get('final_scaffold_family', '—')} "
        f"({cascade.get('scaffold_precedent', '—')} NP precedent)"
    )
    if cascade.get("precedent_products"):
        out.append(
            "  Related NPs: "
            + "; ".join(str(p) for p in cascade["precedent_products"][:3])
        )
    for i, step in enumerate(report.get("steps", []), 1):
        fams = step.get("enzyme_families", [])
        fam_names = ", ".join(f["name"].split("(")[0].strip() for f in fams[:2])
        out.append(
            f"  Step {i} ({step['edit_class']}): chemistry {step['chemistry_score']}, "
            f"enzyme support {step['enzyme_family_support']}, "
            f"PKS precedent {step['pks_precedent']}"
        )
        if fam_names:
            out.append(f"      families: {fam_names}")
    return out


def pick_medium_realizability_rows(
    df: pd.DataFrame,
    per_class: int = 2,
    seed: int = 0,
    max_tries_per_class: int = 400,
    include_triplet_ids: Optional[Sequence[int]] = None,
) -> List[Tuple[pd.Series, Dict[str, Any]]]:
    """Sample rows with MEDIUM tailoring-realizability verdict, stratified by class."""
    work = df.copy()
    if "tailoring_class" not in work.columns:
        raise ValueError("parquet missing tailoring_class column")

    picks: List[Tuple[pd.Series, Dict[str, Any]]] = []
    seen_ids: Set[int] = set()

    if include_triplet_ids:
        for tid in include_triplet_ids:
            if "triplet_id" not in work.columns:
                break
            match = work[work["triplet_id"] == tid]
            if match.empty:
                continue
            row = match.iloc[0]
            report = tr.evaluate_cascade(
                str(row["pks_smiles"]),
                str(row["aug_smiles"]),
                str(row["tailoring_class"]),
            )
            if report["verdict"] == "MEDIUM":
                picks.append((row, report))
                seen_ids.add(int(tid))

    rng = random.Random(seed)
    classes = sorted(work["tailoring_class"].dropna().unique())
    for tclass in classes:
        sub = work[work["tailoring_class"] == tclass]
        if sub.empty:
            continue
        found = 0
        tries = 0
        indices = list(sub.index)
        rng.shuffle(indices)
        for idx in indices:
            if found >= per_class:
                break
            if tries >= max_tries_per_class:
                break
            tries += 1
            row = sub.loc[idx]
            tid = row.get("triplet_id")
            if pd.notna(tid) and int(tid) in seen_ids:
                continue
            report = tr.evaluate_cascade(
                str(row["pks_smiles"]),
                str(row["aug_smiles"]),
                str(row["tailoring_class"]),
            )
            if report["verdict"] != "MEDIUM":
                continue
            picks.append((row, report))
            if pd.notna(tid):
                seen_ids.add(int(tid))
            found += 1
    return picks


def render_realizability_row(
    row: pd.Series,
    report: Dict[str, Any],
    out_dir: Path,
    jn_index: Dict[str, List[Dict[str, Any]]],
    name: Optional[str] = None,
) -> Tuple[Path, Path]:
    """Render stacked cascade figure with realizability caption."""
    row = enrich_row(row)
    source = str(row.get("source", "aug"))
    tclass = str(row.get("tailoring_class", "") or source)
    tid = row.get("triplet_id")
    verdict = report.get("verdict", "unknown")
    stem = name or _slug(
        f"medium_{verdict}_{tclass}_{tid if pd.notna(tid) else 'row'}"
    )
    out_dir = out_dir.resolve()
    png = out_dir / f"{stem}.png"
    summary_path = out_dir / f"{stem}_summary.json"

    prov = provenance_for_row(row, jn_index)
    core_mol = Chem.MolFromSmiles(str(row["pks_smiles"]))
    aug_mol = Chem.MolFromSmiles(str(row["aug_smiles"]))
    if core_mol is None or aug_mol is None:
        raise ValueError("Invalid SMILES in augmentation row")

    core_hi, aug_hi = tailoring_reaction_sites(core_mol, aug_mol)
    n_core = core_mol.GetNumAtoms()
    pks_atoms = pks_precursor_atoms(core_mol, aug_mol)
    n_tailoring = aug_mol.GetNumAtoms() - len(pks_atoms)
    use_cascade = source == "stacked" and "+" in tclass

    caption = build_caption_lines(
        prov,
        tclass,
        source,
        n_core,
        n_tailoring,
        len(core_hi),
        len(aug_hi),
        product_decomposition=use_cascade,
        n_pks_on_product=len(pks_atoms),
        n_tailor_on_product=n_tailoring,
        tailoring_scope="all",
    )
    caption = append_realizability_caption_lines(caption, report)

    counts = draw_training_augmentation(
        str(row["pks_smiles"]),
        str(row["aug_smiles"]),
        caption,
        png,
        product_decomposition=use_cascade,
        tailoring_scope="all",
        tailoring_class=tclass,
    )

    inter_smiles = None
    if use_cascade:
        inter_smiles = _stacked_intermediate_smiles(core_mol, aug_mol, tclass)

    data_root = DATA_DIR.parent.resolve()
    summary = {
        "name": stem,
        "pks_smiles": str(row["pks_smiles"]),
        "aug_smiles": str(row["aug_smiles"]),
        "figure": str(png.relative_to(data_root)),
        "caption": caption,
        "realizability": report,
        **counts,
        **prov,
    }
    if inter_smiles:
        summary["intermediate_smiles"] = inter_smiles
    summary_path.write_text(json.dumps(summary, indent=2))
    return png, summary_path


def run_medium_realizability_panels(
    parquet_path: Path,
    out_dir: Path,
    n_per_class: int = 2,
    seed: int = 0,
    include_triplet_ids: Optional[Sequence[int]] = None,
) -> List[Path]:
    """Generate case-study figures for MEDIUM realizability candidates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(parquet_path)
    jn_index = load_jn_rule_index()
    picks = pick_medium_realizability_rows(
        df,
        per_class=n_per_class,
        seed=seed,
        include_triplet_ids=include_triplet_ids,
    )
    if not picks:
        print("No MEDIUM realizability candidates found.", flush=True)
        return []

    written: List[Path] = []
    for row, report in picks:
        png, _ = render_realizability_row(row, report, out_dir, jn_index)
        written.append(png)
        tid = row.get("triplet_id")
        tc = row.get("tailoring_class")
        print(
            f"  wrote {png.name} (triplet {tid}, {tc}, {report['verdict']})",
            flush=True,
        )
    return written


def _wrap_caption_line(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    if not text:
        return [""]
    words = text.split()
    if not words:
        return [text]
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        box = draw.textbbox((0, 0), trial, font=font)
        if box[2] - box[0] <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _as_pil_rgb(img: Any) -> Image.Image:
    """Normalize RDKit/Jupyter draw output to a loaded PIL RGB image."""
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    data: Optional[bytes] = None
    if isinstance(img, (bytes, bytearray)):
        data = bytes(img)
    else:
        raw = getattr(img, "data", None)
        if isinstance(raw, (bytes, bytearray)):
            data = bytes(raw)
    if data is not None:
        return Image.open(BytesIO(data)).convert("RGB")
    raise TypeError(
        f"Expected PIL Image or PNG bytes, got {type(img).__name__}"
    )


def _mols_to_grid_pil(mols: Sequence[Chem.Mol], **kwargs: Any) -> Image.Image:
    """Draw a molecule grid as PIL, bypassing Jupyter's IPythonConsole wrapper."""
    grid_draw = getattr(Draw, "_MolsToGridImageSaved", Draw.MolsToGridImage)
    return _as_pil_rgb(
        grid_draw(
            list(mols),
            useSVG=False,
            returnPNG=False,
            **kwargs,
        )
    )


def composite_with_caption(
    structure: Image.Image,
    caption_lines: Sequence[str],
    out_png: Path,
    font_size: int = 16,
    margin: int = 24,
    line_gap: int = 6,
) -> None:
    structure = _as_pil_rgb(structure)
    font = _caption_font(font_size)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    line_height = probe.textbbox((0, 0), "Ag", font=font)[3]
    max_text_w = max(structure.width - 2 * margin, 400)

    wrapped: List[str] = []
    for raw in caption_lines:
        if raw.startswith("  "):
            indent = "  "
            body = raw[2:]
            for part in _wrap_caption_line(probe, body, font, max_text_w - 24):
                wrapped.append(indent + part if part else "")
        else:
            wrapped.extend(_wrap_caption_line(probe, raw, font, max_text_w))

    caption_h = len(wrapped) * (line_height + line_gap) + margin
    canvas_h = structure.height + caption_h + margin
    canvas_w = max(structure.width, max_text_w + 2 * margin)
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    x_off = (canvas_w - structure.width) // 2
    canvas.paste(structure, (x_off, 0))

    draw = ImageDraw.Draw(canvas)
    y = structure.height + margin // 2
    for line in wrapped:
        draw.text((margin, y), line, fill=(20, 20, 20), font=font)
        y += line_height + line_gap

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_png))


def draw_training_augmentation(
    pks_smiles: str,
    aug_smiles: str,
    caption_lines: Sequence[str],
    out_png: Path,
    product_decomposition: bool = False,
    tailoring_scope: str = "all",
    tailoring_class: str = "",
) -> Dict[str, int]:
    core_mol = Chem.MolFromSmiles(pks_smiles)
    aug_mol = Chem.MolFromSmiles(aug_smiles)
    if core_mol is None or aug_mol is None:
        raise ValueError("Invalid SMILES for core or augmented product")

    stacked_steps = [
        s.strip() for s in tailoring_class.split("+") if s.strip()
    ] if "+" in tailoring_class else []
    inter_smiles = (
        _stacked_intermediate_smiles(core_mol, aug_mol, tailoring_class)
        if len(stacked_steps) >= 2
        else None
    )
    inter_mol = Chem.MolFromSmiles(inter_smiles) if inter_smiles else None
    use_cascade = (
        product_decomposition
        and inter_mol is not None
        and len(stacked_steps) >= 2
    )

    core_highlight, aug_highlight = tailoring_reaction_sites(core_mol, aug_mol)
    n_core = core_mol.GetNumAtoms()
    n_aug = aug_mol.GetNumAtoms()
    pks_atoms = pks_precursor_atoms(core_mol, aug_mol)
    n_tailoring = n_aug - len(pks_atoms)
    all_tailoring_atoms = set(range(n_aug)) - pks_atoms
    product_tailoring_atoms = all_tailoring_atoms
    if product_decomposition and tailoring_scope == "last_step":
        last_step = _last_step_tailoring_atoms(core_mol, aug_mol, tailoring_class)
        if last_step is not None:
            product_tailoring_atoms = last_step

    mols: List[Chem.Mol] = []
    highlight_atoms: List[List[int]] = []
    highlight_bonds: List[List[int]] = []
    highlight_atom_colors: List[Dict[int, Tuple[float, float, float]]] = []
    highlight_bond_colors: List[Dict[int, Tuple[float, float, float]]] = []
    legends: List[str] = []

    if use_cascade and inter_mol is not None:
        step1_class = stacked_steps[0]
        step2_class = stacked_steps[1]
        core_step1_hi, _ = tailoring_reaction_sites(core_mol, inter_mol)
        pks_on_inter = pks_precursor_atoms(core_mol, inter_mol)
        step1_tailoring = _step_tailoring_atoms(core_mol, inter_mol)
        step2_tailoring = _step_tailoring_atoms(inter_mol, aug_mol)

        _prepare_2d_coords(core_mol)
        a, b, ac, bc = _highlight_style(core_mol, core_step1_hi)
        mols.append(core_mol)
        highlight_atoms.append(a)
        highlight_bonds.append(b)
        highlight_atom_colors.append(ac)
        highlight_bond_colors.append(bc)
        legends.append(
            f"(1) PKS core — {step1_class} attachment site "
            f"({len(core_step1_hi)} atom(s))"
        )

        _prepare_2d_coords(inter_mol)
        a, b, ac, bc = _pks_tailoring_highlight_style(
            inter_mol, pks_on_inter, step1_tailoring
        )
        mols.append(inter_mol)
        highlight_atoms.append(a)
        highlight_bonds.append(b)
        highlight_atom_colors.append(ac)
        highlight_bond_colors.append(bc)
        legends.append(
            f"(2) After {_step_mechanism(step1_class)} — "
            f"{len(pks_on_inter)} PKS (green) + "
            f"{len(step1_tailoring)} step-1 tailoring (pink)"
        )

        _prepare_2d_coords(aug_mol)
        a, b, ac, bc = _pks_tailoring_highlight_style(
            aug_mol, pks_atoms, step2_tailoring
        )
        mols.append(aug_mol)
        highlight_atoms.append(a)
        highlight_bonds.append(b)
        highlight_atom_colors.append(ac)
        highlight_bond_colors.append(bc)
        legends.append(
            f"(3) After {_step_mechanism(step2_class)} — "
            f"{len(pks_atoms)} PKS (green) + "
            f"{len(step2_tailoring)} step-2 tailoring (pink)"
        )

        n_panels = 3
        product_tailoring_atoms = step2_tailoring
    else:
        _prepare_2d_coords(core_mol)
        a, b, ac, bc = _highlight_style(core_mol, core_highlight)
        mols.append(core_mol)
        highlight_atoms.append(a)
        highlight_bonds.append(b)
        highlight_atom_colors.append(ac)
        highlight_bond_colors.append(bc)
        legends.append(
            f"PKS core — attachment site ({len(core_highlight)} atom(s))"
        )

        _prepare_2d_coords(aug_mol)
        if product_decomposition:
            a, b, ac, bc = _pks_tailoring_highlight_style(
                aug_mol, pks_atoms, product_tailoring_atoms
            )
            aug_legend = (
                f"Product — {len(pks_atoms)} PKS core (green) + "
                f"{len(product_tailoring_atoms)} tailoring (pink)"
            )
        else:
            a, b, ac, bc = _highlight_style(aug_mol, aug_highlight)
            aug_legend = (
                f"Product — tailoring site ({len(aug_highlight)} atom(s))"
            )
        mols.append(aug_mol)
        highlight_atoms.append(a)
        highlight_bonds.append(b)
        highlight_atom_colors.append(ac)
        highlight_bond_colors.append(bc)
        legends.append(aug_legend)
        n_panels = 2

    n_atoms = max(mol.GetNumAtoms() for mol in mols)
    panel_w, panel_h = _export_panel_size(n_panels, n_atoms, DRAW_PIXEL_SCALE)
    drawer = rdMolDraw2D.MolDraw2DCairo(10, 10)
    _configure_draw_style(drawer.drawOptions(), n_atoms, scale=DRAW_PIXEL_SCALE)

    structure = _mols_to_grid_pil(
        mols,
        molsPerRow=n_panels,
        subImgSize=(panel_w, panel_h),
        legends=legends,
        highlightAtomLists=highlight_atoms,
        highlightBondLists=highlight_bonds,
        highlightAtomColors=highlight_atom_colors,
        highlightBondColors=highlight_bond_colors,
        drawOptions=drawer.drawOptions(),
    )
    composite_with_caption(structure, caption_lines, out_png)

    out: Dict[str, int] = {
        "core_atoms": n_core,
        "aug_atoms": n_aug,
        "pks_labeled_atoms": len(pks_atoms),
        "tailoring_atoms": n_tailoring,
        "highlight_core_atoms": len(core_highlight),
        "highlight_aug_atoms": len(aug_highlight),
        "product_pks_atoms": len(pks_atoms),
        "product_tailoring_atoms": len(product_tailoring_atoms),
    }
    if use_cascade and inter_mol is not None:
        out["intermediate_atoms"] = inter_mol.GetNumAtoms()
        out["step1_tailoring_atoms"] = len(_step_tailoring_atoms(core_mol, inter_mol))
        out["step2_tailoring_atoms"] = len(_step_tailoring_atoms(inter_mol, aug_mol))
        out["stacked_panels"] = 3
    else:
        out["stacked_panels"] = 2
    return out


def pick_representative_rows(
    df: pd.DataFrame, source: str, max_per_class: int = 1
) -> List[pd.Series]:
    work = df.copy()
    if source == "enzymatic_tailoring":
        work = pd.DataFrame([enrich_row(r) for _, r in work.iterrows()])
        work = work[~work.get("_implausible_tailoring", False)]
    work["_core_n"] = work["pks_smiles"].map(_core_atom_count)
    work = work[
        (work["_core_n"] >= 18)
        & (work["_core_n"] <= 65)
        & (work["n_added_atoms"] >= 1)
    ]
    if work.empty:
        work = df.copy()
        work["_core_n"] = work["pks_smiles"].map(_core_atom_count)

    picks: List[pd.Series] = []
    if "tailoring_class" in work.columns and work["tailoring_class"].notna().any():
        if source == "enzymatic_tailoring":
            priority = [
                "halogenation",
                "sulfation",
                "methylation",
                "o_methylation",
                "acylation",
                "oxidation",
                "glycosylation",
                "prenylation",
                "decoration",
            ]
            for cls in priority:
                sub = work[work["tailoring_class"] == cls]
                if sub.empty:
                    continue
                picks.append(
                    sub.sort_values("n_added_atoms", kind="stable").iloc[
                        min(len(sub) // 2, len(sub) - 1)
                    ]
                )
                if len(picks) >= max_per_class:
                    break
        else:
            for cls in sorted(work["tailoring_class"].dropna().unique()):
                sub = work[work["tailoring_class"] == cls].sort_values(
                    "n_added_atoms", kind="stable"
                )
                if sub.empty:
                    continue
                picks.append(sub.iloc[min(len(sub) // 2, len(sub) - 1)])
                if len(picks) >= max_per_class:
                    break
    else:
        sub = work.sort_values("n_added_atoms", kind="stable")
        if not sub.empty:
            picks.append(sub.iloc[min(len(sub) // 2, len(sub) - 1)])

    return picks


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_+" else "_" for c in text)[:80]


def render_row(
    row: pd.Series,
    out_dir: Path,
    jn_index: Dict[str, List[Dict[str, Any]]],
    name: Optional[str] = None,
    product_decomposition: bool = False,
    tailoring_scope: str = "all",
) -> Tuple[Path, Path]:
    row = enrich_row(row)
    source = str(row.get("source", "aug"))
    tclass = str(row.get("tailoring_class", "") or source)
    tid = row.get("triplet_id")
    stem = name or _slug(f"{source}_{tclass}_{tid if pd.notna(tid) else 'row'}")
    png = out_dir / f"{stem}.png"
    summary_path = out_dir / f"{stem}_summary.json"

    prov = provenance_for_row(row, jn_index)
    core_mol = Chem.MolFromSmiles(str(row["pks_smiles"]))
    aug_mol = Chem.MolFromSmiles(str(row["aug_smiles"]))
    if core_mol is None or aug_mol is None:
        raise ValueError("Invalid SMILES in augmentation row")

    core_hi, aug_hi = tailoring_reaction_sites(core_mol, aug_mol)
    n_core = core_mol.GetNumAtoms()
    pks_atoms = pks_precursor_atoms(core_mol, aug_mol)
    n_tailoring = aug_mol.GetNumAtoms() - len(pks_atoms)

    caption = build_caption_lines(
        prov,
        tclass,
        source,
        n_core,
        n_tailoring,
        len(core_hi),
        len(aug_hi),
        product_decomposition=product_decomposition,
        n_pks_on_product=len(pks_atoms),
        n_tailor_on_product=(
            len(_last_step_tailoring_atoms(core_mol, aug_mol, tclass) or set())
            if product_decomposition and tailoring_scope == "last_step"
            else n_tailoring
        ),
        tailoring_scope=tailoring_scope,
    )
    counts = draw_training_augmentation(
        str(row["pks_smiles"]),
        str(row["aug_smiles"]),
        caption,
        png,
        product_decomposition=product_decomposition,
        tailoring_scope=tailoring_scope,
        tailoring_class=tclass,
    )

    inter_smiles = None
    if "+" in tclass:
        inter_smiles = _stacked_intermediate_smiles(core_mol, aug_mol, tclass)

    summary = {
        "name": stem,
        "pks_smiles": str(row["pks_smiles"]),
        "aug_smiles": str(row["aug_smiles"]),
        "figure": str(png.relative_to(DATA_DIR.parent)),
        "caption": caption,
        **counts,
        **prov,
    }
    if inter_smiles:
        summary["intermediate_smiles"] = inter_smiles
    if product_decomposition:
        scope = (
            "glycosylation step"
            if tailoring_scope == "last_step"
            else "post-PKS tailoring"
        )
        summary["labeling"] = (
            f"Product: green = PKS core ({len(pks_atoms)} atoms); "
            f"pink = {scope} ({summary['product_tailoring_atoms']} atoms)"
        )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return png, summary_path


def run_curated(out_dir: Path) -> List[Path]:
    jn_index = load_jn_rule_index()
    written: List[Path] = []
    for source, parquet in CURATED_PARQUETS:
        if not parquet.exists():
            print(f"  [skip] missing {parquet}", flush=True)
            continue
        df = pd.read_parquet(parquet)
        max_per = 4 if source == "enzymatic_tailoring" else (
            3 if source in ("halogenation", "acylation") else 1
        )
        rows = pick_representative_rows(df, source, max_per_class=max_per)
        for row in rows:
            png, _ = render_row(row, out_dir, jn_index)
            written.append(png)
            print(f"  wrote {png.name}", flush=True)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--curated", action="store_true", help="One panel per augmentation source")
    ap.add_argument(
        "--medium-realizability",
        action="store_true",
        help="Sample MEDIUM chemistry-first realizability candidates from stacked parquet",
    )
    ap.add_argument("--parquet", type=Path, help="Augmentation parquet to sample from")
    ap.add_argument("--triplet-id", type=int, help="Row triplet_id (glyco/halo/acyl/stacked)")
    ap.add_argument("--row-index", type=int, help="Integer row index in parquet")
    ap.add_argument("--name", type=str, help="Output stem override")
    ap.add_argument(
        "--n-per-class",
        type=int,
        default=2,
        help="MEDIUM candidates per tailoring_class (--medium-realizability)",
    )
    ap.add_argument("--seed", type=int, default=0, help="Random seed for MEDIUM sampling")
    ap.add_argument(
        "--include-triplet-id",
        type=int,
        action="append",
        dest="include_triplet_ids",
        help="Always include this triplet_id if verdict is MEDIUM (repeatable)",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jn_index = load_jn_rule_index()

    if args.medium_realizability:
        if args.parquet is None:
            args.parquet = DATA_DIR / "processed" / "pks_stacked_augmentations.parquet"
        paths = run_medium_realizability_panels(
            args.parquet,
            args.out_dir,
            n_per_class=args.n_per_class,
            seed=args.seed,
            include_triplet_ids=args.include_triplet_ids,
        )
        print(f"Wrote {len(paths)} MEDIUM realizability figures under {args.out_dir}")
        return

    if args.curated:
        paths = run_curated(args.out_dir)
        print(f"Wrote {len(paths)} figures under {args.out_dir}")
        return

    if args.parquet is None:
        ap.error("Provide --curated or --parquet (with --triplet-id or --row-index)")

    df = pd.read_parquet(args.parquet)
    if args.triplet_id is not None:
        if "triplet_id" not in df.columns:
            ap.error("parquet has no triplet_id column")
        match = df[df["triplet_id"] == args.triplet_id]
        if match.empty:
            ap.error(f"triplet_id {args.triplet_id} not found")
        row = match.iloc[0]
    elif args.row_index is not None:
        row = df.iloc[args.row_index]
    else:
        rows = pick_representative_rows(df, str(df.iloc[0].get("source", "aug")), 1)
        if not rows:
            ap.error("no suitable row in parquet")
        row = rows[0]

    png, summary = render_row(row, args.out_dir, jn_index, name=args.name)
    print(f"Wrote {png}")
    print(f"Wrote {summary}")


if __name__ == "__main__":
    main()
