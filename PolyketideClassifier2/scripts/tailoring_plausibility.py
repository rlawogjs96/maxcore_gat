"""
Shared filters for post-PKS tailoring augmentations.

DORAnet can produce chemically valid products that are poor models of
single-step post-PKS tailoring (CoA thioester loading, macrocyclic PK grafts).
Those are excluded from generation, labeling showcases, and edit-class buckets.
"""

from __future__ import annotations

from typing import Optional

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

# Pantetheine arm of CoA (rule0021_* thioester loading onto substrates).
COA_PANTETHEINE_PAT = Chem.MolFromSmarts("SCCNC(=O)CCNC(=O)")

# Hexose / pyranose ring attached via glycosidic oxygen (biomimetic O-glycosylation).
GLYCO_PYRANOSE_PAT = Chem.MolFromSmarts("[OR]1[CR][CR][CR][CR][CR]1")

# Isoprenoid / prenyl motif (C5 repeat or classic prenyl double bond).
PRENYL_UNIT_PAT = Chem.MolFromSmarts("[CH2]=[CH][CH2]")

# Max heavy-atom delta for a plausible single decoration (disaccharide-scale).
MAX_PLAUSIBLE_DECORATION_HA = 22

# Ring-count increase above this HA threshold flags macrocycle grafts, not tailoring.
MACROCYCLIC_GRAFT_MIN_HA = 15


def is_coa_thioester_append(core_mol: Chem.Mol, aug_mol: Chem.Mol) -> bool:
    """True when aug gains the CoA pantetheine arm not present on the core."""
    if COA_PANTETHEINE_PAT is None:
        return False
    return aug_mol.HasSubstructMatch(COA_PANTETHEINE_PAT) and not core_mol.HasSubstructMatch(
        COA_PANTETHEINE_PAT
    )


def is_new_glycosylation(core_mol: Chem.Mol, aug_mol: Chem.Mol) -> bool:
    """True when aug gains a pyranose ring absent from the core."""
    if GLYCO_PYRANOSE_PAT is None:
        return False
    return aug_mol.HasSubstructMatch(GLYCO_PYRANOSE_PAT) and not core_mol.HasSubstructMatch(
        GLYCO_PYRANOSE_PAT
    )


def is_new_prenylation(core_mol: Chem.Mol, aug_mol: Chem.Mol) -> bool:
    """True when aug gains a prenyl/isoprenoid motif absent from the core."""
    if PRENYL_UNIT_PAT is None:
        return False
    core_n = len(core_mol.GetSubstructMatches(PRENYL_UNIT_PAT))
    aug_n = len(aug_mol.GetSubstructMatches(PRENYL_UNIT_PAT))
    return aug_n > core_n


def is_giant_carbon_skeleton_graft(core_mol: Chem.Mol, aug_mol: Chem.Mol, n_added: int) -> bool:
    """
    True for large non-glyco / non-prenyl carbon grafts (e.g. second macrocycle).

    These are valid DORAnet products but not realistic one-step post-PKS tailoring.
    """
    if n_added <= MACROCYCLIC_GRAFT_MIN_HA:
        return False
    if is_new_glycosylation(core_mol, aug_mol):
        return False
    if (
        n_added <= MAX_PLAUSIBLE_DECORATION_HA
        and is_new_prenylation(core_mol, aug_mol)
    ):
        return False
    core_rings = rdMolDescriptors.CalcNumRings(core_mol)
    aug_rings = rdMolDescriptors.CalcNumRings(aug_mol)
    if aug_rings > core_rings:
        return True
    return n_added > MAX_PLAUSIBLE_DECORATION_HA


def is_implausible_tailoring_augmentation(
    core_mol: Chem.Mol, aug_mol: Chem.Mol, n_added: int
) -> bool:
    """Return True if (core, aug) should be dropped from tailoring training data."""
    return is_coa_thioester_append(core_mol, aug_mol) or is_giant_carbon_skeleton_graft(
        core_mol, aug_mol, n_added
    )


def is_implausible_tailoring_smiles(
    core_smiles: str, aug_smiles: str, n_added: Optional[int] = None
) -> bool:
    """SMILES-level wrapper for parquet / notebook filtering."""
    core_mol = Chem.MolFromSmiles(core_smiles)
    aug_mol = Chem.MolFromSmiles(aug_smiles)
    if core_mol is None or aug_mol is None:
        return True
    if n_added is None:
        n_added = aug_mol.GetNumAtoms() - core_mol.GetNumAtoms()
    return is_implausible_tailoring_augmentation(core_mol, aug_mol, n_added)


def is_excluded_tailoring_operator(rule_name: str, reactants: str) -> bool:
    """True for JN operators that model CoA loading, not product decoration."""
    name = str(rule_name)
    if name.startswith("rule0021_"):
        return True
    tokens = set(str(reactants).split(";"))
    return "CoA" in tokens and "ACETYL-COA" not in tokens
