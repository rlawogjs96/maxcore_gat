"""
Generate controlled JN rule-derived post-PKS tailoring augmentations for MAXCore_GAT.

For each PKS core SMILES we run the DORAnet *enzymatic* expander forward for
``--gen`` steps (default 1), restricted to the explicit parent-rule whitelist
from ``.cursor/rules/jn-tailoring-rules.mdc``. DORAnet SMARTS matching is only
the first gate: selected products must also pass parent-rule site filters and
product sanity QC before they enter the main Library A corpus.

Output is a long-format parquet, one row per kept augmentation:
    pks_smiles, aug_smiles, atom_labels, core_atom_indices,
    tailoring_atom_indices, parent_rule, variant_rule, tailoring_class,
    confidence, site_pass, sanity_pass, augmentation_type, is_experimental,
    audit_status

Rows are synthetic JN tailoring perturbations for MAXCore_GAT atom-level
PKS-core/tailoring segmentation, not experimentally validated products or
enzyme-level assignments.

Usage:
    mpirun -np <NUM_PROCESSES> python 02_generate_PKS_augmentations.py \
        [--input INPUT] [--output OUTPUT] [--gen 1] [--max-augs 6]
"""

import argparse
from dataclasses import dataclass
import glob
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdFMCS

# Resolve the generate_network *module* (not the re-exported function): the
# enzymatic package's __init__ exposes `generate_network` as the function, which
# shadows the submodule attribute, so `import ... .generate_network as x` would
# bind the function. importlib.import_module returns the real module so we can
# register a custom tailoring ruleset in its AVAILABLE_RULESETS and reuse
# cofactors_set / DEFAULT_RULESET.
enz_gn = importlib.import_module("doranet.modules.enzymatic.generate_network")

RDLogger.DisableLog('rdApp.*')

SCRIPT_DIR = Path(__file__).resolve().parent

_tp_spec = importlib.util.spec_from_file_location(
    "tailoring_plausibility", SCRIPT_DIR / "tailoring_plausibility.py"
)
_tailoring_plausibility = importlib.util.module_from_spec(_tp_spec)
assert _tp_spec.loader is not None
_tp_spec.loader.exec_module(_tailoring_plausibility)
is_implausible_tailoring_augmentation = (
    _tailoring_plausibility.is_implausible_tailoring_augmentation
)
is_excluded_tailoring_operator = _tailoring_plausibility.is_excluded_tailoring_operator

_label_spec = importlib.util.spec_from_file_location(
    "atom_label_io", SCRIPT_DIR / "atom_label_io.py"
)
_atom_label_io = importlib.util.module_from_spec(_label_spec)
assert _label_spec.loader is not None
_label_spec.loader.exec_module(_atom_label_io)
pks_precursor_atoms = _atom_label_io.pks_precursor_atoms

# Default paths
DEFAULT_INPUT = '../data/processed/libraries/library_a/pks_library_a_bulk_no_stereo_SMILES.txt'
DEFAULT_OUTPUT = (
    '../data/library_a/augmentations/jn/'
    'whitelist_site_filtered_v1/augmentations.parquet'
)
DEFAULT_STATS = (
    '../data/library_a/augmentations/jn/'
    'whitelist_site_filtered_v1/stats.json'
)
DEFAULT_SKIPPED = (
    '../data/library_a/augmentations/jn/'
    'whitelist_site_filtered_v1/skipped.tsv'
)
DEFAULT_MANIFEST = (
    '../data/library_a/augmentations/jn/'
    'whitelist_site_filtered_v1/manifest.json'
)

# Cached policy ruleset for the main Library A training corpus. The previous
# broad cofactor-filtered output is intentionally left untouched as permissive
# / exploratory material; this file is the whitelist_site_filtered_v1 ruleset.
TAILORING_RULESET_KEY = "PKS_TAILORING_WHITELIST_SITE_FILTERED_V1"
TAILORING_TSV_PATH = (
    SCRIPT_DIR / '..' / 'data' / 'processed' /
    'JN3604IMT_whitelist_site_filtered_v1_rules.tsv'
)
TAILORING_RULESET_VERSION = 3
TAILORING_RULESET_VERSION_PATH = TAILORING_TSV_PATH.with_suffix(".version")

DATASET_VERSION = "whitelist_site_filtered_v1"

# Parent-rule whitelist from .cursor/rules/jn-tailoring-rules.mdc. These are
# chemical operators for synthetic JN tailoring augmentations, not enzyme calls.
PARENT_RULE_DETAILS: Dict[str, Tuple[str, str]] = {
    "rule0009": ("glycosylation", "HIGH"),
    "rule0011": ("hetero_methylation", "HIGH"),
    "rule0043": ("c_methylation", "MEDIUM"),
    "rule0002": ("alcohol_oxidation", "HIGH"),
    "rule0003": ("carbonyl_reduction", "HIGH"),
    "rule0004": ("hydroxylation_proxy", "MEDIUM"),
    "rule0042": ("acyl_transfer", "HIGH"),
    "rule0024": ("beta_keto_acid_decarboxylation", "HIGH"),
}
PARENT_RULE_WHITELIST = frozenset(PARENT_RULE_DETAILS)

# Site-aware filters. These intentionally sit above DORAnet SMARTS matching:
# a product must be compatible with the parent rule's expected acceptor/motif.
ALCOHOL_ACCEPTOR_PAT = Chem.MolFromSmarts("[OX2H][#6;!$([#6]=O)]")
HETERO_METHYL_ACCEPTOR_PAT = Chem.MolFromSmarts("[O,N,S;H1,H2]")
C_METHYL_ALPHA_CARBONYL_PAT = Chem.MolFromSmarts("[#6;H1,H2,H3][CX3](=O)[#6,#7,#8]")
C_METHYL_AROMATIC_PAT = Chem.MolFromSmarts("[cH]")
CARBONYL_PAT = Chem.MolFromSmarts("[CX3](=O)[#6,#7,#8]")
ALCOHOL_PRODUCT_PAT = Chem.MolFromSmarts("[CX4;H1,H2]([OX2H])")
HYDROXYLATION_ACCEPTOR_PAT = Chem.MolFromSmarts("[cH,#6;H1,H2,H3]")
BETA_KETO_ACID_PAT = Chem.MolFromSmarts("[CX3](=O)[#6][CX3](=O)[OX2H,O-]")
CARBOXYL_PAT = Chem.MolFromSmarts("[CX3](=O)[OX2H,O-]")
METHOXY_PAT = Chem.MolFromSmarts("[O,N,S]([CH3])")


@dataclass(frozen=True)
class AugmentationCandidate:
    aug_smiles: str
    n_added_atoms: int
    parent_rule: str
    variant_rule: str
    tailoring_class: str
    confidence: str
    site_pass: bool
    sanity_pass: bool

# Diversity bins by number of heavy atoms added relative to the PKS core.
# Large captures glycosylation/prenylation-scale decorations.
EDIT_BINS = (
    ("large", 7, _tailoring_plausibility.MAX_PLAUSIBLE_DECORATION_HA),
    ("medium", 3, 6),
    ("small", 1, 2),
)

# Batch processing parameters (resumable). None = process all remaining.
BATCH_SIZE: Optional[int] = 10000
DEFAULT_TRIPLET_ID_START = 3_000_000

HALOGEN_PAT = Chem.MolFromSmarts("[Cl,Br,I,F]")
OMETHYL_PAT = Chem.MolFromSmarts("[OX2]([CH3])C")
AMIDE_ACYL_PAT = Chem.MolFromSmarts("[NX3]C(=O)")
ESTER_ACYL_PAT = Chem.MolFromSmarts("[OX2]C(=O)[#6]")
# Reserve slots so ox / methyl / halogen / acyl edits are not crowded out by large appends.
EDIT_QUOTAS: Dict[str, int] = {
    "halogenation": 1,
    "methylation": 1,
    "o_methylation": 1,
    "oxidation": 2,
    "acylation": 1,
}
REDOX_TAILORING_CLASSES = ("carbonyl_reduction", "alcohol_oxidation")

_VARIANT_PATTERNS: Optional[Dict[str, List[Tuple[str, Chem.Mol]]]] = None


def cleanup_pgnet_files(pattern: str = "*.pgnet", directory: str = ".") -> int:
    """Delete .pgnet files matching the given pattern. Returns count removed."""
    files = glob.glob(os.path.join(directory, pattern))
    count = 0
    for f in files:
        try:
            os.remove(f)
            count += 1
        except OSError:
            pass
    return count


def canonical(smiles: str) -> Optional[str]:
    """Canonical SMILES, or None if RDKit cannot parse it."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def _activate_tailoring_ruleset(path: Path) -> None:
    """Register tailoring rules for both modern and legacy DORAnet builds."""
    if hasattr(enz_gn, "AVAILABLE_RULESETS"):
        enz_gn.AVAILABLE_RULESETS[TAILORING_RULESET_KEY] = path
    else:
        enz_gn.bio_rules_path = path
        enz_gn.bio_rules = pd.read_csv(path, sep="\t")


def ensure_tailoring_ruleset(write: bool) -> Tuple[Path, Optional[int], Optional[int]]:
    """
    Make the tailoring-only ruleset available to ``enz_gn.generate_network``.

    When ``write`` is True (rank 0), filter JN3604IMT down to the explicit
    parent-rule whitelist and write the cached TSV if it does not already exist.
    Every rank registers the path in the module-global AVAILABLE_RULESETS so
    ``ruleset=TAILORING_RULESET_KEY`` resolves. Returns (path, n_kept, n_total);
    the counts are None when not writing.
    """
    out = TAILORING_TSV_PATH.resolve()
    n_kept = n_total = None

    def _ruleset_is_current() -> bool:
        if not out.exists() or not TAILORING_RULESET_VERSION_PATH.exists():
            return False
        try:
            return int(TAILORING_RULESET_VERSION_PATH.read_text().strip()) >= TAILORING_RULESET_VERSION
        except ValueError:
            return False

    if write and not _ruleset_is_current():
        src_key = getattr(enz_gn, "DEFAULT_RULESET", "JN3604IMT")
        if hasattr(enz_gn, "AVAILABLE_RULESETS"):
            src = enz_gn.AVAILABLE_RULESETS[src_key]
        else:
            src = enz_gn.bio_rules_path
        rules = pd.read_csv(src, sep="\t")
        n_total = len(rules)

        def is_tailoring(row) -> bool:
            parent_rule = str(row["Name"]).split("_", 1)[0]
            if parent_rule not in PARENT_RULE_WHITELIST:
                return False
            if is_excluded_tailoring_operator(row["Name"], row["Reactants"]):
                return False
            if parent_rule == "rule0042":
                tokens = set(str(row["Reactants"]).split(";")) | set(str(row["Products"]).split(";"))
                return "ACETYL-COA" in tokens
            return True

        kept = rules[rules.apply(is_tailoring, axis=1)]
        n_kept = len(kept)
        out.parent.mkdir(parents=True, exist_ok=True)
        kept.to_csv(out, sep="\t", index=False)
        TAILORING_RULESET_VERSION_PATH.write_text(str(TAILORING_RULESET_VERSION))

    _activate_tailoring_ruleset(out)
    return out, n_kept, n_total


def _safe_job_name(pks_smiles: str, unique_id: str) -> str:
    """Filesystem-safe DORAnet job name (SMILES may contain ``/`` and break ``.pgnet`` save)."""
    digest = hashlib.sha256(pks_smiles.encode("utf-8")).hexdigest()[:16]
    return f"pks_{digest}_{unique_id}"


def generate_tailoring_products(pks_smiles: str, gen: int, ruleset_key: str) -> List[str]:
    """Run the enzymatic expander forward and return canonical product SMILES."""
    unique_id = str(uuid.uuid4())
    unique_jobname = _safe_job_name(pks_smiles, unique_id)

    try:
        gn_kwargs = dict(
            job_name=unique_jobname,
            starters={pks_smiles},
            gen=gen,
            direction="forward",
        )
        if "ruleset" in inspect.signature(enz_gn.generate_network).parameters:
            gn_kwargs["ruleset"] = ruleset_key
        forward_network = enz_gn.generate_network(**gn_kwargs)
        products = []
        for mol in forward_network.mols:
            smi = canonical(mol.uid)
            if smi:
                products.append(smi)
        cleanup_pgnet_files(f"*{unique_id}*.pgnet")
        return products
    except Exception:
        cleanup_pgnet_files(f"*{unique_id}*.pgnet")
        return []


def _count_substruct(mol: Chem.Mol, pattern: Optional[Chem.Mol]) -> int:
    if pattern is None:
        return 0
    return len(mol.GetSubstructMatches(pattern))


def _has_substruct(mol: Chem.Mol, pattern: Optional[Chem.Mol]) -> bool:
    return _count_substruct(mol, pattern) > 0


def _carbon_count(mol: Chem.Mol) -> int:
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6)


def _oxygen_count(mol: Chem.Mol) -> int:
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 8)


def _compiled_variant_patterns() -> Dict[str, List[Tuple[str, Chem.Mol]]]:
    """Compile substrate-side SMARTS from the cached whitelist ruleset."""
    global _VARIANT_PATTERNS
    if _VARIANT_PATTERNS is not None:
        return _VARIANT_PATTERNS

    patterns: Dict[str, List[Tuple[str, Chem.Mol]]] = {p: [] for p in PARENT_RULE_WHITELIST}
    if not TAILORING_TSV_PATH.exists():
        _VARIANT_PATTERNS = patterns
        return patterns

    try:
        rules = pd.read_csv(TAILORING_TSV_PATH, sep="\t")
    except Exception:
        _VARIANT_PATTERNS = patterns
        return patterns

    for row in rules.itertuples(index=False):
        name = str(getattr(row, "Name"))
        parent = name.split("_", 1)[0]
        if parent not in patterns:
            continue
        smarts = str(getattr(row, "SMARTS"))
        lhs = smarts.split(">>", 1)[0]
        compiled = []
        for frag in lhs.split("."):
            patt = Chem.MolFromSmarts(frag)
            if patt is not None:
                compiled.append(patt)
        if not compiled:
            continue
        # Pick the non-cofactor-like fragment by size; it is the substrate side.
        patt = max(compiled, key=lambda p: p.GetNumAtoms())
        patterns[parent].append((name, patt))

    _VARIANT_PATTERNS = patterns
    return patterns


def representative_variant_rule(parent_rule: str, core_mol: Chem.Mol) -> str:
    """
    Best-effort variant provenance for product-only DORAnet outputs.

    DORAnet versions used by this script expose product molecules but not always
    the fired operator edge. We therefore preserve the parent-rule whitelist and
    record the first cached variant whose substrate-side SMARTS matches the core.
    """
    for variant, patt in _compiled_variant_patterns().get(parent_rule, []):
        try:
            if core_mol.HasSubstructMatch(patt):
                return variant
        except Exception:
            continue
    return f"{parent_rule}_site_filtered"


def product_sanity_pass(core_mol: Chem.Mol, aug_mol: Chem.Mol, n_added: int) -> bool:
    """General product QC: valid molecule, one fragment, bounded delta, scaffold retained."""
    if aug_mol.GetNumAtoms() == 0:
        return False
    if len(Chem.GetMolFrags(aug_mol)) != 1:
        return False
    if any(atom.GetNumRadicalElectrons() != 0 for atom in aug_mol.GetAtoms()):
        return False
    if abs(n_added) > _tailoring_plausibility.MAX_PLAUSIBLE_DECORATION_HA:
        return False
    try:
        mcs = rdFMCS.FindMCS(
            [core_mol, aug_mol],
            timeout=2,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
        )
    except Exception:
        return False
    if mcs.numAtoms == 0:
        return False
    core_heavy = max(1, core_mol.GetNumHeavyAtoms())
    return (mcs.numAtoms / core_heavy) >= 0.65


def site_passes_parent_rule(
    parent_rule: str,
    core_mol: Chem.Mol,
    aug_mol: Chem.Mol,
    n_added: int,
) -> bool:
    """Parent-rule-specific site and product-expectation gate."""
    if parent_rule == "rule0009":
        return (
            _has_substruct(core_mol, ALCOHOL_ACCEPTOR_PAT)
            and _tailoring_plausibility.is_new_glycosylation(core_mol, aug_mol)
        )
    if parent_rule == "rule0011":
        return (
            _has_substruct(core_mol, HETERO_METHYL_ACCEPTOR_PAT)
            and _count_substruct(aug_mol, METHOXY_PAT) > _count_substruct(core_mol, METHOXY_PAT)
            and n_added >= 1
        )
    if parent_rule == "rule0043":
        activated_c = (
            _has_substruct(core_mol, C_METHYL_ALPHA_CARBONYL_PAT)
            or _has_substruct(core_mol, C_METHYL_AROMATIC_PAT)
        )
        return activated_c and _carbon_count(aug_mol) > _carbon_count(core_mol) and n_added >= 1
    if parent_rule == "rule0002":
        return (
            _has_substruct(core_mol, ALCOHOL_PRODUCT_PAT)
            and _count_substruct(aug_mol, CARBONYL_PAT) > _count_substruct(core_mol, CARBONYL_PAT)
        )
    if parent_rule == "rule0003":
        return (
            _has_substruct(core_mol, CARBONYL_PAT)
            and _count_substruct(aug_mol, ALCOHOL_PRODUCT_PAT)
            > _count_substruct(core_mol, ALCOHOL_PRODUCT_PAT)
        )
    if parent_rule == "rule0004":
        return (
            _has_substruct(core_mol, HYDROXYLATION_ACCEPTOR_PAT)
            and _oxygen_count(aug_mol) > _oxygen_count(core_mol)
            and n_added >= 1
        )
    if parent_rule == "rule0042":
        acyl_delta = (
            _count_substruct(aug_mol, AMIDE_ACYL_PAT) + _count_substruct(aug_mol, ESTER_ACYL_PAT)
            - _count_substruct(core_mol, AMIDE_ACYL_PAT) - _count_substruct(core_mol, ESTER_ACYL_PAT)
        )
        return _has_substruct(core_mol, HETERO_METHYL_ACCEPTOR_PAT) and acyl_delta > 0
    if parent_rule == "rule0024":
        return (
            _has_substruct(core_mol, BETA_KETO_ACID_PAT)
            and _count_substruct(aug_mol, CARBOXYL_PAT) < _count_substruct(core_mol, CARBOXYL_PAT)
            and n_added <= -1
        )
    return False


def infer_parent_rule(core_mol: Chem.Mol, aug_mol: Chem.Mol, n_added: int) -> Optional[str]:
    """Infer the whitelist parent rule from site-passing product chemistry."""
    priority = (
        "rule0009",
        "rule0042",
        "rule0011",
        "rule0043",
        "rule0004",
        "rule0002",
        "rule0003",
        "rule0024",
    )
    for parent_rule in priority:
        if site_passes_parent_rule(parent_rule, core_mol, aug_mol, n_added):
            return parent_rule
    return None


def classify_tailoring_edit(core_mol: Chem.Mol, aug_mol: Chem.Mol, n_added: int) -> str:
    """Heuristic edit class for stratified augmentation selection."""
    if HALOGEN_PAT and aug_mol.HasSubstructMatch(HALOGEN_PAT):
        if not core_mol.HasSubstructMatch(HALOGEN_PAT):
            return "halogenation"
    if AMIDE_ACYL_PAT and aug_mol.HasSubstructMatch(AMIDE_ACYL_PAT):
        if not core_mol.HasSubstructMatch(AMIDE_ACYL_PAT):
            return "acylation"
    if OMETHYL_PAT:
        core_om = len(core_mol.GetSubstructMatches(OMETHYL_PAT))
        aug_om = len(aug_mol.GetSubstructMatches(OMETHYL_PAT))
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
    if _tailoring_plausibility.is_new_glycosylation(core_mol, aug_mol):
        return "glycosylation"
    if _tailoring_plausibility.is_new_prenylation(core_mol, aug_mol):
        return "prenylation"
    return "decoration"


def select_diverse_augmentations(
    core_smiles: str,
    products: List[str],
    max_keep: int,
    redox_quota: bool = False,
    diagnostics: Optional[Dict[str, Dict[str, int]]] = None,
) -> List[AugmentationCandidate]:
    """
    Keep a diverse set of genuine tailoring products.

    Products are valid atom-label augmentations only after parent-rule
    inference, parent-specific site filtering, and product sanity QC. Selection
    is stratified by absolute heavy-atom delta so addition, neutral, and removal
    perturbations can be represented without letting glycosylation dominate.

    Returns up to ``max_keep`` site-filtered augmentation records.
    """
    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return []
    core_n = core_mol.GetNumAtoms()
    core_canon = Chem.MolToSmiles(core_mol)
    cofactor_smiles: Set[str] = getattr(enz_gn, "cofactors_set", set())

    seen: Set[str] = set()
    candidates: List[Tuple[AugmentationCandidate, str]] = []
    for smi in products:
        if smi == core_canon or smi in cofactor_smiles or smi in seen:
            continue
        seen.add(smi)
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
        except (Chem.AtomValenceException, Chem.KekulizeException, ValueError):
            continue
        n_added = mol.GetNumAtoms() - core_n
        if not product_sanity_pass(core_mol, mol, n_added):
            continue
        if is_implausible_tailoring_augmentation(core_mol, mol, n_added):
            continue
        parent_rule = infer_parent_rule(core_mol, mol, n_added)
        if parent_rule is None:
            continue
        site_pass = site_passes_parent_rule(parent_rule, core_mol, mol, n_added)
        if not site_pass:
            continue
        edit_cls = classify_tailoring_edit(core_mol, mol, n_added)
        tailoring_class, confidence = PARENT_RULE_DETAILS[parent_rule]
        candidate = AugmentationCandidate(
            aug_smiles=Chem.MolToSmiles(mol),
            n_added_atoms=int(n_added),
            parent_rule=parent_rule,
            variant_rule=representative_variant_rule(parent_rule, core_mol),
            tailoring_class=tailoring_class,
            confidence=confidence,
            site_pass=True,
            sanity_pass=True,
        )
        candidates.append((candidate, edit_cls))

    by_class: Dict[str, List[AugmentationCandidate]] = {}
    by_tailoring_class: Dict[str, List[AugmentationCandidate]] = {}
    for candidate, edit_cls in candidates:
        by_class.setdefault(edit_cls, []).append(candidate)
        by_tailoring_class.setdefault(candidate.tailoring_class, []).append(candidate)
    if diagnostics is not None:
        diagnostics["candidate_tailoring_class_counts"] = {
            cls_name: len(pool)
            for cls_name, pool in sorted(by_tailoring_class.items())
        }

    kept: List[AugmentationCandidate] = []
    kept_smiles: Set[str] = set()

    def keep_candidate(candidate: AugmentationCandidate) -> bool:
        if len(kept) >= max_keep or candidate.aug_smiles in kept_smiles:
            return False
        kept.append(candidate)
        kept_smiles.add(candidate.aug_smiles)
        return True

    def take_tailoring_class(class_name: str, limit: int) -> None:
        pool = sorted(
            by_tailoring_class.get(class_name, []),
            key=lambda x: (abs(x.n_added_atoms), x.aug_smiles),
        )
        for candidate in pool:
            if len(kept) >= max_keep or limit <= 0:
                break
            if keep_candidate(candidate):
                limit -= 1

    def take_from(class_name: str, limit: int) -> None:
        pool = sorted(by_class.get(class_name, []), key=lambda x: -abs(x.n_added_atoms))
        for candidate in pool:
            if len(kept) >= max_keep or limit <= 0:
                break
            if keep_candidate(candidate):
                limit -= 1

    if redox_quota:
        for cls_name in REDOX_TAILORING_CLASSES:
            take_tailoring_class(cls_name, 1)
        redox_neutral = sorted(
            (
                candidate
                for cls_name in REDOX_TAILORING_CLASSES
                for candidate in by_tailoring_class.get(cls_name, [])
                if candidate.aug_smiles not in kept_smiles
                and candidate.n_added_atoms == 0
            ),
            key=lambda x: x.aug_smiles,
        )
        neutral_slots = 1
        for candidate in redox_neutral:
            if len(kept) >= max_keep or neutral_slots <= 0:
                break
            if keep_candidate(candidate):
                neutral_slots -= 1

    for cls_name, quota in EDIT_QUOTAS.items():
        take_from(cls_name, quota)

    # Bucket remaining by edit size, large -> medium -> small.
    buckets: List[List[AugmentationCandidate]] = []
    for _name, lo, hi in EDIT_BINS:
        bucket = sorted(
            (
                candidate
                for candidate, _ in candidates
                if candidate.aug_smiles not in kept_smiles
                and lo <= abs(candidate.n_added_atoms) <= hi
            ),
            key=lambda x: -abs(x.n_added_atoms),
        )
        buckets.append(bucket)

    while len(kept) < max_keep and any(buckets):
        for bucket in buckets:
            if bucket and len(kept) < max_keep:
                candidate = bucket.pop(0)
                keep_candidate(candidate)
    if diagnostics is not None:
        kept_counts: Dict[str, int] = {}
        for candidate in kept:
            kept_counts[candidate.tailoring_class] = kept_counts.get(candidate.tailoring_class, 0) + 1
        diagnostics["kept_tailoring_class_counts"] = kept_counts
    return kept


def process_single_pks(
    pks_smiles: str,
    gen: int,
    ruleset_key: str,
    max_keep: int,
    redox_quota: bool = False,
) -> Dict[str, object]:
    """Process one PKS core into a list of diverse tailoring augmentations."""
    result: Dict[str, object] = {
        'pks_smiles': pks_smiles,
        'success': False,
        'skip_reason': None,
        'augs': [],  # list of AugmentationCandidate
        'selection_diagnostics': {},
    }

    if canonical(pks_smiles) is None:
        result['skip_reason'] = 'rdkit_error'
        return result

    products = generate_tailoring_products(pks_smiles, gen, ruleset_key)
    if not products:
        result['skip_reason'] = 'no_products'
        return result

    selection_diagnostics: Dict[str, Dict[str, int]] = {}
    augs = select_diverse_augmentations(
        pks_smiles,
        products,
        max_keep,
        redox_quota=redox_quota,
        diagnostics=selection_diagnostics,
    )
    result['selection_diagnostics'] = selection_diagnostics
    if not augs:
        result['skip_reason'] = 'no_tailoring_kept'
        return result

    result['success'] = True
    result['augs'] = augs
    return result


def chunkify(lst: list, n: int) -> List[list]:
    """Split list into n (roughly) equal-sized chunks. Avoid creating empty chunks."""
    n = max(1, min(n, len(lst)))
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n)]


def load_already_processed(output_path: Path, skipped_path: Path) -> Set[str]:
    """Load PKS SMILES already processed (successful or skipped) from prior runs."""
    processed: Set[str] = set()
    if output_path.exists():
        df = pd.read_parquet(output_path)
        if 'pks_smiles' in df.columns:
            processed.update(df['pks_smiles'].unique().tolist())
    if skipped_path.exists():
        if skipped_path.suffix == ".tsv":
            skipped_df = pd.read_csv(skipped_path, sep="\t")
            if "pks_smiles" in skipped_df.columns:
                processed.update(skipped_df["pks_smiles"].dropna().astype(str).tolist())
        else:
            with open(skipped_path, 'r') as f:
                for item in json.load(f):
                    processed.add(item['pks_smiles'])
    return processed


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate post-PKS tailoring augmentations for atom attribution')
    parser.add_argument('--input', type=str, action='append', dest='inputs',
                        help='PKS core SMILES file(s); repeat for multiple tiers')
    parser.add_argument('--output', type=str, default=DEFAULT_OUTPUT,
                        help='Output parquet (long format: one row per augmentation)')
    parser.add_argument('--stats', type=str, default=DEFAULT_STATS,
                        help='Output JSON file for generation statistics')
    parser.add_argument('--skipped', type=str, default=DEFAULT_SKIPPED,
                        help='Output TSV file for skipped molecules')
    parser.add_argument('--manifest', type=str, default=DEFAULT_MANIFEST,
                        help='Output JSON dataset manifest')
    parser.add_argument('--gen', type=int, default=1,
                        help='DORAnet generations (1=single-step; 2=multi-step tailoring)')
    parser.add_argument('--max-augs', type=int, default=6,
                        help='Max diverse tailoring products kept per PKS core')
    parser.add_argument(
        '--redox-quota',
        action='store_true',
        help='Redox-focused pilot mode: keep carbonyl_reduction/alcohol_oxidation before size buckets.',
    )
    parser.add_argument('--triplet-id-start', type=int, default=DEFAULT_TRIPLET_ID_START,
                        help='First triplet_id-compatible row identifier')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Max cores per MPI batch (default 10000)')
    parser.add_argument(
        '--ruleset',
        type=str,
        default=DATASET_VERSION,
        choices=(DATASET_VERSION, 'tailoring', 'JN3604IMT', 'JN1224MIN'),
        help='DORAnet ruleset: whitelist_site_filtered_v1 (main training policy), '
             'tailoring (deprecated alias for the same whitelist policy), '
             'JN3604IMT (BioPKS default), or JN1224MIN (promiscuous)',
    )
    parser.add_argument(
        '--all-operators',
        action='store_true',
        help='Deprecated alias for --ruleset JN3604IMT',
    )
    parser.add_argument('--limit', type=int, default=None,
                        help='Cap cores processed this run (for staged/validation runs); '
                             'applied with batch-size, whichever is smaller')
    args = parser.parse_args()
    if not args.inputs:
        args.inputs = [DEFAULT_INPUT]
    if args.all_operators:
        args.ruleset = 'JN3604IMT'
    return args


def resolve_ruleset_key(ruleset: str, rank: int, comm) -> str:
    """
    Register the requested DORAnet ruleset and return the key for ``generate_network``.

    ``whitelist_site_filtered_v1`` / ``tailoring``: explicit parent-rule whitelist.
    ``JN3604IMT`` / ``JN1224MIN``: full rule files from doranet (BioPKS / TridentSynth).
    """
    if ruleset in {DATASET_VERSION, 'tailoring'}:
        if rank == 0:
            _, n_kept, n_total = ensure_tailoring_ruleset(write=True)
            if n_kept is not None:
                print(
                    f"Built {DATASET_VERSION} ruleset: kept {n_kept}/{n_total} operators "
                    f"-> {TAILORING_TSV_PATH.resolve()}",
                    flush=True,
                )
            else:
                print(
                    f"Reusing cached {DATASET_VERSION} ruleset: {TAILORING_TSV_PATH.resolve()}",
                    flush=True,
                )
        comm.Barrier()
        ensure_tailoring_ruleset(write=False)
        return TAILORING_RULESET_KEY

    available = getattr(enz_gn, 'AVAILABLE_RULESETS', {})
    if ruleset not in available:
        raise ValueError(
            f"Unknown ruleset {ruleset!r}; available: {sorted(available.keys())}"
        )
    if rank == 0:
        print(f"Using DORAnet ruleset: {ruleset}", flush=True)
    return ruleset


if __name__ == '__main__':
    from mpi4py import MPI

    args = parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    ruleset_key = resolve_ruleset_key(args.ruleset, rank, comm)

    # Only rank 0 reads the input file and handles resume logic
    if rank == 0:
        output_path = Path(args.output)
        skipped_path = Path(args.skipped)

        pks_list: List[str] = []
        for input_str in args.inputs:
            input_path = Path(input_str)
            if not input_path.exists():
                raise FileNotFoundError(f"Input file not found: {input_path}")
            with open(input_path, 'r') as f:
                file_cores = [line.strip() for line in f if line.strip()]
            print(f"Loaded {len(file_cores)} PKS molecules from {input_path}", flush=True)
            pks_list.extend(file_cores)
        print(f"Total cores to consider: {len(pks_list)}", flush=True)

        already_processed = load_already_processed(output_path, skipped_path)
        if already_processed:
            pks_list = [s for s in pks_list if s not in already_processed]
            print(f"Skipping {len(already_processed)} already-processed cores, "
                  f"{len(pks_list)} remaining", flush=True)

        cap = args.batch_size if args.batch_size is not None else BATCH_SIZE
        if args.limit is not None:
            cap = args.limit if cap is None else min(cap, args.limit)
        if cap is not None and len(pks_list) > cap:
            pks_list = pks_list[:cap]
            print(f"Limiting to {cap} cores this run", flush=True)

        if len(pks_list) == 0:
            print("All molecules already processed! Nothing to do.", flush=True)
            chunks = [[] for _ in range(size)]
        else:
            print(f"Processing {len(pks_list)} cores this run "
                  f"(gen={args.gen}, max_augs={args.max_augs}, ruleset={ruleset_key})", flush=True)
            chunks = chunkify(pks_list, size)
        while len(chunks) < size:
            chunks.append([])
    else:
        chunks = None

    my_pks_list = comm.scatter(chunks, root=0)
    print(f"[Rank {rank}] received {len(my_pks_list)} PKS molecules to process.", flush=True)

    my_results = []
    for i, pks_smiles in enumerate(my_pks_list):
        my_results.append(
            process_single_pks(
                pks_smiles,
                args.gen,
                ruleset_key,
                args.max_augs,
                redox_quota=args.redox_quota,
            )
        )
        if (i + 1) % 100 == 0:
            cleaned = cleanup_pgnet_files()
            print(f"[Rank {rank}] processed {i + 1}/{len(my_pks_list)} cores "
                  f"(cleaned {cleaned} .pgnet files)", flush=True)

    final_cleaned = cleanup_pgnet_files()
    print(f"[Rank {rank}] completed {len(my_pks_list)} cores. "
          f"Final cleanup: {final_cleaned} .pgnet files.", flush=True)

    all_results = comm.gather(my_results, root=0)

    if rank == 0:
        flat_results = [r for sublist in all_results for r in sublist]
        successful = [r for r in flat_results if r['success']]
        skipped = [r for r in flat_results if not r['success']]

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Expand successful cores into long-format augmentation rows.
        rows = []
        triplet_id = args.triplet_id_start
        if output_path.exists():
            try:
                existing_ids = pd.read_parquet(output_path, columns=["triplet_id"])
                if len(existing_ids):
                    triplet_id = int(existing_ids["triplet_id"].max()) + 1
            except Exception:
                pass
        for r in successful:
            core_mol = Chem.MolFromSmiles(r['pks_smiles'])
            core_heavy = core_mol.GetNumHeavyAtoms() if core_mol else None
            for aug in r['augs']:
                aug_mol = Chem.MolFromSmiles(aug.aug_smiles)
                if core_mol is None or aug_mol is None:
                    continue
                core_atom_indices = sorted(pks_precursor_atoms(core_mol, aug_mol))
                tailoring_atom_indices = [
                    idx for idx in range(aug_mol.GetNumAtoms()) if idx not in core_atom_indices
                ]
                atom_labels = [
                    1 if idx in core_atom_indices else 0
                    for idx in range(aug_mol.GetNumAtoms())
                ]
                edit_class = (
                    classify_tailoring_edit(core_mol, aug_mol, aug.n_added_atoms)
                )
                rows.append({
                    'triplet_id': triplet_id,
                    'pks_smiles': r['pks_smiles'],
                    'aug_smiles': aug.aug_smiles,
                    'atom_labels': atom_labels,
                    'core_atom_indices': core_atom_indices,
                    'tailoring_atom_indices': tailoring_atom_indices,
                    'anchor_smiles': r['pks_smiles'],
                    'positive_smiles': aug.aug_smiles,
                    'source': 'synthetic_JN_tailoring',
                    'n_added_atoms': int(aug.n_added_atoms),
                    'core_heavy_atoms': core_heavy,
                    'tailoring_class': aug.tailoring_class,
                    'edit_class': edit_class,
                    'parent_rule': aug.parent_rule,
                    'variant_rule': aug.variant_rule,
                    'confidence': aug.confidence,
                    'site_pass': bool(aug.site_pass),
                    'sanity_pass': bool(aug.sanity_pass),
                    'augmentation_type': 'synthetic_JN_tailoring',
                    'is_experimental': False,
                    'audit_status': 'not_audited',
                    'dataset_version': DATASET_VERSION,
                })
                triplet_id += 1

        if rows:
            df_new = pd.DataFrame(rows)
            if output_path.exists():
                df_existing = pd.read_parquet(output_path)
                if 'negative_smiles' in df_existing.columns:
                    df_existing = df_existing.drop(columns=['negative_smiles'])
                df_out = pd.concat([df_existing, df_new], ignore_index=True)
                print(f"Appended {len(df_new)} new augmentations to existing {len(df_existing)} "
                      f"(total: {len(df_out)})", flush=True)
            else:
                df_out = df_new
                print(f"Created new output with {len(df_out)} augmentations", flush=True)
            df_out.to_parquet(output_path, index=False)
            print(f"Wrote {len(df_out)} total augmentation rows to {output_path}", flush=True)
        else:
            print("WARNING: No augmentations generated this batch!", flush=True)
            df_out = pd.read_parquet(output_path) if output_path.exists() else pd.DataFrame()

        # Append skipped cores.
        skipped_path = Path(args.skipped)
        new_skipped_data = [{'pks_smiles': r['pks_smiles'], 'reason': r['skip_reason']}
                            for r in skipped]
        if skipped_path.exists():
            if skipped_path.suffix == ".tsv":
                old_skipped = pd.read_csv(skipped_path, sep="\t")
                all_skipped_df = pd.concat(
                    [old_skipped, pd.DataFrame(new_skipped_data)],
                    ignore_index=True,
                )
                all_skipped_data = all_skipped_df.to_dict(orient="records")
            else:
                with open(skipped_path, 'r') as f:
                    all_skipped_data = json.load(f) + new_skipped_data
        else:
            all_skipped_data = new_skipped_data
        skipped_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_skipped_data, columns=["pks_smiles", "reason"]).to_csv(
            skipped_path,
            sep="\t",
            index=False,
        )
        print(f"Total skipped cores: {len(all_skipped_data)} "
              f"(+{len(new_skipped_data)} this batch)", flush=True)

        # Statistics.
        skip_reasons: Dict[str, int] = {}
        for r in skipped:
            skip_reasons[r['skip_reason']] = skip_reasons.get(r['skip_reason'], 0) + 1
        augs_per_core = [len(r['augs']) for r in successful]
        n_added_all = [aug.n_added_atoms for r in successful for aug in r['augs']]
        candidate_class_counts: Dict[str, int] = {}
        kept_class_counts: Dict[str, int] = {}
        for r in successful:
            diag = r.get("selection_diagnostics") or {}
            for key, target in (
                ("candidate_tailoring_class_counts", candidate_class_counts),
                ("kept_tailoring_class_counts", kept_class_counts),
            ):
                for cls_name, count in (diag.get(key) or {}).items():
                    target[cls_name] = target.get(cls_name, 0) + int(count)

        stats = {
            'inputs': args.inputs,
            'gen': args.gen,
            'max_augs': args.max_augs,
            'ruleset': ruleset_key,
            'dataset_version': DATASET_VERSION,
            'allowed_parent_rules': sorted(PARENT_RULE_WHITELIST),
            'edit_quotas': EDIT_QUOTAS,
            'redox_quota': bool(args.redox_quota),
            'redox_tailoring_classes': list(REDOX_TAILORING_CLASSES),
            'selection_candidate_tailoring_class_counts': candidate_class_counts,
            'selection_kept_tailoring_class_counts': kept_class_counts,
            'batch_size_setting': args.batch_size if args.batch_size is not None else BATCH_SIZE,
            'triplet_id_start': args.triplet_id_start,
            'this_batch': {
                'cores_processed': len(flat_results),
                'cores_successful': len(successful),
                'cores_skipped': len(skipped),
                'augmentations_generated': len(rows),
            },
            'cumulative': {
                'total_augmentations': len(df_out) if not df_out.empty else 0,
                'total_skipped': len(all_skipped_data),
            },
            'this_batch_skip_reasons': {
                'no_products': skip_reasons.get('no_products', 0),
                'no_tailoring_kept': skip_reasons.get('no_tailoring_kept', 0),
                'rdkit_error': skip_reasons.get('rdkit_error', 0),
            },
            'this_batch_augs_per_core': {
                'mean': float(np.mean(augs_per_core)) if augs_per_core else None,
                'median': float(np.median(augs_per_core)) if augs_per_core else None,
                'max': int(np.max(augs_per_core)) if augs_per_core else None,
            },
            'this_batch_atoms_added': {
                'mean': float(np.mean(n_added_all)) if n_added_all else None,
                'median': float(np.median(n_added_all)) if n_added_all else None,
                'min': int(np.min(n_added_all)) if n_added_all else None,
                'max': int(np.max(n_added_all)) if n_added_all else None,
            },
        }
        stats_path = Path(args.stats)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"Wrote statistics to {args.stats}", flush=True)

        manifest = {
            "dataset_name": DATASET_VERSION,
            "purpose": "MAXCore_GAT atom-label corpus",
            "source": "Library A PKS cores",
            "inputs": args.inputs,
            "output": str(output_path),
            "stats": str(Path(args.stats)),
            "skipped": str(skipped_path),
            "augmentation_type": "synthetic_JN_tailoring",
            "is_experimental": False,
            "rule_policy": "parent whitelist + site-aware filter + product sanity QC",
            "parent_rules": sorted(PARENT_RULE_WHITELIST),
            "uses_case_study": False,
            "uses_permissive_bulk": False,
            "audit_policy": (
                "not_audited for bulk; selective audit only for representatives"
            ),
            "schema": {
                "primary": [
                    "pks_smiles",
                    "aug_smiles",
                    "atom_labels",
                    "core_atom_indices",
                    "tailoring_atom_indices",
                    "parent_rule",
                    "variant_rule",
                    "tailoring_class",
                    "confidence",
                    "site_pass",
                    "sanity_pass",
                    "n_added_atoms",
                    "augmentation_type",
                    "is_experimental",
                    "audit_status",
                ],
                "compatibility": ["triplet_id", "anchor_smiles", "positive_smiles"],
                "not_generated": ["negative_smiles"],
            },
        }
        manifest_path = Path(args.manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"Wrote dataset manifest to {manifest_path}", flush=True)

        print("\n" + "=" * 60)
        print("BATCH SUMMARY")
        print("=" * 60)
        print(f"Cores processed:        {stats['this_batch']['cores_processed']}")
        print(f"Cores successful:       {stats['this_batch']['cores_successful']}")
        print(f"Cores skipped:          {stats['this_batch']['cores_skipped']}")
        print(f"Augmentations this run: {stats['this_batch']['augmentations_generated']}")
        print(f"\nCUMULATIVE:")
        print(f"Total augmentations:    {stats['cumulative']['total_augmentations']}")
        print(f"Total skipped:          {stats['cumulative']['total_skipped']}")
        print(f"\nThis batch skip reasons:")
        print(f"  No products:          {stats['this_batch_skip_reasons']['no_products']}")
        print(f"  No tailoring kept:    {stats['this_batch_skip_reasons']['no_tailoring_kept']}")
        print(f"  RDKit error:          {stats['this_batch_skip_reasons']['rdkit_error']}")
        if n_added_all:
            print(f"\nAtoms added per augmentation: "
                  f"mean={stats['this_batch_atoms_added']['mean']:.1f}, "
                  f"median={stats['this_batch_atoms_added']['median']:.1f}, "
                  f"max={stats['this_batch_atoms_added']['max']}")
        print("=" * 60)
