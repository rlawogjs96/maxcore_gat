"""
Site-aware sequential post-PKS tailoring for training data and de novo candidates.

For each PKS core, run a random walk of 1–N tailoring steps. At every step the
orchestrator inspects the *current* molecule, builds the list of chemically valid
edits (reaction site must exist), samples one edit class, applies it, and
recalculates valid sites. Stops early when no edit is feasible.

Reuses site detectors / reactions from ``02b`` (glycosylation), ``02c``
(halogenation), ``02d`` (oxidation / C-methylation), and ``02e`` (O-methylation /
acylation).

Output schema matches other ``02*`` generators with ``source = "sequential"`` and
``tailoring_class`` = ``"step1+step2+..."``.

Usage (de novo panel on Tier B 5–6 ext cores):
    python 02f_generate_sequential_tailoring.py \\
        --input ../data/processed/pks_products_tier_b_5_6ext_with_stereo_..._natprod_SMILES.txt \\
        --output ../data/processed/pks_sequential_tier_b_natprod_augmentations.parquet \\
        --smiles-out ../data/processed/de_novo_sequential_candidates_SMILES.txt \\
        --min-steps 1 --max-steps 4 --max-walks-per-core 3 --resume
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT = (
    "../data/processed/"
    "pks_products_tier_b_5_6ext_with_stereo_mal_mmal_mxmal_emal_allylmal_butmal_hmal_"
    "isobutmal_disobutmal_dcp_hexmal_natprod_SMILES.txt"
)
DEFAULT_OUTPUT = "../data/processed/pks_sequential_tier_b_natprod_augmentations.parquet"
DEFAULT_SMILES_OUT = "../data/processed/de_novo_sequential_candidates_SMILES.txt"
DEFAULT_STATS = "../data/processed/pks_sequential_stats.json"
DEFAULT_SKIPPED = "../data/processed/pks_sequential_skipped.json"
DEFAULT_TRIPLET_ID_START = 7_000_000

# Policy weights: random at biology level, site checks constrain application.
EDIT_WEIGHTS: Dict[str, int] = {
    "oxidation": 3,
    "c_methylation": 2,
    "o_methylation": 2,
    "glycosylation": 4,
    "halogenation": 1,
    "acylation": 1,
}

# ``events``: coarse relative rates from Type I PKS NP tailoring survey
# (post_pks_tailoring_events.txt) — glyco/ox/methyl common, halo/acyl rarer.
EDIT_WEIGHT_PRESETS: Dict[str, Dict[str, int]] = {
    "default": EDIT_WEIGHTS,
    "uniform": {k: 1 for k in EDIT_WEIGHTS},
    "events": {
        "glycosylation": 5,
        "oxidation": 4,
        "c_methylation": 3,
        "o_methylation": 3,
        "halogenation": 2,
        "acylation": 2,
    },
    # ``oxygen_rich``: chosen mainly to raise tailoring *burden* toward the reals.
    # Measured on the MCS ruler (same as atom labels), raw_set reals are ~75% C /
    # ~23% O and ~36 added atoms per molecule; the ``events`` preset already
    # matched O (~24%) but under-decorated (~21 added atoms). Suppressing
    # methylation and favoring glycosylation/oxidation pushes mean burden to ~29
    # (added atoms 17.8 -> 25.2) while keeping O in range (~27%).
    "oxygen_rich": {
        "glycosylation": 8,
        "oxidation": 5,
        "acylation": 2,
        "c_methylation": 1,
        "o_methylation": 1,
        "halogenation": 1,
    },
}


def resolve_edit_weights(preset: str) -> Dict[str, int]:
    if preset not in EDIT_WEIGHT_PRESETS:
        choices = ", ".join(sorted(EDIT_WEIGHT_PRESETS))
        raise ValueError(f"Unknown edit-weight preset {preset!r}; choose: {choices}")
    return dict(EDIT_WEIGHT_PRESETS[preset])

STEP1_RXNS: Tuple[Tuple[str, str], ...] = (
    ("oxidation", "[CH2:1]-[C,c]=[O,N,S]>>[CH:1]([OH])-[C,c]=[O,N,S]"),
    ("c_methylation", "[CH2:1]>>[CH:1]C"),
)


def _load_sibling(module_name: str, filename: str):
    path = SCRIPT_DIR / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_glyco_mod = None
_halo_mod = None
_acyl_mod = None


def glyco_module():
    global _glyco_mod
    if _glyco_mod is None:
        _glyco_mod = _load_sibling("glyco_02b_f", "02b_generate_glycosylation_augmentations.py")
    return _glyco_mod


def halo_module():
    global _halo_mod
    if _halo_mod is None:
        _halo_mod = _load_sibling("halo_02c_f", "02c_generate_halogenation_augmentations.py")
    return _halo_mod


def acyl_module():
    global _acyl_mod
    if _acyl_mod is None:
        _acyl_mod = _load_sibling("acyl_02e_f", "02e_generate_acylation_augmentations.py")
    return _acyl_mod


def canonical(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def _compile_step1() -> Dict[str, AllChem.ChemicalReaction]:
    out: Dict[str, AllChem.ChemicalReaction] = {}
    for name, smarts in STEP1_RXNS:
        rxn = AllChem.ReactionFromSmarts(smarts)
        if rxn is None:
            raise ValueError(f"Invalid SMARTS for {name}")
        out[name] = rxn
    return out


_COMPILED_STEP1 = _compile_step1()


def _one_reaction_product(
    mol: Chem.Mol,
    rxn: AllChem.ChemicalReaction,
    rng: random.Random,
    forbidden: Set[str],
) -> Optional[str]:
    canon_in = Chem.MolToSmiles(mol)
    try:
        outcomes = list(rxn.RunReactants((mol,)))
    except Exception:
        return None
    rng.shuffle(outcomes)
    for outcome in outcomes:
        for prod in outcome:
            if prod is None:
                continue
            try:
                Chem.SanitizeMol(prod)
            except (Chem.AtomValenceException, Chem.KekulizeException, ValueError):
                continue
            smi = Chem.MolToSmiles(prod)
            if smi == canon_in or smi in forbidden:
                continue
            return smi
    return None


def try_oxidation(current: Chem.Mol, rng: random.Random, forbidden: Set[str]) -> Optional[str]:
    return _one_reaction_product(current, _COMPILED_STEP1["oxidation"], rng, forbidden)


def try_c_methylation(current: Chem.Mol, rng: random.Random, forbidden: Set[str]) -> Optional[str]:
    return _one_reaction_product(current, _COMPILED_STEP1["c_methylation"], rng, forbidden)


def try_o_methylation(current: Chem.Mol, rng: random.Random, forbidden: Set[str]) -> Optional[str]:
    amod = acyl_module()
    sites = amod.find_ester_acceptor_oxygens(current)
    if not sites:
        return None
    rng.shuffle(sites)
    canon_in = Chem.MolToSmiles(current)
    for oh_idx in sites:
        prod = amod.o_methylate(current, oh_idx)
        if prod is None:
            continue
        smi = Chem.MolToSmiles(prod)
        if smi != canon_in and smi not in forbidden:
            return smi
    return None


def try_glycosylation(
    current: Chem.Mol,
    rng: random.Random,
    forbidden: Set[str],
    sugar_lib: Sequence[Tuple[str, Chem.Mol]],
    core_heavy: int,
    max_glyco_ratio: float,
) -> Optional[str]:
    gmod = glyco_module()
    sites = gmod.find_acceptor_oxygens(current)
    if not sites:
        return None
    canon_in = Chem.MolToSmiles(current)
    rng.shuffle(sites)
    for o_idx in sites:
        _name, sugar = rng.choice(list(sugar_lib))
        prod = gmod.attach_sugar(current, o_idx, sugar)
        if prod is None:
            continue
        if not gmod.passes_glyco_ratio(core_heavy, prod.GetNumHeavyAtoms(), max_glyco_ratio):
            continue
        smi = Chem.MolToSmiles(prod)
        if smi != canon_in and smi not in forbidden:
            return smi
    return None


def try_halogenation(current_smiles: str, rng: random.Random, forbidden: Set[str]) -> Optional[str]:
    hmod = halo_module()
    augs = hmod.halogenate_core(current_smiles, max_augs=1, rng=rng)
    for smi, _n, _cls in augs:
        if smi not in forbidden:
            return smi
    return None


def try_acylation(current: Chem.Mol, rng: random.Random, forbidden: Set[str]) -> Optional[str]:
    amod = acyl_module()
    sites = amod.find_ester_acceptor_oxygens(current)
    if not sites:
        return None
    canon_in = Chem.MolToSmiles(current)
    fragments = list(amod.ACYL_FRAGMENTS)
    rng.shuffle(fragments)
    rng.shuffle(sites)
    for acyl_class, acyl_smi in fragments:
        for oh_idx in sites[:4]:
            prod = amod.attach_acyl_ester(current, oh_idx, acyl_smi)
            if prod is None:
                continue
            smi = Chem.MolToSmiles(prod)
            if smi != canon_in and smi not in forbidden:
                return smi
    return None


def valid_edits(
    current_smiles: str,
    rng: random.Random,
    forbidden: Set[str],
    sugar_lib: Sequence[Tuple[str, Chem.Mol]],
    core_heavy: int,
    max_glyco_ratio: float,
) -> List[Tuple[str, str]]:
    """Return (edit_class, product_smiles) pairs feasible on ``current_smiles``."""
    mol = Chem.MolFromSmiles(current_smiles)
    if mol is None:
        return []

    options: List[Tuple[str, str]] = []

    ox = try_oxidation(mol, rng, forbidden)
    if ox:
        options.append(("oxidation", ox))

    cm = try_c_methylation(mol, rng, forbidden)
    if cm:
        options.append(("c_methylation", cm))

    om = try_o_methylation(mol, rng, forbidden)
    if om:
        options.append(("o_methylation", om))

    gly = try_glycosylation(mol, rng, forbidden, sugar_lib, core_heavy, max_glyco_ratio)
    if gly:
        options.append(("glycosylation", gly))

    halo = try_halogenation(current_smiles, rng, forbidden)
    if halo:
        options.append(("halogenation", halo))

    acyl = try_acylation(mol, rng, forbidden)
    if acyl:
        options.append(("acylation", acyl))

    return options


def apply_edit_class(
    current_smiles: str,
    edit_cls: str,
    rng: random.Random,
    forbidden: Set[str],
    sugar_lib: Sequence[Tuple[str, Chem.Mol]],
    core_heavy: int,
    max_glyco_ratio: float,
) -> Optional[str]:
    """Apply one named edit class to ``current_smiles`` (first feasible site)."""
    mol = Chem.MolFromSmiles(current_smiles)
    if mol is None:
        return None
    if edit_cls == "oxidation":
        return try_oxidation(mol, rng, forbidden)
    if edit_cls == "c_methylation":
        return try_c_methylation(mol, rng, forbidden)
    if edit_cls == "o_methylation":
        return try_o_methylation(mol, rng, forbidden)
    if edit_cls == "glycosylation":
        return try_glycosylation(
            mol, rng, forbidden, sugar_lib, core_heavy, max_glyco_ratio
        )
    if edit_cls == "halogenation":
        return try_halogenation(current_smiles, rng, forbidden)
    if edit_cls == "acylation":
        return try_acylation(mol, rng, forbidden)
    return None


def replay_sequence_trace(
    core_smiles: str,
    sequence: Sequence[str],
    rng: random.Random,
    sugar_lib: Sequence[Tuple[str, Chem.Mol]],
    max_glyco_ratio: float = 0.75,
) -> Optional[Tuple[List[str], List[str]]]:
    """
    Re-apply a stored edit-class sequence on ``core_smiles``.

    Returns ``(step_smiles, applied_sequence)`` where ``step_smiles[0]`` is the
    core and ``step_smiles[k]`` is the structure after edit ``k``.
    """
    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return None
    core_heavy = core_mol.GetNumHeavyAtoms()
    core_canon = Chem.MolToSmiles(core_mol)
    current = core_canon
    visited: Set[str] = {core_canon}
    step_smiles: List[str] = [core_canon]
    applied: List[str] = []
    for edit_cls in sequence:
        if not edit_cls:
            continue
        nxt = apply_edit_class(
            current,
            edit_cls,
            rng,
            visited,
            sugar_lib,
            core_heavy,
            max_glyco_ratio,
        )
        if nxt is None:
            return None
        applied.append(edit_cls)
        current = nxt
        visited.add(current)
        step_smiles.append(current)
    if not applied:
        return None
    return step_smiles, applied


def parse_step_smiles(value: Union[str, List[str], None]) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, list):
            return [str(v) for v in parsed]
    return None


def resolve_row_trace(
    core_smiles: str,
    aug_smiles: str,
    tailoring_class: str,
    step_smiles_field: Union[str, List[str], None],
    rng: random.Random,
    sugar_lib: Sequence[Tuple[str, Chem.Mol]],
    max_glyco_ratio: float = 0.75,
    replay_attempts: int = 64,
) -> Optional[Tuple[List[str], List[str], bool]]:
    """
    Return ``(step_smiles, edit_sequence, exact_match)`` for visualization.

    Uses stored ``step_smiles`` when present; otherwise replays ``tailoring_class``
    with seeded RNG until the final structure matches ``aug_smiles`` (if possible).
    """
    stored = parse_step_smiles(step_smiles_field)
    sequence = [s for s in str(tailoring_class).split("+") if s]
    if stored and len(stored) >= 2:
        applied = sequence[: len(stored) - 1]
        exact = canonical(stored[-1]) == canonical(aug_smiles)
        return stored, applied, exact

    target = canonical(aug_smiles)
    base_seed = rng.randint(0, 2**31 - 1)
    for attempt in range(replay_attempts):
        trial_rng = random.Random(base_seed + attempt)
        replayed = replay_sequence_trace(
            core_smiles, sequence, trial_rng, sugar_lib, max_glyco_ratio
        )
        if replayed is None:
            continue
        steps, applied = replayed
        if target is not None and canonical(steps[-1]) == target:
            return steps, applied, True
    replayed = replay_sequence_trace(
        core_smiles, sequence, random.Random(base_seed), sugar_lib, max_glyco_ratio
    )
    if replayed is None:
        return None
    steps, applied = replayed
    exact = target is not None and canonical(steps[-1]) == target
    return steps, applied, exact


def sequential_walk(
    core_smiles: str,
    rng: random.Random,
    min_steps: int,
    max_steps: int,
    sugar_lib: Sequence[Tuple[str, Chem.Mol]],
    max_glyco_ratio: float,
    edit_weights: Optional[Dict[str, int]] = None,
) -> Optional[Tuple[str, List[str], List[str]]]:
    """
    One site-aware random tailoring walk.

    Returns ``(final_smiles, step_sequence, step_smiles)`` or None if no step applied.
    ``step_smiles[0]`` is the core; ``step_smiles[k]`` follows edit ``k``.
    """
    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return None
    weights_map = edit_weights or EDIT_WEIGHTS
    core_heavy = core_mol.GetNumHeavyAtoms()
    core_canon = Chem.MolToSmiles(core_mol)

    n_target = rng.randint(min_steps, max_steps)
    current = core_canon
    sequence: List[str] = []
    step_smiles: List[str] = [core_canon]
    visited: Set[str] = {core_canon}

    for _ in range(n_target):
        options = valid_edits(
            current, rng, visited, sugar_lib, core_heavy, max_glyco_ratio
        )
        if not options:
            break
        classes = [c for c, _ in options]
        weights = [weights_map.get(c, 1) for c in classes]
        choice = rng.choices(options, weights=weights, k=1)[0]
        edit_cls, nxt = choice
        sequence.append(edit_cls)
        current = nxt
        visited.add(current)
        step_smiles.append(current)

    if not sequence or current == core_canon:
        return None
    return current, sequence, step_smiles


def walks_for_core(
    core_smiles: str,
    max_walks: int,
    rng: random.Random,
    min_steps: int,
    max_steps: int,
    sugar_lib: Sequence[Tuple[str, Chem.Mol]],
    max_glyco_ratio: float,
    edit_weights: Optional[Dict[str, int]] = None,
) -> List[Tuple[str, List[str], int, List[str]]]:
    """Distinct (final_smiles, sequence, n_added_heavy) from multiple walks."""
    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return []
    core_heavy = core_mol.GetNumHeavyAtoms()
    results: Dict[str, Tuple[List[str], int, List[str]]] = {}
    attempts = 0
    max_attempts = max_walks * 25
    while len(results) < max_walks and attempts < max_attempts:
        attempts += 1
        walked = sequential_walk(
            core_smiles,
            rng,
            min_steps,
            max_steps,
            sugar_lib,
            max_glyco_ratio,
            edit_weights=edit_weights,
        )
        if walked is None:
            continue
        final_smi, seq, step_smiles = walked
        if final_smi in results:
            continue
        final_mol = Chem.MolFromSmiles(final_smi)
        if final_mol is None:
            continue
        n_added = final_mol.GetNumHeavyAtoms() - core_heavy
        if n_added < 1:
            continue
        results[final_smi] = (seq, n_added, step_smiles)
    return [
        (smi, seq, n_added, steps)
        for smi, (seq, n_added, steps) in results.items()
    ]


def load_already_processed(output_path: Path, skipped_path: Path) -> Set[str]:
    processed: Set[str] = set()
    if output_path.exists():
        df = pd.read_parquet(output_path)
        if "pks_smiles" in df.columns:
            processed.update(df["pks_smiles"].unique().tolist())
    if skipped_path.exists():
        with open(skipped_path) as f:
            for item in json.load(f):
                processed.add(item["pks_smiles"])
    return processed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Site-aware sequential post-PKS tailoring (training + de novo)"
    )
    parser.add_argument("--input", type=str, action="append", dest="inputs")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--smiles-out", type=str, default=DEFAULT_SMILES_OUT)
    parser.add_argument("--stats", type=str, default=DEFAULT_STATS)
    parser.add_argument("--skipped", type=str, default=DEFAULT_SKIPPED)
    parser.add_argument("--min-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--max-walks-per-core", type=int, default=3)
    parser.add_argument("--max-glyco-ratio", type=float, default=0.75)
    parser.add_argument("--triplet-id-start", type=int, default=DEFAULT_TRIPLET_ID_START)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--flush-every", type=int, default=500)
    parser.add_argument(
        "--edit-weight-preset",
        type=str,
        default="default",
        choices=sorted(EDIT_WEIGHT_PRESETS),
        help="Sampling policy among feasible edits: default | uniform | events",
    )
    return parser.parse_args()


def _flush(
    output_path: Path,
    rows: List[dict],
    triplet_id: int,
) -> Tuple[int, int]:
    if not rows:
        return 0, triplet_id
    for row in rows:
        row["triplet_id"] = triplet_id
        triplet_id += 1
    df_new = pd.DataFrame(rows)
    if output_path.exists():
        df_out = pd.concat([pd.read_parquet(output_path), df_new], ignore_index=True)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_out = df_new
    df_out.to_parquet(output_path, index=False)
    return len(df_out), triplet_id


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    edit_weights = resolve_edit_weights(args.edit_weight_preset)
    gmod = glyco_module()
    sugar_lib = gmod.load_sugar_library()

    inputs = args.inputs or [DEFAULT_INPUT]
    cores: List[str] = []
    for input_str in inputs:
        path = Path(input_str)
        if not path.exists():
            raise FileNotFoundError(path)
        with open(path) as f:
            cores.extend(line.strip() for line in f if line.strip())

    output_path = Path(args.output)
    skipped_path = Path(args.skipped)
    smiles_out = Path(args.smiles_out)

    if args.resume:
        done = load_already_processed(output_path, skipped_path)
        if done:
            cores = [c for c in cores if c not in done]
            print(f"Resume: {len(done)} cores skipped, {len(cores)} remaining", flush=True)

    if args.limit is not None:
        cores = cores[: args.limit]
        print(f"Limiting to {args.limit} cores", flush=True)

    triplet_id = args.triplet_id_start
    if args.resume and output_path.exists():
        existing = pd.read_parquet(output_path, columns=["triplet_id"])
        if len(existing):
            triplet_id = int(existing["triplet_id"].max()) + 1

    rows: List[dict] = []
    new_skipped: List[dict] = []
    step_hist: Dict[str, int] = {}
    seq_len_hist: Dict[int, int] = {}
    n_added_all: List[int] = []
    total_written = 0

    for i, core_smiles in enumerate(cores):
        core_mol = Chem.MolFromSmiles(core_smiles)
        if core_mol is None:
            new_skipped.append({"pks_smiles": core_smiles, "reason": "rdkit_error"})
            continue
        core_heavy = core_mol.GetNumHeavyAtoms()
        walks = walks_for_core(
            core_smiles,
            args.max_walks_per_core,
            rng,
            args.min_steps,
            args.max_steps,
            sugar_lib,
            args.max_glyco_ratio,
            edit_weights=edit_weights,
        )
        if not walks:
            new_skipped.append({
                "pks_smiles": core_smiles,
                "reason": "no_sequential_products",
                "core_heavy": core_heavy,
            })
            continue
        for aug_smiles, sequence, n_added, step_smiles in walks:
            seq_key = "+".join(sequence)
            for step in sequence:
                step_hist[step] = step_hist.get(step, 0) + 1
            seq_len_hist[len(sequence)] = seq_len_hist.get(len(sequence), 0) + 1
            n_added_all.append(n_added)
            rows.append({
                "pks_smiles": core_smiles,
                "aug_smiles": aug_smiles,
                "source": "sequential",
                "n_added_atoms": int(n_added),
                "core_heavy_atoms": int(core_heavy),
                "tailoring_class": seq_key,
                "n_tailoring_steps": len(sequence),
                "step_smiles": json.dumps(step_smiles),
            })

        if (i + 1) % args.flush_every == 0:
            total_written, triplet_id = _flush(output_path, rows, triplet_id)
            rows = []
            print(f"Processed {i + 1}/{len(cores)} cores | rows: {total_written}", flush=True)

    if rows:
        total_written, triplet_id = _flush(output_path, rows, triplet_id)
    elif output_path.exists():
        total_written = len(pd.read_parquet(output_path))

    if new_skipped:
        if skipped_path.exists():
            with open(skipped_path) as f:
                all_skipped = json.load(f) + new_skipped
        else:
            all_skipped = new_skipped
        skipped_path.parent.mkdir(parents=True, exist_ok=True)
        with open(skipped_path, "w") as f:
            json.dump(all_skipped, f, indent=2)

    if output_path.exists():
        df_all = pd.read_parquet(output_path)
        uniq_aug = df_all["aug_smiles"].drop_duplicates()
        smiles_out.parent.mkdir(parents=True, exist_ok=True)
        smiles_out.write_text("\n".join(uniq_aug.tolist()) + "\n")
        print(f"Wrote {len(uniq_aug)} unique candidate SMILES -> {smiles_out}", flush=True)

    stats = {
        "inputs": [str(Path(p)) for p in inputs],
        "output": str(output_path),
        "smiles_out": str(smiles_out),
        "min_steps": args.min_steps,
        "max_steps": args.max_steps,
        "max_walks_per_core": args.max_walks_per_core,
        "edit_weight_preset": args.edit_weight_preset,
        "edit_weights": edit_weights,
        "seed": args.seed,
        "triplet_id_start": args.triplet_id_start,
        "this_run": {
            "cores_processed": len(cores),
            "cores_skipped": len(new_skipped),
            "products_generated": len(n_added_all),
            "step_counts": step_hist,
            "sequence_length_counts": seq_len_hist,
        },
        "cumulative_total_rows": total_written,
        "atoms_added": {
            "mean": float(np.mean(n_added_all)) if n_added_all else None,
            "median": float(np.median(n_added_all)) if n_added_all else None,
        },
    }
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats, "w") as f:
        json.dump(stats, f, indent=2)

    print("\n" + "=" * 60)
    print("SEQUENTIAL TAILORING SUMMARY")
    print("=" * 60)
    print(f"Cores processed:     {len(cores)}")
    print(f"Cores skipped:       {len(new_skipped)}")
    print(f"Products generated:  {len(n_added_all)}")
    print(f"Total rows:          {total_written}")
    print(f"Step breakdown:      {step_hist}")
    print(f"Seq length counts:   {seq_len_hist}")
    print("=" * 60)


if __name__ == "__main__":
    main()
