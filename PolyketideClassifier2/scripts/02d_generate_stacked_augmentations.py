"""
Generate compositional (multi-step) post-PKS augmentations for atom-attribution v2.

Applies a biomimetic first tailoring edit via RDKit (oxidation, C-methylation, or
O-methylation), then a second edit via the glycosylation (02b) or halogenation
(02c) generators on the *intermediate* product. Labels downstream still anchor to
the original PKS core (``pks_smiles``) via MCS in ``23_label_triplet_atoms.py``.

Recipes (step1 -> step2):
  oxidation      -> glycosylation | halogenation
  c_methylation  -> glycosylation | halogenation
  o_methylation  -> glycosylation | halogenation

Output schema matches ``02`` / ``02b`` / ``02c`` with ``source = "stacked"``.

Usage:
    python 02d_generate_stacked_augmentations.py \
        --input ../data/processed/pks_products_tier_b_4_12ext_no_stereo_mal_mmal_mxmal_emal_allylmal_hmal_SMILES.txt \
        --output ../data/processed/pks_stacked_augmentations.parquet \
        --max-augs 4 --resume
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT = (
    "../data/processed/"
    "pks_products_tier_b_4_12ext_no_stereo_mal_mmal_mxmal_emal_allylmal_hmal_SMILES.txt"
)
DEFAULT_OUTPUT = "../data/processed/pks_stacked_augmentations.parquet"
DEFAULT_STATS = "../data/processed/pks_stacked_stats.json"
DEFAULT_SKIPPED = "../data/processed/pks_stacked_skipped.json"
DEFAULT_TRIPLET_ID_START = 5_100_000

STEP1_RXNS: Tuple[Tuple[str, str], ...] = (
    ("oxidation", "[CH2:1]-[C,c]=[O,N,S]>>[CH:1]([OH])-[C,c]=[O,N,S]"),
    ("c_methylation", "[CH2:1]>>[CH:1]C"),
    ("o_methylation", "[OH:1]>>[O:1]C"),
)

STACK_RECIPES: Tuple[Tuple[str, str], ...] = (
    ("oxidation", "glycosylation"),
    ("oxidation", "halogenation"),
    ("c_methylation", "glycosylation"),
    ("c_methylation", "halogenation"),
    ("o_methylation", "glycosylation"),
    ("o_methylation", "halogenation"),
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


def glyco_module():
    global _glyco_mod
    if _glyco_mod is None:
        _glyco_mod = _load_sibling("glyco_02b", "02b_generate_glycosylation_augmentations.py")
    return _glyco_mod


def halo_module():
    global _halo_mod
    if _halo_mod is None:
        _halo_mod = _load_sibling("halo_02c", "02c_generate_halogenation_augmentations.py")
    return _halo_mod


def canonical(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def _compile_step1_rxns() -> List[Tuple[str, AllChem.ChemicalReaction]]:
    compiled: List[Tuple[str, AllChem.ChemicalReaction]] = []
    for name, smarts in STEP1_RXNS:
        rxn = AllChem.ReactionFromSmarts(smarts)
        if rxn is None:
            raise ValueError(f"Invalid step-1 SMARTS for {name}: {smarts}")
        compiled.append((name, rxn))
    return compiled


_COMPILED_STEP1 = _compile_step1_rxns()


def step1_products(
    core_smiles: str,
    step1_class: str,
    max_products: int,
    rng: random.Random,
) -> List[str]:
    """Return distinct canonical SMILES after one step-1 edit."""
    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return []
    core_canon = Chem.MolToSmiles(core_mol)
    rxn_map = {name: rxn for name, rxn in _COMPILED_STEP1}
    rxn = rxn_map.get(step1_class)
    if rxn is None:
        return []

    candidates: List[str] = []
    seen: Set[str] = {core_canon}
    try:
        products = rxn.RunReactants((core_mol,))
    except Exception:
        return []
    product_list = list(products)
    rng.shuffle(product_list)
    for outcome in product_list:
        if len(candidates) >= max_products:
            break
        for mol in outcome:
            if mol is None:
                continue
            try:
                Chem.SanitizeMol(mol)
            except (Chem.AtomValenceException, Chem.KekulizeException, ValueError):
                continue
            smi = Chem.MolToSmiles(mol)
            if smi in seen:
                continue
            seen.add(smi)
            candidates.append(smi)
            break
    return candidates


def apply_second_step(
    intermediate_smiles: str,
    second_step: str,
    rng: random.Random,
    sugar_lib: Sequence[Tuple[str, Chem.Mol]],
    count_weights: Dict[int, int],
) -> List[Tuple[str, int]]:
    if second_step == "glycosylation":
        gmod = glyco_module()
        return gmod.glycosylate_core(
            intermediate_smiles,
            sugar_lib,
            count_weights,
            max_augs=1,
            rng=rng,
            enforce_tier_caps=True,
        )
    if second_step == "halogenation":
        hmod = halo_module()
        augs = hmod.halogenate_core(intermediate_smiles, max_augs=1, rng=rng)
        return [(smi, n_added) for smi, n_added, _site in augs]
    return []


def stacked_augmentations(
    core_smiles: str,
    max_augs: int,
    rng: random.Random,
    sugar_lib: Sequence[Tuple[str, Chem.Mol]],
    count_weights: Dict[int, int],
    max_step1_per_recipe: int = 2,
) -> List[Tuple[str, int, str]]:
    """
    Return (aug_smiles, n_added_vs_core, tailoring_stack) tuples.
    """
    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return []
    core_n = core_mol.GetNumAtoms()
    results: Dict[str, Tuple[int, str]] = {}
    recipes = list(STACK_RECIPES)
    rng.shuffle(recipes)

    for step1_class, second_step in recipes:
        if len(results) >= max_augs:
            break
        intermediates = step1_products(
            core_smiles, step1_class, max_step1_per_recipe, rng
        )
        for inter_smi in intermediates:
            if len(results) >= max_augs:
                break
            for aug_smi, _n_added_inter in apply_second_step(
                inter_smi, second_step, rng, sugar_lib, count_weights
            ):
                aug_mol = Chem.MolFromSmiles(aug_smi)
                if aug_mol is None:
                    continue
                n_added = aug_mol.GetNumAtoms() - core_n
                if n_added < 2:
                    continue
                stack_label = f"{step1_class}+{second_step}"
                if aug_smi not in results:
                    results[aug_smi] = (n_added, stack_label)
                break
    return [(smi, n_added, stack) for smi, (n_added, stack) in results.items()]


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
        description="Generate compositional stacked post-PKS augmentations (v2)"
    )
    parser.add_argument("--input", type=str, action="append", dest="inputs")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--stats", type=str, default=DEFAULT_STATS)
    parser.add_argument("--skipped", type=str, default=DEFAULT_SKIPPED)
    parser.add_argument("--max-augs", type=int, default=4)
    parser.add_argument("--triplet-id-start", type=int, default=DEFAULT_TRIPLET_ID_START)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--flush-every", type=int, default=500)
    return parser.parse_args()


def _flush(output_path: Path, rows: List[dict], triplet_id: int) -> Tuple[int, int]:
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
    gmod = glyco_module()
    sugar_lib = gmod.load_sugar_library()
    count_weights = dict(gmod.DEFAULT_COUNT_WEIGHTS)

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
        existing = pd.read_parquet(output_path)
        if "triplet_id" in existing.columns and len(existing):
            triplet_id = int(existing["triplet_id"].max()) + 1

    rows: List[dict] = []
    new_skipped: List[dict] = []
    stack_counts: Dict[str, int] = {}
    n_added_all: List[int] = []
    augs_per_core: List[int] = []
    total_written = 0

    for i, core_smiles in enumerate(cores):
        core_mol = Chem.MolFromSmiles(core_smiles)
        if core_mol is None:
            new_skipped.append({"pks_smiles": core_smiles, "reason": "rdkit_error"})
            continue
        core_heavy = core_mol.GetNumHeavyAtoms()
        augs = stacked_augmentations(
            core_smiles, args.max_augs, rng, sugar_lib, count_weights
        )
        if not augs:
            new_skipped.append({
                "pks_smiles": core_smiles,
                "reason": "no_stacked_products",
                "core_heavy": core_heavy,
            })
            continue
        augs_per_core.append(len(augs))
        for aug_smiles, n_added, stack in augs:
            n_added_all.append(int(n_added))
            stack_counts[stack] = stack_counts.get(stack, 0) + 1
            rows.append({
                "pks_smiles": core_smiles,
                "aug_smiles": aug_smiles,
                "source": "stacked",
                "n_added_atoms": int(n_added),
                "core_heavy_atoms": int(core_heavy),
                "tailoring_class": stack,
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

    stats = {
        "inputs": [str(Path(p)) for p in inputs],
        "output": str(output_path),
        "max_augs": args.max_augs,
        "stack_recipes": list(STACK_RECIPES),
        "step1_rxns": list(STEP1_RXNS),
        "seed": args.seed,
        "triplet_id_start": args.triplet_id_start,
        "this_run": {
            "cores_processed": len(cores),
            "cores_skipped": len(new_skipped),
            "augmentations_generated": len(n_added_all),
            "stack_counts": stack_counts,
        },
        "cumulative_total_rows": total_written,
        "augs_per_core": {
            "mean": float(np.mean(augs_per_core)) if augs_per_core else None,
            "max": int(np.max(augs_per_core)) if augs_per_core else None,
        },
        "atoms_added": {
            "mean": float(np.mean(n_added_all)) if n_added_all else None,
            "median": float(np.median(n_added_all)) if n_added_all else None,
        },
    }
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats, "w") as f:
        json.dump(stats, f, indent=2)

    print("\n" + "=" * 60)
    print("STACKED AUGMENTATION SUMMARY")
    print("=" * 60)
    print(f"Cores processed:     {len(cores)}")
    print(f"Cores skipped:     {len(new_skipped)}")
    print(f"Augmentations:     {len(n_added_all)}")
    print(f"Total rows:          {total_written}")
    print(f"Stack breakdown:     {stack_counts}")
    print("=" * 60)


if __name__ == "__main__":
    main()
