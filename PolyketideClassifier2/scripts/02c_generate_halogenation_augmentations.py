"""
Generate biomimetic halogenation augmentations for atom-attribution training.

DORAnet halogenation rules in ``JN3604IMT_tailoring_rules.tsv`` require aromatic /
scaffold-locked reactant SMARTS and produced **zero** products on Tier A PKS cores
during ``02_generate_PKS_augmentations.py``. Polyketide halogenases nonetheless
decorate activated positions (aromatic rings, alpha-to-carbonyl, allylic sites) on
larger aglycones — exactly the Tier B/C core scale.

This script mirrors ``02b_generate_glycosylation_augmentations.py``: for each PKS
core it finds halogenatable sites and appends Cl or Br via RDKit reactions. The core
skeleton is preserved so ``23_label_triplet_atoms.py`` labels core atoms as PKS (1)
and the halogen as tailoring (0).

Output schema matches ``02`` / ``02b``::

    triplet_id, pks_smiles, aug_smiles, source, n_added_atoms, core_heavy_atoms,
    tailoring_class

Usage:
    python 02c_generate_halogenation_augmentations.py \
        --input ../data/processed/<tier_b>_SMILES.txt \
        --input ../data/processed/<tier_c_pilot>_SMILES.txt \
        --output ../data/processed/pks_halogenation_augmentations.parquet \
        --max-augs 4 --resume
"""

from __future__ import annotations

import argparse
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

DEFAULT_INPUT = "../data/processed/pks_products_tier_b_4_12ext_no_stereo_mal_mmal_mxmal_emal_allylmal_hmal_SMILES.txt"
DEFAULT_OUTPUT = "../data/processed/pks_halogenation_augmentations.parquet"
DEFAULT_STATS = "../data/processed/pks_halogenation_stats.json"
DEFAULT_SKIPPED = "../data/processed/pks_halogenation_skipped.json"
DEFAULT_TRIPLET_ID_START = 4_000_000

# Site classes ordered by polyketide halogenase preference (aromatic > activated).
SITE_RXNS: Tuple[Tuple[str, str], ...] = (
    (
        "aromatic",
        "[cH:1]>>[c:1][Cl,Br]",
    ),
    (
        "alpha_carbonyl",
        "[CH2:1]-[C,c]=[O,N,S]>>[CH:1]([Cl,Br])-[C,c]=[O,N,S]",
    ),
    (
        "allylic",
        "[CH2:1]-[C,c]=[C,c]>>[CH:1]([Cl,Br])-[C,c]=[C,c]",
    ),
)

HALOGENS: Tuple[str, ...] = ("Cl", "Br")


def canonical(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def _compile_rxns() -> List[Tuple[str, AllChem.ChemicalReaction]]:
    compiled: List[Tuple[str, AllChem.ChemicalReaction]] = []
    for site_cls, smarts in SITE_RXNS:
        rxn = AllChem.ReactionFromSmarts(smarts)
        if rxn is None:
            raise ValueError(f"Invalid halogenation SMARTS for {site_cls}: {smarts}")
        compiled.append((site_cls, rxn))
    return compiled


_COMPILED_RXNS = _compile_rxns()


def halogenate_core(
    core_smiles: str,
    max_augs: int,
    rng: random.Random,
) -> List[Tuple[str, int, str]]:
    """
    Return up to ``max_augs`` distinct (aug_smiles, n_added_atoms, site_class) tuples.
    """
    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return []

    core_n = core_mol.GetNumAtoms()
    core_canon = Chem.MolToSmiles(core_mol)
    candidates: List[Tuple[str, int, str]] = []
    seen: Set[str] = set()

    # Shuffle site classes so we don't always chlorinate the same aromatic ring first.
    site_order = list(_COMPILED_RXNS)
    rng.shuffle(site_order)

    for site_cls, rxn in site_order:
        try:
            products = rxn.RunReactants((core_mol,))
        except Exception:
            continue
        if not products:
            continue
        product_list = list(products)
        rng.shuffle(product_list)
        for prod_tuple in product_list:
            for prod_mol in prod_tuple:
                if prod_mol is None:
                    continue
                try:
                    Chem.SanitizeMol(prod_mol)
                except Exception:
                    continue
                smi = canonical(Chem.MolToSmiles(prod_mol))
                if smi is None or smi == core_canon or smi in seen:
                    continue
                n_added = prod_mol.GetNumAtoms() - core_n
                if n_added < 1:
                    continue
                seen.add(smi)
                candidates.append((smi, n_added, site_cls))
                if len(candidates) >= max_augs * 3:
                    break
            if len(candidates) >= max_augs * 3:
                break

    if not candidates:
        return []

    # Prefer one product per site class, then fill remaining slots.
    by_site: Dict[str, List[Tuple[str, int, str]]] = {}
    for item in candidates:
        by_site.setdefault(item[2], []).append(item)

    kept: List[Tuple[str, int, str]] = []
    kept_smiles: Set[str] = set()
    for site_cls in ("aromatic", "alpha_carbonyl", "allylic"):
        if len(kept) >= max_augs:
            return kept
        pool = by_site.get(site_cls, [])
        rng.shuffle(pool)
        for smi, n_added, cls in pool:
            if smi in kept_smiles:
                continue
            kept.append((smi, n_added, cls))
            kept_smiles.add(smi)
            break

    rng.shuffle(candidates)
    for smi, n_added, cls in candidates:
        if len(kept) >= max_augs:
            break
        if smi in kept_smiles:
            continue
        kept.append((smi, n_added, cls))
        kept_smiles.add(smi)
    return kept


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
    p = argparse.ArgumentParser(
        description="Generate biomimetic halogenation augmentations for atom attribution"
    )
    p.add_argument(
        "--input",
        type=str,
        action="append",
        dest="inputs",
        help="PKS core SMILES file(s); repeat for Tier B/C.",
    )
    p.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    p.add_argument("--stats", type=str, default=DEFAULT_STATS)
    p.add_argument("--skipped", type=str, default=DEFAULT_SKIPPED)
    p.add_argument("--max-augs", type=int, default=4,
                   help="Max distinct halogenation products kept per PKS core")
    p.add_argument("--triplet-id-start", type=int, default=DEFAULT_TRIPLET_ID_START)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None,
                   help="Cap cores processed this run (after resume filtering)")
    p.add_argument("--resume", action="store_true",
                   help="Skip cores already present in --output / --skipped")
    p.add_argument("--flush-every", type=int, default=2000)
    args = p.parse_args()
    if not args.inputs:
        args.inputs = [DEFAULT_INPUT]
    return args


def _flush(output_path: Path, rows: List[dict], triplet_id: int) -> Tuple[int, int]:
    if not rows:
        return 0, triplet_id
    for row in rows:
        row["triplet_id"] = triplet_id
        triplet_id += 1
    df_new = pd.DataFrame(rows)
    if output_path.exists():
        df_old = pd.read_parquet(output_path)
        df_out = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_out = df_new
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(output_path, index=False)
    return len(df_out), triplet_id


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)

    output_path = Path(args.output)
    skipped_path = Path(args.skipped)
    for input_str in args.inputs:
        if not Path(input_str).exists():
            raise FileNotFoundError(f"Input file not found: {input_str}")

    cores: List[str] = []
    for input_str in args.inputs:
        with open(input_str) as f:
            file_cores = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(file_cores)} cores from {input_str}", flush=True)
        cores.extend(file_cores)
    print(f"Total cores: {len(cores)}", flush=True)

    if args.resume:
        done = load_already_processed(output_path, skipped_path)
        if done:
            cores = [c for c in cores if c not in done]
            print(f"Resume: {len(done)} cores already processed, {len(cores)} remaining", flush=True)

    if args.limit is not None and len(cores) > args.limit:
        cores = cores[: args.limit]
        print(f"Limiting to {args.limit} cores this run", flush=True)

    rows: List[dict] = []
    new_skipped: List[dict] = []
    n_added_all: List[int] = []
    site_counts: Dict[str, int] = {}
    augs_per_core: List[int] = []
    total_written = 0
    triplet_id = args.triplet_id_start
    if args.resume and output_path.exists():
        existing = pd.read_parquet(output_path)
        if "triplet_id" in existing.columns and len(existing):
            triplet_id = int(existing["triplet_id"].max()) + 1

    for i, core_smiles in enumerate(cores):
        core_mol = Chem.MolFromSmiles(core_smiles)
        if core_mol is None:
            new_skipped.append({"pks_smiles": core_smiles, "reason": "rdkit_error"})
            continue
        core_heavy = core_mol.GetNumHeavyAtoms()
        augs = halogenate_core(core_smiles, args.max_augs, rng)
        if not augs:
            new_skipped.append({
                "pks_smiles": core_smiles,
                "reason": "no_halogenation_site",
                "core_heavy": core_heavy,
            })
            continue
        augs_per_core.append(len(augs))
        for aug_smiles, n_added, site_cls in augs:
            n_added_all.append(int(n_added))
            site_counts[site_cls] = site_counts.get(site_cls, 0) + 1
            rows.append({
                "pks_smiles": core_smiles,
                "aug_smiles": aug_smiles,
                "source": "halogenation",
                "n_added_atoms": int(n_added),
                "core_heavy_atoms": int(core_heavy),
                "tailoring_class": site_cls,
            })

        if (i + 1) % args.flush_every == 0:
            total_written, triplet_id = _flush(output_path, rows, triplet_id)
            rows = []
            print(f"Processed {i + 1}/{len(cores)} cores | total rows: {total_written}", flush=True)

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
        "inputs": [str(Path(p)) for p in args.inputs],
        "output": str(output_path),
        "max_augs": args.max_augs,
        "site_rxns": [cls for cls, _ in SITE_RXNS],
        "seed": args.seed,
        "triplet_id_start": args.triplet_id_start,
        "this_run": {
            "cores_processed": len(cores),
            "cores_skipped": len(new_skipped),
            "augmentations_generated": len(n_added_all),
            "site_class_counts": site_counts,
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
    print("HALOGENATION AUGMENTATION SUMMARY")
    print("=" * 60)
    print(f"Cores processed:        {stats['this_run']['cores_processed']}")
    print(f"Cores skipped:          {stats['this_run']['cores_skipped']}")
    print(f"Augmentations this run: {stats['this_run']['augmentations_generated']}")
    print(f"Total rows in output:   {total_written}")
    if site_counts:
        print(f"Site classes:           {site_counts}")
    print(f"Wrote {output_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
