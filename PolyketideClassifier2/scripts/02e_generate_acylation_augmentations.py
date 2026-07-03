"""
Generate biomimetic acylation / O-alkylation augmentations for atom-attribution v2.

Covers post-PKS chemistry underrepresented in DORAnet Tier-B runs:
  * O-acetylation / O-propionylation (ester on aglycone alcohols)
  * O-methylation (methoxy ether; distinct from C-methylation)
  * Maleamate / malonate ester appendages (bafilomycin-class side chains)

Core skeleton is preserved; appended acyl atoms are tailoring (0) downstream via
MCS against the original ``pks_smiles``.

Output schema matches ``02`` / ``02b`` with ``source = "acylation"``.

Usage:
    python 02e_generate_acylation_augmentations.py \
        --input ../data/processed/pks_products_tier_b_4_12ext_no_stereo_mal_mmal_mxmal_emal_allylmal_hmal_SMILES.txt \
        --output ../data/processed/pks_acylation_augmentations.parquet \
        --max-augs 4 --resume
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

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
DEFAULT_OUTPUT = "../data/processed/pks_acylation_augmentations.parquet"
DEFAULT_STATS = "../data/processed/pks_acylation_stats.json"
DEFAULT_SKIPPED = "../data/processed/pks_acylation_skipped.json"
DEFAULT_TRIPLET_ID_START = 5_600_000

# (class_name, acyl_carboxylic_acid_SMILES) — attached via ester condensation.
ACYL_FRAGMENTS: Tuple[Tuple[str, str], ...] = (
    ("acetate", "CC(=O)O"),
    ("propionate", "CCC(=O)O"),
    ("malonate_methyl", "COC(=O)CC(=O)O"),
    ("maleamate", "NC(=O)C=CC(=O)O"),
)

OMETHYL_RXN = AllChem.ReactionFromSmarts("[OH:1]>>[O:1]C")


def canonical(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def find_ester_acceptor_oxygens(mol: Chem.Mol) -> List[int]:
    """Hydroxyl oxygens eligible for esterification (same filter as glyco acceptors)."""
    sites: List[int] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 8:
            continue
        if atom.GetTotalNumHs() < 1 or atom.GetDegree() != 1:
            continue
        carbon = atom.GetNeighbors()[0]
        if carbon.GetAtomicNum() != 6:
            continue
        if any(
            b.GetBondType() == Chem.BondType.DOUBLE
            and b.GetOtherAtom(carbon).GetAtomicNum() == 8
            for b in carbon.GetBonds()
        ):
            continue
        sites.append(atom.GetIdx())
    return sites


def attach_acyl_ester(
    aglycone: Chem.Mol,
    oh_idx: int,
    acyl_smiles: str,
) -> Optional[Chem.Mol]:
    """Condense aglycone OH with a carboxylic acid to form an ester (-H2O)."""
    acyl = Chem.MolFromSmiles(acyl_smiles)
    if acyl is None:
        return None

    acyl_carbonyl_c: Optional[int] = None
    acid_o_idx: Optional[int] = None
    for atom in acyl.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        if any(
            b.GetBondType() == Chem.BondType.DOUBLE
            and b.GetOtherAtom(atom).GetAtomicNum() == 8
            for b in atom.GetBonds()
        ):
            acyl_carbonyl_c = atom.GetIdx()
            for nb in atom.GetNeighbors():
                if nb.GetAtomicNum() == 8 and nb.GetDegree() == 1:
                    acid_o_idx = nb.GetIdx()
                    break
            break
    if acyl_carbonyl_c is None or acid_o_idx is None:
        return None

    rw = Chem.RWMol(Chem.CombineMols(aglycone, acyl))
    n_ag = aglycone.GetNumAtoms()
    rw.AddBond(oh_idx, n_ag + acyl_carbonyl_c, Chem.BondType.SINGLE)
    rw.RemoveAtom(n_ag + acid_o_idx)
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except (Chem.AtomValenceException, Chem.KekulizeException, ValueError):
        return None
    if any(a.GetNumRadicalElectrons() != 0 for a in mol.GetAtoms()):
        return None
    return mol


def o_methylate(mol: Chem.Mol, oh_idx: int) -> Optional[Chem.Mol]:
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(oh_idx).SetNumExplicitHs(0)
    methyl = Chem.Atom(6)
    methyl_idx = rw.AddAtom(methyl)
    rw.AddBond(oh_idx, methyl_idx, Chem.BondType.SINGLE)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except (Chem.AtomValenceException, Chem.KekulizeException, ValueError):
        return None
    return out


def acylate_core(
    core_smiles: str,
    max_augs: int,
    rng: random.Random,
) -> List[Tuple[str, int, str]]:
    core_mol = Chem.MolFromSmiles(core_smiles)
    if core_mol is None:
        return []
    core_n = core_mol.GetNumAtoms()
    core_canon = Chem.MolToSmiles(core_mol)
    results: Dict[str, Tuple[int, str]] = {}

    fragments = list(ACYL_FRAGMENTS)
    rng.shuffle(fragments)
    for acyl_class, acyl_smi in fragments:
        if len(results) >= max_augs:
            break
        sites = find_ester_acceptor_oxygens(core_mol)
        if not sites:
            break
        rng.shuffle(sites)
        for oh_idx in sites[:3]:
            product = attach_acyl_ester(core_mol, oh_idx, acyl_smi)
            if product is None:
                continue
            smi = Chem.MolToSmiles(product)
            if smi == core_canon or smi in results:
                continue
            results[smi] = (product.GetNumAtoms() - core_n, acyl_class)
            break

    if len(results) < max_augs and OMETHYL_RXN is not None:
        sites = find_ester_acceptor_oxygens(core_mol)
        rng.shuffle(sites)
        for oh_idx in sites[:4]:
            if len(results) >= max_augs:
                break
            product = o_methylate(core_mol, oh_idx)
            if product is None:
                continue
            smi = Chem.MolToSmiles(product)
            if smi == core_canon or smi in results:
                continue
            results[smi] = (product.GetNumAtoms() - core_n, "o_methylation")
    return [(smi, n_added, cls) for smi, (n_added, cls) in results.items()]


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
    parser = argparse.ArgumentParser(description="Generate acylation augmentations (v2)")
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
    class_counts: Dict[str, int] = {}
    n_added_all: List[int] = []
    total_written = 0

    for i, core_smiles in enumerate(cores):
        core_mol = Chem.MolFromSmiles(core_smiles)
        if core_mol is None:
            new_skipped.append({"pks_smiles": core_smiles, "reason": "rdkit_error"})
            continue
        core_heavy = core_mol.GetNumHeavyAtoms()
        augs = acylate_core(core_smiles, args.max_augs, rng)
        if not augs:
            new_skipped.append({
                "pks_smiles": core_smiles,
                "reason": "no_acylation_site",
                "core_heavy": core_heavy,
            })
            continue
        for aug_smiles, n_added, acyl_class in augs:
            n_added_all.append(int(n_added))
            class_counts[acyl_class] = class_counts.get(acyl_class, 0) + 1
            rows.append({
                "pks_smiles": core_smiles,
                "aug_smiles": aug_smiles,
                "source": "acylation",
                "n_added_atoms": int(n_added),
                "core_heavy_atoms": int(core_heavy),
                "tailoring_class": acyl_class,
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
        "acyl_fragments": list(ACYL_FRAGMENTS),
        "max_augs": args.max_augs,
        "seed": args.seed,
        "this_run": {
            "cores_processed": len(cores),
            "cores_skipped": len(new_skipped),
            "augmentations_generated": len(n_added_all),
            "class_counts": class_counts,
        },
        "cumulative_total_rows": total_written,
    }
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats, "w") as f:
        json.dump(stats, f, indent=2)

    print("\n" + "=" * 60)
    print("ACYLATION AUGMENTATION SUMMARY")
    print("=" * 60)
    print(f"Cores processed:   {len(cores)}")
    print(f"Augmentations:     {len(n_added_all)}")
    print(f"Total rows:        {total_written}")
    print(f"Class breakdown:   {class_counts}")
    print("=" * 60)


if __name__ == "__main__":
    main()
