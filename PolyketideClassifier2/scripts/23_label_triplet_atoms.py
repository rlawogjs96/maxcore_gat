"""
Atom labels for DORAnet tailoring augmentations: atoms matching PKS anchor = 1, else 0.

Uses krswaps.pks_precursor_atoms(pks_mol, aug_mol) on the augmentation vs anchor.

Consumes the long-format output of 02_generate_PKS_augmentations.py
(columns: pks_smiles, aug_smiles, source, n_added_atoms). Legacy triplet
parquets (enzymatic_aug_smiles / synthetic_aug_smiles) are still supported.

Usage (full Tier A run; use --resume after interruption):
  export PYTHONPATH="/path/to/max_subset/RetroTideV2:$PYTHONPATH"
  python 23_label_triplet_atoms.py \
    --input ../data/processed/pks_tailoring_augmentations.parquet \
    --resume --flush-every 5000
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from typing import List, Optional, Set

import pandas as pd
from rdkit import Chem

from atom_label_io import DEFAULT_CHUNKS, DEFAULT_LABELS, load_done_triplet_ids, pks_precursor_atoms

SCRIPT_DIR = Path(__file__).resolve().parent
_tp_spec = importlib.util.spec_from_file_location(
    "tailoring_plausibility", SCRIPT_DIR / "tailoring_plausibility.py"
)
_tailoring_plausibility = importlib.util.module_from_spec(_tp_spec)
assert _tp_spec.loader is not None
_tp_spec.loader.exec_module(_tailoring_plausibility)
OUTPUT_DIR = SCRIPT_DIR.parent / "data" / "labels"
MANIFEST_OUT = OUTPUT_DIR / "triplet_atom_manifest.json"


def mol_from_smiles(smiles: str) -> Optional[Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.RemoveHs(mol)


def label_aug(
    pks_mol: Chem.Mol,
    aug_smiles: str,
    source: str,
    triplet_id: int,
    pks_smiles: str,
) -> List[dict]:
    aug_mol = mol_from_smiles(aug_smiles)
    if aug_mol is None:
        return []
    core = pks_precursor_atoms(pks_mol, aug_mol)
    rows = []
    for i in range(aug_mol.GetNumAtoms()):
        rows.append({
            "triplet_id": triplet_id,
            "source": source,
            "pks_smiles": pks_smiles,
            "aug_smiles": aug_smiles,
            "atom_idx": i,
            "label": 1 if i in core else 0,
            "label_meaning": "pks" if i in core else "tailoring",
        })
    return rows


def write_chunk(chunks_dir: Path, chunk_idx: int, rows: List[dict]) -> Path:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    path = chunks_dir / f"chunk_{chunk_idx:06d}.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def count_labeled_triplets(labels_path: Path, chunks_dir: Path) -> int:
    return len(load_done_triplet_ids(labels_path, chunks_dir))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--start-offset", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--flush-every", type=int, default=5000)
    parser.add_argument(
        "--skip-plausibility-filter",
        action="store_true",
        help="Skip redundant tailoring plausibility filtering for catalogs already filtered upstream.",
    )
    args = parser.parse_args()

    tri = pd.read_parquet(args.input)
    if "triplet_id" not in tri.columns:
        tri = tri.reset_index().rename(columns={"index": "triplet_id"})

    if (
        not args.skip_plausibility_filter
        and "aug_smiles" in tri.columns
        and "pks_smiles" in tri.columns
    ):
        n_before = len(tri)
        keep = []
        for row in tri.itertuples(index=False):
            n_added = getattr(row, "n_added_atoms", None)
            if pd.isna(n_added) and hasattr(row, "aug_smiles"):
                pm = Chem.MolFromSmiles(str(row.pks_smiles))
                am = Chem.MolFromSmiles(str(row.aug_smiles))
                if pm is not None and am is not None:
                    n_added = am.GetNumAtoms() - pm.GetNumAtoms()
            if _tailoring_plausibility.is_implausible_tailoring_smiles(
                str(row.pks_smiles),
                str(row.aug_smiles),
                int(n_added) if n_added is not None and not pd.isna(n_added) else None,
            ):
                keep.append(False)
            else:
                keep.append(True)
        tri = tri[keep].copy()
        dropped = n_before - len(tri)
        if dropped:
            print(f"Dropped {dropped} implausible tailoring rows (CoA load / carbon graft)")

    n_total = len(tri)
    done: Set[int] = set()
    if args.resume:
        done = load_done_triplet_ids(args.output, args.chunks_dir)
        print(f"Resume: skipping {len(done)} / {n_total} triplets already labeled")

    if args.start_offset:
        tri = tri.iloc[args.start_offset :]

    buffer: List[dict] = []
    n_fail = 0
    n_processed = 0
    chunk_idx = len(list(args.chunks_dir.glob("chunk_*.parquet"))) if args.chunks_dir.is_dir() else 0
    t0 = time.time()

    for row in tri.itertuples(index=False):
        tid = int(row.triplet_id)
        if tid in done:
            continue
        pks = row.pks_smiles
        # Long format (one aug per row, from reworked 02) or legacy triplet
        # columns (enzymatic_aug_smiles / synthetic_aug_smiles).
        if "aug_smiles" in tri.columns:
            src = getattr(row, "source", "enzymatic_tailoring")
            augs_for_row = ((src, row.aug_smiles),)
        else:
            augs_for_row = (
                ("enzymatic", row.enzymatic_aug_smiles),
                ("synthetic", row.synthetic_aug_smiles),
            )
        pks_mol = mol_from_smiles(pks)
        if pks_mol is None:
            n_fail += len(augs_for_row)
            n_processed += 1
            continue
        for source, aug in augs_for_row:
            labeled = label_aug(pks_mol, aug, source, tid, pks)
            if not labeled:
                n_fail += 1
            buffer.extend(labeled)
        n_processed += 1

        if n_processed % args.flush_every == 0:
            write_chunk(args.chunks_dir, chunk_idx, buffer)
            chunk_idx += 1
            elapsed = time.time() - t0
            n_done = len(done) + n_processed
            rate = n_processed / elapsed if elapsed > 0 else 0.0
            print(
                f"Flushed chunk {chunk_idx - 1}: +{args.flush_every} triplets "
                f"({len(buffer)} atom rows) | {n_done}/{n_total} ({100*n_done/n_total:.1f}%) "
                f"| {rate:.1f} triplet/s"
            )
            buffer = []

    if buffer:
        write_chunk(args.chunks_dir, chunk_idx, buffer)
        chunk_idx += 1

    n_done_total = count_labeled_triplets(args.output, args.chunks_dir)
    print(
        f"Done: +{n_processed} triplets this run, {n_fail} failed aug mols, "
        f"{n_done_total}/{n_total} labeled ({100*n_done_total/n_total:.1f}%)"
    )

    MANIFEST_OUT.write_text(
        json.dumps(
            {
                "method": "pks_precursor_atoms(pks, aug)",
                "input": str(args.input),
                "output": str(args.output),
                "chunks_dir": str(args.chunks_dir),
                "n_triplets_labeled_total": n_done_total,
                "n_triplets_total": n_total,
                "n_triplets_this_run": n_processed,
                "resume": args.resume,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
