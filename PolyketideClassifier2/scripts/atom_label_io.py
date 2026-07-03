"""Load triplet atom labels from monolithic parquet and/or chunk shards."""

from __future__ import annotations

from pathlib import Path
from typing import List, Set

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFMCS

DEFAULT_LABELS = Path(__file__).resolve().parent.parent / "data" / "labels" / "triplet_atom_labels.parquet"
DEFAULT_CHUNKS = Path(__file__).resolve().parent.parent / "data" / "labels" / "triplet_atom_labels_chunks"


def mcs_search(mol_1: Chem.Mol, mol_2: Chem.Mol, chiral: bool) -> tuple[int, Chem.Mol | None]:
    """MCS between two mols (matches krswaps.mcs_search; RDKit-only)."""
    mcs = rdFMCS.FindMCS(
        [mol_1, mol_2],
        timeout=10,
        matchValences=True,
        matchChiralTag=chiral,
        bondCompare=Chem.rdFMCS.BondCompare.CompareOrderExact,
        ringMatchesRingOnly=False,
    )
    smarts = Chem.MolFromSmarts(mcs.smartsString) if mcs.numAtoms > 0 else None
    return mcs.numAtoms, smarts


def pks_precursor_atoms(unbound_mol: Chem.Mol, mol: Chem.Mol) -> Set[int]:
    """Atom indices in ``mol`` that match the PKS precursor (krswaps-compatible)."""
    mcs_atoms, mcs_smarts = mcs_search(unbound_mol, mol, False)
    if mcs_atoms > 0 and mcs_smarts is not None:
        match = mol.GetSubstructMatch(mcs_smarts)
        return set(match) if match else set()
    return set()


def chunk_paths(chunks_dir: Path) -> List[Path]:
    if not chunks_dir.is_dir():
        return []
    return sorted(chunks_dir.glob("chunk_*.parquet"))


def load_done_triplet_ids(
    labels_path: Path = DEFAULT_LABELS,
    chunks_dir: Path = DEFAULT_CHUNKS,
) -> Set[int]:
    done: Set[int] = set()
    if labels_path.exists():
        try:
            done.update(
                pd.read_parquet(labels_path, columns=["triplet_id"])["triplet_id"].unique()
            )
        except Exception as exc:
            print(
                f"WARNING: could not read {labels_path} ({exc}); "
                "using chunk shards only for resume."
            )
    for path in chunk_paths(chunks_dir):
        done.update(pd.read_parquet(path, columns=["triplet_id"])["triplet_id"].unique())
    return done


def load_chunk_shards(chunks_dir: Path) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for path in chunk_paths(chunks_dir):
        frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_triplet_atom_labels(
    labels_path: Path = DEFAULT_LABELS,
    chunks_dir: Path = DEFAULT_CHUNKS,
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    if labels_path.exists():
        try:
            frames.append(pd.read_parquet(labels_path))
        except Exception as exc:
            raise RuntimeError(f"Cannot read atom labels at {labels_path}: {exc}") from exc
    for path in chunk_paths(chunks_dir):
        frames.append(pd.read_parquet(path))
    if not frames:
        raise FileNotFoundError(f"No atom labels at {labels_path} or {chunks_dir}")
    return pd.concat(frames, ignore_index=True)


def consolidate_labels(
    labels_path: Path = DEFAULT_LABELS,
    chunks_dir: Path = DEFAULT_CHUNKS,
) -> pd.DataFrame:
    out = load_triplet_atom_labels(labels_path, chunks_dir)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(labels_path, index=False)
    for path in chunk_paths(chunks_dir):
        path.unlink()
    if chunks_dir.is_dir() and not any(chunks_dir.iterdir()):
        chunks_dir.rmdir()
    return out
