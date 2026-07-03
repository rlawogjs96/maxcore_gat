"""
Merge chunk shards + monolithic triplet_atom_labels.parquet into one parquet.

Run after 23_label_triplet_atoms.py completes (or before merge/train if you prefer a single file).

Usage:
  python 23_consolidate_atom_labels.py
"""

from __future__ import annotations

from pathlib import Path

from atom_label_io import DEFAULT_CHUNKS, DEFAULT_LABELS, consolidate_labels


def main() -> None:
    out = consolidate_labels(DEFAULT_LABELS, DEFAULT_CHUNKS)
    print(f"Consolidated {len(out)} atom rows -> {DEFAULT_LABELS}")


if __name__ == "__main__":
    main()
