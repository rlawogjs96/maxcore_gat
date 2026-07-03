"""Connected-component train/val/test split for triplet SMILES graphs."""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd


class UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: str, y: str) -> None:
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1


def build_components(tri: pd.DataFrame) -> pd.DataFrame:
    """
    Union each PKS core with its augmentation(s) so that a core and everything
    derived from it land in the same split component (leak-free).

    Supports both the long format (one `aug_smiles` per row, from the reworked
    02) and the legacy triplet format (`enzymatic_aug_smiles` /
    `synthetic_aug_smiles`).
    """
    long_format = "aug_smiles" in tri.columns
    uf = UnionFind()
    for row in tri.itertuples(index=False):
        if long_format:
            uf.union(row.pks_smiles, row.aug_smiles)
        else:
            uf.union(row.pks_smiles, row.enzymatic_aug_smiles)
            uf.union(row.pks_smiles, row.synthetic_aug_smiles)
    out = tri.copy()
    out["component_id"] = out["pks_smiles"].map(uf.find)
    return out


def split_components_greedy(
    tri: pd.DataFrame,
    target_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> Dict[str, str]:
    component_sizes = tri.groupby("component_id").size().to_dict()
    total = sum(component_sizes.values())
    targets = {k: total * r for k, r in zip(["train", "val", "test"], target_ratios)}
    current = {"train": 0, "val": 0, "test": 0}
    assignments: Dict[str, str] = {}
    for comp_id, size in sorted(component_sizes.items(), key=lambda x: x[1], reverse=True):
        gaps = {k: targets[k] - current[k] for k in targets}
        best = max(gaps, key=gaps.get)
        assignments[comp_id] = best
        current[best] += size
    return assignments
