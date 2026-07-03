#!/usr/bin/env python3
"""
Build MaxCore-GAT atom-attribution train/val/test parquets from train_manifest.json.

Stages:
  filter  — plausibility-filter each source parquet -> data/processed/maxcore_filtered/
  catalog — subsample/oversample per manifest -> maxcore_triplets_catalog.parquet
  label   — 23_label_triplet_atoms on catalog (chunked, resumable)
  split   — leak-free component split map
  merge   — join labels + split -> data/atom_attribution/maxcore/{train,val,test}.parquet
  preflight — check train PKS atom fraction vs manifest thresholds
  all     — filter, catalog, split, merge, preflight (label must be run separately with --resume)

Usage:
  cd PolyketideClassifier/scripts
  python build_atom_attribution_maxcore.py filter
  python build_atom_attribution_maxcore.py catalog
  python build_atom_attribution_maxcore.py label --resume
  python build_atom_attribution_maxcore.py split
  python build_atom_attribution_maxcore.py merge
  python build_atom_attribution_maxcore.py preflight
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_ROOT = SCRIPT_DIR.parent
DEFAULT_MANIFEST = PKG_ROOT / "data" / "atom_attribution" / "maxcore" / "train_manifest.json"

REQUIRED_COLS = ("triplet_id", "pks_smiles", "aug_smiles", "source", "n_added_atoms")


def _load_plausibility():
    spec = importlib.util.spec_from_file_location(
        "tailoring_plausibility", SCRIPT_DIR / "tailoring_plausibility.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load_split_logic():
    spec = importlib.util.spec_from_file_location(
        "triplet_split_logic", SCRIPT_DIR / "triplet_split_logic.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text())


def resolve_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else PKG_ROOT / p


def filter_source(
    src: dict,
    plausibility_mod,
    out_path: Path,
) -> dict:
    in_path = resolve_path(src["parquet"])
    if not in_path.exists():
        raise FileNotFoundError(f"Missing source parquet: {in_path}")

    cols = pq.read_schema(in_path).names
    read_cols = [c for c in REQUIRED_COLS if c in cols]
    read_cols += [
        c
        for c in (
            "tailoring_class",
            "core_heavy_atoms",
            "parent_rule",
            "confidence",
            "tailoring_atom_indices",
        )
        if c in cols
    ]
    df = pd.read_parquet(in_path, columns=read_cols)

    n_before = len(df)
    drop_classes = set(src.get("drop_tailoring_classes") or [])
    if drop_classes and "tailoring_class" in df.columns:
        tc = df["tailoring_class"].astype(str)
        df = df[~tc.isin(drop_classes)].copy()

    keep_classes = set(src.get("keep_tailoring_classes") or [])
    if keep_classes:
        if "tailoring_class" not in df.columns:
            raise ValueError(f"{src['id']} requested keep_tailoring_classes, but source lacks tailoring_class")
        tc = df["tailoring_class"].astype(str)
        df = df[tc.isin(keep_classes)].copy()

    if src.get("require_nonempty_tailoring_atoms", False):
        if "tailoring_atom_indices" not in df.columns:
            raise ValueError(
                f"{src['id']} requested require_nonempty_tailoring_atoms, "
                "but source parquet lacks tailoring_atom_indices"
            )
        df = df[df["tailoring_atom_indices"].map(len) > 0].copy()

    min_n_added = src.get("min_n_added_atoms")
    if min_n_added is not None:
        if "n_added_atoms" not in df.columns:
            raise ValueError(f"{src['id']} requested min_n_added_atoms, but source lacks n_added_atoms")
        df = df[pd.to_numeric(df["n_added_atoms"], errors="coerce") >= float(min_n_added)].copy()

    min_added_ratio = src.get("min_added_to_core_ratio")
    if min_added_ratio is not None:
        if "n_added_atoms" not in df.columns or "core_heavy_atoms" not in df.columns:
            raise ValueError(
                f"{src['id']} requested min_added_to_core_ratio, "
                "but source lacks n_added_atoms/core_heavy_atoms"
            )
        n_added = pd.to_numeric(df["n_added_atoms"], errors="coerce")
        core_heavy = pd.to_numeric(df["core_heavy_atoms"], errors="coerce")
        ratio = n_added / core_heavy.replace(0, np.nan)
        df = df[ratio >= float(min_added_ratio)].copy()

    if src.get("filter_implausible", True):
        keep: List[bool] = []
        for row in df.itertuples(index=False):
            n_added = getattr(row, "n_added_atoms", None)
            if pd.isna(n_added):
                pm = Chem.MolFromSmiles(str(row.pks_smiles))
                am = Chem.MolFromSmiles(str(row.aug_smiles))
                n_added = (
                    am.GetNumAtoms() - pm.GetNumAtoms()
                    if pm is not None and am is not None
                    else None
                )
            bad = plausibility_mod.is_implausible_tailoring_smiles(
                str(row.pks_smiles),
                str(row.aug_smiles),
                int(n_added) if n_added is not None and not pd.isna(n_added) else None,
            )
            keep.append(not bad)
        df = df[keep].copy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return {
        "id": src["id"],
        "input": str(in_path),
        "output": str(out_path),
        "rows_in": n_before,
        "rows_out": len(df),
        "dropped": n_before - len(df),
    }


def stage_filter(manifest: dict) -> None:
    plausibility_mod = _load_plausibility()
    filtered_dir = resolve_path(manifest["paths"]["filtered_dir"])
    stats = []
    for src in manifest["sources"]:
        out_path = filtered_dir / f"{src['id']}.parquet"
        stats.append(filter_source(src, plausibility_mod, out_path))
        print(f"filter {src['id']}: {stats[-1]['rows_out']:,} rows ({stats[-1]['dropped']:,} dropped)")

    summary_path = filtered_dir / "filter_summary.json"
    summary_path.write_text(json.dumps(stats, indent=2))
    print(f"Wrote {summary_path}")


def stage_catalog(manifest: dict) -> None:
    rng = np.random.default_rng(int(manifest.get("seed", 0)))
    filtered_dir = resolve_path(manifest["paths"]["filtered_dir"])
    frames: List[pd.DataFrame] = []
    catalog_stats: List[dict] = []

    for src in manifest["sources"]:
        fp = filtered_dir / f"{src['id']}.parquet"
        if not fp.exists():
            raise FileNotFoundError(f"Run filter first; missing {fp}")
        df = pd.read_parquet(fp)
        n_in = len(df)
        frac = float(src.get("row_fraction", 1.0))
        if frac < 1.0 and n_in > 0:
            n_keep = max(1, int(round(n_in * frac)))
            idx = rng.choice(n_in, size=n_keep, replace=False)
            df = df.iloc[idx].copy()
        max_rows = src.get("max_rows")
        if max_rows is not None and len(df) > int(max_rows):
            idx = rng.choice(len(df), size=int(max_rows), replace=False)
            df = df.iloc[idx].copy()
        oversample = int(src.get("oversample_factor", 1))
        if oversample > 1 and len(df):
            df = pd.concat([df] * oversample, ignore_index=True)
        if "source_tag" in src:
            df["source"] = src["source_tag"]
        frames.append(df)
        catalog_stats.append(
            {
                "id": src["id"],
                "rows_in_filtered": n_in,
                "rows_in_catalog": len(df),
                "row_fraction": frac,
                "max_rows": max_rows,
                "oversample_factor": oversample,
            }
        )

    catalog = pd.concat(frames, ignore_index=True)
    catalog = catalog.drop_duplicates(subset=["triplet_id"])
    out = resolve_path(manifest["paths"]["catalog_parquet"])
    out.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(out, index=False)

    summary = {
        "catalog_parquet": str(out),
        "n_rows": int(len(catalog)),
        "n_unique_cores": int(catalog["pks_smiles"].nunique()),
        "n_unique_triplets": int(catalog["triplet_id"].nunique()),
        "by_source": catalog_stats,
        "source_counts": catalog["source"].value_counts().to_dict(),
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


def stage_label(manifest: dict, resume: bool) -> None:
    catalog = resolve_path(manifest["paths"]["catalog_parquet"])
    chunks_dir = resolve_path(manifest["paths"]["label_chunks_dir"])
    labels_path = resolve_path(manifest["paths"]["label_monolith"])
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "23_label_triplet_atoms.py"),
        "--input",
        str(catalog),
        "--output",
        str(labels_path),
        "--chunks-dir",
        str(chunks_dir),
        "--skip-plausibility-filter",
        "--flush-every",
        "5000",
    ]
    if resume:
        cmd.append("--resume")
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR))


def stage_split(manifest: dict) -> None:
    split_logic = _load_split_logic()
    catalog = resolve_path(manifest["paths"]["catalog_parquet"])
    out_map = resolve_path(manifest["paths"]["split_map"])
    ratios = tuple(manifest.get("split_ratios", [0.8, 0.1, 0.1]))

    cols = pq.read_schema(catalog).names
    read_cols = ["triplet_id", "pks_smiles", "aug_smiles"]
    if "tailoring_class" in cols:
        read_cols.append("tailoring_class")
    if manifest.get("source_stratified_split", False) and "source" in cols:
        read_cols.append("source")
    tri = pd.read_parquet(catalog, columns=read_cols)
    tri = split_logic.build_components(tri)

    if manifest.get("class_stratified_split", False) and "tailoring_class" in tri.columns:
        rng = np.random.default_rng(int(manifest.get("seed", 0)))
        component_classes = (
            tri.assign(_class=tri["tailoring_class"].fillna("unknown").astype(str))
            .groupby("component_id")["_class"]
            .agg(lambda values: sorted(set(values)))
            .to_dict()
        )
        component_sizes = tri.groupby("component_id").size().to_dict()
        component_ids = list(component_sizes)
        assignments: Dict[str, str] = {}
        current = {"train": 0, "val": 0, "test": 0}

        class_to_components: Dict[str, List[str]] = {}
        for comp_id, classes in component_classes.items():
            for cls in classes:
                class_to_components.setdefault(cls, []).append(comp_id)

        def assign_component(comp_id: str, split: str) -> bool:
            if comp_id in assignments:
                return False
            assignments[comp_id] = split
            current[split] += int(component_sizes[comp_id])
            return True

        # Reserve components for val/test class coverage without splitting a component.
        configured_classes = manifest.get("stratify_tailoring_classes")
        if configured_classes:
            stratify_classes = set(str(cls) for cls in configured_classes)
        else:
            min_count = int(manifest.get("min_stratify_class_components", 3))
            stratify_classes = {
                cls
                for cls, comps in class_to_components.items()
                if len(comps) >= min_count
            }

        for cls, comps in sorted(
            (
                (cls, comps)
                for cls, comps in class_to_components.items()
                if cls in stratify_classes
            ),
            key=lambda item: len(item[1]),
        ):
            unassigned = [c for c in comps if c not in assignments]
            if len(unassigned) >= 2:
                shuffled = list(rng.permutation(unassigned))
                assign_component(str(shuffled[0]), "val")
                assign_component(str(shuffled[1]), "test")

        total = sum(component_sizes.values())
        targets = {k: total * r for k, r in zip(["train", "val", "test"], ratios)}

        if manifest.get("source_stratified_split", False) and "source" in tri.columns:
            component_source_counts = (
                tri.assign(_source=tri["source"].fillna("unknown").astype(str))
                .groupby(["component_id", "_source"])
                .size()
                .unstack(fill_value=0)
            )
            source_totals = component_source_counts.sum(axis=0).to_dict()
            source_targets = {
                split: {
                    source: float(total_for_source) * ratio
                    for source, total_for_source in source_totals.items()
                }
                for split, ratio in zip(["train", "val", "test"], ratios)
            }
            current_sources = {
                split: {source: 0.0 for source in source_totals}
                for split in ("train", "val", "test")
            }

            for comp_id, split in assignments.items():
                if comp_id not in component_source_counts.index:
                    continue
                row = component_source_counts.loc[comp_id]
                for source in source_totals:
                    current_sources[split][source] += float(row.get(source, 0))

            def source_balance_score(comp_id: str, split: str, size: int) -> float:
                source_counts = component_source_counts.loc[comp_id]
                score = 0.0
                for candidate_split in ("train", "val", "test"):
                    for source in source_totals:
                        target = max(float(source_targets[candidate_split][source]), 1.0)
                        projected = current_sources[candidate_split][source]
                        if candidate_split == split:
                            projected += float(source_counts.get(source, 0))
                        score += ((projected - target) / target) ** 2
                    total_target = max(float(targets[candidate_split]), 1.0)
                    projected_total = current[candidate_split]
                    if candidate_split == split:
                        projected_total += int(size)
                    score += 2.0 * ((projected_total - total_target) / total_target) ** 2
                return score

            for comp_id, size in sorted(component_sizes.items(), key=lambda item: item[1], reverse=True):
                if comp_id in assignments:
                    continue
                split = min(
                    ("train", "val", "test"),
                    key=lambda candidate: source_balance_score(str(comp_id), candidate, int(size)),
                )
                assign_component(str(comp_id), split)
                row = component_source_counts.loc[comp_id]
                for source in source_totals:
                    current_sources[split][source] += float(row.get(source, 0))
        else:
            for comp_id, size in sorted(component_sizes.items(), key=lambda item: item[1], reverse=True):
                if comp_id in assignments:
                    continue
                gaps = {k: targets[k] - current[k] for k in targets}
                split = max(gaps, key=gaps.get)
                assign_component(str(comp_id), split)

        tri["split"] = tri["component_id"].map(assignments)
    else:
        comp_to_split = split_logic.split_components_greedy(tri, ratios)
        tri["split"] = tri["component_id"].map(comp_to_split)

    out = tri[["triplet_id", "component_id", "split"]].drop_duplicates(subset=["triplet_id"])
    split_smiles: Dict[str, set] = {}
    for split, group in tri.groupby("split"):
        smiles = set(group["pks_smiles"].astype(str)) | set(group["aug_smiles"].astype(str))
        split_smiles[str(split)] = smiles
    leakage = {
        "train_val_overlap": len(split_smiles.get("train", set()) & split_smiles.get("val", set())),
        "train_test_overlap": len(split_smiles.get("train", set()) & split_smiles.get("test", set())),
        "val_test_overlap": len(split_smiles.get("val", set()) & split_smiles.get("test", set())),
    }
    no_smiles_leakage = all(v == 0 for v in leakage.values())
    if not no_smiles_leakage:
        raise RuntimeError(f"SMILES leakage detected across splits: {leakage}")
    out_map.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_map, index=False)

    manifest_out = {
        "catalog_parquet": str(catalog),
        "n_triplets": int(len(out)),
        "n_components": int(out["component_id"].nunique()),
        "split_counts": {k: int(v) for k, v in out["split"].value_counts().items()},
        "ratios": list(ratios),
        "class_stratified_split": bool(manifest.get("class_stratified_split", False)),
        "source_stratified_split": bool(manifest.get("source_stratified_split", False)),
        "stratify_tailoring_classes": sorted(stratify_classes) if manifest.get("class_stratified_split", False) and "tailoring_class" in tri.columns else [],
        "component_aware": True,
        "no_smiles_leakage": no_smiles_leakage,
        "smiles_leakage": leakage,
    }
    out_map.with_suffix(".json").write_text(json.dumps(manifest_out, indent=2))
    print(json.dumps(manifest_out, indent=2))
    print(f"Wrote {out_map}")


def _burden_label(n_added: object, tailoring_class: object) -> str:
    cls = str(tailoring_class).lower()
    if "+" in cls:
        return "multi_step"
    if "glycosylation" in cls:
        return "large"
    try:
        n = abs(float(n_added))
    except (TypeError, ValueError):
        return "unknown"
    if n <= 2:
        return "small"
    if n <= 6:
        return "medium"
    return "large"


def _safe_len(value: object) -> int:
    if value is None:
        return 0
    try:
        if pd.isna(value):
            return 0
    except (TypeError, ValueError):
        pass
    try:
        return len(value)  # type: ignore[arg-type]
    except TypeError:
        return 0


def stage_metrics(manifest: dict) -> None:
    """Summarize candidate corpus balance before expensive model training."""
    catalog = resolve_path(manifest["paths"]["catalog_parquet"])
    out_dir = resolve_path(manifest["paths"]["out_dir"])
    if not catalog.exists():
        raise FileNotFoundError(f"Run catalog first; missing {catalog}")

    cols = pq.read_schema(catalog).names
    read_cols = [
        c
        for c in (
            "triplet_id",
            "source",
            "pks_smiles",
            "aug_smiles",
            "n_added_atoms",
            "tailoring_class",
            "parent_rule",
            "confidence",
            "tailoring_atom_indices",
            "atom_labels",
        )
        if c in cols
    ]
    df = pd.read_parquet(catalog, columns=read_cols)
    df["tailoring_burden"] = [
        _burden_label(n, c)
        for n, c in zip(
            df.get("n_added_atoms", pd.Series([None] * len(df))),
            df.get("tailoring_class", pd.Series(["unknown"] * len(df))),
        )
    ]

    metrics: Dict[str, object] = {
        "catalog_parquet": str(catalog),
        "n_rows": int(len(df)),
        "n_unique_cores": int(df["pks_smiles"].nunique()) if "pks_smiles" in df else None,
        "source_counts": df["source"].value_counts().to_dict() if "source" in df else {},
        "tailoring_burden_counts": df["tailoring_burden"].value_counts().to_dict(),
    }
    if "tailoring_class" in df:
        metrics["tailoring_class_counts"] = df["tailoring_class"].astype(str).value_counts().head(50).to_dict()
    if "parent_rule" in df:
        metrics["parent_rule_counts"] = df["parent_rule"].astype(str).value_counts().to_dict()
    if "n_added_atoms" in df:
        n_added = pd.to_numeric(df["n_added_atoms"], errors="coerce")
        metrics["n_added_atoms"] = {
            "min": float(n_added.min()) if len(n_added.dropna()) else None,
            "median": float(n_added.median()) if len(n_added.dropna()) else None,
            "p90": float(n_added.quantile(0.9)) if len(n_added.dropna()) else None,
            "max": float(n_added.max()) if len(n_added.dropna()) else None,
            "bins": {
                "negative": int((n_added < 0).sum()),
                "zero": int((n_added == 0).sum()),
                "small_1_2": int(((n_added >= 1) & (n_added <= 2)).sum()),
                "medium_3_6": int(((n_added >= 3) & (n_added <= 6)).sum()),
                "large_7_plus": int((n_added >= 7).sum()),
            },
        }
    if "tailoring_atom_indices" in df:
        has_embedded_indices = df["tailoring_atom_indices"].map(lambda value: value is not None)
        tail_counts = df["tailoring_atom_indices"].map(_safe_len)
        metrics["embedded_tailoring_atom_indices"] = {
            "missing_rows": int((~has_embedded_indices).sum()),
            "empty_embedded_rows": int(((tail_counts == 0) & has_embedded_indices).sum()),
            "mean_len": float(tail_counts.mean()) if len(tail_counts) else None,
            "median_len": float(tail_counts.median()) if len(tail_counts) else None,
        }
    if "atom_labels" in df:
        labels = df["atom_labels"]
        total_atoms = int(labels.map(len).sum())
        pks_atoms = int(labels.map(lambda xs: sum(int(x) for x in xs)).sum())
        metrics["pks_atom_fraction_from_embedded_labels"] = (
            pks_atoms / total_atoms if total_atoms else None
        )
    split_manifest_path = out_dir / "split_manifest.json"
    if split_manifest_path.exists():
        split_manifest = json.loads(split_manifest_path.read_text())
        metrics["split_pks_atom_fraction"] = {
            split: stats.get("pks_atom_fraction_mean")
            for split, stats in split_manifest.get("stats", {}).items()
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "corpus_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Wrote {out}")


def stage_merge(manifest: dict) -> None:
    from atom_label_io import load_triplet_atom_labels

    labels_path = resolve_path(manifest["paths"]["label_monolith"])
    chunks_dir = resolve_path(manifest["paths"]["label_chunks_dir"])
    split_map_path = resolve_path(manifest["paths"]["split_map"])
    out_dir = resolve_path(manifest["paths"]["out_dir"])

    atoms = load_triplet_atom_labels(labels_path, chunks_dir)
    if len(atoms) == 0:
        raise RuntimeError("No labeled atoms found; run label stage first.")

    split_map = pd.read_parquet(split_map_path)
    catalog_path = resolve_path(manifest["paths"]["catalog_parquet"])
    catalog_cols = pq.read_schema(catalog_path).names
    meta_cols = [
        c
        for c in (
            "triplet_id",
            "tailoring_class",
            "parent_rule",
            "variant_rule",
            "confidence",
            "n_added_atoms",
            "core_heavy_atoms",
            "augmentation_type",
            "is_experimental",
            "audit_status",
        )
        if c in catalog_cols
    ]
    catalog_meta = pd.read_parquet(catalog_path, columns=meta_cols).drop_duplicates("triplet_id")
    catalog_ids = set(catalog_meta["triplet_id"].astype(int))
    atoms = atoms[atoms["triplet_id"].isin(catalog_ids)].copy()
    atoms = atoms.merge(split_map[["triplet_id", "split"]], on="triplet_id", how="inner")
    atoms = atoms.merge(catalog_meta, on="triplet_id", how="left")
    atoms = atoms.dropna(subset=["split"])
    atoms = atoms.rename(columns={"aug_smiles": "smiles"})

    out_dir.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, dict] = {}
    for split in ("train", "val", "test"):
        sub = atoms[atoms["split"] == split]
        sub.to_parquet(out_dir / f"{split}.parquet", index=False)
        if split == "val":
            sub.to_parquet(out_dir / "valid.parquet", index=False)
        stats[split] = {
            "n_atom_rows": int(len(sub)),
            "n_molecules": int(sub["smiles"].nunique()),
            "n_triplets": int(sub["triplet_id"].nunique()),
            "pks_atom_fraction_mean": float(sub["label"].mean()) if len(sub) else 0.0,
        }
        by_src = (
            sub.groupby("source")["label"]
            .agg(n_atoms="size", pks_frac="mean")
            .reset_index()
        )
        stats[split]["by_source"] = by_src.to_dict(orient="records")
        print(f"{split}: {stats[split]}")

    split_manifest = {
        "name": manifest["name"],
        "train_manifest": str(DEFAULT_MANIFEST),
        "atom_labels_path": str(labels_path),
        "chunks_dir": str(chunks_dir),
        "split_map_path": str(split_map_path),
        "catalog_parquet": str(resolve_path(manifest["paths"]["catalog_parquet"])),
        "n_labeled_triplets": int(atoms["triplet_id"].nunique()),
        "stats": stats,
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2))
    print(f"Wrote {out_dir / 'split_manifest.json'}")


def stage_preflight(manifest: dict) -> None:
    thresholds_path = PKG_ROOT / "data" / "atom_attribution" / "maxcore" / "benchmark_thresholds.json"
    thresholds = json.loads(thresholds_path.read_text())
    out_dir = resolve_path(manifest["paths"]["out_dir"])
    split_manifest_path = out_dir / "split_manifest.json"
    if not split_manifest_path.exists():
        raise FileNotFoundError(f"Run merge first; missing {split_manifest_path}")

    sm = json.loads(split_manifest_path.read_text())
    train_frac = float(sm["stats"]["train"]["pks_atom_fraction_mean"])
    max_limit = float(manifest.get("max_train_pks_atom_fraction_limit", 0.5))
    min_limit = float(manifest.get("min_train_pks_atom_fraction_limit", 0.3))
    target = manifest.get("target_train_pks_atom_fraction", [0.35, 0.45])

    passed = min_limit <= train_frac <= max_limit
    result = {
        "train_pks_atom_fraction_mean": train_frac,
        "min_limit": min_limit,
        "max_limit": max_limit,
        "target": target,
        "passed": passed,
        "ready_to_train": passed,
        "action": (
            "Proceed to 24_train_atom_gat.py --profile maxcore"
            if passed
            else thresholds["merge_preflight"]["action_if_fail"]
        ),
    }
    preflight_out = out_dir / "preflight_result.json"
    preflight_out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not passed:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MaxCore-GAT atom-attribution dataset")
    parser.add_argument(
        "stage",
        choices=["filter", "catalog", "metrics", "label", "split", "merge", "preflight", "all"],
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--resume", action="store_true", help="Resume labeling")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)

    if args.stage == "filter":
        stage_filter(manifest)
    elif args.stage == "catalog":
        stage_catalog(manifest)
    elif args.stage == "metrics":
        stage_metrics(manifest)
    elif args.stage == "label":
        stage_label(manifest, resume=args.resume)
    elif args.stage == "split":
        stage_split(manifest)
    elif args.stage == "merge":
        stage_merge(manifest)
    elif args.stage == "preflight":
        stage_preflight(manifest)
    elif args.stage == "all":
        stage_filter(manifest)
        stage_catalog(manifest)
        stage_split(manifest)
        print("NOTE: run `label --resume` before merge/preflight/train.")


if __name__ == "__main__":
    main()
