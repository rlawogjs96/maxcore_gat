#!/usr/bin/env python3
"""2D maps (UMAP / t-SNE) of structure corpora in GAT or Morgan fingerprint space."""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_ROOT = SCRIPT_DIR.parent
ROOT = PKG_ROOT.parent
DEFAULT_CKPT = (
    PKG_ROOT / "models" / "maxcore_gat_library_a_jn_whitelist_bulk_v1" / "best_atom_gat.pt"
)
DEFAULT_OUT = PKG_ROOT / "results" / "umap_gat_structure_embeddings"
PI_OUT = PKG_ROOT / "figures" / "pi_approval"
STREAMS = PKG_ROOT / "data" / "library_a" / "augmentations" / "jn" / "balanced_tailoring_v1" / "streams"
OXYGEN_RICH_PILOT = STREAMS / "sequential_heavy_oxygen_rich_pilot.parquet"
BULK_CATALOG = (
    PKG_ROOT / "data" / "library_a" / "augmentations" / "jn" / "library_a_jn_whitelist_bulk_v1" / "catalog.parquet"
)
DEFAULT_HIGHLIGHT_TRIPLETS = (7000162, 7003706)

GROUP_COLORS = {
    "PKS core": "#2ca02c",
    "train bulk (current GAT)": "#aec7e8",
    "synth JN single-edit": "#1f77b4",
    "synth sequential (events)": "#ff9896",
    "synth sequential (oxygen_rich)": "#ff7f0e",
    "real NP (test_set holdout)": "#d62728",
}
HIGHLIGHT_COLORS = {
    "7000162 PKS": "#1a9850",
    "7000162 aug": "#006837",
    "7003706 PKS": "#2166ac",
    "7003706 aug": "#053061",
}
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _load_eval25():
    spec = importlib.util.spec_from_file_location("eval25", SCRIPT_DIR / "25_eval_atom_attribution.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load_graph_utils():
    spec = importlib.util.spec_from_file_location("gnn_graph_utils", SCRIPT_DIR / "gnn_graph_utils.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _sample_smiles(df: pd.DataFrame, col: str, n: int, rng: random.Random) -> List[str]:
    pool = df[col].dropna().astype(str).unique().tolist()
    rng.shuffle(pool)
    return pool[: min(n, len(pool))]


def _highlight_rows(
    triplet_ids: Sequence[int],
    pilot_parquet: Path,
) -> List[Tuple[str, str, str]]:
    if not triplet_ids or not pilot_parquet.is_file():
        return []
    df = pd.read_parquet(pilot_parquet, columns=["triplet_id", "pks_smiles", "aug_smiles"])
    rows: List[Tuple[str, str, str]] = []
    for tid in triplet_ids:
        sub = df[df["triplet_id"] == int(tid)]
        if sub.empty:
            print(f"  warn: triplet #{tid} not in {pilot_parquet}")
            continue
        rec = sub.iloc[0]
        rows.append((str(rec["pks_smiles"]), "PKS core", f"{tid} PKS"))
        rows.append((str(rec["aug_smiles"]), "synth sequential (oxygen_rich)", f"{tid} aug"))
    return rows


def collect_samples(
    per_group: int,
    seed: int,
    raw_set: Path,
    test_set: Path,
    highlight_triplets: Sequence[int] = (),
    pilot_parquet: Path = OXYGEN_RICH_PILOT,
) -> List[Tuple[str, str, Optional[str]]]:
    rng = random.Random(seed)
    rows: List[Tuple[str, str, Optional[str]]] = []
    seen: set[str] = set()

    def add(smi: str, label: str, highlight: Optional[str] = None) -> None:
        smi = str(smi).strip()
        if not smi or smi in seen:
            return
        seen.add(smi)
        rows.append((smi, label, highlight))

    for smi, label, tag in _highlight_rows(highlight_triplets, pilot_parquet):
        add(smi, label, tag)

    def pq_cols(path: Path) -> List[str]:
        import pyarrow.parquet as pq
        return pq.read_schema(path).names

    def add_from_parquet(path: Path, col: str, label: str, n: int) -> None:
        if not path.is_file():
            print(f"  skip missing {path}")
            return
        cols = pq_cols(path)
        if col not in cols:
            return
        df = pd.read_parquet(path, columns=[col])
        for smi in _sample_smiles(df, col, n, rng):
            add(smi, label)

    specs = [
        (BULK_CATALOG, "aug_smiles", "train bulk (current GAT)", per_group),
        (STREAMS / "jn_whitelist.parquet", "aug_smiles", "synth JN single-edit", per_group // 2),
        (STREAMS / "sequential_heavy_pilot.parquet", "aug_smiles", "synth sequential (events)", per_group),
        (OXYGEN_RICH_PILOT, "aug_smiles", "synth sequential (oxygen_rich)", per_group),
        (OXYGEN_RICH_PILOT, "pks_smiles", "PKS core", per_group // 4),
    ]
    for path, col, label, n in specs:
        add_from_parquet(path, col, label, n)

    raw = pd.read_csv(raw_set)
    test = pd.read_csv(test_set)
    test_ids = set(test.bgc_id.astype(str))
    finals = raw[(raw.module_num == -1) & (raw.bgc_id.astype(str).isin(test_ids))]
    for smi in finals.intermediate_smiles.dropna().astype(str):
        add(smi, "real NP (test_set holdout)")

    return rows


def embed_checkpoint(checkpoint: Path, device: torch.device):
    eval25 = _load_eval25()
    gnn = _load_graph_utils()
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = eval25.AtomLevelGAT().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    @torch.no_grad()
    def pooled_embed(smiles: str) -> Optional[np.ndarray]:
        try:
            nf, ei, ea = gnn.smiles_to_graph(smiles)
        except Exception:
            return None
        x = model.input_proj(torch.from_numpy(nf).float().to(device))
        ei_t = torch.from_numpy(ei).long().to(device)
        ea_t = torch.from_numpy(ea).float().to(device)
        for gat, norm in zip(model.gat_layers, model.layer_norms):
            residual = x
            x = gat(x, ei_t, ea_t)
            x = norm(x)
            x = F.elu(x)
            x = x + residual
        return x.mean(dim=0).cpu().numpy()

    return pooled_embed, ckpt


def morgan_embed(smiles: str) -> Optional[np.ndarray]:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return np.asarray(_MORGAN.GetFingerprint(mol), dtype=np.float32)


def project_2d(X: np.ndarray, method: str, seed: int) -> Tuple[np.ndarray, str, str]:
    Xs = StandardScaler().fit_transform(X)
    if method == "umap":
        import umap
        n_neighbors = min(30, max(5, len(Xs) // 20))
        coords = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=0.25,
            metric="cosine",
            random_state=seed,
        ).fit_transform(Xs)
        return coords, "UMAP 1", "UMAP 2"
    perplexity = min(40, max(5, len(Xs) // 8))
    coords = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(Xs)
    return coords, "t-SNE 1", "t-SNE 2"


def _plot_map(
    coords: np.ndarray,
    groups: List[str],
    highlights: List[Optional[str]],
    *,
    xlab: str,
    ylab: str,
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12.5, 9.5), dpi=160, facecolor="white")
    groups_arr = np.array(groups)
    for grp in GROUP_COLORS:
        mask = groups_arr == grp
        if not mask.any():
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=32 if "real" in grp else 20,
            alpha=0.72 if "real" in grp else 0.50,
            c=GROUP_COLORS[grp],
            label=f"{grp} (n={mask.sum()})",
            edgecolors="none",
            zorder=2,
        )

    highlight_tags = sorted({h for h in highlights if h})
    for tag in highlight_tags:
        mask = np.array([h == tag for h in highlights])
        if not mask.any():
            continue
        color = HIGHLIGHT_COLORS.get(tag, "#111111")
        marker = "D" if tag.endswith("PKS") else "*"
        size = 140 if tag.endswith("PKS") else 220
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=size,
            c=color,
            marker=marker,
            edgecolors="black",
            linewidths=1.0,
            label=tag,
            zorder=6,
        )
        xy = coords[mask][0]
        ax.annotate(
            tag.replace(" ", "\n"),
            xy,
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color, alpha=0.92),
            zorder=7,
        )

    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="best", fontsize=8.5, framealpha=0.92)
    ax.grid(True, ls="--", lw=0.5, alpha=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def run_structure_map(
    checkpoint: Path,
    out_dir: Path,
    per_group: int,
    seed: int,
    raw_set: Path,
    test_set: Path,
    method: str = "umap",
    space: str = "gat",
    highlight_triplets: Sequence[int] = (),
    pilot_parquet: Path = OXYGEN_RICH_PILOT,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pooled_embed, ckpt = embed_checkpoint(checkpoint, device)

    print("Collecting structure samples ...")
    samples = collect_samples(
        per_group, seed, raw_set, test_set, highlight_triplets, pilot_parquet
    )

    embs: List[np.ndarray] = []
    groups: List[str] = []
    highlights: List[Optional[str]] = []
    smiles_logged: List[str] = []

    for smi, grp, tag in samples:
        if space == "morgan":
            vec = morgan_embed(smi)
        else:
            vec = pooled_embed(smi)
        if vec is None:
            continue
        embs.append(vec)
        groups.append(grp)
        highlights.append(tag)
        smiles_logged.append(smi)

    if len(embs) < 10:
        raise RuntimeError("Too few embeddable structures")

    X = np.vstack(embs)
    coords, xlab, ylab = project_2d(X, method, seed)

    epoch = ckpt.get("epoch", "?")
    space_label = "Morgan FP" if space == "morgan" else f"Atom-GAT pooled (epoch {epoch})"
    method_label = method.upper()
    hi = ", ".join(str(t) for t in highlight_triplets) if highlight_triplets else "none"
    title = (
        f"{method_label} — {space_label}\n"
        f"synthetic training corpora vs test_set finals (n={len(embs)}) · highlighted: {hi}"
    )
    stem = f"{method}_{space}_structures"
    if highlight_triplets:
        stem += "_exemplars_" + "_".join(str(t) for t in highlight_triplets)
    out_path = out_dir / f"{stem}.png"
    _plot_map(coords, groups, highlights, xlab=xlab, ylab=ylab, title=title, out_path=out_path)

    meta = pd.DataFrame(
        {
            "smiles": smiles_logged,
            "group": groups,
            "highlight": highlights,
            "x": coords[:, 0],
            "y": coords[:, 1],
            "method": method,
            "space": space,
        }
    )
    meta.to_csv(out_dir / f"{stem}_coords.csv", index=False)
    return out_path


def run_umap(
    checkpoint: Path,
    out_dir: Path,
    per_group: int,
    seed: int,
    raw_set: Path,
    test_set: Path,
) -> Path:
    return run_structure_map(
        checkpoint, out_dir, per_group, seed, raw_set, test_set, method="umap", space="gat"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="2D maps of GAT / Morgan structure embeddings")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--per-group", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--raw-set", type=Path, default=ROOT / "raw_set.csv")
    ap.add_argument("--test-set", type=Path, default=ROOT / "deterministic_stage" / "test_set.csv")
    ap.add_argument("--method", choices=["umap", "tsne"], default="tsne")
    ap.add_argument("--space", choices=["gat", "morgan"], default="gat")
    ap.add_argument(
        "--highlight-triplet",
        type=int,
        action="append",
        default=None,
        help="Pin triplet PKS+aug from oxygen_rich pilot (repeatable)",
    )
    ap.add_argument("--pilot-parquet", type=Path, default=OXYGEN_RICH_PILOT)
    ap.add_argument(
        "--pi-exemplar-tsne",
        action="store_true",
        help="Generate GAT + Morgan t-SNE maps for #7000162 and #7003706",
    )
    args = ap.parse_args()

    if args.pi_exemplar_tsne:
        triplets = args.highlight_triplet or list(DEFAULT_HIGHLIGHT_TRIPLETS)
        out = args.out_dir or PI_OUT
        for space in ("gat", "morgan"):
            run_structure_map(
                args.checkpoint,
                out,
                args.per_group,
                args.seed,
                args.raw_set,
                args.test_set,
                method="tsne",
                space=space,
                highlight_triplets=triplets,
                pilot_parquet=args.pilot_parquet,
            )
        return

    out_dir = args.out_dir or DEFAULT_OUT
    triplets = args.highlight_triplet or []
    run_structure_map(
        args.checkpoint,
        out_dir,
        args.per_group,
        args.seed,
        args.raw_set,
        args.test_set,
        method=args.method,
        space=args.space,
        highlight_triplets=triplets,
        pilot_parquet=args.pilot_parquet,
    )


if __name__ == "__main__":
    main()
