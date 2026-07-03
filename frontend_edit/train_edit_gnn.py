"""Train the reverse-tailoring EditGNN on (final -> intermediate) edit pairs.

Data: frontend_edit/data/edit_pairs_v1.parquet (built by gen_edit_pairs.py) with a
leakage-safe `split` column (none of the 64 test BGCs appear).

Loss = keep-atom BCE + cut-bond BCE + lambda * node supervised-contrastive.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import edit_gnn as eg

HERE = Path(__file__).resolve().parent


class EditPairDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.rows = df.reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows.iloc[idx]
        keep = list(r["keep_labels"])
        cut = [list(p) for p in r["cut_bonds"]] if r["cut_bonds"] is not None else []
        meta = {"regime": r.get("regime", "additive"), "source": r.get("source", "")}
        sample = eg.build_sample(str(r["final_smiles"]), keep, cut, meta)
        return sample


def collate_skip_none(batch: List):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return eg.collate_edits(batch)


def contrast_labels_from_keep(keep_labels: torch.Tensor) -> torch.Tensor:
    # 0 = remove (tailoring), 1 = keep (core)
    return (keep_labels >= 0.5).long()


def subsample(mask_size: int, max_nodes: int, device) -> torch.Tensor:
    if mask_size <= max_nodes:
        return torch.arange(mask_size, device=device)
    return torch.randperm(mask_size, device=device)[:max_nodes]


def sample_weights(df: pd.DataFrame) -> torch.Tensor:
    if "tailoring_class" in df.columns:
        key = []
        for _, row in df.iterrows():
            if str(row.get("regime", "")) == "topological":
                key.append(str(row.get("tailoring_class", "")))
            else:
                key.append("additive")
        key = pd.Series(key)
    else:
        key = df.get("regime", pd.Series([""] * len(df))).fillna("").astype(str)
    counts = key.value_counts().to_dict()
    weights = [1.0 / counts.get(k, 1) for k in key]
    return torch.tensor(weights, dtype=torch.double)


@torch.no_grad()
def evaluate(model, loader, device, atom_crit, bond_crit):
    model.eval()
    tot = {"loss": 0.0, "n": 0}
    atom_tp = atom_fp = atom_fn = 0
    bond_tp = bond_fp = bond_fn = 0
    for batch in loader:
        if batch is None:
            continue
        for k in ("node_feat", "edge_index", "edge_attr", "bond_pairs", "bond_feats", "keep_labels", "bond_labels"):
            batch[k] = batch[k].to(device)
        atom_logits, bond_logits = model(
            batch["node_feat"], batch["edge_index"], batch["edge_attr"],
            batch["bond_pairs"], batch["bond_feats"],
        )
        la = atom_crit(atom_logits, batch["keep_labels"])
        lb = bond_crit(bond_logits, batch["bond_labels"]) if bond_logits.numel() else torch.zeros((), device=device)
        tot["loss"] += float(la + lb)
        tot["n"] += 1
        ap = (torch.sigmoid(atom_logits) >= 0.5).float()
        # atom "remove" is the minority positive we care about -> treat remove=1
        ar = 1 - ap
        at = 1 - batch["keep_labels"]
        atom_tp += float(((ar == 1) & (at == 1)).sum())
        atom_fp += float(((ar == 1) & (at == 0)).sum())
        atom_fn += float(((ar == 0) & (at == 1)).sum())
        if bond_logits.numel():
            bp = (torch.sigmoid(bond_logits) >= 0.5).float()
            bt = batch["bond_labels"]
            bond_tp += float(((bp == 1) & (bt == 1)).sum())
            bond_fp += float(((bp == 1) & (bt == 0)).sum())
            bond_fn += float(((bp == 0) & (bt == 1)).sum())

    def f1(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        return 2 * p * r / (p + r) if (p + r) else 0.0, p, r

    af1, ap_, ar_ = f1(atom_tp, atom_fp, atom_fn)
    bf1, bp_, br_ = f1(bond_tp, bond_fp, bond_fn)
    return {
        "val_loss": tot["loss"] / max(tot["n"], 1),
        "atom_remove_f1": af1, "atom_remove_p": ap_, "atom_remove_r": ar_,
        "bond_cut_f1": bf1, "bond_cut_p": bp_, "bond_cut_r": br_,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "edit_pairs_v1.parquet"))
    ap.add_argument("--out", default=str(HERE.parent / "PolyketideClassifier2" / "models" / "frontend_edit_gnn_v1"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--atom-pos-weight", type=float, default=1.0, help="weight on keep=1 (majority); <1 upweights remove")
    ap.add_argument("--bond-pos-weight", type=float, default=20.0, help="cut bonds are rare")
    ap.add_argument("--supcon-weight", type=float, default=0.1)
    ap.add_argument("--supcon-max-nodes", type=int, default=1024)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--balanced-tailoring-sampling",
        action="store_true",
        help="Sample training rows inversely to tailoring_class frequency.",
    )
    ap.add_argument(
        "--no-save",
        action="store_true",
        help="Run a smoke training pass without writing checkpoints or history.",
    )
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    if not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.data)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    if args.max_train:
        train_df = train_df.sample(n=min(args.max_train, len(train_df)), random_state=0)
    print(f"train={len(train_df)} val={len(val_df)} "
          f"regimes={df.groupby(['split','regime']).size().to_dict()}")
    if "tailoring_class" in df.columns:
        print(f"tailoring_classes={df.groupby(['split','tailoring_class']).size().to_dict()}")

    train_ds = EditPairDataset(train_df)
    val_ds = EditPairDataset(val_df)
    sampler = None
    shuffle = True
    if args.balanced_tailoring_sampling and len(train_df):
        sampler = WeightedRandomSampler(
            weights=sample_weights(train_df),
            num_samples=len(train_df),
            replacement=True,
        )
        shuffle = False
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=shuffle,
                              sampler=sampler, num_workers=args.num_workers,
                              collate_fn=collate_skip_none, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate_skip_none)
    val_group_loaders = {}
    if "tailoring_class" in val_df.columns:
        grouped = val_df.copy()
        grouped["_eval_class"] = [
            str(row.get("tailoring_class", "")) if str(row.get("regime", "")) == "topological" else "additive"
            for _, row in grouped.iterrows()
        ]
        for cls, grp in grouped.groupby("_eval_class"):
            if len(grp):
                val_group_loaders[str(cls)] = DataLoader(
                    EditPairDataset(grp.drop(columns=["_eval_class"])),
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    collate_fn=collate_skip_none,
                )

    model = eg.EditGNN(hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    atom_crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.atom_pos_weight], device=device))
    bond_crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.bond_pos_weight], device=device))
    supcon = eg.NodeSupConLoss()

    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run = 0.0
        nb = 0
        for batch in train_loader:
            if batch is None:
                continue
            for k in ("node_feat", "edge_index", "edge_attr", "bond_pairs", "bond_feats", "keep_labels", "bond_labels"):
                batch[k] = batch[k].to(device)
            opt.zero_grad()
            atom_logits, bond_logits, z = model(
                batch["node_feat"], batch["edge_index"], batch["edge_attr"],
                batch["bond_pairs"], batch["bond_feats"], return_embed=True,
            )
            la = atom_crit(atom_logits, batch["keep_labels"])
            lb = bond_crit(bond_logits, batch["bond_labels"]) if bond_logits.numel() else torch.zeros((), device=device)
            loss = la + lb
            if args.supcon_weight > 0:
                clabels = contrast_labels_from_keep(batch["keep_labels"])
                idx = subsample(z.size(0), args.supcon_max_nodes, device)
                loss = loss + args.supcon_weight * supcon(z[idx], clabels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += float(loss.detach())
            nb += 1
        metrics = evaluate(model, val_loader, device, atom_crit, bond_crit)
        group_metrics = {
            cls: evaluate(model, loader, device, atom_crit, bond_crit)
            for cls, loader in val_group_loaders.items()
        }
        combo = metrics["bond_cut_f1"] + metrics["atom_remove_f1"]
        sched.step(combo)
        metrics.update({"epoch": epoch, "train_loss": run / max(nb, 1), "sec": round(time.time() - t0, 1), "combo": combo})
        if group_metrics:
            metrics["by_tailoring_class"] = {
                cls: {
                    "atom_remove_f1": gm["atom_remove_f1"],
                    "bond_cut_f1": gm["bond_cut_f1"],
                    "bond_cut_p": gm["bond_cut_p"],
                    "bond_cut_r": gm["bond_cut_r"],
                }
                for cls, gm in group_metrics.items()
            }
        history.append(metrics)
        print(f"[{epoch:02d}] train={metrics['train_loss']:.4f} val={metrics['val_loss']:.4f} "
              f"atom_rm_f1={metrics['atom_remove_f1']:.3f}(p{metrics['atom_remove_p']:.2f}/r{metrics['atom_remove_r']:.2f}) "
              f"bond_cut_f1={metrics['bond_cut_f1']:.3f}(p{metrics['bond_cut_p']:.2f}/r{metrics['bond_cut_r']:.2f}) "
              f"{metrics['sec']}s")
        if group_metrics:
            parts = []
            for cls, gm in sorted(group_metrics.items()):
                parts.append(f"{cls}:bondF1={gm['bond_cut_f1']:.3f}")
            print("     by_class " + " | ".join(parts))
        if combo > best:
            best = combo
            if not args.no_save:
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "config": {"hidden_dim": args.hidden_dim, "num_layers": args.num_layers, "dropout": args.dropout},
                    "metrics": metrics,
                }, out_dir / "best_edit_gnn.pt")
                print(f"     saved best (combo={combo:.3f})")
            else:
                print(f"     best so far (combo={combo:.3f}; no-save)")

    if not args.no_save:
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"done. best combo={best:.3f}. checkpoint: {out_dir / 'best_edit_gnn.pt'}")
    else:
        print(f"done. best combo={best:.3f}. no files written.")


if __name__ == "__main__":
    main()
