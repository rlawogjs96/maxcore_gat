#!/usr/bin/env python3
"""
Train an atom-level supervised-contrastive encoder for PKS vs post-PKS tailoring.

Phase 1 of the in-silico retrobiosynthesis plan ("max_subset" enabler). Reuses
the GAT backbone and AtomGraphDataset from 24_train_atom_gat.py and the per-atom
labels in data/atom_attribution/, but replaces the BCE node head with per-node
projection heads trained with a node-level supervised contrastive (SupCon) loss
adapted from ContrastiveGNNs/scripts/07_train_supcon_gnn_distributed.py.

Each ATOM is an embedding. PKS atoms (label 1) are pulled together and pushed
away from tailoring atoms (label 0). Because both classes co-occur inside the
same augmentation graph, PKS and tailoring atoms in one molecule act as hard
positives/negatives -- exactly the signal needed for atom attribution.

Downstream attribution (probe + maximum-PKS-subgraph extraction) lives in
28_atom_supcon_probe_eval.py, which loads this encoder's checkpoint.

Output: models/atom_supcon/best_atom_supcon.pt  (encoder weights + config)

Usage:
  # quick validation run on a subset
  python 27_train_atom_supcon.py --max-train-molecules 2000 --max-val-molecules 500 --epochs 3
  # full run
  python 27_train_atom_supcon.py --epochs 20
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from gnn_graph_utils import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    collate_atom_graphs,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data" / "atom_attribution"
DEFAULT_OUT = SCRIPT_DIR.parent / "models" / "atom_supcon"

# Reuse GraphAttentionLayer + AtomGraphDataset from the supervised GAT trainer
# (same approach 25_eval_atom_attribution.py uses to avoid code duplication).
_train_spec = importlib.util.spec_from_file_location(
    "train_atom_gat", SCRIPT_DIR / "24_train_atom_gat.py"
)
train_mod = importlib.util.module_from_spec(_train_spec)
assert _train_spec.loader is not None
_train_spec.loader.exec_module(train_mod)
GraphAttentionLayer = train_mod.GraphAttentionLayer
AtomGraphDataset = train_mod.AtomGraphDataset


class AtomSupConEncoder(nn.Module):
    """GAT backbone (no graph pooling) with per-node embed + projection heads.

    Uses Jumping-Knowledge concatenation: the heads see the input projection
    (node-distinct, pre-smoothing) concatenated with every GAT layer output.
    Without this, 3 layers of mean-aggregation GAT oversmooth the graph and all
    atom embeddings collapse to one point at init, which stalls the contrastive
    loss (the supervised BCE GAT does not need it because it has per-node targets).

    forward returns (g, z):
      g : [N, embed_dim] L2-normalized node embedding (for downstream probe)
      z : [N, proj_dim]  L2-normalized projection (used by the SupCon loss)
    """

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 256,
        heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        embed_dim: int = 128,
        proj_dim: int = 64,
    ):
        super().__init__()
        self.config = {
            "node_dim": node_dim,
            "edge_dim": edge_dim,
            "hidden_dim": hidden_dim,
            "heads": heads,
            "num_layers": num_layers,
            "dropout": dropout,
            "embed_dim": embed_dim,
            "proj_dim": proj_dim,
        }
        self.input_proj = nn.Linear(node_dim, hidden_dim)
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.gat_layers.append(
                GraphAttentionLayer(hidden_dim, hidden_dim, heads, edge_dim, dropout)
            )
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
        self.dropout = dropout
        jk_dim = hidden_dim * (num_layers + 1)
        self.embed_head = nn.Sequential(
            nn.Linear(jk_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, proj_dim),
        )
        # Per-node attribution head (absolute PKS-vs-tailoring decision). Jointly
        # trained with the contrastive loss; without an absolute supervised signal
        # a single-view contrastive encoder + linear probe underperforms direct
        # supervision (ROC-AUC ~0.55 vs ~0.73) because its separation is only
        # molecule-relative. This head consumes the same JK backbone features.
        self.node_head = nn.Sequential(
            nn.Linear(jk_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def backbone(
        self,
        node_feat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_proj(node_feat)
        reps = [x]
        for gat, norm in zip(self.gat_layers, self.layer_norms):
            residual = x
            x = gat(x, edge_index, edge_attr)
            x = norm(x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = x + residual
            reps.append(x)
        return torch.cat(reps, dim=-1)

    def embed(
        self,
        node_feat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h = self.backbone(node_feat, edge_index, edge_attr)
        return F.normalize(self.embed_head(h), dim=-1, eps=1e-8)

    def attribution_logits(
        self,
        node_feat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h = self.backbone(node_feat, edge_index, edge_attr)
        return self.node_head(h).squeeze(-1)

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.backbone(node_feat, edge_index, edge_attr)
        g = F.normalize(self.embed_head(h), dim=-1, eps=1e-8)
        z = F.normalize(self.proj_head(g), dim=-1, eps=1e-8)
        logits = self.node_head(h).squeeze(-1)
        return g, z, logits


class NodeSupConLoss(nn.Module):
    """Node-level supervised contrastive loss with a uniformity anti-collapse term.

    SupCon part (adapted from ContrastiveGNNs DistributedSupConLoss, single
    device): pull same-class node projections together, push different-class
    apart.

    Contrast scope:
      - ``within`` (default): restrict positives AND negatives (the softmax
        denominator) to atoms of the *same molecule*. This realizes the design
        point that PKS vs tailoring atoms inside one molecule are the hard
        positives/negatives. Global pooling instead is dominated by trivially
        separable cross-molecule pairs and barely generalizes (ROC-AUC ~0.55).
      - ``global``: classic batch-wide SupCon (kept for ablation).

    Uniformity part (Wang & Isola alignment-uniformity): the GAT backbone starts
    in a tight cone on the hypersphere, where uniform collapse (all atoms -> one
    point) is a loss-neutral flat direction for plain SupCon, so AdamW drifts
    straight into it. Adding L_unif = log E[exp(-2 ||z_i - z_j||^2)] (computed
    globally) makes the fully-collapsed state the *maximum* of the regularizer,
    producing a gradient that spreads embeddings over the sphere.
    """

    def __init__(
        self,
        temperature: float = 0.07,
        eps: float = 1e-8,
        max_anchors: int = 4096,
        unif_weight: float = 1.0,
        unif_samples: int = 1024,
        scope: str = "within",
    ):
        super().__init__()
        self.tau = temperature
        self.eps = eps
        self.max_anchors = max_anchors
        self.unif_weight = unif_weight
        self.unif_samples = unif_samples
        self.scope = scope

    def _uniformity(self, z: torch.Tensor) -> torch.Tensor:
        m = z.size(0)
        if self.unif_samples and m > self.unif_samples:
            idx = torch.randperm(m, device=z.device)[: self.unif_samples]
            z = z[idx]
        if z.size(0) < 2:
            return torch.tensor(0.0, device=z.device)
        sq_dists = torch.pdist(z, p=2).pow(2)
        return torch.log(torch.exp(-2.0 * sq_dists).mean() + self.eps)

    def forward(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        mol_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z = F.normalize(z.float(), dim=-1, eps=self.eps)
        unif = self._uniformity(z)

        # Global scope may subsample anchors to bound the O(B^2) matrix; within
        # scope keeps all atoms (the per-molecule blocks are tiny).
        if self.scope == "global" and self.max_anchors and z.size(0) > self.max_anchors:
            idx = torch.randperm(z.size(0), device=z.device)[: self.max_anchors]
            z = z[idx]
            labels = labels[idx]
            mol_index = mol_index[idx] if mol_index is not None else None

        B = z.size(0)
        sim = (z @ z.t()) / self.tau
        eye = torch.eye(B, dtype=torch.bool, device=z.device)
        lab = labels.view(-1, 1)
        same_label = lab == lab.t()

        if self.scope == "within" and mol_index is not None:
            mi = mol_index.view(-1, 1)
            same_mol = mi == mi.t()
            candidate = same_mol & (~eye)  # softmax denominator: same-molecule others
        else:
            candidate = ~eye  # global: all others

        pos_mask = candidate & same_label
        valid = pos_mask.sum(1) > 0
        if not valid.any():
            supcon = torch.tensor(0.0, device=z.device)
        else:
            sim_v = sim[valid]
            pos_v = pos_mask[valid]
            cand_v = candidate[valid]
            sim_v = sim_v - sim_v.max(dim=1, keepdim=True).values
            # Denominator over candidate atoms only (within-molecule when scoped).
            sim_masked = sim_v.masked_fill(~cand_v, float("-inf"))
            denom = torch.logsumexp(sim_masked, dim=1, keepdim=True)
            log_prob = sim_v - denom
            pos_counts = pos_v.sum(1).clamp_min(1)
            pos_log_prob = (pos_v * log_prob).sum(1) / pos_counts
            supcon = -pos_log_prob.mean()

        loss = supcon + self.unif_weight * unif
        if not torch.isfinite(loss):
            return torch.tensor(0.0, device=z.device, requires_grad=True)
        return loss


def train_epoch(
    model: AtomSupConEncoder,
    loader: DataLoader,
    criterion: NodeSupConLoss,
    bce: nn.Module,
    bce_weight: float,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        node_feat = batch["node_feat"].to(device)
        edge_index = batch["edge_index"].to(device)
        edge_attr = batch["edge_attr"].to(device)
        labels = batch["node_labels"].to(device).long()
        mol_index = batch["batch"].to(device)

        if labels.unique().numel() < 2:
            continue

        optimizer.zero_grad()
        _g, z, logits = model(node_feat, edge_index, edge_attr)
        loss = criterion(z, labels, mol_index) + bce_weight * bce(logits, labels.float())
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def eval_epoch(
    model: AtomSupConEncoder,
    loader: DataLoader,
    criterion: NodeSupConLoss,
    bce: nn.Module,
    bce_weight: float,
    device: torch.device,
) -> Tuple[float, float]:
    """Return (val joint loss, attribution-head node AUPRC).

    The head AUPRC is the metric that matters for max_subset (absolute per-atom
    PKS probability), so checkpoints are selected on it.
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    probs: List[np.ndarray] = []
    labs: List[np.ndarray] = []

    for batch in loader:
        node_feat = batch["node_feat"].to(device)
        edge_index = batch["edge_index"].to(device)
        edge_attr = batch["edge_attr"].to(device)
        labels = batch["node_labels"].to(device).long()
        mol_index = batch["batch"].to(device)

        _g, z, logits = model(node_feat, edge_index, edge_attr)
        if labels.unique().numel() >= 2:
            loss = criterion(z, labels, mol_index) + bce_weight * bce(logits, labels.float())
            if torch.isfinite(loss):
                total_loss += loss.item()
                n_batches += 1
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labs.append(labels.cpu().numpy())

    avg_loss = total_loss / max(n_batches, 1)
    p_all = np.concatenate(probs)
    y_all = np.concatenate(labs)
    auprc = 0.0
    if 0 < y_all.sum() < y_all.shape[0]:
        auprc = float(average_precision_score(y_all, p_all))
    return avg_loss, auprc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--max-anchors", type=int, default=4096)
    parser.add_argument("--unif-weight", type=float, default=1.0,
                        help="Weight of the uniformity anti-collapse term.")
    parser.add_argument("--unif-samples", type=int, default=1024,
                        help="Nodes sampled per batch for the uniformity term.")
    parser.add_argument("--scope", choices=["within", "global"], default="within",
                        help="Contrast within each molecule (hard) or batch-globally.")
    parser.add_argument("--bce-weight", type=float, default=1.0,
                        help="Weight of the per-node attribution BCE head loss.")
    parser.add_argument("--pos-weight", type=float, default=1.0,
                        help="BCE positive (PKS) class weight.")
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="AdamW weight decay (0 avoids pulling embeddings to collapse).")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--proj-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-train-molecules", type=int, default=None)
    parser.add_argument("--max-val-molecules", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = AtomGraphDataset(args.data_dir / "train.parquet", args.max_train_molecules)
    val_ds = AtomGraphDataset(args.data_dir / "val.parquet", args.max_val_molecules)
    print(f"Train molecules: {len(train_ds)}, val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_atom_graphs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_atom_graphs,
    )

    model = AtomSupConEncoder(
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        embed_dim=args.embed_dim,
        proj_dim=args.proj_dim,
    ).to(device)
    criterion = NodeSupConLoss(
        temperature=args.temperature,
        max_anchors=args.max_anchors,
        unif_weight=args.unif_weight,
        unif_samples=args.unif_samples,
        scope=args.scope,
    )
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_auprc = -1.0
    best_path = args.output_dir / "best_atom_supcon.pt"

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_epoch(model, train_loader, criterion, bce, args.bce_weight, optimizer, device)
        va_loss, va_auprc = eval_epoch(model, val_loader, criterion, bce, args.bce_weight, device)
        print(
            f"Epoch {epoch:03d}  train_joint={tr_loss:.4f}  "
            f"val_joint={va_loss:.4f}  val_head_auprc={va_auprc:.4f}"
        )
        if va_auprc > best_auprc:
            best_auprc = va_auprc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "encoder_config": model.config,
                    "val_joint_loss": va_loss,
                    "val_head_auprc": va_auprc,
                    "args": vars(args),
                },
                best_path,
            )
            print(f"  saved {best_path}")

    print("Done.")


if __name__ == "__main__":
    main()
