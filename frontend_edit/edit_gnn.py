"""Reverse-tailoring edit GNN for PKS front-end recovery.

Given a final-product molecular graph, the model predicts:
  * per-atom keep/remove probability  (de-tailoring: 1=retained PKS core, 0=appended tailoring)
  * per-bond cut probability          (ring-opening + tailoring detachment)

A downstream deterministic applier (apply_edits.py) turns these two prediction
streams into a candidate PKS-intermediate SMILES that the fixed deterministic_stage
engine can decompose.

The GAT backbone (edge_softmax + GraphAttentionLayer) mirrors
PolyketideClassifier2/scripts/24_train_atom_gat.py so featurization and learned
priors stay compatible with the existing MaxCore_GAT stack. Node/edge featurization
is imported directly from that stack.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS = Path(__file__).resolve().parent.parent / "PolyketideClassifier2" / "scripts"


def _load_graph_utils():
    path = _SCRIPTS / "gnn_graph_utils.py"
    spec = importlib.util.spec_from_file_location("gnn_graph_utils", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gu = _load_graph_utils()
NODE_FEAT_DIM = gu.NODE_FEAT_DIM
EDGE_FEAT_DIM = gu.EDGE_FEAT_DIM


# --------------------------------------------------------------------------- #
# GAT backbone (copied from 24_train_atom_gat.py to avoid importing the trainer)
# --------------------------------------------------------------------------- #
def edge_softmax(dst: torch.Tensor, scores: torch.Tensor, num_nodes: int) -> torch.Tensor:
    heads = scores.size(1)
    out = []
    for h in range(heads):
        s = scores[:, h]
        max_vals = torch.full((num_nodes,), -float("inf"), device=s.device)
        max_vals.scatter_reduce_(0, dst, s, reduce="amax")
        s = s - max_vals[dst]
        exp_s = torch.exp(s)
        denom = torch.zeros(num_nodes, device=s.device).scatter_add_(0, dst, exp_s)
        out.append(exp_s / (denom[dst] + 1e-16))
    return torch.stack(out, dim=1)


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int, edge_dim: int, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.lin = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.att_src = nn.Parameter(torch.Tensor(heads, out_dim))
        self.att_dst = nn.Parameter(torch.Tensor(heads, out_dim))
        self.bias = nn.Parameter(torch.Tensor(out_dim))
        self.edge_proj = nn.Linear(edge_dim, heads, bias=False)
        self.dropout = dropout
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        nn.init.zeros_(self.bias)
        nn.init.xavier_uniform_(self.edge_proj.weight)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.lin(x)
        num_nodes = h.size(0)
        h = h.view(num_nodes, self.heads, self.out_dim)
        att_src = (h * self.att_src).sum(dim=-1)
        att_dst = (h * self.att_dst).sum(dim=-1)
        src, dst = edge_index
        edge_logits = att_src[src] + att_dst[dst] + self.edge_proj(edge_attr)
        edge_logits = F.leaky_relu(edge_logits, 0.2)
        edge_alpha = edge_softmax(dst, edge_logits, num_nodes)
        edge_alpha = F.dropout(edge_alpha, p=self.dropout, training=self.training)
        out = h[src] * edge_alpha.unsqueeze(-1)
        agg = torch.zeros(num_nodes, self.heads, self.out_dim, device=x.device)
        agg.index_add_(0, dst, out)
        return agg.mean(dim=1) + self.bias


# --------------------------------------------------------------------------- #
# Edit model
# --------------------------------------------------------------------------- #
class EditGNN(nn.Module):
    """Two-head edit predictor on a shared GAT backbone.

    atom head -> keep(1)/remove(0) logit per atom
    bond head -> cut logit per (real) bond, from endpoint hidden states + bond feature
    proj head -> L2-normalized embedding for supervised contrastive auxiliary
    """

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 256,
        heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        proj_dim: int = 64,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(node_dim, hidden_dim)
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.gat_layers.append(GraphAttentionLayer(hidden_dim, hidden_dim, heads, edge_dim, dropout))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
        self.dropout = dropout

        self.atom_head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.ReLU(inplace=True), nn.Linear(128, 1)
        )
        self.bond_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, proj_dim)
        )

    def encode(self, node_feat, edge_index, edge_attr) -> torch.Tensor:
        x = self.input_proj(node_feat)
        for gat, norm in zip(self.gat_layers, self.layer_norms):
            residual = x
            x = gat(x, edge_index, edge_attr)
            x = norm(x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = x + residual
        return x

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        bond_pairs: torch.Tensor,  # [B, 2] atom indices (global, batched)
        bond_feats: torch.Tensor,  # [B, edge_dim]
        return_embed: bool = False,
    ):
        x = self.encode(node_feat, edge_index, edge_attr)
        atom_logits = self.atom_head(x).squeeze(-1)

        if bond_pairs.numel() > 0:
            hi = x[bond_pairs[:, 0]]
            hj = x[bond_pairs[:, 1]]
            bond_in = torch.cat([hi * hj, (hi - hj).abs(), bond_feats], dim=-1)
            bond_logits = self.bond_head(bond_in).squeeze(-1)
        else:
            bond_logits = x.new_zeros(0)

        if return_embed:
            z = F.normalize(self.proj_head(x), dim=-1, eps=1e-8)
            return atom_logits, bond_logits, z
        return atom_logits, bond_logits


# --------------------------------------------------------------------------- #
# Supervised contrastive auxiliary (node-level, keep vs remove roles)
# --------------------------------------------------------------------------- #
class NodeSupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.t = temperature

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # z: [N, d] normalized; labels: [N] int class ids
        n = z.size(0)
        if n < 3:
            return z.new_zeros(())
        sim = (z @ z.t()) / self.t
        self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(self_mask, -1e4)
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~self_mask)
        has_pos = pos_mask.any(dim=1)
        if not has_pos.any():
            return z.new_zeros(())
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos_log = (log_prob * pos_mask).sum(dim=1) / pos_mask.sum(dim=1).clamp(min=1)
        return -pos_log[has_pos].mean()


# --------------------------------------------------------------------------- #
# Per-molecule sample + batching
# --------------------------------------------------------------------------- #
class EditSample:
    __slots__ = (
        "node_feat", "edge_index", "edge_attr",
        "keep_labels", "bond_pairs", "bond_feats", "bond_labels", "meta",
    )

    def __init__(self, node_feat, edge_index, edge_attr, keep_labels,
                 bond_pairs, bond_feats, bond_labels, meta=None):
        self.node_feat = node_feat
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.keep_labels = keep_labels
        self.bond_pairs = bond_pairs
        self.bond_feats = bond_feats
        self.bond_labels = bond_labels
        self.meta = meta or {}


def build_sample(final_smiles: str, keep_labels, cut_bonds, meta=None) -> Optional[EditSample]:
    """Build an EditSample from a final SMILES + keep labels + cut-bond list.

    Atom order is Chem.MolFromSmiles(final_smiles) heavy-atom order (matches
    gnn_graph_utils.smiles_to_graph). Bond pairs enumerate real (non-self-loop)
    bonds; bond_labels[b]=1 iff that undirected bond is in cut_bonds.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(final_smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    keep = np.asarray(keep_labels, dtype=np.float32)
    if keep.shape[0] != n:
        return None

    nf, ei, ea = gu.smiles_to_graph(final_smiles)

    cut_set = set()
    for pair in (cut_bonds or []):
        i, j = int(pair[0]), int(pair[1])
        cut_set.add((min(i, j), max(i, j)))

    pairs: List[Tuple[int, int]] = []
    bfeats: List[np.ndarray] = []
    blabels: List[float] = []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        key = (min(u, v), max(u, v))
        pairs.append(key)
        bfeats.append(gu.bond_to_feature(bond))
        blabels.append(1.0 if key in cut_set else 0.0)

    bond_pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    bond_feats = np.vstack(bfeats).astype(np.float32) if bfeats else np.zeros((0, EDGE_FEAT_DIM), np.float32)
    bond_labels = np.asarray(blabels, dtype=np.float32)

    return EditSample(nf, ei, ea, keep, bond_pairs, bond_feats, bond_labels, meta)


def collate_edits(batch: List[EditSample]) -> Dict[str, torch.Tensor]:
    node_feats, edge_indices, edge_attrs, batch_idx = [], [], [], []
    keep_labels = []
    bond_pairs, bond_feats, bond_labels = [], [], []
    node_off = 0
    for gi, s in enumerate(batch):
        nfe = torch.from_numpy(s.node_feat)
        node_feats.append(nfe)
        edge_indices.append(torch.from_numpy(s.edge_index) + node_off)
        edge_attrs.append(torch.from_numpy(s.edge_attr))
        n = nfe.size(0)
        batch_idx.append(torch.full((n,), gi, dtype=torch.long))
        keep_labels.append(torch.from_numpy(s.keep_labels))
        if s.bond_pairs.shape[0] > 0:
            bond_pairs.append(torch.from_numpy(s.bond_pairs) + node_off)
            bond_feats.append(torch.from_numpy(s.bond_feats))
            bond_labels.append(torch.from_numpy(s.bond_labels))
        node_off += n
    return {
        "node_feat": torch.cat(node_feats, 0),
        "edge_index": torch.cat(edge_indices, 1),
        "edge_attr": torch.cat(edge_attrs, 0),
        "batch": torch.cat(batch_idx, 0),
        "keep_labels": torch.cat(keep_labels, 0),
        "bond_pairs": torch.cat(bond_pairs, 0) if bond_pairs else torch.zeros((0, 2), dtype=torch.long),
        "bond_feats": torch.cat(bond_feats, 0) if bond_feats else torch.zeros((0, EDGE_FEAT_DIM)),
        "bond_labels": torch.cat(bond_labels, 0) if bond_labels else torch.zeros((0,)),
    }
