#!/usr/bin/env python3
"""
Train atom-level GAT for PKS vs tailoring on DORAnet augmentation graphs.

Labels: triplet_atom_labels with train/val/test splits from 23_merge_atom_dataset.py.

Usage:
  python 24_train_atom_gat.py --epochs 20
  python 24_train_atom_gat.py --profile maxcore --data-dir ../data/atom_attribution/maxcore
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

from gnn_graph_utils import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    AtomGraphSample,
    collate_atom_graphs,
    smiles_to_graph,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data" / "atom_attribution" / "maxcore"
DEFAULT_OUT = SCRIPT_DIR.parent / "models" / "maxcore_gat"
ROOT = SCRIPT_DIR.parents[1]
DEFAULT_RAW_SET = ROOT / "raw_set.csv"

PROFILE_DEFAULTS = {
    "default": {
        "pos_weight": 0.85,
        "mibig_early_stop": False,
        "early_stop_metric": "val_loss",
    },
    "maxcore": {
        "pos_weight": 0.85,
        "mibig_early_stop": False,
        "early_stop_metric": "val_loss",
    },
}

SMALL_TAILORING_CLASSES = {
    "hetero_methylation",
    "c_methylation",
    "hydroxylation_proxy",
    "alcohol_oxidation",
    "carbonyl_reduction",
}
LARGE_TAILORING_CLASSES = {
    "glycosylation",
    "glycosylation_heavy",
}
DEFAULT_POLYETHER_CLUSTERS = (
    "Lasalocid",
    "Monensin",
    "Nanchangmycin",
    "Nigericin",
    "Salinomycin",
)
CONTRAST_LABELS = {
    "linear_pks": 0,
    "internal_polyether_pks": 1,
    "appended_glycoside": 2,
    "other_tailoring": 3,
}


def tailoring_burden_from_class(tailoring_class: object) -> str:
    cls = str(tailoring_class)
    if cls in SMALL_TAILORING_CLASSES:
        return "small_tailoring"
    if "glycosylation" in cls or cls in LARGE_TAILORING_CLASSES:
        return "large_tailoring"
    if "+" in cls:
        return "large_tailoring"
    return "other_tailoring"


def _load_mibig_eval():
    path = SCRIPT_DIR / "29c_eval_bgc_positive_control.py"
    spec = importlib.util.spec_from_file_location("mibig_eval", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_atom_label_io():
    path = SCRIPT_DIR / "atom_label_io.py"
    spec = importlib.util.spec_from_file_location("atom_label_io", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _score_improved(metric: str, value: float, best: float) -> bool:
    if metric == "val_loss" or metric == "mibig_fraction_mae":
        return value < best
    return value > best


def _initial_best(metric: str) -> float:
    if metric == "val_loss" or metric == "mibig_fraction_mae":
        return float("inf")
    return float("-inf")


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


class AtomLevelGAT(nn.Module):
    """GAT backbone with per-node logits (PKS=1 vs tailoring=0)."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        hidden_dim: int = 256,
        heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(node_dim, hidden_dim)
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.gat_layers.append(
                GraphAttentionLayer(hidden_dim, hidden_dim, heads, edge_dim, dropout)
            )
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
        self.dropout = dropout
        self.node_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        return_hidden: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        x = self.input_proj(node_feat)
        for gat, norm in zip(self.gat_layers, self.layer_norms):
            residual = x
            x = gat(x, edge_index, edge_attr)
            x = norm(x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = x + residual
        logits = self.node_head(x)
        if return_hidden:
            return logits, x
        return logits


class AtomGraphDataset(Dataset):
    """Lazy per-molecule graphs (labels in RAM; RDKit featurization on __getitem__)."""

    def __init__(self, parquet_path: Path, max_molecules: int | None = None):
        df = pd.read_parquet(parquet_path)
        self.molecules: List[Tuple[str, np.ndarray, np.ndarray, Dict[str, object]]] = []
        group_cols = ["triplet_id", "smiles"] if "triplet_id" in df.columns else ["smiles"]
        meta_cols = [
            c
            for c in (
                "triplet_id",
                "source",
                "tailoring_class",
                "parent_rule",
                "n_added_atoms",
            )
            if c in df.columns
        ]
        for key, grp in df.groupby(group_cols, sort=False):
            smiles = key[-1] if isinstance(key, tuple) else key
            meta = {c: grp[c].iloc[0] for c in meta_cols}
            meta["tailoring_burden"] = tailoring_burden_from_class(
                meta.get("tailoring_class", "unknown")
            )
            self.molecules.append(
                (
                    str(smiles),
                    grp["atom_idx"].to_numpy(dtype=np.int64),
                    grp["label"].to_numpy(dtype=np.float32),
                    meta,
                )
            )
        if max_molecules is not None:
            self.molecules = self.molecules[:max_molecules]
        print(f"Loaded {len(self.molecules)} molecules from {parquet_path.name}")

    def __len__(self) -> int:
        return len(self.molecules)

    def __getitem__(self, idx: int) -> AtomGraphSample:
        smiles, atom_idxs, atom_labels, meta = self.molecules[idx]
        nf, ei, ea = smiles_to_graph(smiles)
        n = nf.shape[0]
        labels = np.zeros(n, dtype=np.float32)
        for ai, lab in zip(atom_idxs, atom_labels):
            if 0 <= int(ai) < n:
                labels[int(ai)] = float(lab)
        contrast_labels = contrast_labels_for_molecule(smiles, labels, meta)
        return AtomGraphSample(nf, ei, ea, labels, contrast_labels)


def contrast_labels_for_molecule(
    smiles: str,
    atom_labels: np.ndarray,
    meta: Dict[str, object],
) -> np.ndarray:
    """
    Node-level classes for supervised contrastive learning.

    These classes are weak motif roles, not enzyme annotations:
      0 linear/default PKS atom
      1 internal polyether PKS atom
      2 appended glycoside atom
      3 other tailoring atom
    """
    labels = np.full(atom_labels.shape[0], CONTRAST_LABELS["other_tailoring"], dtype=np.int64)
    labels[atom_labels >= 0.5] = CONTRAST_LABELS["linear_pks"]

    tailoring_class = str(meta.get("tailoring_class", "")).lower()
    source = str(meta.get("source", "")).lower()

    if "glycosylation" in tailoring_class:
        labels[atom_labels < 0.5] = CONTRAST_LABELS["appended_glycoside"]

    if "polyether_internal_cyclization" in tailoring_class or "polyether" in source:
        mol = _mol_from_smiles(smiles)
        if mol is not None:
            for atom_idx in _oxygen_ring_carbons(mol):
                if 0 <= atom_idx < len(labels) and atom_labels[atom_idx] >= 0.5:
                    labels[atom_idx] = CONTRAST_LABELS["internal_polyether_pks"]

    return labels


def _mol_from_smiles(smiles: object) -> Optional[Chem.Mol]:
    if smiles is None or pd.isna(smiles):
        return None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    return Chem.RemoveHs(mol) if mol is not None else None


def _pick_last_intermediate(bgc_df: pd.DataFrame) -> Optional[pd.Series]:
    mods = bgc_df[pd.to_numeric(bgc_df["module_num"], errors="coerce") >= 0].copy()
    if mods.empty:
        return None
    mods["_module_num"] = pd.to_numeric(mods["module_num"], errors="coerce")
    mods = mods.sort_values("_module_num")
    for _, row in mods.iloc[::-1].iterrows():
        if _mol_from_smiles(row.get("intermediate_smiles")) is not None:
            return row
    return None


def _oxygen_ring_carbons(mol: Chem.Mol) -> set[int]:
    atoms: set[int] = set()
    for ring in mol.GetRingInfo().AtomRings():
        if not any(mol.GetAtomWithIdx(i).GetAtomicNum() == 8 for i in ring):
            continue
        atoms.update(
            i for i in ring if mol.GetAtomWithIdx(i).GetAtomicNum() == 6
        )
    return atoms


def _polyether_labels(
    final_mol: Chem.Mol,
    core_mol: Chem.Mol,
    *,
    label_mode: str,
) -> np.ndarray:
    label_io = _load_atom_label_io()
    pks_atoms = set(label_io.pks_precursor_atoms(core_mol, final_mol))
    if label_mode == "weak_mcs":
        pass
    elif label_mode == "weak_mcs_plus_oxygen_ring_carbons":
        pks_atoms |= _oxygen_ring_carbons(final_mol)
    elif label_mode == "all_carbons":
        pks_atoms |= {
            atom.GetIdx()
            for atom in final_mol.GetAtoms()
            if atom.GetAtomicNum() == 6
        }
    else:
        raise ValueError(f"Unknown polyether label mode: {label_mode}")
    return np.array(
        [1.0 if i in pks_atoms else 0.0 for i in range(final_mol.GetNumAtoms())],
        dtype=np.float32,
    )


def build_polyether_finetune_molecules(
    raw_set: Path,
    clusters: List[str],
    *,
    label_mode: str,
    repeat: int,
) -> List[Tuple[str, np.ndarray, np.ndarray, Dict[str, object]]]:
    """
    Build a small in-memory target-domain set from raw_set polyether finals.

    Default labels are deliberately conservative weak labels: MCS-mapped last
    intermediate atoms plus oxygen-containing ring carbons. They are adaptation
    examples, not experimentally validated atom-level annotations.
    """
    raw = pd.read_csv(raw_set)
    molecules: List[Tuple[str, np.ndarray, np.ndarray, Dict[str, object]]] = []
    repeat = max(1, int(repeat))

    for cluster in clusters:
        cluster_df = raw[raw["cluster_name"].eq(cluster)]
        if cluster_df.empty:
            print(f"WARNING: polyether cluster not found in raw_set: {cluster}")
            continue

        bgc_id = str(cluster_df["bgc_id"].iloc[0])
        bgc_df = cluster_df[cluster_df["bgc_id"].eq(bgc_id)]
        final_rows = bgc_df[bgc_df["module"].eq("final product")]
        last_row = _pick_last_intermediate(bgc_df)
        if final_rows.empty or last_row is None:
            print(f"WARNING: missing final/last intermediate for {cluster} ({bgc_id})")
            continue

        final_smiles = str(final_rows.iloc[0]["intermediate_smiles"]).strip()
        core_smiles = str(last_row["intermediate_smiles"]).strip()
        final_mol = _mol_from_smiles(final_smiles)
        core_mol = _mol_from_smiles(core_smiles)
        if final_mol is None or core_mol is None:
            print(f"WARNING: cannot parse polyether pair for {cluster} ({bgc_id})")
            continue

        labels = _polyether_labels(final_mol, core_mol, label_mode=label_mode)
        atom_idxs = np.arange(final_mol.GetNumAtoms(), dtype=np.int64)
        meta = {
            "triplet_id": f"polyether:{bgc_id}",
            "source": "polyether_internal_cyclization",
            "tailoring_class": "polyether_internal_cyclization",
            "parent_rule": "raw_set_last_intermediate_alignment",
            "n_added_atoms": int(final_mol.GetNumAtoms() - core_mol.GetNumAtoms()),
            "cluster_name": cluster,
            "bgc_id": bgc_id,
            "label_mode": label_mode,
        }
        molecules.extend([(final_smiles, atom_idxs, labels, meta)] * repeat)

    if molecules:
        atom_count = sum(len(labels) for _, _, labels, _ in molecules)
        pks_frac = sum(float(labels.sum()) for _, _, labels, _ in molecules) / atom_count
        print(
            f"Polyether fine-tune molecules: {len(molecules)} "
            f"(unique={len(molecules) // repeat}, repeat={repeat}, pks_frac={pks_frac:.3f})"
        )
    else:
        print("WARNING: no polyether fine-tune molecules built")
    return molecules


@torch.no_grad()
def eval_group_metrics(
    model: nn.Module,
    dataset: AtomGraphDataset,
    device: torch.device,
    group_key: str,
    threshold: float = 0.5,
) -> List[Dict[str, object]]:
    """Small validation-only diagnostic by source/rule class."""
    model.eval()
    groups: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for smiles, atom_idxs, atom_labels, meta in dataset.molecules:
        nf, ei, ea = smiles_to_graph(smiles)
        n = nf.shape[0]
        labels = np.zeros(n, dtype=np.float32)
        for ai, lab in zip(atom_idxs, atom_labels):
            if 0 <= int(ai) < n:
                labels[int(ai)] = float(lab)
        logits = model(
            torch.from_numpy(nf).to(device),
            torch.from_numpy(ei).to(device),
            torch.from_numpy(ea).to(device),
        ).squeeze(-1)
        probs = torch.sigmoid(logits).cpu().numpy()
        name = str(meta.get(group_key, "unknown"))
        bucket = groups.setdefault(name, {"labels": [], "probs": []})
        bucket["labels"].append(labels)
        bucket["probs"].append(probs)

    rows: List[Dict[str, object]] = []
    for name, values in groups.items():
        labels = np.concatenate(values["labels"])
        probs = np.concatenate(values["probs"])
        pred = (probs >= threshold).astype(np.int32)
        rows.append(
            {
                group_key: name,
                "n_atoms": int(labels.size),
                "pks_precision": precision_score(labels, pred, pos_label=1, zero_division=0),
                "pks_recall": recall_score(labels, pred, pos_label=1, zero_division=0),
                "tailoring_precision": precision_score(labels, pred, pos_label=0, zero_division=0),
                "tailoring_recall": recall_score(labels, pred, pos_label=0, zero_division=0),
                "tailoring_f1": f1_score(labels, pred, pos_label=0, zero_division=0),
            }
        )
    return sorted(rows, key=lambda row: int(row["n_atoms"]), reverse=True)


@torch.no_grad()
def eval_atom_metrics(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    for batch in loader:
        node_feat = batch["node_feat"].to(device)
        edge_index = batch["edge_index"].to(device)
        edge_attr = batch["edge_attr"].to(device)
        y = batch["node_labels"].to(device)

        logits = model(node_feat, edge_index, edge_attr).squeeze(-1)
        loss = criterion(logits, y)
        if torch.isfinite(loss):
            total_loss += loss.item()
            n_batches += 1
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(y.cpu().numpy())

    avg_loss = total_loss / max(n_batches, 1)
    if not all_probs:
        return avg_loss, 0.0, 0.0, {
            "pks_precision": 0.0,
            "pks_recall": 0.0,
            "tailoring_precision": 0.0,
            "tailoring_recall": 0.0,
            "tailoring_f1": 0.0,
        }
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    pred = (probs >= 0.5).astype(np.int32)
    auprc = average_precision_score(labels, probs)
    f1 = f1_score(labels, pred)
    class_metrics = {
        "pks_precision": precision_score(labels, pred, pos_label=1, zero_division=0),
        "pks_recall": recall_score(labels, pred, pos_label=1, zero_division=0),
        "tailoring_precision": precision_score(labels, pred, pos_label=0, zero_division=0),
        "tailoring_recall": recall_score(labels, pred, pos_label=0, zero_division=0),
        "tailoring_f1": f1_score(labels, pred, pos_label=0, zero_division=0),
    }
    return avg_loss, auprc, f1, class_metrics


def split_class_counts(data_dir: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for split in ("train", "val", "test"):
        path = data_dir / f"{split}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=["triplet_id", "label", "tailoring_class"])
        df["tailoring_class"] = df["tailoring_class"].fillna("None").astype(str)
        for cls, group in df.groupby("tailoring_class", sort=True):
            rows.append(
                {
                    "split": split,
                    "tailoring_class": cls,
                    "row_count": int(group["triplet_id"].nunique()),
                    "tailoring_atom_count": int((group["label"] == 0).sum()),
                    "pks_atom_count": int((group["label"] == 1).sum()),
                }
            )
    return rows


class NodeProjectionHead(nn.Module):
    """Projection head used only for node-level contrastive auxiliary loss."""

    def __init__(self, hidden_dim: int, proj_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1, eps=1e-8)


class NodeSupConLoss(nn.Module):
    """Supervised contrastive loss over node embeddings in a batch."""

    def __init__(self, temperature: float = 0.07, eps: float = 1e-8):
        super().__init__()
        self.temperature = temperature
        self.eps = eps

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        valid = labels >= 0
        z = z[valid]
        labels = labels[valid]
        if z.size(0) < 2:
            return torch.tensor(0.0, device=z.device, requires_grad=True)

        z = F.normalize(z.float(), dim=-1, eps=self.eps)
        sim = (z @ z.t()) / self.temperature
        n = z.size(0)
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.t()) & (~eye)
        valid_anchor = pos_mask.sum(1) > 0
        if not valid_anchor.any():
            return torch.tensor(0.0, device=z.device, requires_grad=True)

        sim = sim[valid_anchor]
        pos_mask = pos_mask[valid_anchor]
        eye = eye[valid_anchor]
        sim = sim - sim.max(dim=1, keepdim=True).values
        denom = torch.logsumexp(sim.masked_fill(eye, float("-inf")), dim=1, keepdim=True)
        log_prob = sim - denom
        pos_counts = pos_mask.sum(1).clamp_min(1)
        loss = -((pos_mask * log_prob).sum(1) / pos_counts).mean()
        if not torch.isfinite(loss):
            return torch.tensor(0.0, device=z.device, requires_grad=True)
        return loss


def subsample_contrast_nodes(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    max_nodes: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if max_nodes <= 0 or hidden.size(0) <= max_nodes:
        return hidden, labels

    # Keep minority / hard classes first, then fill with random remaining nodes.
    priority = labels != CONTRAST_LABELS["linear_pks"]
    priority_idx = torch.where(priority)[0]
    other_idx = torch.where(~priority)[0]
    if priority_idx.numel() >= max_nodes:
        perm = torch.randperm(priority_idx.numel(), device=hidden.device)[:max_nodes]
        chosen = priority_idx[perm]
    else:
        n_other = max_nodes - priority_idx.numel()
        perm = torch.randperm(other_idx.numel(), device=hidden.device)[:n_other]
        chosen = torch.cat([priority_idx, other_idx[perm]], dim=0)
    return hidden[chosen], labels[chosen]


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    contrast_head: Optional[nn.Module] = None,
    contrast_criterion: Optional[nn.Module] = None,
    contrast_weight: float = 0.0,
    contrast_max_nodes: int = 2048,
) -> Tuple[float, float]:
    model.train()
    if contrast_head is not None:
        contrast_head.train()
    total_loss = 0.0
    n_batches = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    for batch in loader:
        node_feat = batch["node_feat"].to(device)
        edge_index = batch["edge_index"].to(device)
        edge_attr = batch["edge_attr"].to(device)
        y = batch["node_labels"].to(device)

        optimizer.zero_grad()
        if contrast_weight > 0 and contrast_head is not None and contrast_criterion is not None:
            logits, hidden = model(node_feat, edge_index, edge_attr, return_hidden=True)
            logits = logits.squeeze(-1)
            contrast_labels = batch["node_contrast_labels"].to(device)
            contrast_hidden, contrast_labels = subsample_contrast_nodes(
                hidden,
                contrast_labels,
                contrast_max_nodes,
            )
            z = contrast_head(contrast_hidden)
            loss = criterion(logits, y) + contrast_weight * contrast_criterion(z, contrast_labels)
        else:
            logits = model(node_feat, edge_index, edge_attr).squeeze(-1)
            loss = criterion(logits, y)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        all_probs.append(torch.sigmoid(logits).detach().cpu().numpy())
        all_labels.append(y.detach().cpu().numpy())

    avg_loss = total_loss / max(n_batches, 1)
    auprc = 0.0
    if all_probs:
        auprc = average_precision_score(
            np.concatenate(all_labels), np.concatenate(all_probs)
        )
    return avg_loss, auprc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Initialize model weights from an existing atom-GAT checkpoint for fine-tuning.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=None,
        help="BCE pos_weight for PKS (label=1). Lower => less PKS over-prediction.",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILE_DEFAULTS),
        default="maxcore",
        help="Training profile (maxcore: biomimetic merge, val_loss early-stop)",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--max-train-molecules", type=int, default=None)
    parser.add_argument("--max-val-molecules", type=int, default=None)
    parser.add_argument(
        "--mibig-early-stop",
        action="store_true",
        help="Track MIBiG raw_set.csv metrics each epoch for checkpoint selection",
    )
    parser.add_argument(
        "--early-stop-metric",
        choices=[
            "val_loss",
            "mibig_auprc",
            "mibig_tailoring_recall",
            "mibig_fraction_mae",
        ],
        default=None,
    )
    parser.add_argument("--raw-set", type=Path, default=DEFAULT_RAW_SET)
    parser.add_argument("--mibig-threshold", type=float, default=0.5)
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run training/evaluation without writing a checkpoint; useful for smoke tests.",
    )
    parser.add_argument(
        "--group-metrics",
        action="store_true",
        help="Print validation metrics grouped by source and tailoring_class.",
    )
    parser.add_argument("--group-metrics-top-k", type=int, default=8)
    parser.add_argument(
        "--polyether-finetune",
        action="store_true",
        help="Mix representative raw_set polyether final-product labels into training.",
    )
    parser.add_argument(
        "--polyether-clusters",
        default=",".join(DEFAULT_POLYETHER_CLUSTERS),
        help="Comma-separated raw_set cluster names used by --polyether-finetune.",
    )
    parser.add_argument(
        "--polyether-repeat",
        type=int,
        default=200,
        help="Repeat each small polyether fine-tune molecule this many times in the train set.",
    )
    parser.add_argument(
        "--polyether-label-mode",
        choices=[
            "weak_mcs",
            "weak_mcs_plus_oxygen_ring_carbons",
            "all_carbons",
        ],
        default="weak_mcs_plus_oxygen_ring_carbons",
        help="Weak label policy for --polyether-finetune adaptation examples.",
    )
    parser.add_argument(
        "--node-supcon-weight",
        type=float,
        default=0.0,
        help="Weight for node-level supervised contrastive auxiliary loss.",
    )
    parser.add_argument(
        "--node-supcon-temperature",
        type=float,
        default=0.07,
        help="Temperature for node-level supervised contrastive loss.",
    )
    parser.add_argument(
        "--node-supcon-proj-dim",
        type=int,
        default=64,
        help="Projection dimension for node-level contrastive loss.",
    )
    parser.add_argument(
        "--node-supcon-max-nodes",
        type=int,
        default=2048,
        help="Max nodes per batch used for SupCon similarity matrix; <=0 uses all nodes.",
    )
    args = parser.parse_args()

    prof = PROFILE_DEFAULTS[args.profile]
    if args.pos_weight is None:
        args.pos_weight = prof["pos_weight"]
    if not args.mibig_early_stop:
        args.mibig_early_stop = prof["mibig_early_stop"]
    if args.early_stop_metric is None:
        args.early_stop_metric = prof["early_stop_metric"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(
        f"Profile={args.profile} pos_weight={args.pos_weight} "
        f"early_stop_metric={args.early_stop_metric} mibig_early_stop={args.mibig_early_stop}"
    )

    mibig_labels = None
    mibig_mod = None
    if args.mibig_early_stop:
        if not args.raw_set.is_file():
            raise FileNotFoundError(f"MIBiG raw_set not found: {args.raw_set}")
        mibig_mod = _load_mibig_eval()
        mibig_labels, _ = mibig_mod.labels_from_raw_set(args.raw_set)
        print(f"MIBiG positive-control labels: {mibig_labels['bgc_id'].nunique()} BGCs")

    train_ds = AtomGraphDataset(args.data_dir / "train.parquet", args.max_train_molecules)
    val_ds = AtomGraphDataset(args.data_dir / "val.parquet", args.max_val_molecules)
    if args.polyether_finetune:
        clusters = [c.strip() for c in args.polyether_clusters.split(",") if c.strip()]
        train_ds.molecules.extend(
            build_polyether_finetune_molecules(
                args.raw_set,
                clusters,
                label_mode=args.polyether_label_mode,
                repeat=args.polyether_repeat,
            )
        )
    print(f"Train molecules: {len(train_ds)}, val: {len(val_ds)}")
    if args.group_metrics:
        print("Split class counts:")
        for row in split_class_counts(args.data_dir):
            print(
                f"  {row['split']} {row['tailoring_class']} "
                f"rows={row['row_count']} tailoring_atoms={row['tailoring_atom_count']} "
                f"pks_atoms={row['pks_atom_count']}"
            )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_atom_graphs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_atom_graphs,
    )

    model = AtomLevelGAT(hidden_dim=args.hidden_dim).to(device)
    if args.init_checkpoint is not None:
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Initialized model from {args.init_checkpoint}")
    contrast_head = None
    contrast_criterion = None
    optim_params = list(model.parameters())
    if args.node_supcon_weight > 0:
        contrast_head = NodeProjectionHead(
            args.hidden_dim,
            proj_dim=args.node_supcon_proj_dim,
        ).to(device)
        contrast_criterion = NodeSupConLoss(
            temperature=args.node_supcon_temperature,
        )
        optim_params += list(contrast_head.parameters())
        print(
            f"Node SupCon enabled: weight={args.node_supcon_weight} "
            f"temperature={args.node_supcon_temperature} "
            f"proj_dim={args.node_supcon_proj_dim}"
        )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([args.pos_weight], device=device)
    )
    optimizer = torch.optim.AdamW(optim_params, lr=args.lr, weight_decay=1e-4)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_score = _initial_best(args.early_stop_metric)
    best_path = args.output_dir / "best_atom_gat.pt"

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_auprc = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            contrast_head=contrast_head,
            contrast_criterion=contrast_criterion,
            contrast_weight=args.node_supcon_weight,
            contrast_max_nodes=args.node_supcon_max_nodes,
        )
        va_loss, va_auprc, va_f1, va_class = eval_atom_metrics(
            model, val_loader, criterion, device
        )

        mibig_summary: Dict[str, float] = {}
        if args.mibig_early_stop and mibig_mod is not None and mibig_labels is not None:
            mibig_summary = mibig_mod.mibig_aggregate_metrics(
                model, device, mibig_labels, threshold=args.mibig_threshold
            )

        mibig_str = ""
        if mibig_summary:
            mibig_str = (
                f"  mibig_auprc={mibig_summary.get('atom_auprc', 0):.4f}"
                f" mibig_tail_rec={mibig_summary.get('tailoring_recall_mean', 0):.4f}"
                f" mibig_frac_mae={mibig_summary.get('pks_fraction_mae', 0):.3f}"
            )

        print(
            f"Epoch {epoch:03d}  train_loss={tr_loss:.4f} train_auprc={tr_auprc:.4f}  "
            f"val_loss={va_loss:.4f} val_auprc={va_auprc:.4f} val_f1={va_f1:.4f}"
            f" val_pks_prec={va_class['pks_precision']:.4f}"
            f" val_pks_rec={va_class['pks_recall']:.4f}"
            f" val_tail_prec={va_class['tailoring_precision']:.4f}"
            f" val_tail_rec={va_class['tailoring_recall']:.4f}"
            f" val_tail_f1={va_class['tailoring_f1']:.4f}"
            f"{mibig_str}"
        )
        if args.group_metrics:
            for key in ("source", "tailoring_class"):
                rows = eval_group_metrics(model, val_ds, device, key)
                print(f"  val_by_{key}:")
                for row in rows[: args.group_metrics_top_k]:
                    print(
                        f"    {row[key]} n_atoms={row['n_atoms']} "
                        f"pks_prec={row['pks_precision']:.3f} "
                        f"pks_rec={row['pks_recall']:.3f} "
                        f"tail_prec={row['tailoring_precision']:.3f} "
                        f"tail_rec={row['tailoring_recall']:.3f} "
                        f"tail_f1={row['tailoring_f1']:.3f}"
                    )
            burden_rows = eval_group_metrics(model, val_ds, device, "tailoring_burden")
            print("  val_by_tailoring_burden:")
            for row in burden_rows:
                print(
                    f"    {row['tailoring_burden']} n_atoms={row['n_atoms']} "
                    f"pks_prec={row['pks_precision']:.3f} "
                    f"pks_rec={row['pks_recall']:.3f} "
                    f"tail_prec={row['tailoring_precision']:.3f} "
                    f"tail_rec={row['tailoring_recall']:.3f} "
                    f"tail_f1={row['tailoring_f1']:.3f}"
                )

        metric_values = {
            "val_loss": va_loss,
            "mibig_auprc": float(mibig_summary.get("atom_auprc", float("nan"))),
            "mibig_tailoring_recall": float(
                mibig_summary.get("tailoring_recall_mean", float("nan"))
            ),
            "mibig_fraction_mae": float(
                mibig_summary.get("pks_fraction_mae", float("nan"))
            ),
        }
        current = metric_values[args.early_stop_metric]
        if (
            not args.no_save
            and np.isfinite(current)
            and _score_improved(args.early_stop_metric, current, best_score)
        ):
            best_score = current
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "contrast_head_state_dict": (
                        contrast_head.state_dict() if contrast_head is not None else None
                    ),
                    "val_loss": va_loss,
                    "val_auprc": va_auprc,
                    "mibig_summary": mibig_summary,
                    "early_stop_metric": args.early_stop_metric,
                    "early_stop_score": current,
                    "args": vars(args),
                },
                best_path,
            )
            print(f"  saved {best_path} ({args.early_stop_metric}={current:.4f})")

    print("Done.")


if __name__ == "__main__":
    main()
