"""Turn EditGNN predictions into candidate PKS-intermediate SMILES.

Beyond masking: this applier performs graph *edits* (bond cuts + atom deletions)
AND the state-restoration edits that masking cannot express:

  1. cut predicted bonds            -> opens post-PKS rings / detaches tailoring
  2. drop predicted tailoring atoms -> de-tailoring
  3. heal valences                  -> removes radicals left by cutting
  4. neutralize charges             -> [O-]->OH, [N+]->N so anchors are recognized
  5. restore the C1 anchor          -> oxidize a terminal backbone carbon to -COOH
                                       when no thioester/acid terminus exists
  6. rank candidates by decodability -> prefer intermediates the fixed engine accepts

Steps 3-5 are the mechanism the segmentation/mask front end structurally could not
do: they change atom oxidation state and add functional oxygens so the recovered
core is engine-ready (carbon_backbone.find_c1 needs a thioester or carboxylic acid).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit import RDLogger

import edit_gnn as eg

RDLogger.DisableLog("rdApp.*")

REPO = Path("/data/lukecarlate/MaxCore_GAT")
DEFAULT_FINALS_CSV = (
    REPO
    / "PolyketideClassifier2/figures/maxcore_gat_performance"
    / "smiles_index_v2_eval/base/bgc_positive_control_eval.csv"
)
DEFAULT_REF_CSV = REPO / "deterministic_stage/test_set_reduction_chemistry_first.csv"

_THIOESTER = Chem.MolFromSmarts("[CX3](=O)[SX2]")
_CARBOXYL = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")


# --------------------------------------------------------------------------- #
# prediction
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_edits(model, device, final_smiles: str) -> Optional[Dict[str, np.ndarray]]:
    n = _n_atoms(final_smiles)
    if n == 0:
        return None
    sample = eg.build_sample(final_smiles, [0] * n, [])
    if sample is None:
        return None
    batch = eg.collate_edits([sample])
    for k in ("node_feat", "edge_index", "edge_attr", "bond_pairs", "bond_feats"):
        batch[k] = batch[k].to(device)
    model.eval()
    atom_logits, bond_logits = model(
        batch["node_feat"], batch["edge_index"], batch["edge_attr"],
        batch["bond_pairs"], batch["bond_feats"],
    )
    return {
        "keep_prob": torch.sigmoid(atom_logits).cpu().numpy(),
        "cut_prob": torch.sigmoid(bond_logits).cpu().numpy(),
        "bond_pairs": batch["bond_pairs"].cpu().numpy(),
    }


def _n_atoms(smiles: str) -> int:
    m = Chem.MolFromSmiles(smiles)
    return m.GetNumAtoms() if m is not None else 0


# --------------------------------------------------------------------------- #
# restoration primitives (the "beyond masking" edits)
# --------------------------------------------------------------------------- #
def _sanitize(mol) -> Optional[Chem.Mol]:
    try:
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        try:
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
            return mol
        except Exception:
            return None


def _heal_and_neutralize(rw: Chem.RWMol) -> Optional[Chem.Mol]:
    """Remove radicals from cutting, allow implicit H, neutralize simple charges."""
    for atom in rw.GetAtoms():
        atom.SetNumRadicalElectrons(0)
        # let RDKit refill implicit H on atoms that lost a bond
        atom.SetNoImplicit(False)
        sym = atom.GetSymbol()
        chg = atom.GetFormalCharge()
        # neutralize carboxylate O-, protonated amines, alkoxide etc. (non-aromatic)
        if sym == "O" and chg == -1:
            atom.SetFormalCharge(0)
        elif sym == "N" and chg == 1 and not atom.GetIsAromatic():
            atom.SetFormalCharge(0)
        elif sym == "O" and chg == 1:
            atom.SetFormalCharge(0)
    return _sanitize(rw.GetMol())


def _has_anchor(mol) -> bool:
    return bool(mol.GetSubstructMatches(_THIOESTER) or mol.GetSubstructMatches(_CARBOXYL))


def _carbon_termini(mol) -> List[int]:
    """Backbone-terminal carbons: carbons with exactly one carbon neighbor."""
    out = []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 6:
            continue
        c_nbrs = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() == 6)
        if c_nbrs == 1:
            out.append(a.GetIdx())
    return out


def _oxidize_to_acid(mol, c_idx: int) -> Optional[str]:
    """Convert terminal carbon c_idx into a carboxylic acid C(=O)OH.

    Strips existing degree-1 O substituents on that carbon, then attaches =O and
    -OH. The target carbon is tagged with an atom-map number so it survives the
    index shifts caused by atom removal. Returns canonical SMILES or None.
    """
    work = Chem.RWMol(mol)
    tag = 999
    work.GetAtomWithIdx(c_idx).SetAtomMapNum(tag)
    if work.GetAtomWithIdx(c_idx).GetAtomicNum() != 6:
        return None
    drop = [nb.GetIdx() for nb in work.GetAtomWithIdx(c_idx).GetNeighbors()
            if nb.GetAtomicNum() == 8 and nb.GetDegree() == 1]
    for oi in sorted(drop, reverse=True):
        work.RemoveAtom(oi)
    ci = next((a.GetIdx() for a in work.GetAtoms() if a.GetAtomMapNum() == tag), None)
    if ci is None:
        return None
    atom = work.GetAtomWithIdx(ci)
    atom.SetAtomMapNum(0)
    atom.SetNumRadicalElectrons(0)
    o_dbl = work.AddAtom(Chem.Atom(8))
    o_sng = work.AddAtom(Chem.Atom(8))
    work.AddBond(ci, o_dbl, Chem.BondType.DOUBLE)
    work.AddBond(ci, o_sng, Chem.BondType.SINGLE)
    m = _sanitize(work.GetMol())
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# core edit application
# --------------------------------------------------------------------------- #
def _cut_remove(final_smiles, keep_prob, cut_prob, bond_pairs, keep_thresh, cut_thresh) -> Optional[Chem.Mol]:
    mol = Chem.MolFromSmiles(final_smiles)
    if mol is None:
        return None
    rw = Chem.RWMol(mol)
    for b in range(bond_pairs.shape[0]):
        if cut_prob[b] >= cut_thresh:
            i, j = int(bond_pairs[b, 0]), int(bond_pairs[b, 1])
            if rw.GetBondBetweenAtoms(i, j) is not None:
                rw.RemoveBond(i, j)
    remove = [i for i in range(mol.GetNumAtoms()) if keep_prob[i] < keep_thresh]
    for i in sorted(remove, reverse=True):
        rw.RemoveAtom(i)
    healed = _heal_and_neutralize(rw)
    if healed is None:
        return None
    frags = Chem.GetMolFrags(healed, asMols=True, sanitizeFrags=False)
    if not frags:
        return None
    best = max(frags, key=lambda fr: sum(1 for a in fr.GetAtoms() if a.GetAtomicNum() == 6))
    if sum(1 for a in best.GetAtoms() if a.GetAtomicNum() == 6) < 3:
        return None
    return _sanitize(best)


def _variants(core: Chem.Mol, max_anchor_hyp: int = 4) -> List[str]:
    """Emit the healed core plus C1-anchor-restored oxidation variants."""
    out: List[str] = []
    try:
        base = Chem.MolToSmiles(core, canonical=True, isomericSmiles=True)
        out.append(base)
    except Exception:
        base = None
    if _has_anchor(core):
        return out  # already engine-ready; no oxidation needed
    # rank termini: prefer those already bearing oxygen, then higher carbon count
    termini = _carbon_termini(core)
    def pref(ci):
        a = core.GetAtomWithIdx(ci)
        has_o = any(nb.GetAtomicNum() == 8 for nb in a.GetNeighbors())
        return (1 if has_o else 0)
    termini.sort(key=pref, reverse=True)
    for ci in termini[:max_anchor_hyp]:
        smi = _oxidize_to_acid(core, ci)
        if smi and smi not in out:
            out.append(smi)
    return out


def candidates(
    final_smiles: str,
    preds: Dict[str, np.ndarray],
    keep_threshs: Tuple[float, ...] = (0.5, 0.35, 0.65),
    cut_threshs: Tuple[float, ...] = (0.5, 0.35, 0.7),
    max_candidates: int = 8,
) -> List[str]:
    keep_prob = preds["keep_prob"]
    cut_prob = preds["cut_prob"]
    bond_pairs = preds["bond_pairs"]

    seen = set()
    ordered: List[str] = []
    for kt in keep_threshs:
        for ct in cut_threshs:
            core = _cut_remove(final_smiles, keep_prob, cut_prob, bond_pairs, kt, ct)
            if core is None:
                continue
            for smi in _variants(core):
                if smi and smi not in seen:
                    seen.add(smi)
                    ordered.append(smi)
    # Keep the untouched final product as a conservative fallback. This matters
    # for internal/topological tailoring, where an over-eager edit can shorten a
    # PKS-derived polyether backbone more than the deterministic engine would.
    mol = Chem.MolFromSmiles(final_smiles)
    if mol is not None:
        original = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if original not in seen:
            ordered.append(original)
    if len(ordered) <= max_candidates:
        return ordered
    if mol is not None and original in ordered[:max_candidates]:
        return ordered[:max_candidates]
    if mol is not None and original in ordered:
        return ordered[: max_candidates - 1] + [original]
    return ordered[:max_candidates]


# --------------------------------------------------------------------------- #
# decodability-aware ranking (production top-1 selection)
# --------------------------------------------------------------------------- #
_ENGINE = None


def _load_engine():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    import sys
    from pathlib import Path
    det = Path(__file__).resolve().parent.parent / "deterministic_stage"
    if str(det) not in sys.path:
        sys.path.insert(0, str(det))
    import ringbreaker as rb  # type: ignore
    import carbon_backbone as cb  # type: ignore
    _ENGINE = (rb, cb)
    return _ENGINE


def _decode_score(smi: str) -> float:
    """Higher = more decodable. engine-ready (C1 + backbone) dominates."""
    try:
        rb, cb = _load_engine()
        lin = rb.prepare_for_backbone_analysis(smi)
        lsmi = lin["smiles"] if isinstance(lin, dict) else lin
        m = Chem.MolFromSmiles(lsmi) if lsmi else None
        if m is None:
            return 0.0
        name, c1 = cb.NXBackboneAnalyzer.find_c1(m)
        if c1 is None:
            return 0.0
        analyzer = cb.NXBackboneAnalyzer()
        try:
            backbone, _ = analyzer.find_pks_backbone(m, c1)
        except Exception:
            backbone = []
        blen = len(backbone) if backbone else 0
        anchor_bonus = 2.0 if name == "thioester" else 1.0
        ring_penalty = 0.25 * _small_ether_ring_count(m)
        # Polyether candidates should be engine-ready and less internally
        # cyclized; otherwise the deterministic engine still under-reads modules.
        return anchor_bonus + 0.07 * blen - ring_penalty
    except Exception:
        return 0.0


def _small_ether_ring_count(mol: Chem.Mol) -> int:
    rings = mol.GetRingInfo().AtomRings()
    count = 0
    for ring in rings:
        if not (5 <= len(ring) <= 7):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        n_o = sum(1 for a in atoms if a.GetAtomicNum() == 8)
        n_c = sum(1 for a in atoms if a.GetAtomicNum() == 6)
        if n_o >= 1 and n_c >= 3:
            count += 1
    return count


def rank_candidates(cands: List[str]) -> List[str]:
    scored = [( _decode_score(s), -i, s) for i, s in enumerate(cands)]
    scored.sort(reverse=True)
    return [s for _, _, s in scored]


def recover(model, device, final_smiles: str, rank: bool = True, **kw) -> List[str]:
    preds = predict_edits(model, device, final_smiles)
    if preds is None:
        return []
    cands = candidates(final_smiles, preds, **kw)
    if rank and cands:
        cands = rank_candidates(cands)
    return cands


def load_model(checkpoint: Path, device: torch.device) -> eg.EditGNN:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = eg.EditGNN(
        hidden_dim=int(config.get("hidden_dim", 256)),
        num_layers=int(config.get("num_layers", 3)),
        dropout=float(config.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def load_final_products(finals_csv: Path, ref_csv: Path) -> pd.DataFrame:
    finals = pd.read_csv(finals_csv)
    if "bgc_id" not in finals.columns:
        raise ValueError(f"{finals_csv} must contain bgc_id")
    if "final_smiles" in finals.columns:
        smi_col = "final_smiles"
    elif "target_smiles" in finals.columns:
        smi_col = "target_smiles"
    else:
        raise ValueError(f"{finals_csv} must contain final_smiles or target_smiles")
    finals = finals[["bgc_id", smi_col]].rename(columns={smi_col: "final_smiles"})
    finals = finals.dropna(subset=["final_smiles"]).copy()
    finals["bgc_id"] = finals["bgc_id"].astype(str)

    if ref_csv.is_file():
        ref_ids = set(pd.read_csv(ref_csv)["bgc_id"].astype(str))
        finals = finals[finals["bgc_id"].isin(ref_ids)]
    return finals.drop_duplicates("bgc_id")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Apply a trained EditGNN front-end and emit candidate intermediate SMILES."
    )
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--finals-csv", type=Path, default=DEFAULT_FINALS_CSV)
    ap.add_argument("--ref-csv", type=Path, default=DEFAULT_REF_CSV)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-bgcs", type=int, default=None)
    ap.add_argument("--no-rank", action="store_true")
    args = ap.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    finals = load_final_products(args.finals_csv, args.ref_csv)
    if args.max_bgcs is not None:
        finals = finals.head(args.max_bgcs)

    rows = []
    for _, row in finals.iterrows():
        bgc_id = str(row["bgc_id"])
        final_smiles = str(row["final_smiles"]).strip()
        cands = recover(
            model,
            device,
            final_smiles,
            rank=not args.no_rank,
            max_candidates=args.topk,
        )
        if not cands:
            cands = [final_smiles]
        out = {"bgc_id": bgc_id}
        for i in range(args.topk):
            out[f"cand_smiles_{i + 1}"] = cands[i] if i < len(cands) else ""
        rows.append(out)

    out_df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"[apply_edits] wrote {len(out_df)} BGCs to {args.out_csv}")


if __name__ == "__main__":
    main()
