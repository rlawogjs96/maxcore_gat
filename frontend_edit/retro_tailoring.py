"""Reverse-tailoring PKS-subset recovery via synkit DPO graph rewriting.

Motivation
----------
The edit-GNN front end (edit_gnn.py + apply_edits.py) recovers the PKS core by
learned atom-keep / bond-cut masking plus state restoration. That solved the
"masking can't open a ring or restore a C1 anchor" wall, but a residual tail of
BGCs are still mis-recovered: the model deletes the wrong atoms, so the emitted
intermediate has a low MCS to the true PKS core (e.g. Erythromycin, Megalomicin,
Selvamicin, Streptolydigin, Simocyclinone).

Those failures are dominated by *appended, chemically-well-defined* tailoring:
glycosylation and O-methylation. Instead of asking a GNN to guess which atoms
were appended, we UNDO the tailoring with explicit graph-rewriting rules applied
by synkit's SynReactor (the DPO engine behind SynTemp). Each rule is a balanced
reaction template written in the *cleavage* direction (i.e. the reverse of the
forward tailoring step); applying it detaches one tailoring unit and restores the
acceptor's -OH, yielding a chemically valid precursor.

This is a candidate GENERATOR only. It writes a pred CSV (bgc_id + cand_smiles_1..k)
that the fixed eval_through_deterministic.py harness scores against the reference
module architecture, exactly like the edit-GNN predictions -- so the two front
ends are directly comparable and neither touches deterministic_stage.

Scope honesty: reverse-tailoring targets the low-MCS mis-recovery cases. It does
nothing for BGCs whose recovered structure is already high-MCS but whose module
count is under-read by the deterministic backbone traversal (e.g. Nystatin-type
long polyenes) -- that is engine readout, not front-end recovery.

Environment: runs in the `synkit` conda env (needs synkit + rdkit). The pred CSV
it writes is consumed by eval_through_deterministic.py in `retrobiosynthesis`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

from synkit.Synthesis.Reactor.syn_reactor import SynReactor

RDLogger.DisableLog("rdApp.*")

REPO = Path("/data/lukecarlate/MaxCore_GAT")
DEFAULT_FINALS_CSV = (
    REPO
    / "PolyketideClassifier2/figures/maxcore_gat_performance"
    / "smiles_index_v2_eval/base/bgc_positive_control_eval.csv"
)
DEFAULT_REF_CSV = REPO / "deterministic_stage/test_set_reduction_chemistry_first.csv"


# --------------------------------------------------------------------------- #
# Reverse-tailoring rule library (balanced, cleavage-direction templates)
# --------------------------------------------------------------------------- #
# Each template is a balanced reaction SMILES applied with invert=False (the
# template already encodes tailoring removal). A water cofactor is appended to
# the substrate so the released -OH / leaving group is balanced.
#
#   deglyc : glycoside hydrolysis. C4 is the anomeric acetal carbon, bonded to a
#            ring oxygen O5 and the glycosidic oxygen O2 that links to aglycone
#            C1. Cleaving O2-C4 returns aglycone C1-OH and the free sugar
#            hemiacetal C4(-O5)-OH. Maps to JN glycosylation (parent rule0009).
#   odemet : O-demethylation. R-O-CH3 -> R-OH + CH3OH. The methyl donor is
#            constrained to CH3 so backbone methyls are never touched. Maps to
#            JN hetero-/O-methylation (parent rule0011).
REVERSE_RULES: Dict[str, str] = {
    "deglyc": "[C:1][O:2][C:4][O:5].[O:3]([H:7])[H:8]"
              ">>[C:1][O:2][H:8].[C:4]([O:5])[O:3][H:7]",
    "odemet": "[C:1][O:2][CH3:3].[O:4]([H:5])[H:6]"
              ">>[C:1][O:2][H:5].[CH3:3][O:4][H:6]",
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def clean(smiles: Optional[str]) -> Optional[str]:
    """Canonical SMILES with atom-map numbers stripped, or None."""
    if not smiles:
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    try:
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def ncarb(smiles: Optional[str]) -> int:
    m = Chem.MolFromSmiles(smiles) if smiles else None
    return sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 6) if m else -1


# --------------------------------------------------------------------------- #
# one reverse-tailoring step
# --------------------------------------------------------------------------- #
def strip_once(smiles: str) -> Set[str]:
    """Apply every reverse rule once; return the set of aglycone precursors
    (largest-carbon fragment) that actually removed carbons vs the input."""
    base_c = ncarb(smiles)
    outs: Set[str] = set()
    substrate = smiles + ".O"
    for tpl in REVERSE_RULES.values():
        try:
            reactor = SynReactor(
                substrate=substrate,
                template=tpl,
                invert=False,
                explicit_h=True,
                implicit_temp=False,
                strategy="comp",
            )
            smiles_list = reactor.smiles_list
        except Exception:
            continue
        for prod in smiles_list:
            frags = [clean(f) for f in prod.split(".")]
            frags = [f for f in frags if f]
            if not frags:
                continue
            aglycone = max(frags, key=ncarb)
            if 0 <= ncarb(aglycone) < base_c:
                outs.add(aglycone)
    return outs


def recover(smiles: str, min_carbon: int = 10, max_depth: int = 12) -> Tuple[str, List[str]]:
    """Greedy fixpoint de-tailoring.

    At each step, choose the precursor that removed the *smallest* tailoring unit
    (i.e. keeps the most carbons), so we peel one modification at a time and stop
    when nothing more can be stripped or the carbon floor would be crossed.

    Returns (recovered_core, trace) where trace is [final, ..., recovered_core]
    (most-stripped last).
    """
    cur = clean(smiles)
    if cur is None:
        return smiles, [smiles]
    trace = [cur]
    seen = {cur}
    for _ in range(max_depth):
        cands = [c for c in strip_once(cur) if ncarb(c) >= min_carbon and c not in seen]
        if not cands:
            break
        cur = max(cands, key=ncarb)
        seen.add(cur)
        trace.append(cur)
    return cur, trace


def candidates_for(smiles: str, k: int, min_carbon: int, max_depth: int) -> List[str]:
    """Ranked candidate list for one final molecule.

    rank 1 = fully de-tailored core (greedy fixpoint); lower ranks = shallower
    de-tailoring states and finally the original final, so the eval harness can
    also report best-of-k (some cores over-strip a backbone O-methyl by one step).
    """
    _, trace = recover(smiles, min_carbon=min_carbon, max_depth=max_depth)
    ranked: List[str] = []
    for smi in reversed(trace):  # most-stripped first
        if smi not in ranked:
            ranked.append(smi)
    original = clean(smiles)
    if original and original not in ranked:
        ranked.append(original)
    return ranked[:k]


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finals-csv", default=str(DEFAULT_FINALS_CSV),
                    help="CSV with bgc_id + final_smiles (wild products).")
    ap.add_argument("--ref-csv", default=str(DEFAULT_REF_CSV),
                    help="Restrict to the held-out BGCs present in this reference CSV.")
    ap.add_argument("--out-csv", required=True,
                    help="Pred CSV to write (bgc_id + cand_smiles_1..k).")
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--min-carbon", type=int, default=10)
    ap.add_argument("--max-depth", type=int, default=12)
    args = ap.parse_args()

    finals = pd.read_csv(args.finals_csv)
    if "final_smiles" in finals.columns:
        smi_col = "final_smiles"
    elif "target_smiles" in finals.columns:
        smi_col = "target_smiles"
    else:
        raise ValueError(
            f"{args.finals_csv} must contain final_smiles or target_smiles"
        )
    finals = finals[["bgc_id", smi_col]].rename(columns={smi_col: "final_smiles"})
    finals = finals.dropna(subset=["final_smiles"])
    finals["bgc_id"] = finals["bgc_id"].astype(str)

    ref_ids = set(pd.read_csv(args.ref_csv)["bgc_id"].astype(str))
    finals = finals[finals["bgc_id"].isin(ref_ids)].drop_duplicates("bgc_id")

    rows = []
    n_stripped = 0
    for _, r in finals.iterrows():
        bgc = r["bgc_id"]
        final_smiles = str(r["final_smiles"]).strip()
        cands = candidates_for(final_smiles, args.topk, args.min_carbon, args.max_depth)
        if not cands:
            cands = [final_smiles]
        top1_c = ncarb(cands[0])
        final_c = ncarb(final_smiles)
        if top1_c >= 0 and top1_c < final_c:
            n_stripped += 1
        row = {"bgc_id": bgc}
        for i in range(args.topk):
            row[f"cand_smiles_{i + 1}"] = cands[i] if i < len(cands) else ""
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"[retro_tailoring] wrote {len(out_df)} bgcs to {out_path}")
    print(f"[retro_tailoring] de-tailored (top-1 carbons < final) in {n_stripped}/{len(out_df)} bgcs")


if __name__ == "__main__":
    main()
