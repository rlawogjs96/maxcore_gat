"""Score front-end-recovered PKS intermediate SMILES against the fixed
deterministic engine and the known-good reference module architecture.

This harness answers: does a recovered intermediate reproduce the correct PKS
module decomposition when decoded by the SAME GAT-free chemistry path that
produced the reference CSV?

It deliberately decodes candidates WITHOUT the old GAT mask. It reuses:
  - ringbreaker.prepare_for_backbone_analysis  (macrolactone linearization)
  - carbon_backbone.find_c1 / backbone traversal (C1 anchor + backbone)
  - predict_extenders._choose_best_backbone_hypothesis (starter + extender AT)
  - predict_reduction_chemistry_first._infer_module_reduction (beta-state KR/DH/ER)

so the decoded architecture is directly comparable to
deterministic_stage/test_set_reduction_chemistry_first.csv.

CLI:
  python eval_through_deterministic.py --pred-csv PATH --out-csv PATH \
      [--topk-cols cand_smiles_1,cand_smiles_2,...]

--pred-csv must have a `bgc_id` column and either a single `cand_smiles`
column OR ranked candidate columns (cand_smiles_1..k). Both are supported.
"""

import argparse
import re
import sys
from pathlib import Path
from statistics import median

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdFMCS

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

REPO_ROOT = Path("/data/lukecarlate/MaxCore_GAT")
DET_DIR = REPO_ROOT / "deterministic_stage"
RETROTIDE_BCS_DATA = REPO_ROOT / "RetroTideV2" / "bcs" / "data"

REF_REDUCTION_CSV = DET_DIR / "test_set_reduction_chemistry_first.csv"
TEST_SET_CSV = DET_DIR / "test_set.csv"

STARTER_WHITELIST = "mal,mmal,prop,acetyl,isobut,2metbut,pyr,cyclopentene,trans,chc"

# Import the fixed deterministic engine modules (GAT-free chemistry path).
if str(DET_DIR) not in sys.path:
    sys.path.insert(0, str(DET_DIR))
import carbon_backbone as cb  # type: ignore
import ringbreaker as rb  # type: ignore
import predict_extenders as pe  # type: ignore
import predict_reduction_chemistry_first as pr  # type: ignore


# --------------------------------------------------------------------------
# Tailoring regime tagging (topological polyethers vs additive)
# --------------------------------------------------------------------------
TOPOLOGICAL_BGC_IDS = {
    "BGC0000100",  # Monensin
    "BGC0001670",  # Monensin
    "BGC0000114",  # Nigericin
    "BGC0000144",  # Salinomycin
    "BGC0000086",  # Lasalocid
    "BGC0000105",  # Nanchangmycin
}
TOPOLOGICAL_NAME_TOKENS = (
    "monensin",
    "nigericin",
    "salinomycin",
    "lasalocid",
    "nanchangmycin",
    "tetronasin",
    "tetronomycin",
    "nemadectin",
    "selvamicin",
    "griseochelin",
    "zincophorin",
)
HARD_POLYETHER_BGC_IDS = {
    "BGC0000086",  # Lasalocid
    "BGC0000100",  # Monensin
    "BGC0000105",  # Nanchangmycin
    "BGC0000114",  # Nigericin
    "BGC0001670",  # Monensin
}
HARD_POLYETHER_NAME_TOKENS = (
    "lasalocid",
    "monensin",
    "nanchangmycin",
    "nigericin",
)


def regime_for(bgc_id, cluster_name):
    if str(bgc_id).strip() in TOPOLOGICAL_BGC_IDS:
        return "topological"
    name = str(cluster_name or "").strip().lower()
    if any(tok in name for tok in TOPOLOGICAL_NAME_TOKENS):
        return "topological"
    return "additive"


def topological_subgroup_for(bgc_id, cluster_name):
    regime = regime_for(bgc_id, cluster_name)
    if regime != "topological":
        return "additive"
    bgc = str(bgc_id).strip()
    name = str(cluster_name or "").strip().lower()
    if bgc in HARD_POLYETHER_BGC_IDS or any(tok in name for tok in HARD_POLYETHER_NAME_TOKENS):
        return "hard_polyether"
    return "other_topological"


# --------------------------------------------------------------------------
# Reference architecture loader (comparable to decoded readout)
# --------------------------------------------------------------------------
_MODULE_NUM_RE = re.compile(r"module\s+(\d+)\s*$")


def _norm(x):
    """Match pr._normalize_label: lower-case strip, empty for NaN."""
    if x is None:
        return ""
    if isinstance(x, float) and pd.isna(x):
        return ""
    return str(x).strip().lower()


def load_reference(ref_csv=REF_REDUCTION_CSV):
    """Parse test_set_reduction_chemistry_first.csv into per-bgc architecture.

    Returns {bgc_id: {cluster_name, starter, at_seq[list], dh_seq[list],
    er_seq[list], n_modules}} where module 0 is the starter and modules>=1 are
    extenders (module-ordered).
    """
    df = pd.read_csv(ref_csv)
    out = {}
    for bgc_id, grp in df.groupby("bgc_id"):
        cluster_name = str(grp["cluster_name"].iloc[0])
        starter = ""
        modules = {}
        for _, r in grp.iterrows():
            m = _MODULE_NUM_RE.search(str(r.get("module", "")))
            if not m:
                continue
            module_num = int(m.group(1))
            if module_num == 0:
                starter = _norm(r.get("at_annotation"))
                continue
            modules[module_num] = {
                "at": _norm(r.get("at_annotation")),
                "dh": _norm(r.get("dh_annotation")),
                "er": _norm(r.get("er_annotation")),
            }
        ordered = [modules[k] for k in sorted(modules)]
        out[str(bgc_id)] = {
            "cluster_name": cluster_name,
            "starter": starter,
            "at_seq": [m["at"] for m in ordered],
            "dh_seq": [m["dh"] for m in ordered],
            "er_seq": [m["er"] for m in ordered],
            "n_modules": len(ordered),
        }
    return out


def load_target_smiles(test_csv=TEST_SET_CSV):
    df = pd.read_csv(test_csv)
    out = {}
    for _, r in df.iterrows():
        bgc = str(r.get("bgc_id", "")).strip()
        smi = str(r.get("target_smiles", "")).strip()
        if bgc and smi and smi != "nan":
            out[bgc] = smi
    return out


# --------------------------------------------------------------------------
# GAT-free decode of a candidate intermediate SMILES
# --------------------------------------------------------------------------
def build_starter_context():
    starter_carbons = pe._load_starter_carbon_counts(
        RETROTIDE_BCS_DATA / "starters.smi", carbon_mode="backbone_path"
    )
    starter_carbons = pe._filter_starter_carbons(starter_carbons, STARTER_WHITELIST)
    starter_preference = pe._starter_preference_from_whitelist(
        STARTER_WHITELIST, starter_carbons
    )
    return starter_carbons, starter_preference


def decode_intermediate(smiles, starter_carbons, starter_preference):
    """Decode a candidate intermediate exactly as the reference pipeline does:
    linearize -> C1/backbone -> joint starter/extender AT -> beta-state KR/DH/ER.

    Returns a dict with engine_ready + decoded architecture fields.
    """
    result = {
        "engine_ready": False,
        "status": "",
        "dec_starter": "",
        "dec_modules": 0,
        "dec_at_list": [],
        "dec_dh_list": [],
        "dec_er_list": [],
    }

    raw = "" if smiles is None else str(smiles).strip()
    if not raw or raw == "nan":
        result["status"] = "missing_smiles"
        return result

    # Step 0: macrolactone linearization (same as ringbreaker stage).
    prep = rb.prepare_for_backbone_analysis(raw)
    lin_mol = prep.get("mol")
    lin_smiles = prep.get("smiles")
    if lin_mol is None or not lin_smiles:
        result["status"] = "invalid_smiles"
        return result

    # engine_ready gate part 1: C1 anchor from carbon_backbone.find_c1.
    _, c1_idx = cb.find_c1(lin_mol)
    if c1_idx is None:
        result["status"] = "missing_c1"
        return result

    # Backbone used for reduction readout (single best path), as
    # predict_reduction_chemistry_first uses pe._core_backbone_from_smiles.
    mol, backbone, status = pe._core_backbone_from_smiles(lin_smiles)
    if status != "ok" or mol is None or not backbone:
        result["status"] = status if status else "no_backbone"
        return result

    # engine_ready gate part 2: backbone length >= 3.
    if len(backbone) < 3:
        result["status"] = "short_backbone"
        return result

    result["engine_ready"] = True
    result["status"] = "ok"

    # Starter + extender AT via the joint top-k backbone selection used by
    # predict_extenders (which produced the reference AT annotations).
    mol2, backbones, st2 = pe._core_backbone_candidates_from_smiles(lin_smiles)
    module_at = {}
    if st2 == "ok" and backbones:
        chosen, _ = pe._choose_best_backbone_hypothesis(
            mol2, backbones, starter_carbons, starter_preference
        )
        if chosen is not None:
            best = chosen["best_hypothesis"]
            module_at[0] = _norm(best.get("starter_unit", ""))
            for i, ext in enumerate(best.get("extenders", []), start=1):
                module_at[i] = _norm(ext)

    # Fallback (single-backbone hypotheses) if joint selection yielded nothing,
    # mirroring the fallback in predict_reduction_chemistry_first.
    if not any(k >= 1 for k in module_at):
        fb = pr._infer_module_at_fallback(
            mol, backbone, starter_carbons, starter_preference
        )
        module_at = {k: _norm(v) for k, v in fb.items()}

    ext_by_module = {k: v for k, v in module_at.items() if int(k) >= 1}
    if not ext_by_module:
        result["dec_starter"] = module_at.get(0, "")
        return result

    result["dec_starter"] = module_at.get(0, "")
    extension_modules = max(ext_by_module.keys())

    # KR/DH/ER per module, positions computed on the reduction backbone exactly
    # as predict_reduction_chemistry_first (alpha_pos = 2*(E-m+1)).
    at_list, dh_list, er_list = [], [], []
    for module_num in range(1, extension_modules + 1):
        alpha_pos = 2 * (extension_modules - module_num + 1)
        beta_pos = alpha_pos + 1
        at_ann = _norm(module_at.get(module_num, ""))
        at_list.append(at_ann)
        if beta_pos > len(backbone):
            dh_list.append("")
            er_list.append("")
            continue
        alpha_idx = backbone[alpha_pos - 1]
        beta_idx = backbone[beta_pos - 1]
        mp = pr._infer_module_reduction(
            mol,
            alpha_idx,
            beta_idx,
            at_ann,
            backbone=backbone,
            alpha_pos=alpha_pos,
            beta_pos=beta_pos,
        )
        dh_list.append(_norm(mp.get("dh_activity_pred", "")))
        er_list.append(_norm(mp.get("er_activity_pred", "")))

    result["dec_modules"] = extension_modules
    result["dec_at_list"] = at_list
    result["dec_dh_list"] = dh_list
    result["dec_er_list"] = er_list
    return result


# --------------------------------------------------------------------------
# Structural comparison to the true test_set target intermediate
# --------------------------------------------------------------------------
def _canon(smiles):
    if not smiles:
        return None
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return None
    return Chem.MolToSmiles(m, isomericSmiles=True)


def structural_match(cand_smiles, target_smiles):
    canon_equal = False
    mcs_tanimoto = None
    cand_c = _canon(cand_smiles)
    tgt_c = _canon(target_smiles)
    if cand_c is not None and tgt_c is not None:
        canon_equal = cand_c == tgt_c
        m1 = Chem.MolFromSmiles(cand_c)
        m2 = Chem.MolFromSmiles(tgt_c)
        if m1 is not None and m2 is not None:
            n1, n2 = m1.GetNumAtoms(), m2.GetNumAtoms()
            if n1 and n2:
                try:
                    res = rdFMCS.FindMCS(
                        [m1, m2],
                        bondCompare=rdFMCS.BondCompare.CompareAny,
                        timeout=10,
                    )
                    n = res.numAtoms
                    denom = n1 + n2 - n
                    mcs_tanimoto = (n / denom) if denom > 0 else 0.0
                except Exception:
                    mcs_tanimoto = None
    return canon_equal, mcs_tanimoto


# --------------------------------------------------------------------------
# Per-candidate scoring against reference
# --------------------------------------------------------------------------
def _seq_agreement(dec_list, ref_list):
    """Per-position agreement fraction when lengths match, else None."""
    if len(dec_list) != len(ref_list) or len(ref_list) == 0:
        return None
    matches = sum(1 for a, b in zip(dec_list, ref_list) if a == b)
    return matches / len(ref_list)


def score_candidate(bgc_id, rank, cand_smiles, ref, target_smiles,
                    starter_carbons, starter_preference):
    dec = decode_intermediate(cand_smiles, starter_carbons, starter_preference)
    canon_equal, mcs = structural_match(cand_smiles, target_smiles)

    ref_modules = ref["n_modules"] if ref else None
    ref_starter = ref["starter"] if ref else None
    ref_at = ref["at_seq"] if ref else []
    ref_dh = ref["dh_seq"] if ref else []
    ref_er = ref["er_seq"] if ref else []

    dec_at = dec["dec_at_list"]
    dec_dh = dec["dec_dh_list"]
    dec_er = dec["dec_er_list"]

    module_count_match = (ref is not None) and (dec["dec_modules"] == ref_modules)
    starter_match = (ref is not None) and (dec["dec_starter"] == ref_starter)
    at_seq_exact = (ref is not None) and (dec_at == ref_at) and len(dec_at) > 0

    if module_count_match:
        at_agree = _seq_agreement(dec_at, ref_at)
        dh_agree = _seq_agreement(dec_dh, ref_dh)
        er_agree = _seq_agreement(dec_er, ref_er)
    else:
        at_agree = dh_agree = er_agree = None

    return {
        "bgc_id": bgc_id,
        "cluster_name": ref["cluster_name"] if ref else "",
        "regime": regime_for(bgc_id, ref["cluster_name"] if ref else ""),
        "topological_subgroup": topological_subgroup_for(bgc_id, ref["cluster_name"] if ref else ""),
        "rank": rank,
        "cand_smiles": "" if cand_smiles is None else str(cand_smiles),
        "engine_ready": dec["engine_ready"],
        "engine_status": dec["status"],
        "dec_starter": dec["dec_starter"],
        "dec_modules": dec["dec_modules"],
        "dec_at_seq": "|".join(dec_at),
        "dec_dh_seq": "|".join(dec_dh),
        "dec_er_seq": "|".join(dec_er),
        "ref_starter": ref_starter if ref else "",
        "ref_modules": ref_modules if ref else "",
        "ref_at_seq": "|".join(ref_at),
        "ref_dh_seq": "|".join(ref_dh),
        "ref_er_seq": "|".join(ref_er),
        "module_count_match": module_count_match,
        "starter_match": starter_match,
        "at_seq_exact": at_seq_exact,
        "at_agree_frac": at_agree,
        "dh_agree_frac": dh_agree,
        "er_agree_frac": er_agree,
        "canonical_equal": canon_equal,
        "mcs_tanimoto": mcs,
    }


# --------------------------------------------------------------------------
# Candidate-column detection
# --------------------------------------------------------------------------
def detect_candidate_columns(df, topk_cols=None):
    if topk_cols:
        cols = [c.strip() for c in topk_cols.split(",") if c.strip()]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"--topk-cols not found in pred-csv: {missing}")
        return cols
    if "cand_smiles" in df.columns:
        return ["cand_smiles"]
    ranked = []
    for c in df.columns:
        m = re.fullmatch(r"cand_smiles_(\d+)", str(c))
        if m:
            ranked.append((int(m.group(1)), c))
    if ranked:
        ranked.sort()
        return [c for _, c in ranked]
    raise ValueError(
        "pred-csv must contain a 'cand_smiles' column or 'cand_smiles_1..k' columns"
    )


# --------------------------------------------------------------------------
# Summary reporting
# --------------------------------------------------------------------------
def _rate(bools):
    vals = [bool(b) for b in bools]
    return (sum(vals) / len(vals)) if vals else float("nan")


def _median(vals):
    v = [x for x in vals if x is not None]
    return median(v) if v else float("nan")


def summarize(per_bgc_top1, per_bgc_bestk, label):
    lines = []
    lines.append(f"===== SUMMARY: {label} =====")
    n = len(per_bgc_top1)
    lines.append(f"n bgcs: {n}")

    def block(title, rows_top1, rows_bestk):
        lines.append(f"-- {title} --")
        lines.append(
            "  engine_ready       top1={:.3f}  bestK={:.3f}".format(
                _rate([r["engine_ready"] for r in rows_top1]),
                _rate([r["engine_ready_bestk"] for r in rows_bestk]),
            )
        )
        lines.append(
            "  module_count_match top1={:.3f}  bestK={:.3f}".format(
                _rate([r["module_count_match"] for r in rows_top1]),
                _rate([r["module_count_match_bestk"] for r in rows_bestk]),
            )
        )
        lines.append(
            "  starter_match      top1={:.3f}  bestK={:.3f}".format(
                _rate([r["starter_match"] for r in rows_top1]),
                _rate([r["starter_match_bestk"] for r in rows_bestk]),
            )
        )
        lines.append(
            "  at_seq_exact       top1={:.3f}  bestK={:.3f}".format(
                _rate([r["at_seq_exact"] for r in rows_top1]),
                _rate([r["at_seq_exact_bestk"] for r in rows_bestk]),
            )
        )
        lines.append(
            "  median AT_agree    top1={:.3f}  bestK={:.3f}".format(
                _median([r["at_agree_frac"] for r in rows_top1]),
                _median([r["at_agree_frac_bestk"] for r in rows_bestk]),
            )
        )
        lines.append(
            "  median MCS         top1={:.3f}  bestK={:.3f}".format(
                _median([r["mcs_tanimoto"] for r in rows_top1]),
                _median([r["mcs_tanimoto_bestk"] for r in rows_bestk]),
            )
        )

    block("ALL", per_bgc_top1, per_bgc_bestk)
    for regime in ("topological", "additive"):
        sub1 = [r for r in per_bgc_top1 if r["regime"] == regime]
        subk = [r for r in per_bgc_bestk if r["regime"] == regime]
        if sub1:
            block(f"regime={regime} (n={len(sub1)})", sub1, subk)
    for subgroup in ("hard_polyether", "other_topological"):
        sub1 = [r for r in per_bgc_top1 if r.get("topological_subgroup") == subgroup]
        subk = [r for r in per_bgc_bestk if r.get("topological_subgroup") == subgroup]
        if sub1:
            block(f"topological_subgroup={subgroup} (n={len(sub1)})", sub1, subk)
    return "\n".join(lines)


def reduce_per_bgc(cand_rows_by_bgc):
    """Reduce per-(bgc, candidate) rows to TOP-1 and BEST-OF-K records."""
    top1_records = []
    bestk_records = []
    for bgc_id, rows in cand_rows_by_bgc.items():
        rows = sorted(rows, key=lambda r: r["rank"])
        top1 = rows[0]
        top1_records.append(
            {
                "bgc_id": bgc_id,
                "regime": top1["regime"],
                "topological_subgroup": top1["topological_subgroup"],
                "engine_ready": top1["engine_ready"],
                "module_count_match": top1["module_count_match"],
                "starter_match": top1["starter_match"],
                "at_seq_exact": top1["at_seq_exact"],
                "at_agree_frac": top1["at_agree_frac"],
                "mcs_tanimoto": top1["mcs_tanimoto"],
            }
        )

        def maxbool(key):
            return any(bool(r[key]) for r in rows)

        def maxnum(key):
            vals = [r[key] for r in rows if r[key] is not None]
            return max(vals) if vals else None

        bestk_records.append(
            {
                "bgc_id": bgc_id,
                "regime": top1["regime"],
                "topological_subgroup": top1["topological_subgroup"],
                "engine_ready_bestk": maxbool("engine_ready"),
                "module_count_match_bestk": maxbool("module_count_match"),
                "starter_match_bestk": maxbool("starter_match"),
                "at_seq_exact_bestk": maxbool("at_seq_exact"),
                "at_agree_frac_bestk": maxnum("at_agree_frac"),
                "mcs_tanimoto_bestk": maxnum("mcs_tanimoto"),
            }
        )
    return top1_records, bestk_records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-csv", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--topk-cols", default="")
    ap.add_argument("--ref-csv", default=str(REF_REDUCTION_CSV))
    ap.add_argument("--test-set-csv", default=str(TEST_SET_CSV))
    ap.add_argument("--label", default="predictions")
    args = ap.parse_args()

    ref_map = load_reference(Path(args.ref_csv))
    target_map = load_target_smiles(Path(args.test_set_csv))
    starter_carbons, starter_preference = build_starter_context()

    pred_df = pd.read_csv(args.pred_csv)
    if "bgc_id" not in pred_df.columns:
        raise ValueError("pred-csv must contain a 'bgc_id' column")
    cand_cols = detect_candidate_columns(pred_df, args.topk_cols or None)

    all_rows = []
    cand_rows_by_bgc = {}
    for _, prow in pred_df.iterrows():
        bgc_id = str(prow["bgc_id"]).strip()
        ref = ref_map.get(bgc_id)
        target_smiles = target_map.get(bgc_id, "")
        for rank, col in enumerate(cand_cols, start=1):
            cand_smiles = prow.get(col)
            if isinstance(cand_smiles, float) and pd.isna(cand_smiles):
                cand_smiles = ""
            row = score_candidate(
                bgc_id, rank, cand_smiles, ref, target_smiles,
                starter_carbons, starter_preference,
            )
            all_rows.append(row)
            cand_rows_by_bgc.setdefault(bgc_id, []).append(row)

    out_df = pd.DataFrame(all_rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"[eval] wrote {len(out_df)} per-(bgc,rank) rows to {out_path}")

    top1, bestk = reduce_per_bgc(cand_rows_by_bgc)
    print()
    print(summarize(top1, bestk, args.label))


if __name__ == "__main__":
    main()
