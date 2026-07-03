#!/usr/bin/env python
"""Build supervised (final -> intermediate) EDIT training pairs for reverse tailoring.

The reverse-tailoring EDIT model receives a FINAL product graph and must recover the
PKS INTERMEDIATE by (a) removing appended tailoring atoms and (b) cutting post-PKS
ring-closure bonds. Every pair here is generated with an exact atom correspondence, so
supervision needs no atom-mapping heuristic at train time.

Two regimes:
  * additive    -- real corpus JN-whitelist augmentations (final has extra tailoring atoms
                   grafted onto a PKS core; recover core by removing those atoms).
  * topological -- synthetic forward ring-closures on acyclic PKS cores (final has a
                   post-PKS ring; recover the linear core by cutting the formed bond(s)).

Topological pairs are chemically-approximate STRUCTURAL augmentations (in the same spirit
as JN rules: they encode ring topology/valence compatibility, not validated enzymology).
They exist to teach the ring-OPEN edit pattern, not to assert a real cyclase reaction.

Atom-index contract: all indices (keep_labels order, cut_bonds endpoints) are the
heavy-atom order of Chem.MolFromSmiles(final_smiles) -- exactly the mol that
PolyketideClassifier2/scripts/gnn_graph_utils.smiles_to_graph(final_smiles) consumes.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.DataStructs import TanimotoSimilarity

RDLogger.DisableLog("rdApp.*")

REPO = Path("/data/lukecarlate/MaxCore_GAT")
CATALOG = REPO / "PolyketideClassifier2/data/library_a/augmentations/jn/library_a_jn_whitelist_bulk_v1/catalog.parquet"
TEST_SET = REPO / "deterministic_stage/test_set.csv"
EVAL_CSV = REPO / "PolyketideClassifier2/figures/maxcore_gat_performance/smiles_index_v2_eval/base/bgc_positive_control_eval.csv"

sys.path.insert(0, str(REPO / "PolyketideClassifier2/scripts"))
from atom_label_io import pks_precursor_atoms  # noqa: E402

MIN_CORE_MAP_FRAC = 0.60
MIN_TOPO_HEAVY = 12
TANIMOTO_LEAK = 0.95


# --------------------------------------------------------------------------------------
# leakage safety
# --------------------------------------------------------------------------------------
def canon(smiles: str) -> str | None:
    if not isinstance(smiles, str) or not smiles:
        return None
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return Chem.MolToSmiles(m)


def morgan_fp(mol: Chem.Mol):
    return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def load_leakage_guard():
    """Return (canonical_test_set, raw_test_set, list_of_test_final_fps)."""
    canon_set: set[str] = set()
    raw_set: set[str] = set()
    fps = []

    tset = pd.read_csv(TEST_SET)
    for s in tset["target_smiles"].dropna():
        raw_set.add(s.strip())
        c = canon(s)
        if c:
            canon_set.add(c)

    ev = pd.read_csv(EVAL_CSV)
    for s in ev["final_smiles"].dropna():
        raw_set.add(s.strip())
        c = canon(s)
        if c:
            canon_set.add(c)
            m = Chem.MolFromSmiles(s)
            if m is not None:
                fps.append(morgan_fp(m))
    return canon_set, raw_set, fps


def leaks(final_smiles, target_smiles, final_mol, guard) -> bool:
    canon_set, raw_set, fps = guard
    cf, ct = canon(final_smiles), canon(target_smiles)
    if cf and cf in canon_set:
        return True
    if ct and ct in canon_set:
        return True
    if final_smiles.strip() in raw_set or target_smiles.strip() in raw_set:
        return True
    fp = morgan_fp(final_mol)
    for tfp in fps:
        if TanimotoSimilarity(fp, tfp) > TANIMOTO_LEAK:
            return True
    return False


# --------------------------------------------------------------------------------------
# additive pairs
# --------------------------------------------------------------------------------------
def build_additive(n_target, guard, rng, stats):
    df = pd.read_parquet(CATALOG)
    df = df[df["tailoring_class"].notna()].copy()
    df["tailoring_class"] = df["tailoring_class"].astype(str)

    # Stratify: cap any single class at 15% of the target so none dominates.
    cap = max(1, int(math.ceil(n_target * 0.15)))
    parts = []
    for cls, grp in df.groupby("tailoring_class"):
        parts.append(grp.sample(n=min(len(grp), cap), random_state=rng.randint(0, 2**31 - 1)))
    cand = pd.concat(parts, ignore_index=True)
    cand = cand.sample(frac=1.0, random_state=rng.randint(0, 2**31 - 1)).reset_index(drop=True)

    rows = []
    n_seen = n_mcs_fail = n_parse_fail = n_leak = 0
    for _, r in cand.iterrows():
        if len(rows) >= n_target:
            break
        n_seen += 1
        final_smiles = r["aug_smiles"]
        target_smiles = r["pks_smiles"]
        fin = Chem.MolFromSmiles(final_smiles)
        core = Chem.MolFromSmiles(target_smiles)
        if fin is None or core is None:
            n_parse_fail += 1
            continue
        keep_set = pks_precursor_atoms(core, fin)
        if len(keep_set) < MIN_CORE_MAP_FRAC * core.GetNumAtoms():
            n_mcs_fail += 1
            continue
        if leaks(final_smiles, target_smiles, fin, guard):
            n_leak += 1
            continue
        n = fin.GetNumAtoms()
        keep = [1 if i in keep_set else 0 for i in range(n)]
        cut = []
        for b in fin.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if keep[i] != keep[j]:
                cut.append([int(i), int(j)])
        assert len(keep) == n
        rows.append(
            dict(
                source="jn_additive",
                regime="additive",
                final_smiles=final_smiles,
                target_smiles=target_smiles,
                n_atoms=int(n),
                keep_labels=keep,
                cut_bonds=cut,
                tailoring_class=str(r["tailoring_class"]),
            )
        )
    stats["additive"] = dict(
        candidates_scanned=n_seen,
        kept=len(rows),
        parse_fail=n_parse_fail,
        mcs_below_60pct=n_mcs_fail,
        leak_dropped=n_leak,
    )
    return rows


# --------------------------------------------------------------------------------------
# topological (synthetic ring-closure) pairs
# --------------------------------------------------------------------------------------
def _spare_h(atom) -> bool:
    return atom.GetTotalNumHs() >= 1


def _output_order_map(mol) -> list[int]:
    """After MolToSmiles(mol), map original atom idx -> reparsed-final atom idx.

    RDKit writes atoms in `_smilesAtomOutputOrder`; the reparsed mol's atom k is the
    original atom output_order[k]. So orig_to_final[output_order[k]] = k.
    """
    raw = mol.GetProp("_smilesAtomOutputOrder")
    order = [int(x) for x in raw.strip().lstrip("[").rstrip("]").replace(",", " ").split()]
    orig_to_final = [0] * len(order)
    for k, orig in enumerate(order):
        orig_to_final[orig] = k
    return orig_to_final


def _form_ring(core_mol, bond_pairs):
    """Add single bonds (bond_pairs in core index order); sanitize.

    Returns (final_mol, final_smiles, orig_to_final_idx_map) or None on failure.
    """
    rw = Chem.RWMol(core_mol)
    for a, b in bond_pairs:
        if rw.GetBondBetweenAtoms(a, b) is not None:
            return None
        rw.AddBond(a, b, Chem.BondType.SINGLE)
    m = rw.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    if rdMolDescriptors.CalcNumRings(m) != rdMolDescriptors.CalcNumRings(core_mol) + len(bond_pairs):
        return None
    final_smiles = Chem.MolToSmiles(m)
    idx_map = _output_order_map(m)
    return m, final_smiles, idx_map


def _roundtrip_ok(final_mol, bond_pairs_core_idx, core_mol):
    """Cut the formed bonds (core-index endpoints) -> largest frag == core canonical."""
    rw = Chem.RWMol(final_mol)
    for a, b in bond_pairs_core_idx:
        if rw.GetBondBetweenAtoms(a, b) is None:
            return False
        rw.RemoveBond(a, b)
    back = rw.GetMol()
    try:
        Chem.SanitizeMol(back)
    except Exception:
        return False
    frags = Chem.GetMolFrags(back, asMols=True, sanitizeFrags=True)
    if not frags:
        return False
    big = max(frags, key=lambda x: x.GetNumAtoms())
    return Chem.MolToSmiles(big) == Chem.MolToSmiles(core_mol)


def _ring_size_for_bond(mol, i, j, max_size=14):
    bond = mol.GetBondBetweenAtoms(int(i), int(j))
    if bond is None:
        return None
    for size in range(3, max_size + 1):
        if bond.IsInRingSize(size):
            return size
    return None


def _plausible_ether_pairs(core, distances):
    dm = Chem.GetDistanceMatrix(core)
    oh = [a.GetIdx() for a in core.GetAtoms() if a.GetSymbol() == "O" and _spare_h(a)]
    cH = [a.GetIdx() for a in core.GetAtoms() if a.GetSymbol() == "C" and _spare_h(a)]
    pairs = []
    for o in oh:
        for c in cH:
            dist = int(dm[o][c])
            if dist in distances:
                pairs.append((o, c, dist))
    return pairs


def _clustered_pairs(pairs, rng, n_want, allow_shared=False):
    """Choose nearby O-C closure candidates so multi-ring examples are coordinated."""
    if not pairs:
        return []
    seed = rng.choice(pairs)
    center = (seed[0] + seed[1]) / 2.0
    windowed = sorted(
        pairs,
        key=lambda p: (abs(((p[0] + p[1]) / 2.0) - center), rng.random()),
    )
    chosen = []
    used = set()
    for o, c, dist in windowed:
        if len(chosen) >= n_want:
            break
        if not allow_shared and (o in used or c in used):
            continue
        if (o, c) in [(a, b) for a, b, _ in chosen]:
            continue
        chosen.append((o, c, dist))
        used.add(o)
        used.add(c)
    return chosen


def _negative_cut_bonds(final_mol, chosen_final_pairs, max_neg=16):
    """Existing ring O-C bonds that look cuttable but were not generated cuts."""
    chosen = {tuple(sorted((int(i), int(j)))) for i, j in chosen_final_pairs}
    neg = []
    for bond in final_mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        key = tuple(sorted((i, j)))
        if key in chosen or not bond.IsInRing():
            continue
        ai = final_mol.GetAtomWithIdx(i)
        aj = final_mol.GetAtomWithIdx(j)
        nums = {ai.GetAtomicNum(), aj.GetAtomicNum()}
        if nums == {6, 8} and bond.GetBondType() == Chem.BondType.SINGLE:
            neg.append([int(i), int(j)])
            if len(neg) >= max_neg:
                break
    return neg


def _topological_row(source, tailoring_class, fsmiles, target_smiles, final_mol, idx_map, chosen, distances):
    n = final_mol.GetNumAtoms()
    cut = [[int(idx_map[a]), int(idx_map[b])] for a, b in chosen]
    ring_sizes = [
        _ring_size_for_bond(final_mol, int(idx_map[a]), int(idx_map[b]))
        for a, b in chosen
    ]
    return dict(
        source=source,
        regime="topological",
        final_smiles=fsmiles,
        target_smiles=target_smiles,
        n_atoms=int(n),
        keep_labels=[1] * n,
        cut_bonds=cut,
        tailoring_class=tailoring_class,
        n_cuts=len(cut),
        ring_sizes=[int(x) if x is not None else None for x in ring_sizes],
        cut_distances=[int(d) for d in distances],
        negative_cut_bonds=_negative_cut_bonds(final_mol, cut),
    )


def _try_topological_example(core, chosen_with_dist, target_smiles, guard, source, tailoring_class, stats):
    chosen = [(o, c) for o, c, _ in chosen_with_dist]
    distances = [dist for _, _, dist in chosen_with_dist]
    if not chosen:
        return None
    res = _form_ring(core, chosen)
    if res is None:
        stats["discarded_sites"] += len(chosen)
        return None
    fmol, fsmiles, idx_map = res
    if not _roundtrip_ok(fmol, chosen, core):
        stats["discarded_sites"] += len(chosen)
        return None
    stats["geometrically_valid_sites"] += len(chosen)
    if leaks(fsmiles, target_smiles, fmol, guard):
        stats["leak_dropped"] += 1
        return None
    fin = Chem.MolFromSmiles(fsmiles)
    if fin is None:
        return None
    return _topological_row(
        source=source,
        tailoring_class=tailoring_class,
        fsmiles=fsmiles,
        target_smiles=target_smiles,
        final_mol=fin,
        idx_map=idx_map,
        chosen=chosen,
        distances=distances,
    )


def build_topological(n_target, guard, rng, stats):
    df = pd.read_parquet(CATALOG, columns=["pks_smiles"])
    cores = df["pks_smiles"].drop_duplicates().tolist()
    rng.shuffle(cores)

    rows = []
    sites_valid = sites_discarded = 0
    n_leak = 0
    n_macro = n_poly = 0

    for smi in cores:
        if len(rows) >= n_target:
            break
        core = Chem.MolFromSmiles(smi)
        if core is None:
            continue
        if rdMolDescriptors.CalcNumRings(core) != 0 or core.GetNumAtoms() < MIN_TOPO_HEAVY:
            continue
        dm = Chem.GetDistanceMatrix(core)
        oh = [a.GetIdx() for a in core.GetAtoms() if a.GetSymbol() == "O" and _spare_h(a)]
        cH = [a.GetIdx() for a in core.GetAtoms() if a.GetSymbol() == "C" and _spare_h(a)]
        if not oh or not cH:
            continue
        target_smiles = smi
        core_canon = Chem.MolToSmiles(core)

        # ---- macrolactone-like: one large ring (bond distance >= 7 -> >=8-membered) ----
        macro_pairs = []
        for o in oh:
            for c in cH:
                if dm[o][c] >= 7:
                    macro_pairs.append((o, c, dm[o][c]))
        rng.shuffle(macro_pairs)
        made_macro = False
        for o, c, _ in macro_pairs:
            res = _form_ring(core, [(o, c)])
            if res is None:
                sites_discarded += 1
                continue
            fmol, fsmiles, idx_map = res
            if not _roundtrip_ok(fmol, [(o, c)], core):
                sites_discarded += 1
                continue
            sites_valid += 1
            if leaks(fsmiles, target_smiles, fmol, guard):
                n_leak += 1
                break
            fin = Chem.MolFromSmiles(fsmiles)
            rows.append(
                _topological_row(
                    "synth_macrolactone",
                    "macrolactone",
                    fsmiles,
                    target_smiles,
                    fin,
                    idx_map,
                    [(o, c)],
                    [int(dm[o][c])],
                )
            )
            n_macro += 1
            made_macro = True
            break

        if len(rows) >= n_target:
            break

        # ---- polyether: 1-3 small ether rings (bond distance 4 or 5 -> 5/6-membered) ----
        ether_pairs = []
        for o in oh:
            for c in cH:
                if dm[o][c] in (4, 5):
                    ether_pairs.append((o, c, dm[o][c]))
        rng.shuffle(ether_pairs)
        chosen = []
        used = set()
        target_rings = rng.randint(1, 3)
        for o, c, _ in ether_pairs:
            if len(chosen) >= target_rings:
                break
            if o in used or c in used:
                continue
            chosen.append((o, c))
            used.add(o)
            used.add(c)
        if chosen:
            res = _form_ring(core, chosen)
            if res is None:
                sites_discarded += len(chosen)
            else:
                fmol, fsmiles, idx_map = res
                if not _roundtrip_ok(fmol, chosen, core):
                    sites_discarded += len(chosen)
                else:
                    sites_valid += len(chosen)
                    if leaks(fsmiles, target_smiles, fmol, guard):
                        n_leak += 1
                    else:
                        fin = Chem.MolFromSmiles(fsmiles)
                        rows.append(
                            _topological_row(
                                "synth_polyether",
                                "polyether",
                                fsmiles,
                                target_smiles,
                                fin,
                                idx_map,
                                chosen,
                                [int(dm[a][b]) for a, b in chosen],
                            )
                        )
                        n_poly += 1

    stats["topological"] = dict(
        kept=len(rows),
        macrolactone=n_macro,
        polyether=n_poly,
        geometrically_valid_sites=sites_valid,
        discarded_sites=sites_discarded,
        leak_dropped=n_leak,
        roundtrip_pass_rate=(sites_valid / (sites_valid + sites_discarded)) if (sites_valid + sites_discarded) else 0.0,
    )
    return rows


def build_topological_v2(n_single, n_multi, n_fused, n_macro, guard, rng, stats):
    df = pd.read_parquet(CATALOG, columns=["pks_smiles"])
    cores = df["pks_smiles"].drop_duplicates().tolist()
    rng.shuffle(cores)

    rows = []
    detail = {
        "geometrically_valid_sites": 0,
        "discarded_sites": 0,
        "leak_dropped": 0,
        "polyether_single": 0,
        "polyether_multi": 0,
        "polyether_fused_or_shared": 0,
        "macrolactone": 0,
    }
    targets = {
        "polyether_single": int(n_single),
        "polyether_multi": int(n_multi),
        "polyether_fused_or_shared": int(n_fused),
        "macrolactone": int(n_macro),
    }

    def need(cls):
        return detail[cls] < targets[cls]

    def total_need():
        return any(need(cls) for cls in targets)

    passes = 0
    while total_need() and passes < 6:
        passes += 1
        rng.shuffle(cores)
        for smi in cores:
            if not total_need():
                break
            core = Chem.MolFromSmiles(smi)
            if core is None:
                continue
            if rdMolDescriptors.CalcNumRings(core) != 0 or core.GetNumAtoms() < MIN_TOPO_HEAVY:
                continue
            target_smiles = smi
            dm = Chem.GetDistanceMatrix(core)

            if need("macrolactone"):
                macro = []
                for o, c, dist in _plausible_ether_pairs(core, range(7, 16)):
                    macro.append((o, c, dist))
                rng.shuffle(macro)
                if macro:
                    row = _try_topological_example(
                        core, [macro[0]], target_smiles, guard,
                        "synth_macrolactone_v2", "macrolactone", detail,
                    )
                    if row is not None:
                        rows.append(row)
                        detail["macrolactone"] += 1

            ether_pairs = _plausible_ether_pairs(core, range(4, 8))
            rng.shuffle(ether_pairs)

            if need("polyether_single") and ether_pairs:
                row = _try_topological_example(
                    core, [ether_pairs[0]], target_smiles, guard,
                    "synth_polyether_single_v2", "polyether_single", detail,
                )
                if row is not None:
                    rows.append(row)
                    detail["polyether_single"] += 1

            if need("polyether_multi") and len(ether_pairs) >= 2:
                n_want = min(rng.randint(2, 6), len(ether_pairs))
                chosen = _clustered_pairs(ether_pairs, rng, n_want, allow_shared=False)
                if len(chosen) >= 2:
                    row = _try_topological_example(
                        core, chosen, target_smiles, guard,
                        "synth_polyether_multi_v2", "polyether_multi", detail,
                    )
                    if row is not None:
                        rows.append(row)
                        detail["polyether_multi"] += 1

            if need("polyether_fused_or_shared") and len(ether_pairs) >= 2:
                n_want = min(rng.randint(2, 5), len(ether_pairs))
                chosen = _clustered_pairs(ether_pairs, rng, n_want, allow_shared=True)
                if len(chosen) >= 2:
                    row = _try_topological_example(
                        core, chosen, target_smiles, guard,
                        "synth_polyether_fused_v2", "polyether_fused_or_shared", detail,
                    )
                    if row is not None:
                        rows.append(row)
                        detail["polyether_fused_or_shared"] += 1

    kept = len(rows)
    stats["topological"] = dict(
        kept=kept,
        **detail,
        requested=targets,
        roundtrip_pass_rate=(
            detail["geometrically_valid_sites"]
            / (detail["geometrically_valid_sites"] + detail["discarded_sites"])
        ) if (detail["geometrically_valid_sites"] + detail["discarded_sites"]) else 0.0,
    )
    return rows


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
def assign_split(rows, seed, val_frac=0.08):
    rng = random.Random(seed)
    for r in rows:
        r["split"] = "train"
    groups = {}
    for i, r in enumerate(rows):
        if r.get("regime", "") == "topological":
            key = (r.get("regime", ""), r.get("tailoring_class", r.get("source", "")))
        else:
            key = ("additive", "all_jn_hard_negatives")
        groups.setdefault(key, []).append(i)
    for group in groups.values():
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * val_frac))) if group else 0
        for i in group[:n_val]:
            rows[i]["split"] = "val"
    return rows


def verify_row(r):
    m = Chem.MolFromSmiles(r["final_smiles"])
    assert m is not None, f"final parse fail: {r['final_smiles']}"
    assert len(r["keep_labels"]) == m.GetNumAtoms(), "keep_labels length mismatch"
    assert r["n_atoms"] == m.GetNumAtoms(), "n_atoms mismatch"
    for i, j in r["cut_bonds"]:
        assert m.GetBondBetweenAtoms(int(i), int(j)) is not None, "cut bond absent in final"
    # Topological pairs must reverse exactly using the stored (final-order) cut_bonds.
    if r["regime"] == "topological":
        rw = Chem.RWMol(m)
        for i, j in r["cut_bonds"]:
            rw.RemoveBond(int(i), int(j))
        back = rw.GetMol()
        Chem.SanitizeMol(back)
        frags = Chem.GetMolFrags(back, asMols=True, sanitizeFrags=True)
        big = max(frags, key=lambda x: x.GetNumAtoms())
        tgt = Chem.MolFromSmiles(r["target_smiles"])
        assert Chem.MolToSmiles(big) == Chem.MolToSmiles(tgt), "topological round-trip mismatch on stored indices"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", choices=["v1", "v2"], default="v1")
    ap.add_argument("--n-additive", type=int, default=40000)
    ap.add_argument("--n-topological", type=int, default=15000)
    ap.add_argument("--n-polyether-single", type=int, default=7000)
    ap.add_argument("--n-polyether-multi", type=int, default=14000)
    ap.add_argument("--n-polyether-fused", type=int, default=7000)
    ap.add_argument("--n-macrolactone", type=int, default=2000)
    ap.add_argument("--out", type=str, default=str(REPO / "frontend_edit/data/edit_pairs_v1.parquet"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats: dict = {}

    print("[1/5] loading leakage guard ...", flush=True)
    guard = load_leakage_guard()
    print(f"      canonical test smiles: {len(guard[0])} | test final fps: {len(guard[2])}", flush=True)

    print(f"[2/5] building additive pairs (target {args.n_additive}) ...", flush=True)
    add_rows = build_additive(args.n_additive, guard, rng, stats)
    print(f"      kept {len(add_rows)} additive", flush=True)

    if args.version == "v2":
        print(
            "[3/5] building v2 topological pairs "
            f"(single={args.n_polyether_single}, multi={args.n_polyether_multi}, "
            f"fused={args.n_polyether_fused}, macrolactone={args.n_macrolactone}) ...",
            flush=True,
        )
        top_rows = build_topological_v2(
            args.n_polyether_single,
            args.n_polyether_multi,
            args.n_polyether_fused,
            args.n_macrolactone,
            guard,
            rng,
            stats,
        )
    else:
        print(f"[3/5] building topological pairs (target {args.n_topological}) ...", flush=True)
        top_rows = build_topological(args.n_topological, guard, rng, stats)
    print(f"      kept {len(top_rows)} topological", flush=True)

    rows = add_rows + top_rows
    rng.shuffle(rows)
    rows = assign_split(rows, args.seed)
    for i, r in enumerate(rows):
        r["pair_id"] = i

    print("[4/5] verifying every row's atom-index contract ...", flush=True)
    for r in rows:
        verify_row(r)

    df = pd.DataFrame(rows)
    for col, default in (
        ("tailoring_class", ""),
        ("n_cuts", None),
        ("ring_sizes", []),
        ("cut_distances", []),
        ("negative_cut_bonds", []),
    ):
        if col not in df.columns:
            df[col] = [default for _ in range(len(df))]
    df["tailoring_class"] = df["tailoring_class"].fillna("").astype(str)
    df["n_cuts"] = [
        int(v) if pd.notna(v) else len(cuts or [])
        for v, cuts in zip(df["n_cuts"], df["cut_bonds"])
    ]
    for col in ("ring_sizes", "cut_distances", "negative_cut_bonds"):
        df[col] = df[col].apply(lambda x: x if isinstance(x, list) else [])
    df = df[
        [
            "pair_id", "source", "regime", "final_smiles", "target_smiles",
            "n_atoms", "keep_labels", "cut_bonds", "split", "tailoring_class",
            "n_cuts", "ring_sizes", "cut_distances", "negative_cut_bonds",
        ]
    ]
    df["pair_id"] = df["pair_id"].astype("int64")
    df["n_atoms"] = df["n_atoms"].astype("int64")
    df.to_parquet(out_path, index=False)

    # ---- stats.json ----
    keep_fracs = [np.mean(r["keep_labels"]) for r in rows]
    topo_cutcounts = [len(r["cut_bonds"]) for r in rows if r["regime"] == "topological"]
    total_leak = stats.get("additive", {}).get("leak_dropped", 0) + stats.get("topological", {}).get("leak_dropped", 0)
    out_stats = dict(
        total_rows=len(rows),
        by_source=df["source"].value_counts().to_dict(),
        by_regime=df["regime"].value_counts().to_dict(),
        by_tailoring_class=df["tailoring_class"].fillna("").value_counts().to_dict(),
        by_split=df["split"].value_counts().to_dict(),
        by_regime_split={
            f"{reg}|{sp}": int(((df["regime"] == reg) & (df["split"] == sp)).sum())
            for reg in df["regime"].unique() for sp in df["split"].unique()
        },
        by_tailoring_class_split={
            f"{cls}|{sp}": int(((df["tailoring_class"].fillna("") == cls) & (df["split"] == sp)).sum())
            for cls in df["tailoring_class"].fillna("").unique() for sp in df["split"].unique()
        },
        leakage_dropped_total=int(total_leak),
        median_keep_fraction=float(np.median(keep_fracs)) if keep_fracs else None,
        median_cut_bonds_topological=float(np.median(topo_cutcounts)) if topo_cutcounts else None,
        roundtrip_pass_rate=stats.get("topological", {}).get("roundtrip_pass_rate"),
        additive_detail=stats.get("additive"),
        topological_detail=stats.get("topological"),
    )
    stats_path = out_path.with_name(out_path.stem + "_stats.json")
    stats_path.write_text(json.dumps(out_stats, indent=2, default=str))

    print("[5/5] wrote:", flush=True)
    print("   ", out_path, flush=True)
    print("   ", stats_path, flush=True)
    print(json.dumps(out_stats, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
