"""
Generate biomimetic glycosylation augmentations for atom-attribution training.

Motivation
----------
Glycosylation is the dominant post-PKS tailoring step in nature (sugars appear in
~67% of the real BGCs in ``raw_set.csv``, up to 6 per molecule), yet it is
essentially absent from the DORAnet enzymatic augmentations produced by
``02_generate_PKS_augmentations.py``:

* ``JN3604IMT_tailoring_rules.tsv`` glucosyl operators each carry a huge recursive
  SMARTS precondition encoding a *specific known glycoside scaffold* (flavonoid /
  steroid / coumarin glucosides) and are written as trans-glycosylations, so they
  never fire on a novel PKS macrolactone aglycone.
* The generic ``JN1224MIN`` operator would fire, but its only donor cofactor is
  UDP-alpha-D-glucose -- none of the deoxy / amino / O-methyl sugars that actually
  decorate polyketides (desosamine, cladinose, mycaminose, mycarose, ...).

Consequently the attribution model never learns "sugar = tailoring" and paints
glycoside rings (e.g. erythromycin's desosamine + cladinose) as PKS.

This script fills that gap directly. For each PKS core it forms one or more
*O-glycosidic* bonds between an aglycone hydroxyl oxygen and the anomeric carbon
of a sugar drawn from a curated library of canonical polyketide deoxy / amino /
O-methyl sugars. Because the sugar is *appended* (the core skeleton is preserved
intact) the per-atom provenance is recovered for free downstream by
``23_label_triplet_atoms.py`` via MCS against the core: core atoms -> PKS (1),
appended sugar atoms -> tailoring (0).

Output schema is identical to ``02_generate_PKS_augmentations.py`` so the existing
labeling pipeline consumes it unchanged::

    pks_smiles, aug_smiles, source, n_added_atoms      (source = "glycosylation")

The number of sugars attached per molecule is capped by **aglycone size** so
glycosylation mass stays below PKS core mass (actinomycete-like ratios). Small
cores (Tier A) receive monosaccharides only; larger cores allow di- through
hexasaccharides. A hard ratio cap rejects products with
``glyco_heavy > max_glyco_ratio * core_heavy`` (default 0.75).

Sugar-count weights can be calibrated from ``raw_set.csv`` (``--calibrate-from``);
weights above the per-core cap are dropped. Attachment site and sugar identity are
randomized; chaining on sugar –OH yields oligosaccharides.

A DORA-XGB enzymatic-feasibility filter is stubbed behind ``--xgb-filter`` (off by
default; the deployable ``dora_xgb`` package is not installed in this env).

Usage:
    python 02b_generate_glycosylation_augmentations.py \
        --input  ../data/processed/<cores>_SMILES.txt \
        --output ../data/processed/pks_glycosylation_augmentations.parquet \
        --max-augs 6 --resume
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT = "../data/processed/pks_products_3_ext_no_stereo_mal_mmal_allylmal_hmal_emal_mxmal_SMILES.txt"
DEFAULT_OUTPUT = "../data/processed/pks_glycosylation_augmentations.parquet"
DEFAULT_STATS = "../data/processed/pks_glycosylation_stats.json"
DEFAULT_SKIPPED = "../data/processed/pks_glycosylation_skipped.json"

# Curated library of canonical polyketide sugars, written WITHOUT stereochemistry
# (the default PKS core sets are non-stereo; connectivity -- ring size, deoxy
# positions, amino / O-methyl substituents -- is what distinguishes a sugar from
# the PKS backbone). The anomeric carbon is tagged with atom-map number 1 and
# carries its anomeric hydroxyl, which becomes the leaving group on glycosidic
# bond formation (condensation, -H2O). It is written ``[CH:1]`` -- a bracketed
# atom carrying an atom map gets ZERO implicit H in SMILES, so the explicit H is
# required to keep the anomeric carbon tetravalent (otherwise it becomes a
# 3-valent carbon radical).
SUGAR_LIBRARY: Tuple[Tuple[str, str], ...] = (
    # name                 anomeric-mapped sugar SMILES (no stereo)
    ("D-glucose",          "O[CH:1]1OC(CO)C(O)C(O)C1O"),
    ("L-rhamnose",         "O[CH:1]1OC(C)C(O)C(O)C1O"),
    ("D-desosamine",       "O[CH:1]1OC(C)CC(N(C)C)C1O"),
    ("L-cladinose",        "O[CH:1]1CC(C)(OC)C(O)C(C)O1"),
    ("D-mycaminose",       "O[CH:1]1OC(C)C(O)C(N(C)C)C1O"),
    ("L-mycarose",         "O[CH:1]1CC(C)(O)C(O)C(C)O1"),
    ("D-forosamine",       "O[CH:1]1CCC(N(C)C)C(C)O1"),
    ("D-olivose",          "O[CH:1]1CC(O)C(O)C(C)O1"),
    ("L-oleandrose",       "O[CH:1]1CC(OC)C(O)C(C)O1"),
    ("D-digitoxose",       "O[CH:1]1CC(O)C(O)C(C)O1"),
)

# Default per-molecule sugar-count weights, calibrated to raw_set.csv
# (histogram of >=5/6-membered single-ring-O glycoside rings per final product,
# excluding the zero-sugar bucket): {1:23, 2:20, 3:5, 4:1, 5:3, 6:2}.
DEFAULT_COUNT_WEIGHTS: Dict[int, int] = {1: 23, 2: 20, 3: 5, 4: 1, 5: 3, 6: 2}

# Aglycone heavy-atom breakpoints for max oligosaccharide length (Tier A/B/C).
TIER_A_MAX_HEAVY = 12   # 1–3 modules: mono only
TIER_B_MAX_HEAVY = 25   # 4–8 modules: mono/di
TIER_C_MAX_HEAVY = 40   # 8–15 modules: up to tetra
DEFAULT_MAX_GLYCO_RATIO = 0.75
DEFAULT_TRIPLET_ID_START = 2_000_000


def canonical(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def load_sugar_library() -> List[Tuple[str, Chem.Mol]]:
    """Parse + validate the curated sugars; drop any that lack a usable anomeric
    centre (mapped carbon with a degree-1 exocyclic hydroxyl oxygen)."""
    lib: List[Tuple[str, Chem.Mol]] = []
    for name, smi in SUGAR_LIBRARY:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"  [warn] sugar {name!r} failed to parse, skipping", flush=True)
            continue
        if _find_anomeric(mol) is None:
            print(f"  [warn] sugar {name!r} has no anomeric centre, skipping", flush=True)
            continue
        lib.append((name, mol))
    if not lib:
        raise RuntimeError("No valid sugars in SUGAR_LIBRARY")
    return lib


def _find_anomeric(mol: Chem.Mol) -> Optional[Tuple[int, int]]:
    """Return (anomeric_carbon_idx, anomeric_hydroxyl_O_idx) for a mapped sugar."""
    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum() != 1:
            continue
        for nb in atom.GetNeighbors():
            if (
                nb.GetAtomicNum() == 8
                and not nb.IsInRing()
                and nb.GetDegree() == 1
            ):
                return atom.GetIdx(), nb.GetIdx()
    return None


def find_acceptor_oxygens(mol: Chem.Mol) -> List[int]:
    """Indices of hydroxyl oxygens eligible for O-glycosylation: a degree-1
    oxygen bearing >=1 H on a carbon, excluding carboxylic-acid OH."""
    sites: List[int] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 8:
            continue
        if atom.GetTotalNumHs() < 1 or atom.GetDegree() != 1:
            continue
        carbon = atom.GetNeighbors()[0]
        if carbon.GetAtomicNum() != 6:
            continue
        # Skip carboxylic-acid / ester carbonyl-adjacent OH (C=O on the carbon).
        if any(
            b.GetBondType() == Chem.BondType.DOUBLE
            and b.GetOtherAtom(carbon).GetAtomicNum() == 8
            for b in carbon.GetBonds()
        ):
            continue
        sites.append(atom.GetIdx())
    return sites


def attach_sugar(aglycone: Chem.Mol, o_idx: int, sugar: Chem.Mol) -> Optional[Chem.Mol]:
    """Form an O-glycosidic bond: aglycone O (``o_idx``) -- sugar anomeric C,
    expelling the sugar's anomeric hydroxyl (condensation)."""
    combined = Chem.CombineMols(aglycone, sugar)
    rw = Chem.RWMol(combined)

    found = _find_anomeric(rw)
    if found is None:
        return None
    anomeric_idx, anom_o_idx = found

    rw.AddBond(o_idx, anomeric_idx, Chem.BondType.SINGLE)
    rw.RemoveAtom(anom_o_idx)  # drop the anomeric -OH leaving group

    for atom in rw.GetAtoms():
        atom.SetAtomMapNum(0)

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except (Chem.AtomValenceException, Chem.KekulizeException, ValueError):
        return None
    # Reject any product with a radical/undervalent centre (e.g. a mangled
    # anomeric carbon); sanitization does not flag undervalence.
    if any(a.GetNumRadicalElectrons() != 0 for a in mol.GetAtoms()):
        return None
    return mol


def weighted_sugar_count(weights: Dict[int, int], rng: random.Random) -> int:
    counts = list(weights.keys())
    w = list(weights.values())
    return rng.choices(counts, weights=w, k=1)[0]


def max_sugars_for_core(core_heavy: int) -> int:
    """Max sugars attachable to an aglycone of this heavy-atom count."""
    if core_heavy < TIER_A_MAX_HEAVY:
        return 1
    if core_heavy < TIER_B_MAX_HEAVY:
        return 2
    if core_heavy < TIER_C_MAX_HEAVY:
        return 4
    return 6


def count_weights_for_core(
    base_weights: Dict[int, int], core_heavy: int, enforce_tier_caps: bool
) -> Dict[int, int]:
    cap = max_sugars_for_core(core_heavy) if enforce_tier_caps else max(base_weights)
    filtered = {k: v for k, v in base_weights.items() if k <= cap}
    return filtered or {1: 1}


def passes_glyco_ratio(core_heavy: int, aug_heavy: int, max_ratio: float) -> bool:
    if core_heavy < 1:
        return False
    glyco_heavy = aug_heavy - core_heavy
    if glyco_heavy < 1:
        return False
    return glyco_heavy <= max_ratio * core_heavy


def glycosylate_core(
    core_smiles: str,
    sugar_lib: Sequence[Tuple[str, Chem.Mol]],
    count_weights: Dict[int, int],
    max_augs: int,
    rng: random.Random,
    max_glyco_ratio: float = DEFAULT_MAX_GLYCO_RATIO,
    enforce_tier_caps: bool = True,
) -> List[Tuple[str, int]]:
    """Return up to ``max_augs`` distinct (glycosylated_smiles, n_added_heavy_atoms)."""
    core = Chem.MolFromSmiles(core_smiles)
    if core is None:
        return []
    core_canon = Chem.MolToSmiles(core)
    core_heavy = core.GetNumHeavyAtoms()
    local_weights = count_weights_for_core(count_weights, core_heavy, enforce_tier_caps)

    results: Dict[str, int] = {}
    attempts = 0
    max_attempts = max_augs * 20
    while len(results) < max_augs and attempts < max_attempts:
        attempts += 1
        n_sugars = weighted_sugar_count(local_weights, rng)
        mol: Optional[Chem.Mol] = Chem.Mol(core)
        added_any = False
        for _ in range(n_sugars):
            sites = find_acceptor_oxygens(mol)
            if not sites:
                break
            o_idx = rng.choice(sites)
            _name, sugar = rng.choice(list(sugar_lib))
            nxt = attach_sugar(mol, o_idx, sugar)
            if nxt is None:
                continue
            mol = nxt
            added_any = True
            if not passes_glyco_ratio(core_heavy, mol.GetNumHeavyAtoms(), max_glyco_ratio):
                mol = None
                break
        if not added_any or mol is None:
            continue
        aug_heavy = mol.GetNumHeavyAtoms()
        if not passes_glyco_ratio(core_heavy, aug_heavy, max_glyco_ratio):
            continue
        smi = Chem.MolToSmiles(mol)
        if smi == core_canon or smi in results:
            continue
        results[smi] = aug_heavy - core_heavy
    return list(results.items())


def score_feasibility(core_smiles: str, aug_smiles: str) -> bool:
    """Hook for DORA-XGB enzymatic-feasibility filtering of the glycosylation
    reaction core -> aug. The deployable ``dora_xgb`` package is not installed in
    this environment; until it is, this is a pass-through. Wire the real scorer
    here (reaction feasibility of the glycosyltransfer) when available."""
    try:
        import dora_xgb  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "--xgb-filter requested but the 'dora_xgb' package is not installed. "
            "Install it from github.com/tyo-nu/DORA_XGB (with its model) and wire "
            "the scorer into score_feasibility()."
        ) from exc
    return True  # pragma: no cover - real scoring wired in once package present


def load_already_processed(output_path: Path, skipped_path: Path) -> Set[str]:
    processed: Set[str] = set()
    if output_path.exists():
        df = pd.read_parquet(output_path)
        if "pks_smiles" in df.columns:
            processed.update(df["pks_smiles"].unique().tolist())
    if skipped_path.exists():
        with open(skipped_path) as f:
            for item in json.load(f):
                processed.add(item["pks_smiles"])
    return processed


def calibrate_count_weights(raw_set_csv: Path) -> Dict[int, int]:
    """Re-derive per-molecule sugar-count weights from a raw_set-style CSV with a
    ``module`` column ('final product' rows) and ``intermediate_smiles``."""
    df = pd.read_csv(raw_set_csv)
    fin = df[df["module"] == "final product"].drop_duplicates("bgc_id")
    hist: Dict[int, int] = {}
    for smi in fin["intermediate_smiles"].astype(str):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        n = _count_sugar_rings(mol)
        if n >= 1:
            hist[n] = hist.get(n, 0) + 1
    return hist or dict(DEFAULT_COUNT_WEIGHTS)


def _count_sugar_rings(mol: Chem.Mol) -> int:
    ri = mol.GetRingInfo()
    n = 0
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6):
            continue
        if sum(1 for i in ring if mol.GetAtomWithIdx(i).GetSymbol() == "O") != 1:
            continue
        exo = 0
        for i in ring:
            a = mol.GetAtomWithIdx(i)
            if a.GetSymbol() != "C":
                continue
            exo += sum(
                1
                for nb in a.GetNeighbors()
                if nb.GetSymbol() in ("O", "N") and nb.GetIdx() not in ring
            )
        if exo >= 2:
            n += 1
    return n


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate biomimetic glycosylation augmentations for atom attribution"
    )
    p.add_argument(
        "--input",
        type=str,
        action="append",
        dest="inputs",
        help="PKS core SMILES file(s); repeat for Tier A/B/C. Default: Tier A only.",
    )
    p.add_argument("--output", type=str, default=DEFAULT_OUTPUT,
                   help="Output parquet (long format: one row per augmentation)")
    p.add_argument("--stats", type=str, default=DEFAULT_STATS)
    p.add_argument("--skipped", type=str, default=DEFAULT_SKIPPED)
    p.add_argument("--max-augs", type=int, default=6,
                   help="Max distinct glycosylation products kept per PKS core")
    p.add_argument("--max-glyco-ratio", type=float, default=DEFAULT_MAX_GLYCO_RATIO,
                   help="Reject if glyco_heavy > ratio * core_heavy (default 0.75)")
    p.add_argument("--no-tier-caps", action="store_true",
                   help="Disable aglycone-size caps on max sugars per core")
    p.add_argument("--triplet-id-start", type=int, default=DEFAULT_TRIPLET_ID_START,
                   help="First triplet_id assigned to output rows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None,
                   help="Cap cores processed this run (after resume filtering)")
    p.add_argument("--resume", action="store_true",
                   help="Skip cores already present in --output / --skipped")
    p.add_argument("--flush-every", type=int, default=2000,
                   help="Append to the output parquet every N processed cores")
    p.add_argument("--calibrate-from", type=str, default=None,
                   help="raw_set-style CSV to re-derive per-molecule sugar-count weights")
    p.add_argument("--xgb-filter", action="store_true",
                   help="Gate augmentations on DORA-XGB feasibility (requires dora_xgb)")
    args = p.parse_args()
    if not args.inputs:
        args.inputs = [DEFAULT_INPUT]
    return args


def _flush(output_path: Path, rows: List[dict], triplet_id: int) -> Tuple[int, int]:
    if not rows:
        return 0, triplet_id
    for row in rows:
        row["triplet_id"] = triplet_id
        triplet_id += 1
    df_new = pd.DataFrame(rows)
    if output_path.exists():
        df_old = pd.read_parquet(output_path)
        df_out = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_out = df_new
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(output_path, index=False)
    return len(df_out), triplet_id


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    output_path = Path(args.output)
    skipped_path = Path(args.skipped)
    for input_str in args.inputs:
        input_path = Path(input_str)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

    count_weights = (
        calibrate_count_weights(Path(args.calibrate_from))
        if args.calibrate_from
        else dict(DEFAULT_COUNT_WEIGHTS)
    )
    print(f"Sugar-count weights: {count_weights}", flush=True)
    print(
        f"Realism: max_glyco_ratio={args.max_glyco_ratio}, "
        f"tier_caps={'on' if not args.no_tier_caps else 'off'}",
        flush=True,
    )

    sugar_lib = load_sugar_library()
    print(f"Loaded {len(sugar_lib)} sugars: {[n for n, _ in sugar_lib]}", flush=True)

    if args.xgb_filter:
        score_feasibility("C", "CO")  # fail fast if dora_xgb missing

    cores: List[str] = []
    for input_str in args.inputs:
        input_path = Path(input_str)
        with open(input_path) as f:
            file_cores = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(file_cores)} cores from {input_path}", flush=True)
        cores.extend(file_cores)
    print(f"Total cores: {len(cores)}", flush=True)

    if args.resume:
        done = load_already_processed(output_path, skipped_path)
        if done:
            cores = [c for c in cores if c not in done]
            print(f"Resume: {len(done)} cores already processed, {len(cores)} remaining", flush=True)

    if args.limit is not None and len(cores) > args.limit:
        cores = cores[: args.limit]
        print(f"Limiting to {args.limit} cores this run", flush=True)

    rows: List[dict] = []
    new_skipped: List[dict] = []
    n_added_all: List[int] = []
    glyco_ratios: List[float] = []
    augs_per_core: List[int] = []
    total_written = 0
    triplet_id = args.triplet_id_start
    if args.resume and output_path.exists():
        existing = pd.read_parquet(output_path)
        if "triplet_id" in existing.columns and len(existing):
            triplet_id = int(existing["triplet_id"].max()) + 1

    for i, core_smiles in enumerate(cores):
        core_mol = Chem.MolFromSmiles(core_smiles)
        if core_mol is None:
            new_skipped.append({"pks_smiles": core_smiles, "reason": "rdkit_error"})
            continue
        core_heavy = core_mol.GetNumHeavyAtoms()
        augs = glycosylate_core(
            core_smiles,
            sugar_lib,
            count_weights,
            args.max_augs,
            rng,
            max_glyco_ratio=args.max_glyco_ratio,
            enforce_tier_caps=not args.no_tier_caps,
        )
        if args.xgb_filter:
            augs = [(s, n) for s, n in augs if score_feasibility(core_smiles, s)]
        if not augs:
            new_skipped.append({
                "pks_smiles": core_smiles,
                "reason": "no_glycosylation",
                "core_heavy": core_heavy,
            })
            continue
        augs_per_core.append(len(augs))
        for aug_smiles, n_added in augs:
            aug_mol = Chem.MolFromSmiles(aug_smiles)
            aug_heavy = aug_mol.GetNumHeavyAtoms() if aug_mol else core_heavy + n_added
            glyco_heavy = aug_heavy - core_heavy
            glyco_ratios.append(glyco_heavy / core_heavy if core_heavy else 0.0)
            n_added_all.append(int(n_added))
            rows.append({
                "pks_smiles": core_smiles,
                "aug_smiles": aug_smiles,
                "source": "glycosylation",
                "n_added_atoms": int(n_added),
                "core_heavy_atoms": int(core_heavy),
                "glyco_heavy_atoms": int(glyco_heavy),
            })

        if (i + 1) % args.flush_every == 0:
            total_written, triplet_id = _flush(output_path, rows, triplet_id)
            rows = []
            print(f"Processed {i + 1}/{len(cores)} cores | total rows: {total_written}", flush=True)

    if rows:
        total_written, triplet_id = _flush(output_path, rows, triplet_id)
    elif output_path.exists():
        total_written = len(pd.read_parquet(output_path))

    if new_skipped:
        if skipped_path.exists():
            with open(skipped_path) as f:
                all_skipped = json.load(f) + new_skipped
        else:
            all_skipped = new_skipped
        skipped_path.parent.mkdir(parents=True, exist_ok=True)
        with open(skipped_path, "w") as f:
            json.dump(all_skipped, f, indent=2)

    stats = {
        "inputs": [str(Path(p)) for p in args.inputs],
        "output": str(output_path),
        "max_augs": args.max_augs,
        "max_glyco_ratio": args.max_glyco_ratio,
        "tier_caps": not args.no_tier_caps,
        "tier_breakpoints": {
            "mono_only_below": TIER_A_MAX_HEAVY,
            "di_max_below": TIER_B_MAX_HEAVY,
            "tetra_max_below": TIER_C_MAX_HEAVY,
        },
        "seed": args.seed,
        "triplet_id_start": args.triplet_id_start,
        "count_weights": count_weights,
        "sugars": [n for n, _ in sugar_lib],
        "this_run": {
            "cores_processed": len(cores),
            "cores_skipped": len(new_skipped),
            "augmentations_generated": len(n_added_all),
        },
        "cumulative_total_rows": total_written,
        "augs_per_core": {
            "mean": float(np.mean(augs_per_core)) if augs_per_core else None,
            "max": int(np.max(augs_per_core)) if augs_per_core else None,
        },
        "atoms_added": {
            "mean": float(np.mean(n_added_all)) if n_added_all else None,
            "median": float(np.median(n_added_all)) if n_added_all else None,
            "min": int(np.min(n_added_all)) if n_added_all else None,
            "max": int(np.max(n_added_all)) if n_added_all else None,
        },
        "glyco_to_pks_ratio": {
            "mean": float(np.mean(glyco_ratios)) if glyco_ratios else None,
            "median": float(np.median(glyco_ratios)) if glyco_ratios else None,
            "max": float(np.max(glyco_ratios)) if glyco_ratios else None,
            "fraction_above_ratio_cap": None,
        },
    }
    if glyco_ratios:
        stats["glyco_to_pks_ratio"]["fraction_above_ratio_cap"] = float(
            np.mean([r > args.max_glyco_ratio for r in glyco_ratios])
        )
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats, "w") as f:
        json.dump(stats, f, indent=2)

    print("\n" + "=" * 60)
    print("GLYCOSYLATION AUGMENTATION SUMMARY")
    print("=" * 60)
    print(f"Cores processed:        {stats['this_run']['cores_processed']}")
    print(f"Cores skipped:          {stats['this_run']['cores_skipped']}")
    print(f"Augmentations this run: {stats['this_run']['augmentations_generated']}")
    print(f"Total rows in output:   {total_written}")
    if n_added_all:
        print(f"Atoms added/aug: mean={stats['atoms_added']['mean']:.1f}, "
              f"median={stats['atoms_added']['median']:.1f}, "
              f"min={stats['atoms_added']['min']}, max={stats['atoms_added']['max']}")
    if glyco_ratios:
        gr = stats["glyco_to_pks_ratio"]
        print(
            f"Glyco/PKS ratio: median={gr['median']:.2f}, max={gr['max']:.2f}, "
            f"above_cap={gr['fraction_above_ratio_cap']:.1%}"
        )
    print(f"Wrote {output_path}")
    print(f"Wrote {args.stats}")
    print("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
