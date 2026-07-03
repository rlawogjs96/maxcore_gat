#!/usr/bin/env python3
"""
Generate **Library A** — artificial PKS cores (4–7 extension modules, 11 extenders).

Single bulk library: linear released –COOH, no stereo, no macrocycle (ring < 12).
TE release via ``random_PK_library_maker``; reject CoA, glycosylation, and halogen
on the core (tailoring is added in ``02*``).

Longer extension bands live in legacy tier SMILES (not Library A):
  - ``pks_products_tier_b_4_12ext_*_SMILES.txt`` (~97k, 4–12 ext)
  - ``pks_products_tier_c_13_28ext_*_SMILES.txt`` (~97k, 13–28 ext)

Usage:
  cd PolyketideClassifier/scripts
  export PYTHONPATH="/path/to/max_subset/RetroTideV2:$PYTHONPATH"

  python 01_generate_artificial_PKS_cores.py --profile library_a --resume

Outputs under ``data/processed/libraries/library_a/``.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Set, Tuple

import bcs
import numpy as np
from rdkit import Chem

SCRIPT_DIR = Path(__file__).resolve().parent
PROC = SCRIPT_DIR.parent / "data" / "processed"
LIB_ROOT = PROC / "libraries"

MIN_EXTENSION_MODULES = 4
MAX_EXTENSION_MODULES = 7
BATCH_ATTEMPTS = 25_000
FLUSH_EVERY = 10_000
RANDOM_STATE = 42
MACROCYCLE_MIN_RING = 12

ReleaseMode = Literal["linear_released", "macrocyclic_released"]

EXTENDER_CODES: List[str] = [
    "Malonyl-CoA",
    "Methylmalonyl-CoA",
    "mxmal",
    "emal",
    "allylmal",
    "butmal",
    "hmal",
    "isobutmal",
    "D-isobutmal",
    "DCP",
    "hexmal",
]

TRIVIAL_PRODUCTS = {"S", "O=C=O"}

CARBOXYLATE_PAT = Chem.MolFromSmarts("[CX3](=O)[OX2H1,O-]")
COA_PAT = Chem.MolFromSmarts("SCCNC(=O)CCNC(=O)")
GLYCO_PAT = Chem.MolFromSmarts("[OR]1[CR][CR][CR][CR][CR]1")
HALOGEN_PAT = Chem.MolFromSmarts("[Cl,Br,I,F]")


@dataclass(frozen=True)
class LibraryProfile:
    name: str
    target: int
    keep_stereo: bool
    release_mode: ReleaseMode
    output_stem: str
    seed: int


LIBRARY_PROFILES: Dict[str, LibraryProfile] = {
    "library_a": LibraryProfile(
        name="library_a",
        target=1_000_000,
        keep_stereo=False,
        release_mode="linear_released",
        output_stem="pks_library_a_bulk",
        seed=42,
    ),
}


def modify_bcs_starters_extenders(extender_codes: List[str]) -> None:
    for key in list(bcs.extenders.keys()):
        if key not in extender_codes:
            bcs.extenders.pop(key, None)


def build_length_weights(min_ext: int, max_ext: int) -> np.ndarray:
    p = np.zeros(max_ext, dtype=float)
    p[min_ext - 1 : max_ext] = 1.0
    if p.sum() <= 0:
        raise ValueError(f"Invalid extension range: {min_ext}..{max_ext}")
    return p


def extension_count(modules: object) -> Optional[int]:
    if modules is None:
        return None
    try:
        n = len(modules)
    except TypeError:
        return None
    return max(0, n - 1)


def largest_ring_size(mol: Chem.Mol) -> int:
    ri = mol.GetRingInfo()
    if not ri.NumRings():
        return 0
    return max(len(r) for r in ri.AtomRings())


def _reject_tailoring_contamination(mol: Chem.Mol) -> Optional[str]:
    if COA_PAT and mol.HasSubstructMatch(COA_PAT):
        return "coa_pantetheine"
    if GLYCO_PAT and mol.HasSubstructMatch(GLYCO_PAT):
        return "glycosylation"
    if HALOGEN_PAT and mol.HasSubstructMatch(HALOGEN_PAT):
        return "halogen_tailoring"
    return None


def passes_release_filter(mol: Chem.Mol, release_mode: ReleaseMode) -> Tuple[bool, str]:
    contam = _reject_tailoring_contamination(mol)
    if contam:
        return False, contam

    has_cooh = CARBOXYLATE_PAT is not None and mol.HasSubstructMatch(CARBOXYLATE_PAT)
    max_ring = largest_ring_size(mol)

    if release_mode == "linear_released":
        if not has_cooh:
            return False, "no_terminal_carboxylate"
        if max_ring >= MACROCYCLE_MIN_RING:
            return False, "macrocycle_in_linear_library"
        return True, "ok"

    if release_mode == "macrocyclic_released":
        if max_ring < MACROCYCLE_MIN_RING:
            return False, "no_macrocycle"
        return True, "ok"

    raise ValueError(f"Unknown release_mode: {release_mode}")


def postprocess_smiles(smiles: str, remove_stereo: bool) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if remove_stereo:
        Chem.RemoveStereochemistry(mol)
    smi = Chem.MolToSmiles(mol)
    if smi in TRIVIAL_PRODUCTS:
        return None
    return smi


def profile_output_dir(profile: LibraryProfile) -> Path:
    return LIB_ROOT / profile.name


def output_paths(profile: LibraryProfile) -> Dict[str, Path]:
    out_dir = profile_output_dir(profile)
    stereo_suffix = "with_stereo" if profile.keep_stereo else "no_stereo"
    base = f"{profile.output_stem}_{stereo_suffix}"
    return {
        "dir": out_dir,
        "smiles": out_dir / f"{base}_SMILES.txt",
        "pkl": out_dir / f"{base}.pkl",
        "meta": out_dir / f"{base}_metadata.json",
        "stats": out_dir / f"{base}_generation_stats.json",
    }


def load_resume(paths: Dict[str, Path]) -> Tuple[List[str], List, Set[str], Dict[str, int]]:
    smiles_path = paths["smiles"]
    pkl_path = paths["pkl"]
    unique: List[str] = []
    modules: List = []
    seen: Set[str] = set()
    if smiles_path.is_file():
        unique = [ln.strip() for ln in smiles_path.read_text().splitlines() if ln.strip()]
        seen = set(unique)
    if pkl_path.is_file() and unique:
        payload = pickle.load(pkl_path.open("rb"))
        pkl_smiles, pkl_modules = payload
        if pkl_modules is not None and len(pkl_modules) == len(pkl_smiles):
            mod_map = dict(zip(pkl_smiles, pkl_modules))
            modules = [mod_map.get(s) for s in unique]
        else:
            modules = [None] * len(unique)
    stats: Dict[str, int] = {}
    if paths["stats"].is_file():
        stats = json.loads(paths["stats"].read_text()).get("reject_reasons", {})
    return unique, modules, seen, stats


def flush_outputs(
    paths: Dict[str, Path],
    unique: List[str],
    modules: List,
    meta: dict,
    stats: dict,
) -> None:
    paths["dir"].mkdir(parents=True, exist_ok=True)
    paths["smiles"].write_text("\n".join(unique) + ("\n" if unique else ""))
    with paths["pkl"].open("wb") as f:
        pickle.dump((unique, modules), f)
    paths["meta"].write_text(json.dumps(meta, indent=2) + "\n")
    paths["stats"].write_text(json.dumps(stats, indent=2) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate artificial PKS core libraries A / B / C."
    )
    p.add_argument(
        "--profile",
        type=str,
        choices=sorted(LIBRARY_PROFILES.keys()),
        default="library_a",
        help="library_a (1M no-stereo linear, 4–7 extension modules)",
    )
    p.add_argument(
        "--target",
        type=int,
        default=None,
        help="Override profile default target unique count",
    )
    p.add_argument("--batch-attempts", type=int, default=BATCH_ATTEMPTS)
    p.add_argument("--min-ext", type=int, default=MIN_EXTENSION_MODULES)
    p.add_argument("--max-ext", type=int, default=MAX_EXTENSION_MODULES)
    p.add_argument(
        "--keep-stereo",
        action="store_true",
        default=None,
        help="Override profile stereo setting (force keep)",
    )
    p.add_argument(
        "--no-stereo",
        action="store_true",
        help="Override profile stereo setting (force remove)",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=None, help="Override profile RNG seed")
    return p.parse_args()


def resolve_profile(args: argparse.Namespace) -> LibraryProfile:
    base = LIBRARY_PROFILES[args.profile]
    if args.keep_stereo and args.no_stereo:
        raise ValueError("Use only one of --keep-stereo / --no-stereo")
    keep_stereo = base.keep_stereo
    if args.keep_stereo:
        keep_stereo = True
    if args.no_stereo:
        keep_stereo = False
    target = args.target if args.target is not None else base.target
    seed = args.seed if args.seed is not None else base.seed
    return LibraryProfile(
        name=base.name,
        target=target,
        keep_stereo=keep_stereo,
        release_mode=base.release_mode,
        output_stem=base.output_stem,
        seed=seed,
    )


def main() -> None:
    args = parse_args()
    profile = resolve_profile(args)
    paths = output_paths(profile)

    if args.min_ext < 1 or args.max_ext < args.min_ext:
        raise ValueError(f"Invalid extension range: {args.min_ext}..{args.max_ext}")

    unique, modules, seen, reject_reasons = [], [], set(), {}
    ext_hist: Counter[int] = Counter()
    if args.resume:
        unique, modules, seen, reject_reasons = load_resume(paths)
        for mod in modules:
            ext = extension_count(mod)
            if ext is not None:
                ext_hist[ext] += 1
        print(f"Resumed {profile.name} with {len(unique):,} cores from {paths['smiles']}")

    start = time.time()
    os.makedirs(paths["dir"], exist_ok=True)
    modify_bcs_starters_extenders(EXTENDER_CODES)

    import retrotide.extras as rt_extras

    rt_extras._get_allModuleTypes_allStarterTypes()
    rt_extras.structureDB = rt_extras._get_structureDB()
    length_p = build_length_weights(args.min_ext, args.max_ext)
    remove_stereo = not profile.keep_stereo

    print("=" * 70)
    print(f"ARTIFICIAL PKS CORE GENERATION — {profile.name}")
    print("=" * 70)
    print(f"  Target unique cores:     {profile.target:,}")
    print(f"  Release filter:          {profile.release_mode}")
    print(f"  Extension modules:       {args.min_ext}..{args.max_ext}")
    print(f"  Extender panel:          {len(EXTENDER_CODES)} codes")
    print(f"  Stereochemistry:         {'kept' if profile.keep_stereo else 'removed'}")
    print(f"  Output directory:        {paths['dir']}")

    batch_idx = 0
    total_raw = 0
    since_flush = 0

    while len(unique) < profile.target:
        batch_seed = profile.seed + batch_idx
        raw_smiles, modules_lib = rt_extras.random_PK_library_maker(
            args.batch_attempts,
            max_modules=args.max_ext,
            return_modules=True,
            p=length_p,
            random_state=batch_seed,
            remove_duplicates=True,
        )
        total_raw += len(raw_smiles)
        added = 0

        for smi, mod in zip(raw_smiles, modules_lib):
            if len(unique) >= profile.target:
                break
            ext = extension_count(mod)
            if ext is None or ext < args.min_ext or ext > args.max_ext:
                reject_reasons["extension_count"] = reject_reasons.get("extension_count", 0) + 1
                continue
            processed = postprocess_smiles(smi, remove_stereo)
            if processed is None:
                reject_reasons["invalid_smiles"] = reject_reasons.get("invalid_smiles", 0) + 1
                continue
            mol = Chem.MolFromSmiles(processed)
            if mol is None:
                reject_reasons["invalid_smiles"] = reject_reasons.get("invalid_smiles", 0) + 1
                continue
            ok, reason = passes_release_filter(mol, profile.release_mode)
            if not ok:
                reject_reasons[reason] = reject_reasons.get(reason, 0) + 1
                continue
            if processed in seen:
                reject_reasons["duplicate"] = reject_reasons.get("duplicate", 0) + 1
                continue
            seen.add(processed)
            unique.append(processed)
            modules.append(mod)
            ext_hist[ext] += 1
            added += 1
            since_flush += 1

        batch_idx += 1
        elapsed = time.time() - start
        print(
            f"  batch {batch_idx:4d}  +{added:5,d}  total {len(unique):,}/{profile.target:,}  "
            f"raw_seen {total_raw:,}  elapsed {elapsed:.0f}s",
            flush=True,
        )

        if since_flush >= FLUSH_EVERY or len(unique) >= profile.target:
            meta = {
                "library_profile": profile.name,
                "release_mode": profile.release_mode,
                "target_unique": profile.target,
                "n_unique": len(unique),
                "min_ext": args.min_ext,
                "max_ext": args.max_ext,
                "macrocycle_min_ring": MACROCYCLE_MIN_RING,
                "extender_codes": EXTENDER_CODES,
                "stereochemistry": "kept" if profile.keep_stereo else "removed",
                "extension_distribution": dict(sorted(ext_hist.items())),
                "reject_reasons": reject_reasons,
                "validation": {
                    "exclude_coa": True,
                    "exclude_glycosylation": True,
                    "exclude_halogen_on_core": True,
                    "linear_requires_terminal_carboxylate": profile.release_mode == "linear_released",
                    "macrocyclic_requires_ring_ge": profile.release_mode == "macrocyclic_released",
                },
            }
            stats = {
                "profile": profile.name,
                "target": profile.target,
                "n_unique": len(unique),
                "batches": batch_idx,
                "total_raw_from_maker": total_raw,
                "reject_reasons": reject_reasons,
                "elapsed_s": round(elapsed, 1),
            }
            flush_outputs(paths, unique, modules, meta, stats)
            since_flush = 0

        if added == 0 and batch_idx % 20 == 0:
            print(
                "  warning: no new cores in recent batches; "
                "consider raising --batch-attempts",
                flush=True,
            )

    elapsed = time.time() - start
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Profile:                 {profile.name}")
    print(f"  Unique cores:            {len(unique):,}")
    print(f"  Elapsed:                 {elapsed:.1f}s")
    print(f"  SMILES:                  {paths['smiles']}")
    print(
        f"\nNext: python 02_run_post_pks_augmentations.py "
        f"--input {paths['smiles']} --output-dir {paths['dir']}/augmentations --resume"
    )


if __name__ == "__main__":
    main()
