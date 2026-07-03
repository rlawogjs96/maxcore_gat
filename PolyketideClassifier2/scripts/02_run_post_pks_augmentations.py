#!/usr/bin/env python3
"""
Unified launcher for post-PKS tailoring augmentation generators (``02``–``02f``).

One entry point to run any combination of:
  - **doranet**     — DORAnet forward gen N on JN3604IMT tailoring rules (``02``)
  - **glycosylation** — RDKit O-glycosylation (``02b``)
  - **halogenation**  — RDKit Cl/Br sites (``02c``)
  - **acylation**     — RDKit ester / O-methyl (``02e``)
  - **stacked**       — fixed 2-step recipes (``02d``)
  - **sequential**    — site-aware random walks (``02f``)

**JN rules vs biomimetic:** Only ``doranet`` uses the cached JN tailoring TSV
(``JN3604IMT_tailoring_rules.tsv`` / ``PKS_TAILORING`` ruleset inside ``02``).
``02b``–``02f`` are RDKit fallbacks that mirror biology when DORAnet is scaffold-locked.

Each mode writes its own parquet (same long schema as individual ``02*`` scripts).
Downstream: ``build_atom_attribution_maxcore.py`` / ``data/atom_attribution/maxcore/train_manifest.json``.

**JN-first workflow (Libraries A/B/C):** run ``--modes doranet`` only until stats show
coverage; add ``--modes biomimetic`` only if JN rules are too strict.

Usage:
  cd PolyketideClassifier/scripts
  export PYTHONPATH="/path/to/max_subset/RetroTideV2:/path/to/max_subset/doranet_ycMOD:$PYTHONPATH"

  # Phase 1 — JN rules only (BioPKS-style post-PKS DORAnet on Library A cores):
  python 02_run_post_pks_augmentations.py \\
      --library library_a --modes doranet --jn-ruleset JN3604IMT \\
      --doranet-gen 2 --mpi-np 48 --batch-size 5000 --resume

  # Phase 2 — only if JN hit rate is too low (RDKit biomimetic fallbacks):
  python 02_run_post_pks_augmentations.py \\
      --library library_a --modes biomimetic --resume
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_ROOT = SCRIPT_DIR.parent
PROC = PKG_ROOT / "data" / "processed"
LIB_ROOT = PROC / "libraries"
TIER_A_MANIFEST = PKG_ROOT / "data" / "atom_attribution" / "maxcore" / "train_manifest.json"

LIBRARY_INPUTS: Dict[str, str] = {
    "library_a": str(
        LIB_ROOT / "library_a" / "pks_library_a_bulk_no_stereo_SMILES.txt"
    ),
    "library_b": str(
        LIB_ROOT / "library_b" / "pks_library_b_7_12ext_no_stereo_SMILES.txt"
    ),
    "library_c": str(
        LIB_ROOT / "library_c" / "pks_library_c_13_28ext_no_stereo_SMILES.txt"
    ),
}

LIBRARY_TRIPLET_ID_START: Dict[str, int] = {
    "library_a": 20_000_000,
    "library_b": 21_000_000,
    "library_c": 22_000_000,
}

DEFAULT_INPUT = LIBRARY_INPUTS["library_a"]

# Staged DORAnet outputs for Tier A 4–7 ext (gen 1–4 network depth).
TIER_A_GEN_OUTPUTS: Dict[int, Dict[str, object]] = {
    1: {
        "parquet": "pks_tailoring_tier_a_4_7_gen1_augmentations.parquet",
        "stats": "pks_tailoring_tier_a_4_7_gen1_stats.json",
        "skipped": "pks_tailoring_tier_a_4_7_gen1_skipped.json",
        "triplet_id_start": 10_000_001,
    },
    2: {
        "parquet": "pks_tailoring_tier_a_4_7_gen2_augmentations.parquet",
        "stats": "pks_tailoring_tier_a_4_7_gen2_stats.json",
        "skipped": "pks_tailoring_tier_a_4_7_gen2_skipped.json",
        "triplet_id_start": 11_000_001,
    },
    3: {
        "parquet": "pks_tailoring_tier_a_4_7_gen3_augmentations.parquet",
        "stats": "pks_tailoring_tier_a_4_7_gen3_stats.json",
        "skipped": "pks_tailoring_tier_a_4_7_gen3_skipped.json",
        "triplet_id_start": 12_000_001,
    },
    4: {
        "parquet": "pks_tailoring_tier_a_4_7_gen4_augmentations.parquet",
        "stats": "pks_tailoring_tier_a_4_7_gen4_stats.json",
        "skipped": "pks_tailoring_tier_a_4_7_gen4_skipped.json",
        "triplet_id_start": 13_000_001,
    },
}

BIOMIMETIC_MODES = ("glycosylation", "halogenation", "acylation", "stacked", "sequential")
ALL_MODES = ("doranet",) + BIOMIMETIC_MODES


@dataclass(frozen=True)
class ModeSpec:
    script: str
    source_tag: str
    output_name: str
    stats_name: str
    skipped_name: str
    triplet_id_start: int
    extra_args: tuple[str, ...] = ()


MODE_SPECS: Dict[str, ModeSpec] = {
    "doranet": ModeSpec(
        script="02_generate_PKS_augmentations.py",
        source_tag="enzymatic_tailoring",
        output_name="pks_tailoring_augmentations.parquet",
        stats_name="pks_tailoring_stats.json",
        skipped_name="pks_tailoring_skipped.json",
        triplet_id_start=3_000_000,
        extra_args=("--gen", "1", "--max-augs", "6"),
    ),
    "glycosylation": ModeSpec(
        script="02b_generate_glycosylation_augmentations.py",
        source_tag="glycosylation",
        output_name="pks_glycosylation_augmentations.parquet",
        stats_name="pks_glycosylation_stats.json",
        skipped_name="pks_glycosylation_skipped.json",
        triplet_id_start=4_100_000,
        extra_args=("--max-augs", "6"),
    ),
    "halogenation": ModeSpec(
        script="02c_generate_halogenation_augmentations.py",
        source_tag="halogenation",
        output_name="pks_halogenation_augmentations.parquet",
        stats_name="pks_halogenation_stats.json",
        skipped_name="pks_halogenation_skipped.json",
        triplet_id_start=4_000_000,
        extra_args=("--max-augs", "4"),
    ),
    "acylation": ModeSpec(
        script="02e_generate_acylation_augmentations.py",
        source_tag="acylation",
        output_name="pks_acylation_augmentations.parquet",
        stats_name="pks_acylation_stats.json",
        skipped_name="pks_acylation_skipped.json",
        triplet_id_start=4_200_000,
        extra_args=("--max-augs", "6"),
    ),
    "stacked": ModeSpec(
        script="02d_generate_stacked_augmentations.py",
        source_tag="stacked",
        output_name="pks_stacked_augmentations.parquet",
        stats_name="pks_stacked_stats.json",
        skipped_name="pks_stacked_skipped.json",
        triplet_id_start=5_100_000,
        extra_args=("--max-augs", "4"),
    ),
    "sequential": ModeSpec(
        script="02f_generate_sequential_tailoring.py",
        source_tag="sequential",
        output_name="pks_sequential_augmentations.parquet",
        stats_name="pks_sequential_stats.json",
        skipped_name="pks_sequential_skipped.json",
        triplet_id_start=7_000_000,
        extra_args=(
            "--min-steps",
            "1",
            "--max-steps",
            "4",
            "--max-walks-per-core",
            "3",
            "--edit-weight-preset",
            "events",
        ),
    ),
}


def resolve_modes(raw: str) -> List[str]:
    key = raw.strip().lower()
    if key == "all":
        return list(ALL_MODES)
    if key == "biomimetic":
        return list(BIOMIMETIC_MODES)
    modes = [m.strip().lower() for m in raw.split(",") if m.strip()]
    unknown = [m for m in modes if m not in MODE_SPECS]
    if unknown:
        choices = ", ".join(ALL_MODES + ("all", "biomimetic"))
        raise ValueError(f"Unknown mode(s) {unknown!r}; choose: {choices}")
    return modes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run post-PKS tailoring augmentation generators (02–02f) from one CLI."
    )
    p.add_argument(
        "--library",
        type=str,
        choices=sorted(LIBRARY_INPUTS),
        default=None,
        help="Artificial core library (sets --input and default --output-dir under libraries/)",
    )
    p.add_argument(
        "--modes",
        type=str,
        default="doranet",
        help="Comma-separated modes, or 'all' / 'biomimetic' (default: doranet = JN rules only)",
    )
    p.add_argument(
        "--input",
        type=str,
        action="append",
        dest="inputs",
        help="PKS core SMILES file(s); repeat for multiple tiers",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(PROC),
        help="Directory for per-mode parquets and JSON sidecars",
    )
    p.add_argument("--limit", type=int, default=None, help="Cap cores per mode this run")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Pass --resume to biomimetic child scripts; DORAnet (02) auto-resumes from parquet",
    )
    p.add_argument("--seed", type=int, default=0, help="RNG seed (biomimetic modes)")
    p.add_argument(
        "--mpi-np",
        type=int,
        default=1,
        help="MPI ranks for doranet mode only (requires mpirun + mpi4py)",
    )
    p.add_argument(
        "--jn-ruleset",
        type=str,
        default="JN3604IMT",
        choices=("tailoring", "JN3604IMT", "JN1224MIN"),
        help="DORAnet ruleset (BioPKS default: JN3604IMT; promiscuous: JN1224MIN)",
    )
    p.add_argument(
        "--tier-a-gen",
        type=int,
        choices=[1, 2, 3, 4],
        default=None,
        help="Tier A 4–7 ext staged DORAnet run (implies --modes doranet; gen-specific parquet names)",
    )
    p.add_argument(
        "--doranet-gen",
        type=int,
        default=1,
        help="DORAnet generations when --modes includes doranet (overridden by --tier-a-gen)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="DORAnet MPI batch size (default 5000 for --tier-a-gen, else child script default)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print subprocess commands without running",
    )
    p.add_argument(
        "--run-summary",
        type=str,
        default=None,
        help="Write JSON summary of planned/completed runs (default: <output-dir>/post_pks_run_summary.json)",
    )
    return p.parse_args()


def _load_tier_a_launch_defaults() -> Dict[str, object]:
    if not TIER_A_MANIFEST.is_file():
        return {}
    manifest = json.loads(TIER_A_MANIFEST.read_text())
    return manifest.get("doranet_launch", manifest.get("generation_args", {}))


def _doranet_spec(args: argparse.Namespace) -> ModeSpec:
    base = MODE_SPECS["doranet"]
    if args.tier_a_gen is not None:
        gen = TIER_A_GEN_OUTPUTS[args.tier_a_gen]
        return ModeSpec(
            script=base.script,
            source_tag=base.source_tag,
            output_name=str(gen["parquet"]),
            stats_name=str(gen["stats"]),
            skipped_name=str(gen["skipped"]),
            triplet_id_start=int(gen["triplet_id_start"]),
            extra_args=(
                "--gen",
                str(args.tier_a_gen),
                "--max-augs",
                "6",
                "--ruleset",
                args.jn_ruleset,
            ),
        )

    ruleset_tag = args.jn_ruleset.lower().replace("_", "")
    gen = args.doranet_gen
    stem = f"pks_jn_{ruleset_tag}_gen{gen}"
    triplet_start = (
        LIBRARY_TRIPLET_ID_START.get(args.library, base.triplet_id_start)
        if args.library
        else base.triplet_id_start
    )
    return ModeSpec(
        script=base.script,
        source_tag=base.source_tag,
        output_name=f"{stem}_augmentations.parquet",
        stats_name=f"{stem}_stats.json",
        skipped_name=f"{stem}_skipped.json",
        triplet_id_start=triplet_start,
        extra_args=(
            "--gen",
            str(gen),
            "--max-augs",
            "6",
            "--ruleset",
            args.jn_ruleset,
        ),
    )


def _mpi_launcher() -> str:
    if os.environ.get("MPIRUN"):
        return os.environ["MPIRUN"]
    beside_python = Path(sys.executable).resolve().parent / "mpirun"
    if beside_python.is_file():
        return str(beside_python)
    return shutil.which("mpirun") or "mpirun"


def _child_paths(output_dir: Path, spec: ModeSpec) -> Dict[str, Path]:
    return {
        "output": output_dir / spec.output_name,
        "stats": output_dir / spec.stats_name,
        "skipped": output_dir / spec.skipped_name,
    }


def build_command(
    mode: str,
    spec: ModeSpec,
    inputs: Sequence[str],
    paths: Dict[str, Path],
    args: argparse.Namespace,
) -> List[str]:
    script = SCRIPT_DIR / spec.script
    if not script.is_file():
        raise FileNotFoundError(script)

    if mode == "doranet":
        mpi_bin = _mpi_launcher()
        if shutil.which(mpi_bin) is None and not Path(mpi_bin).is_file():
            raise RuntimeError(
                "doranet mode requires mpirun on PATH (set MPIRUN if needed). "
                "For single-core debugging, import 02 in a notebook instead."
            )
        cmd: List[str] = [
            mpi_bin,
            "-np",
            str(max(1, args.mpi_np)),
            sys.executable,
            str(script),
        ]
        extra = list(spec.extra_args)
        if "--gen" in extra and args.tier_a_gen is None:
            gi = extra.index("--gen")
            extra[gi + 1] = str(args.doranet_gen)
    else:
        cmd = [sys.executable, str(script)]

    for inp in inputs:
        cmd.extend(["--input", inp])
    cmd.extend(["--output", str(paths["output"])])
    cmd.extend(["--stats", str(paths["stats"])])
    cmd.extend(["--skipped", str(paths["skipped"])])
    cmd.extend(["--triplet-id-start", str(spec.triplet_id_start)])

    if mode != "doranet":
        cmd.extend(["--seed", str(args.seed)])
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    if args.resume and mode != "doranet":
        # 02_generate_PKS_augmentations.py always resumes from existing parquet/skipped.
        cmd.append("--resume")

    if mode == "doranet":
        cmd.extend(extra)
        batch = args.batch_size
        if batch is None and args.tier_a_gen is not None:
            launch = _load_tier_a_launch_defaults()
            batch = int(launch.get("batch_size", 5000))
        if batch is not None:
            cmd.extend(["--batch-size", str(batch)])
    else:
        cmd.extend(spec.extra_args)

    return cmd


def run_child(cmd: List[str], env: dict[str, str], dry_run: bool) -> int:
    print(" ".join(cmd), flush=True)
    if dry_run:
        return 0
    result = subprocess.run(cmd, cwd=str(SCRIPT_DIR), env=env)
    return int(result.returncode)


def main() -> int:
    args = parse_args()
    if args.tier_a_gen is not None:
        modes = ["doranet"]
        args.doranet_gen = args.tier_a_gen
        if args.mpi_np == 1:
            launch = _load_tier_a_launch_defaults()
            args.mpi_np = int(launch.get("mpi_np", 8))
        if args.batch_size is None:
            launch = _load_tier_a_launch_defaults()
            args.batch_size = int(launch.get("batch_size", 5000))
    else:
        modes = resolve_modes(args.modes)
    if args.library:
        if args.inputs is None:
            args.inputs = [LIBRARY_INPUTS[args.library]]
        if args.output_dir == str(PROC):
            args.output_dir = str(LIB_ROOT / args.library / "augmentations" / "jn")
    inputs = args.inputs or [DEFAULT_INPUT]
    for inp in inputs:
        if not Path(inp).is_file():
            raise FileNotFoundError(f"Input not found: {inp}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    root = PKG_ROOT.parent
    py_path = os.pathsep.join(
        [
            str(root / "RetroTideV2"),
            str(root / "doranet_ycMOD"),
            os.environ.get("PYTHONPATH", ""),
        ]
    ).strip(os.pathsep)
    env = os.environ.copy()
    env["PYTHONPATH"] = py_path

    summary_path = (
        Path(args.run_summary)
        if args.run_summary
        else output_dir / "post_pks_run_summary.json"
    )
    summary: dict = {
        "inputs": inputs,
        "output_dir": str(output_dir),
        "modes": modes,
        "runs": [],
    }

    exit_code = 0
    for mode in modes:
        spec = _doranet_spec(args) if mode == "doranet" else MODE_SPECS[mode]
        paths = _child_paths(output_dir, spec)
        entry = {
            "mode": mode,
            "script": spec.script,
            "source_tag": spec.source_tag,
            "paths": {k: str(v) for k, v in paths.items()},
            "jn_rules": mode == "doranet",
            "jn_ruleset": args.jn_ruleset if mode == "doranet" else None,
        }
        try:
            cmd = build_command(mode, spec, inputs, paths, args)
            entry["command"] = " ".join(cmd)
            rc = run_child(cmd, env, args.dry_run)
            entry["returncode"] = rc
            if rc != 0:
                entry["status"] = "failed"
                exit_code = rc
                summary["runs"].append(entry)
                print(f"[{mode}] failed with exit code {rc}", flush=True)
                break
            entry["status"] = "dry_run" if args.dry_run else "ok"
        except (FileNotFoundError, RuntimeError) as exc:
            entry["status"] = "error"
            entry["error"] = str(exc)
            exit_code = 1
            summary["runs"].append(entry)
            print(f"[{mode}] {exc}", flush=True)
            break
        summary["runs"].append(entry)

    if not args.dry_run:
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote run summary -> {summary_path}", flush=True)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
