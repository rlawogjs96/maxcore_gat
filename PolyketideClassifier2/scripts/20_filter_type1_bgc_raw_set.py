"""
Filter raw_set.csv to cis-AT Type I modular PKS BGCs whose modules use only
allowed domain tokens: KS, AT, DH, ER, KR, ACP, TE.

Removes BGCs with NRPS / hybrid domains (PCP, A, C, CAL, R, E, MT, etc.).

Writes:
  - Overwrites ../raw_set.csv (filtered rows only) when --apply is set
  - ../../raw_set_type1_manifest.json (kept / removed BGC lists)
  - ../../raw_set_excluded_bgc.csv (full rows for removed BGCs) unless --apply-only

Usage (from PolyketideClassifier/scripts):
  python 20_filter_type1_bgc_raw_set.py              # dry-run stats
  python 20_filter_type1_bgc_raw_set.py --apply      # write filtered raw_set.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Set, Tuple

import pandas as pd

ALLOWED_DOMAINS: Set[str] = {"KS", "AT", "DH", "ER", "KR", "ACP", "TE"}

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "raw_set.csv"
DEFAULT_BACKUP = ROOT / "raw_set.csv.bak"
EXCLUDED_OUT = ROOT / "raw_set_excluded_bgc.csv"
MANIFEST_OUT = ROOT / "raw_set_type1_manifest.json"


def parse_domains(domains_field: str) -> Set[str]:
    if pd.isna(domains_field) or not str(domains_field).strip():
        return set()
    return {part.strip() for part in str(domains_field).split(",") if part.strip()}


def bgc_domain_extra(bgc_id: str, module_rows: pd.DataFrame) -> Set[str]:
    extras: Set[str] = set()
    sub = module_rows[module_rows["bgc_id"] == bgc_id]
    for domains_field in sub["domains"]:
        doms = parse_domains(domains_field)
        extras |= doms - ALLOWED_DOMAINS
    return extras


def classify_bgcs(df: pd.DataFrame) -> Tuple[Set[str], Dict[str, Set[str]]]:
    module_rows = df[df["module_num"] >= 0]
    all_bgcs = set(df["bgc_id"].unique())
    removed: Dict[str, Set[str]] = {}
    kept: Set[str] = set()
    for bgc_id in sorted(all_bgcs):
        extra = bgc_domain_extra(bgc_id, module_rows)
        if extra:
            removed[bgc_id] = extra
        else:
            kept.add(bgc_id)
    return kept, removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter raw_set.csv to Type I PKS domain whitelist")
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--apply", action="store_true", help="Write filtered CSV to --input path")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    n_bgcs_before = df["bgc_id"].nunique()
    n_rows_before = len(df)

    kept, removed = classify_bgcs(df)
    filtered = df[df["bgc_id"].isin(kept)].copy()

    print("=" * 60)
    print("Type I PKS domain filter (KS, AT, DH, ER, KR, ACP, TE only)")
    print("=" * 60)
    print(f"Input:              {args.input}")
    print(f"BGCs before:        {n_bgcs_before}")
    print(f"BGCs kept:          {len(kept)}")
    print(f"BGCs removed:       {len(removed)}")
    print(f"Rows before/after:  {n_rows_before} -> {len(filtered)}")

    if removed:
        print("\nRemoved BGCs (domain tokens outside whitelist):")
        for bgc_id in sorted(removed.keys())[:15]:
            name = df.loc[df["bgc_id"] == bgc_id, "cluster_name"].iloc[0]
            print(f"  {bgc_id}  {name}: {sorted(removed[bgc_id])}")
        if len(removed) > 15:
            print(f"  ... and {len(removed) - 15} more")

    manifest = {
        "allowed_domains": sorted(ALLOWED_DOMAINS),
        "bgcs_kept": sorted(kept),
        "bgcs_removed": {k: sorted(v) for k, v in sorted(removed.items())},
        "n_bgcs_kept": len(kept),
        "n_bgcs_removed": len(removed),
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote manifest: {MANIFEST_OUT}")

    excluded_df = df[df["bgc_id"].isin(removed.keys())]
    excluded_df.to_csv(EXCLUDED_OUT, index=False)
    print(f"Wrote excluded rows: {EXCLUDED_OUT} ({len(excluded_df)} rows)")

    if args.apply:
        if not DEFAULT_BACKUP.exists():
            df.to_csv(DEFAULT_BACKUP, index=False)
            print(f"Backup created: {DEFAULT_BACKUP}")
        filtered.to_csv(args.input, index=False)
        print(f"Applied filter -> {args.input}")
    else:
        print("\nDry run only. Re-run with --apply to overwrite raw_set.csv.")


if __name__ == "__main__":
    main()
