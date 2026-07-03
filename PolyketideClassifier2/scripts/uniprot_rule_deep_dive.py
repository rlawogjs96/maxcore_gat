#!/usr/bin/env python3
"""
Deep-dive JN whitelist rule evidence by resolving rule numbers to UniProt records.

This script asks a narrower question than the bulk augmentation pipeline:
"Do the UniProt IDs linked to this JN rule look like PKS/secondary-metabolism
tailoring enzymes when checked against live UniProt annotations?"

By default it avoids scraping every Comments-column ID. Use --all only when you
intentionally want a broad network-bound audit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RULES = (
    SCRIPT_DIR
    / ".."
    / "data"
    / "processed"
    / "JN3604IMT_whitelist_site_filtered_v1_rules.tsv"
).resolve()
DEFAULT_AUDIT = (
    SCRIPT_DIR
    / ".."
    / "data"
    / "processed"
    / "JN3604IMT_whitelist_site_filtered_v1_uniprot_audit.tsv"
).resolve()

PKS_SUPPORT_TERMS = (
    "polyketide",
    "type i pks",
    "type ii pks",
    "pks",
    "erythromycin",
    "tetracenomycin",
    "elloramycin",
    "rhodomycin",
    "daunorubicin",
    "aklavinone",
    "mycinamicin",
    "neocarzinostatin",
    "anthracycline",
    "macrolide",
    "antibiotic biosynthesis",
    "biosynthetic gene cluster",
    "gene cluster",
)

NON_PKS_CONTEXT_TERMS = (
    "phenylpropanoid",
    "lignin",
    "caffeoyl-coa",
    "primary metabolism",
    "aromatic compound degradation",
    "amino-acid metabolism",
    "carbohydrate metabolism",
    "fatty acid degradation",
    "sphingolipid",
    "corrin",
)

REACTION_TERMS = (
    "methyltransferase",
    "o-methyltransferase",
    "hydroxylase",
    "monooxygenase",
    "oxidoreductase",
    "reductase",
    "glycosyltransferase",
    "acyltransferase",
    "decarboxylase",
)

UNIPROT_ID_RE = re.compile(r"^[A-Z0-9]{6,10}$")


@dataclass
class UniProtDeepDive:
    rule: str
    parent_rule: str
    uniprot_id: str
    url: str
    protein_name: str
    organism: str
    ec: str
    keywords: str
    function: str
    catalytic_activity: str
    pathway: str
    pks_hits: str
    non_pks_hits: str
    reaction_hits: str
    direct_uniprot_class: str
    fetch_status: str


def parse_comment_ids(value: Any) -> list[str]:
    ids: list[str] = []
    for token in str(value or "").split(";"):
        token = token.strip()
        if UNIPROT_ID_RE.match(token):
            ids.append(token)
    return ids


def first_text(value: Any) -> str:
    if not value:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if "value" in value:
            return str(value["value"])
        if "texts" in value:
            return " | ".join(first_text(item) for item in value["texts"])
    return ""


def comment_texts(record: dict[str, Any], comment_type: str) -> list[str]:
    texts: list[str] = []
    for comment in record.get("comments", []) or []:
        if comment.get("commentType") != comment_type:
            continue
        parts: list[str] = []
        for key in ("texts", "reaction", "note"):
            if key not in comment:
                continue
            value = comment[key]
            if isinstance(value, list):
                parts.extend(first_text(item) for item in value)
            else:
                parts.append(first_text(value))
        for reaction in comment.get("reactions", []) or []:
            parts.append(reaction.get("name", ""))
            parts.extend(
                xref.get("id", "")
                for xref in reaction.get("reactionCrossReferences", []) or []
            )
        joined = " | ".join(part for part in parts if part)
        if joined:
            texts.append(joined)
    return texts


def protein_name(record: dict[str, Any]) -> str:
    description = record.get("proteinDescription", {}) or {}
    names: list[str] = []
    recommended = description.get("recommendedName", {}) or {}
    if "fullName" in recommended:
        names.append(first_text(recommended["fullName"]))
    for submitted in description.get("submissionNames", []) or []:
        if "fullName" in submitted:
            names.append(first_text(submitted["fullName"]))
    for alternative in description.get("alternativeNames", []) or []:
        if "fullName" in alternative:
            names.append(first_text(alternative["fullName"]))
    return "; ".join(dict.fromkeys(name for name in names if name))


def ec_numbers(record: dict[str, Any]) -> list[str]:
    found: list[str] = []
    stack: list[Any] = [record.get("proteinDescription", {})]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if "ecNumbers" in item:
                found.extend(ec.get("value", "") for ec in item["ecNumbers"])
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return sorted(set(ec for ec in found if ec))


def keywords(record: dict[str, Any]) -> list[str]:
    return [kw.get("name", "") for kw in record.get("keywords", []) or [] if kw.get("name")]


def fetch_uniprot_json(uniprot_id: str, timeout: int = 30) -> dict[str, Any]:
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
    request = Request(url, headers={"User-Agent": "MaxCore-GAT-UniProt-rule-deep-dive/1.0"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def classify_direct_uniprot_text(record: dict[str, Any]) -> tuple[str, list[str], list[str], list[str]]:
    text = "\n".join(
        [
            protein_name(record),
            " ".join(ec_numbers(record)),
            record.get("organism", {}).get("scientificName", ""),
            " ".join(keywords(record)),
            " ".join(comment_texts(record, "FUNCTION")),
            " ".join(comment_texts(record, "CATALYTIC ACTIVITY")),
            " ".join(comment_texts(record, "PATHWAY")),
        ]
    ).lower()

    pks_hits = [term for term in PKS_SUPPORT_TERMS if term in text]
    non_pks_hits = [term for term in NON_PKS_CONTEXT_TERMS if term in text]
    reaction_hits = [term for term in REACTION_TERMS if term in text]

    if pks_hits and reaction_hits:
        classification = "PKS_SUPPORTED"
    elif pks_hits:
        classification = "PKS_CONTEXT_REACTION_UNCLEAR"
    elif non_pks_hits and reaction_hits:
        classification = "NON_PKS_REACTION_COMPATIBLE"
    elif reaction_hits:
        classification = "REACTION_COMPATIBLE_ONLY"
    elif non_pks_hits:
        classification = "NON_PKS_CONTEXT"
    else:
        classification = "INSUFFICIENT_UNIPROT_EVIDENCE"
    return classification, pks_hits, non_pks_hits, reaction_hits


def build_rule_id_pairs(
    rules: pd.DataFrame,
    audit: pd.DataFrame | None,
    selected_rules: set[str] | None,
    selected_ids: set[str] | None,
    evidence: str,
    max_ids_per_rule: int,
    include_all: bool,
) -> list[tuple[str, str, str]]:
    rules = rules.copy()
    rules["parent_rule"] = rules["Name"].astype(str).str.split("_").str[0]
    pairs: list[tuple[str, str, str]] = []

    if audit is not None and evidence != "comments":
        audited = audit.copy()
        if selected_rules:
            audited = audited[audited["rule"].isin(selected_rules)]
        if selected_ids:
            audited = audited[audited["uniprot_id"].isin(selected_ids)]
        if evidence == "high":
            audited = audited[audited["final_plausibility"].eq("HIGH")]
        elif evidence == "pks":
            audited = audited[
                audited["final_plausibility"].eq("HIGH")
                | audited["bgc_class"].isin(["PKS BGC", "Hybrid BGC"])
                | (audited["L1"].eq("PASS") & audited["L2"].eq("PASS") & audited["L3"].eq("PASS"))
            ]
        elif evidence == "low":
            audited = audited[audited["final_plausibility"].eq("LOW")]

        for rule, sub in audited.groupby("rule", sort=True):
            parent = str(sub["parent_rule"].iloc[0])
            for uid in sub["uniprot_id"].drop_duplicates().head(max_ids_per_rule):
                pairs.append((str(rule), parent, str(uid)))

    if include_all or evidence == "comments":
        for _, row in rules.iterrows():
            rule = str(row["Name"])
            if selected_rules and rule not in selected_rules:
                continue
            ids = parse_comment_ids(row.get("Comments", ""))
            if selected_ids:
                ids = [uid for uid in ids if uid in selected_ids]
            for uid in ids[:max_ids_per_rule]:
                pairs.append((rule, str(row["parent_rule"]), uid))

    # Preserve order while deduplicating.
    seen: set[tuple[str, str, str]] = set()
    unique_pairs: list[tuple[str, str, str]] = []
    for pair in pairs:
        if pair in seen:
            continue
        seen.add(pair)
        unique_pairs.append(pair)
    return unique_pairs


def deep_dive_pair(rule: str, parent_rule: str, uniprot_id: str, sleep_s: float) -> UniProtDeepDive:
    url = f"https://www.uniprot.org/uniprotkb/{uniprot_id}/entry"
    try:
        record = fetch_uniprot_json(uniprot_id)
        classification, pks_hits, non_pks_hits, reaction_hits = classify_direct_uniprot_text(record)
        result = UniProtDeepDive(
            rule=rule,
            parent_rule=parent_rule,
            uniprot_id=uniprot_id,
            url=url,
            protein_name=protein_name(record),
            organism=record.get("organism", {}).get("scientificName", ""),
            ec=";".join(ec_numbers(record)),
            keywords=";".join(keywords(record)),
            function=" | ".join(comment_texts(record, "FUNCTION")),
            catalytic_activity=" | ".join(comment_texts(record, "CATALYTIC ACTIVITY")),
            pathway=" | ".join(comment_texts(record, "PATHWAY")),
            pks_hits=";".join(pks_hits),
            non_pks_hits=";".join(non_pks_hits),
            reaction_hits=";".join(reaction_hits),
            direct_uniprot_class=classification,
            fetch_status="ok",
        )
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        result = UniProtDeepDive(
            rule=rule,
            parent_rule=parent_rule,
            uniprot_id=uniprot_id,
            url=url,
            protein_name="",
            organism="",
            ec="",
            keywords="",
            function="",
            catalytic_activity="",
            pathway="",
            pks_hits="",
            non_pks_hits="",
            reaction_hits="",
            direct_uniprot_class="FETCH_FAILED",
            fetch_status=repr(exc),
        )
    if sleep_s:
        time.sleep(sleep_s)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--rule", action="append", help="Specific rule name, e.g. rule0011_01")
    parser.add_argument("--uniprot-id", action="append", help="Specific UniProt accession")
    parser.add_argument(
        "--evidence",
        choices=["high", "pks", "low", "comments"],
        default="pks",
        help="Which audit/comment IDs to inspect by default.",
    )
    parser.add_argument("--max-ids-per-rule", type=int, default=5)
    parser.add_argument("--all", action="store_true", help="Also include raw Comments-column IDs.")
    parser.add_argument("--sleep", type=float, default=0.1, help="Delay between UniProt requests.")
    parser.add_argument("--out-tsv", type=Path, help="Optional TSV output path.")
    parser.add_argument("--out-json", type=Path, help="Optional JSON output path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rules = pd.read_csv(args.rules, sep="\t").fillna("")
    audit = pd.read_csv(args.audit, sep="\t").fillna("") if args.audit.exists() else None
    selected_rules = set(args.rule or []) or None
    selected_ids = set(args.uniprot_id or []) or None

    pairs = build_rule_id_pairs(
        rules=rules,
        audit=audit,
        selected_rules=selected_rules,
        selected_ids=selected_ids,
        evidence=args.evidence,
        max_ids_per_rule=args.max_ids_per_rule,
        include_all=args.all,
    )
    if not pairs:
        print("No rule-UniProt pairs selected.", file=sys.stderr)
        return 1

    rows = [deep_dive_pair(rule, parent, uid, args.sleep) for rule, parent, uid in pairs]
    out = pd.DataFrame([row.__dict__ for row in rows])

    summary = {
        "n_pairs": int(len(out)),
        "class_counts": out["direct_uniprot_class"].value_counts(dropna=False).to_dict(),
        "rule_class_counts": out.groupby("rule")["direct_uniprot_class"]
        .value_counts(dropna=False)
        .unstack(fill_value=0)
        .to_dict(orient="index"),
    }
    print(json.dumps(summary, indent=2))
    print()
    display_cols = [
        "rule",
        "parent_rule",
        "uniprot_id",
        "direct_uniprot_class",
        "protein_name",
        "organism",
        "ec",
        "pks_hits",
        "non_pks_hits",
        "reaction_hits",
        "url",
    ]
    print(out[display_cols].to_string(index=False, max_colwidth=80))

    if args.out_tsv:
        args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out_tsv, sep="\t", index=False)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"summary": summary, "rows": out.to_dict("records")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
