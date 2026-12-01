#!/usr/bin/env python3
"""Frozen cascade sensitivity to the later block's registered role-family components."""
import argparse
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path


ROOT=Path(__file__).resolve().parent
LOCKED_AGGREGATE="e8df049011915cada1f41176732017140ad5457cf8fde0545e5cdb72bc46d75f"
LOCKED_SELECTION="abb3bd4a8c874a160a8233977bf17ce51e4df6da1f6bf7f5df32b65986b0a314"


def totals(rows):
    n=len(rows)
    result={"pairs":n,"cascade_correct":sum(r["correct"] for r in rows),"dense_correct":sum(r["dense"] for r in rows),
            "lexical_correct":sum(r["lexical"] for r in rows),"dense_calls":sum(r["dense_calls"] for r in rows)}
    assert n>0
    result["dense_call_fraction"]=result["dense_calls"]/(4*n)
    for ref in ("dense","lexical"):
        result["cascade_delta_vs_"+ref+"_pp"]=100*(result["cascade_correct"]-result[ref+"_correct"])/n
    return result


def main(output):
    spec=importlib.util.spec_from_file_location("frozen_cascade",ROOT/"cascade.py")
    cascade=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cascade)
    _,_,lex,_=cascade.apis()
    assert lex.digest(ROOT/"aggregate-receipt.json")==LOCKED_AGGREGATE
    assert lex.digest(ROOT/"early-selection.json")==LOCKED_SELECTION
    chosen=lex.read(ROOT/"early-selection.json")
    assert chosen["positive_label_blocks_opened"]==["discovery"]
    rule=chosen["choice_by_discovery_dense_budget_percentage"]["50"]["rule"]
    frozen=lex.read(ROOT/"aggregate-receipt.json")["frontier_for_early_frozen_budget_choices"]["50"]["later_descriptive"]
    values,cases=cascade.load_block(lex,"late_role_purged")
    rows,_,_=cascade.summarize(values,cases,rule)
    assigned=cascade.paired_component_indices(cases)
    groups=defaultdict(list)
    for row in rows:
        groups[assigned[row["case"]]].append(row)
    summary=totals(rows)
    assert len(groups)==21 and summary["pairs"]==80 and summary["cascade_correct"]==frozen["strict_both_roles_both_dates"]
    assert summary["dense_calls"]==frozen["dense_calls"]
    top=max(len(group) for group in groups.values())
    biggest=[key for key,group in groups.items() if len(group)==top]
    assert top==46 and len(biggest)==1
    inside=groups[biggest[0]]
    rest=[row for key,group in groups.items() if key not in biggest for row in group]
    dropped=[totals([row for key,group in groups.items() if key!=deleted for row in group]) for deleted in groups]
    lex.write_new(output,{"protocol":"kam-ld06-debian-balanced-cascade-component-influence-v1",
        "code_sha256":lex.digest(Path(__file__)),"parent_aggregate_sha256":LOCKED_AGGREGATE,"frozen_selection_sha256":LOCKED_SELECTION,
        "registered_component_size_histogram":dict(Counter(map(str,map(len,groups.values())))),
        "overall_later_block":summary,"largest_component_only":totals(inside),"excluding_largest_component":totals(rest),
        "leave_one_component_out_fixed_policy":{key:{"min":min(r[key] for r in dropped),"max":max(r[key] for r in dropped)}
       for key in ("cascade_delta_vs_dense_pp","cascade_delta_vs_lexical_pp","dense_call_fraction")},
        "scope":"Post hoc influence diagnostics for the already selected rule. No threshold changes, additional model calls, or independent publication blocks. Wider writer overlap remains outside the role-family components."})


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"cluster-sensitivity.json")
    main(p.parse_args().output)
