#!/usr/bin/env python3
"""Count disjoint Natural Questions native-answerability pairs after prior experiments."""

from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from audit_kam_natural_data import digest, stable
from audit_kam_natural_questions_answerability import UPPER, balance_count, by_band, match, scan
from audit_kam_qasper_open_answer import fit_exclusions
from eval_kam_squad_answerability_transfer import LABELS
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_qasper_sufficiency import read


PROTOCOL = "kam-nq-native-abstention-later-capacity-v1"
BANDS = ((256,2048),(2048,4096),(4096,UPPER))
TOLERANCES = (16,32,64,128)
ALLOCATIONS = {"calibration":(32,20,48),"test":(32,16,48)}


def maximum_balanced(supported, missing, tolerance):
    """Find a maximum matching with equal opposite signs and an even tie count."""
    missing = sorted(missing,key=lambda r:(r["input_tokens"],r["rank"]))
    lengths = [r["input_tokens"] for r in missing]
    edges = []
    for i,row in enumerate(supported):
        length = row["input_tokens"]
        for j in range(bisect_left(lengths,length-tolerance),bisect_right(lengths,length+tolerance)):
            delta = lengths[j]-length
            edges.append((i,j,(delta>0)-(delta<0)))
    if not edges:
        return {"maximum":0,"cardinality_upper_bound":0,"opposite_sign_pairs_each":0,"zero_pairs":0,"allowed_edges":0}, []
    n, m = len(supported),len(missing)
    rank = n+m
    dim = len(edges)+1
    row_indices, columns, coefficients = [], [], []
    for col,(i,j,sign) in enumerate(edges):
        row_indices.extend((i,n+j,rank if sign else rank+1))
        columns.extend((col,col,col))
        coefficients.extend((1,1,sign or 1))
    row_indices.append(rank+1)
    columns.append(dim-1)
    coefficients.append(-2)
    matrix = coo_array((np.array(coefficients,dtype=float),(row_indices,columns)),shape=(rank+2,dim)).tocsc()
    objective = np.array([-1.]*(dim-1)+[0.])
    lo = np.array([0.] * dim)
    hi = np.array([1.]*(dim-1)+[min(n,m)//2])
    constraint = LinearConstraint(matrix,np.array([0.]*(rank+2)),np.array([1.]*rank+[0.,0.]))
    answer = milp(objective,integrality=np.ones(dim),bounds=Bounds(lo,hi),constraints=constraint,
                  options={"mip_rel_gap":0.0,"time_limit":45.0})
    if answer.x is None:
        raise RuntimeError(f"Balanced matching returned no incumbent: {answer.message}")
    rounded = np.rint(answer.x).astype(int)
    assert np.max(np.abs(rounded-answer.x)) <= 1e-5
    chosen = [edge for edge,keep in zip(edges,rounded[:-1],strict=True) if keep]
    signs = Counter(sign for _,_,sign in chosen)
    count = len(chosen)
    assert count == len({i for i,_,_ in chosen}) == len({j for _,j,_ in chosen})
    assert signs[1] == signs[-1] and signs[0] == 2*rounded[-1]
    assert all(abs(missing[j]["input_tokens"]-supported[i]["input_tokens"])<=tolerance for i,j,_ in chosen)
    upper = int(np.floor(-answer.mip_dual_bound + 1e-5))
    upper -= upper % 2
    assert count <= upper
    report = {"maximum" if upper == count else "certified_feasible":count,"cardinality_upper_bound":upper,
        "opposite_sign_pairs_each":signs[1],"zero_pairs":signs[0],"allowed_edges":len(edges),"solver_status":int(answer.status)}
    return report, [{"supported":supported[i],"unanswerable":missing[j],
        "length_difference":missing[j]["input_tokens"]-supported[i]["input_tokens"]} for i,j,_ in chosen]


def freeze_panels(selected, destination, capacity_receipt):
    def pair_key(pair):
        return stable(PROTOCOL+pair["supported"]["id"]+pair["unanswerable"]["id"])

    panels = {key:[] for key in ALLOCATIONS}
    for index, band in enumerate(BANDS):
        pool = sorted(selected[band],key=pair_key)
        by_sign = {k:[row for row in pool if (row["length_difference"] > 0)-(row["length_difference"] < 0) == k]
                   for k in (-1,0,1)}
        blocks = list(zip(by_sign[-1],by_sign[1],strict=True)) + list(zip(by_sign[0][::2],by_sign[0][1::2],strict=True))
        blocks.sort(key=lambda p:stable(pair_key(p[0])+pair_key(p[1])))
        cursor = 0
        for phase,allocation in ALLOCATIONS.items():
            count = allocation[index]
            assert count % 2 == 0 and cursor+count//2 <= len(blocks)
            chunk = [pair for block in blocks[cursor:cursor+count//2] for pair in block]
            assert sum(x["length_difference"]>0 for x in chunk) == sum(x["length_difference"]<0 for x in chunk)
            assert all(abs(x["length_difference"]) <= 32 for x in chunk)
            panels[phase].extend(chunk)
            cursor += count//2
    seen = [r[key] for rows in panels.values() for r in rows for key in LABELS]
    for field in ("id","title_sha256","question_sha256","input_sha256"):
        assert len({r[field] for r in seen}) == len(seen)
    for phase,rows in panels.items():
        assert len(rows) == sum(ALLOCATIONS[phase])
        rows.sort(key=lambda r:(max(r[key]["input_tokens"] for key in LABELS),r["supported"]["id"]))
        manifest, fixture = (destination/f"nq-native-{phase}{suffix}" for suffix in (
            "-manifest.json", ".sealed.json" if phase == "test" else ".json"))
        write_json(fixture,rows)
        public = [r | {key:{k:v for k,v in r[key].items() if k not in ("ids","answers","rank")} for key in LABELS} for r in rows]
        write_json(manifest,{"protocol":PROTOCOL,"split":phase,"allocation":ALLOCATIONS[phase],
            "capacity_audit_sha256":digest(capacity_receipt),"raw_sha256":digest(fixture),"pairs":public})


def capacity(args):
    test, cal, reloc, wide, blind = (read(getattr(args,k)) for k in ("test","calibration","relocation","wide","blind"))
    assert cal["reserved_test_manifest_sha256"] == digest(args.test)
    assert reloc["reserved_sha256"]["calibration"] == digest(args.calibration)
    assert wide["reserved_sha256"]["relocation"] == digest(args.relocation)
    assert blind["reserved_sha256"]["wide"] == digest(args.wide)
    tokenizer, locked = load_locked_tokenizer(args.model)
    for key, source in (("evidence_fit",args.evidence),("generation_fit",args.generation),
                        ("musique",args.musique),("squad",args.squad),("tokenizer",locked)):
        assert digest(source) == test["sha256"][key]
    expected = {key:source["sha256"] for key,source in test["sources"].items()} | wide["sources"]
    assert len(args.source) == len(expected) and {p.name for p in args.source} == set(expected)
    used = [pair[k] for study in (test,cal) for pair in study["pairs"] for k in LABELS]
    used += [row for study in (reloc,wide,blind) for row in study["cases"]]
    title, query = fit_exclusions(args.evidence,args.generation,args.musique)
    for pair in read(args.squad)["pairs"]:
        title.add(pair["title_sha256"])
        query.update(pair[k]["surface_sha256"] for k in LABELS)
    title.update(r["title_sha256"] for r in used)
    query.update(r["question_sha256"] for r in used)
    used_id = {r["id"] for r in used}
    used_token = {r.get("input_sha256",r.get("original_sha256")) for r in used}
    assert None not in used_token and len(used_token) == len(used_id) == len(used)

    staged, receipts, duplicates = [], {}, Counter()
    for file in args.source:
        assert digest(file) == expected[file.name]
        rows, scan_counts = scan(file,tokenizer,title,query,args.freeze_dir is not None)
        receipts[file.name] = {"source_sha256":expected[file.name],"audit":dict(scan_counts)}
        staged.extend(row for row in rows if row["id"] not in used_id and row["input_sha256"] not in used_token)
        duplicates["reserved_id_or_token_hash"] += len(rows) - sum(
            r["id"] not in used_id and r["input_sha256"] not in used_token for r in rows)
    keys = ("id","title_sha256","question_sha256","input_sha256")
    seen, selected = {key:set() for key in keys}, []
    for row in sorted(staged,key=lambda r:stable(PROTOCOL+r["id"])):
        overlap = [k for k in keys if row[k] in seen[k]]
        if overlap:
            duplicates.update(overlap)
            continue
        result = row | {"rank":stable(PROTOCOL+row["id"])}
        selected.append(result)
        for key in keys:
            seen[key].add(row[key])
    reports, candidates = {}, {}
    for low,high in BANDS:
        groups = by_band(selected,low,high)
        counts = {}
        for tol in TOLERANCES:
            pairs = match(*groups.values(),tol)
            signs = Counter((delta>0)-(delta<0) for _,_,delta in pairs)
            optimized, complete = maximum_balanced(*groups.values(),tol)
            if tol == 32:
                candidates[(low,high)] = complete
            counts[tol] = {"unbalanced_maximum_given_unique_rows":len(pairs),"constructive_sign_balanced":balance_count(pairs),
                "signed_native_minus_supported_counts":dict(signs),"balanced_optimization":optimized}
        reports[f"{low+1}-{high}"] = {"eligible":{key:len(value) for key,value in groups.items()},"matches":counts}
    long = tuple(reports.values())[1:]
    overall = {}
    for tol in TOLERANCES:
        greedy = [v["matches"][tol]["constructive_sign_balanced"] for v in long]
        optimized = [v["matches"][tol]["balanced_optimization"] for v in long]
        feasible = [x.get("maximum",x.get("certified_feasible")) for x in optimized]
        overall[tol] = {"long_context_constructive_total":sum(greedy),"long_context_equal_band_constructive_total":2*min(greedy),
            "long_context_optimized_feasible":sum(feasible),"long_context_equal_band_optimized_feasible":2*min(feasible),
            "long_context_optimized_upper":sum(x.get("cardinality_upper_bound",0) for x in optimized)}
    output = {"protocol":PROTOCOL,"independent_title_pool":len(selected),"known_reserved_nq_articles":len(used),
        "scan_sources":receipts,"duplicate_flags":dict(duplicates),"bands":reports,"after_2k":overall,
        "excluded_sha256":{k:digest(getattr(args,k)) for k in ("test","calibration","relocation","wide","blind","squad")}}
    write_json(args.output,output)
    if args.freeze_dir is not None:
        freeze_panels(candidates,args.freeze_dir,args.output)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("test","calibration","relocation","wide","blind","model","evidence","generation","musique","squad","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--source",type=Path,nargs=5,required=True)
    cli.add_argument("--freeze-dir",type=Path)
    args=cli.parse_args()
    capacity(args)
