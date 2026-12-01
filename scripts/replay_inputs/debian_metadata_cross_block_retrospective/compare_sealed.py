#!/usr/bin/env python3
"""Read already sealed rankings and candidate views for CPU-only two-block diagnostics."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import lzma
from pathlib import Path
from statistics import median


ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
DISC=BASE/"debian_metadata_augmented_scout"
LATE=BASE/"debian_metadata_last_pair_identical_merge"
BODY=BASE/"debian_development_body_lexical_scout"
ARMS=("lexical","dense","hybrid")
INTERFACES=("synopsis","metadata")
STATES=("rescue","loss","stable_hit","stable_miss")
FIELDS=("Package","Source","Section","Provides")
DEPTHS=(64,128)
BLOCK_PINS={
    "discovery":{"aggregate":"d0d7a60e3a69737601dde3968c5372094e05b6f49058c5c6099c8128ba5b0c4f",
                 "rank":"3db35bfc7bca813519ffbef853e8d32d3f0d724b98bf0c02d34e56ec2e907efc"},
    "late_role_purged":{"aggregate":"df5f9d96943bc2c2bdc8af069d5f24aeeef53a467bcfcfab5f60233096737ec3",
                        "rank":"72328a9ae990366eb203ad0dcc1565b8c610f58ba4b783afe2d67464da3b8119"},
}


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rectangle_counts(cons,labels,records,depth):
    n=len(labels)
    out=Counter()
    widths=[]
    for row in labels:
        early,late=row["pair"]
        hits=[]
        paired=[]
        for view in (early,late):
            record=records[view["body"]]
            chosen=[set(record[side][method][:depth]) for side,method in cons]
            assert all(len(picked)==depth for picked in chosen)
            union=set.union(*chosen)
            widths.append(len(union))
            hits.append(view["target"] in union)
            paired.append([view["target"] in candidates for candidates in chosen])
        out["early"]+=hits[0]
        out["late"]+=hits[1]
        out["joint"]+=all(hits)
        single=any(a and b for a,b in zip(*paired,strict=True))
        out["any_one_whole_arm_joint"]+=single
        out["needs_mixing_at_different_dates"]+=all(hits) and not single
    assert len(widths)==2*n and all(depth<=w<=len(cons)*depth for w in widths)
    return {"pairs":n,"recall_counts":out,"actual_width":{"min":min(widths),"median":median(widths),"max":max(widths),
                 "maximum_theoretical":len(cons)*depth}}


def changed(old,new):
    if new:
        return "stable_hit" if old else "rescue"
    return "loss" if old else "stable_miss"


def hit(row,records,side,method,k):
    return all(view["target"] in records[view["body"]][side][method][:k] for view in row["pair"])


def change_matrix(labels,records,k):
    cells=Counter()
    for row in labels:
        states=[changed(hit(row,records,"synopsis",arm,k),hit(row,records,"metadata",arm,k)) for arm in ("dense","hybrid")]
        cells[tuple(states)]+=1
    n=len(labels)
    matrix={dense:{hybrid:cells[dense,hybrid] for hybrid in STATES} for dense in STATES}
    assert sum(sum(row.values()) for row in matrix.values())==n
    return {"pairs":n,"rows_are_dense_and_columns_hybrid":matrix,
        "both_rescue":cells["rescue","rescue"],"both_loss":cells["loss","loss"],
        "rescue_only_dense":sum(cells["rescue",h] for h in STATES if h!="rescue"),
        "rescue_only_hybrid":sum(cells[d,"rescue"] for d in STATES if d!="rescue"),
        "loss_only_dense":sum(cells["loss",h] for h in STATES if h!="loss"),
        "loss_only_hybrid":sum(cells[d,"loss"] for d in STATES if d!="loss"),
        "opposite_change":cells["rescue","loss"]+cells["loss","rescue"]}


def infer_visible(lex,base,roster,archives,original,metadata,typed,pin):
    path=archives/"indexes"/(pin["sha256"]+".xz")
    assert path.stat().st_size==pin["bytes"] and lex.digest(path)==pin["sha256"]
    active={}
    with lzma.open(path,"rb") as incoming:
        raw=incoming.read()
    for stanza in raw.split(b"\n\n"):
        pairs=base.PACKAGES.findall(stanza)
        fields=dict(pairs)
        if fields.get(b"Architecture")!=b"amd64":
            continue
        assert len(fields)==len(pairs)
        address=typed[fields[b"Package"].decode("ascii")]
        additions=base.fields_for_row(fields,roster)
        synopsis=roster.lexical_tokens(fields.get(b"Description",b""))
        assert original[address]==[list(synopsis)]
        exact=(*synopsis,*(token for versions in additions for token in versions))[:128]
        assert metadata[address]==[list(exact)]
        active_row=tuple(bool(tokens) for tokens in additions)
        assert active.setdefault(address,active_row)==active_row
    assert set(active)==set(original)==set(metadata)==set(typed.values())
    return active


def field_availability(records,labels,available):
    report={}
    for i,field in enumerate(FIELDS):
        slices={"both_cutoffs":[],"one_cutoff":[],"neither_cutoff":[]}
        for row in labels:
            count=sum(available[view["capture"]][view["target"]][i] for view in row["pair"])
            key=("neither_cutoff","one_cutoff","both_cutoffs")[count]
            slices[key].append(row)
        out={}
        for group,items in slices.items():
            breakdown={"pairs":len(items)}
            if items:
                treatment={}
                for k in DEPTHS:
                    variants={}
                    for arm in ("dense","hybrid"):
                        sub=Counter(changed(hit(row,records,"synopsis",arm,k),hit(row,records,"metadata",arm,k)) for row in items)
                        variants[arm]={"baseline_joint":sub["stable_hit"]+sub["loss"],"augmented_joint":sub["stable_hit"]+sub["rescue"],
                                       "rescue":sub["rescue"],"loss":sub["loss"]}
                    treatment[str(k)]=variants
                breakdown["associated_target_recall"]=treatment
            out[group]=breakdown
        assert sum(part["pairs"] for part in out.values())==len(labels)
        report[field]=out
    return report


def partitions(labels,records):
    all_lists=[(side,method) for side in INTERFACES for method in ARMS]
    unions={"all_six_lists":all_lists,
            "all_synopsis_only":[("synopsis",method) for method in ARMS],
            "all_metadata_only":[("metadata",method) for method in ARMS],
            **{method+"_across_both_interfaces":[(side,method) for side in INTERFACES] for method in ARMS}}
    recall={str(k):{name:rectangle_counts(cons,labels,records,k) for name,cons in unions.items()} for k in DEPTHS}
    concordance={str(k):change_matrix(labels,records,k) for k in DEPTHS}
    return {"pairs":len(labels),"candidate_union":recall,"dense_hybrid_change_concordance":concordance}


def block_sources(lex,block):
    root=DISC if block=="discovery" else LATE
    prep_path=root/"preparation-receipt.json"
    prep=lex.read(prep_path)
    seal=lex.read(root/"rank-seal.json")
    aggregate_file=root/"aggregate-receipt.json"
    aggregate=lex.read(aggregate_file)
    assert lex.digest(aggregate_file)==BLOCK_PINS[block]["aggregate"]
    assert seal["prepare_sha256"]==lex.digest(prep_path)
    assert aggregate["rank_sha256"]==seal["rank_sha256"]==lex.digest(root/"restricted/ranks.json.gz")==BLOCK_PINS[block]["rank"]
    scores=lex.read_gzip(root/"restricted/ranks.json.gz")["ranks"]
    if block=="discovery":
        body_seal=lex.read(BODY/"rank-seal.json")
        assert body_seal["preparation_sha256"]==lex.digest(BODY/"preparation-receipt.json")
        labels_file=BODY/"restricted/paired-labels.json.gz"
        label_pin=lex.read(BODY/"preparation-receipt.json")["private_projection_sha256"]["paired-labels.json.gz"]
        source=BASE/"debian_translation_en_feasibility"/"run-lock.json"
        source_pin="60f0bc5ac9256fc1fdf056e528d108520d2d5a3c1f6e2478e6868c04c845f5fd"
        definitions={"banks.json.gz":lex.read(root/"run-lock.json")["same_blind_sha256s"]["banks.json.gz"],
                     "blind-queries.json.gz":lex.read(root/"run-lock.json")["same_blind_sha256s"]["blind-queries.json.gz"],
                     "augmented-banks.json.gz":prep["augmented_candidate_bytes_sha256"]}
        captures=(0,1)
        check=aggregate["quality"]["body"]
    else:
        labels_file=root/"restricted/paired-labels.json.gz"
        label_pin=prep["private_projection_sha256"]["paired-labels.json.gz"]
        source=root/"source-lock.json"
        source_pin="01cb01bca7539a746f42b5ab502e53ccade0060f019e4bfc652063c376756234"
        definitions={name:prep["private_projection_sha256"][name] for name in ("banks.json.gz","blind-queries.json.gz","augmented-banks.json.gz")}
        captures=(3,4)
        check=aggregate["all_role_purged"]["metrics"]["body"]
    assert lex.digest(labels_file)==label_pin
    labels=lex.read_gzip(labels_file)
    assert {view[lane] for row in labels.values() for view in row["pair"] for lane in ("body","verbatim")}==set(scores)
    loaded={}
    for filename,pin in definitions.items():
        path=root/"restricted"/filename
        assert lex.digest(path)==pin
        loaded[filename]=lex.read_gzip(path)
    assert lex.digest(source)==source_pin
    source_pins=lex.read(source)["assets"]
    assert len(source_pins)==2
    for arm in ARMS:
        for k in DEPTHS:
            original=sum(hit(row,scores,"synopsis",arm,k) for row in labels.values())
            metadata=sum(hit(row,scores,"metadata",arm,k) for row in labels.values())
            checked=check[arm][str(k)]
            previous="baseline" if block=="discovery" else "synopsis"
            assert original==checked[previous]["joint"] and metadata==checked["metadata"]["joint"]
    return labels,scores,loaded,captures,source_pins


def main(output):
    base=load("frozen_meta",DISC/"metadata_scout.py")
    dense,lex=base.dependencies()
    assert lex.digest(DISC/"metadata_scout.py")=="7d67e11ec6afeec00493c03c2ef745871a66da988615a92efb9576bf652bd28d"
    source=load("frozen_source",BASE/"debian_translation_en_feasibility"/"probe.py")
    assert lex.digest(BASE/"debian_translation_en_feasibility"/"probe.py")==base.PINNED["source/probe.py"]
    roster=source.source_module()
    old=lex.preparation(lex.verified_lock())
    typed=lex.projection(old,"typed-input.json.gz")["banks"]
    results,overlap={},{}
    for block in BLOCK_PINS:
        labels,records,loaded,captures,pins=block_sources(lex,block)
        before,after=loaded["banks.json.gz"],loaded["augmented-banks.json.gz"]
        queries=loaded["blind-queries.json.gz"]
        visible=[]
        for ordinal,(old_bank,new_bank,capture,key) in enumerate(zip(before,after,captures,pins,strict=True)):
            assert old_bank["ordinal"]==new_bank["ordinal"]==ordinal and typed[capture]["ordinal"]==capture
            fields=infer_visible(lex,base,roster,source.ARCHIVE,old_bank["profiles"],new_bank["profiles"],typed[capture]["keys"],key["existing_binary_package_index"])
            visible.append(fields)
        group=partitions(list(labels.values()),records)
        group["associated_target_visible_field_availability"]=field_availability(records,list(labels.values()),visible)
        if block=="late_role_purged":
            strict=[row for row in labels.values() if row["registered_role_disjoint_witness"]]
            group["strict_registered_role_family_witness"]=partitions(strict,records)
        results[block]=group
        overlap[block]={
            "cases":set(labels),"target_ids":{row["pair"][0]["target"] for row in labels.values()},
            "normalized_body":{sha256(lex.packed(queries[row["pair"][0]["body"]][1])).hexdigest() for row in labels.values()},
            "asof_candidate_ids":set.union(*(set(value) for value in visible)),
            "effective_captures":{key["effective_capture"] for key in pins},
        }
    intersection={key:len(overlap["discovery"][key]&overlap["late_role_purged"][key]) for key in overlap["discovery"]}
    sizes={phase:{key:len(values) for key,values in claims.items()} for phase,claims in overlap.items()}
    assert intersection["cases"]==intersection["effective_captures"]==0
    assert sizes["discovery"]["cases"]==163 and sizes["late_role_purged"]["cases"]==190
    filters=lex.read(LATE/"preparation-receipt.json")["role_family_filters"]
    assert filters["shared_role_families_after_purge"]==0 and filters["capture_endpoints_disjoint"]
    lex.write_new(output,{"protocol":"kam-ld06-debian-gtr-two-block-interface-retrospective-v1",
        "code_sha256":lex.digest(Path(__file__)),"sealed_inputs":BLOCK_PINS,
        "blocks":results,"cross_block_overlap":{"by_set_cardinality":sizes,"intersection_cardinality":intersection,
                           "shared_first_block_target_or_sham_families":filters["shared_role_families_after_purge"]},
        "interpretation":"Association with a registered source package. Independent semantic uniqueness remains unvalidated. Cohorts have distinct dates and no shared registered roles after purge, but reuse overlapping catalogue candidates and the same source and model. Blocks are summarized separately. Metadata field strata are observational; field availability does not isolate a field's causal effect. Union is an expanded-budget upper bound for any reranker confined to that candidate set.",
        "new_ranking_or_model_execution":0,"new_network_or_natural_evaluation_sources":0})


if __name__=="__main__":
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"aggregate-receipt.json")
    main(parser.parse_args().output)
