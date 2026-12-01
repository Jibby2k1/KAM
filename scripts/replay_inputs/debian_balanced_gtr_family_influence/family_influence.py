#!/usr/bin/env python3
"""Aggregate-only GTR versus lexical sensitivity on two existing development blocks."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/"debian_balanced_cascade"
SOURCE="27a93af79a86fa2919f97abd21ec294ce09d36deeefb44739d5210b6bc921fd1"
OBSERVED_DENSE="62d7dca9e3d7961cb979ba30f992743aa2a67f1a9b4ae8a5d3702bd729c46cf4"
DRAW_COUNT=12000
SEED=20261201
BLOCKS={"discovery":(81,58,21),"late_role_purged":(80,51,35)}


def model():
    filename=PARENT/"cascade.py"
    assert sha256(filename.read_bytes()).hexdigest()==SOURCE
    spec=importlib.util.spec_from_file_location("frozen_cascade_component_replay",filename)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    balanced,_,lex,_=mod.apis()
    assert lex.digest(mod.GTR/"balanced-dense-aggregate.json")==OBSERVED_DENSE
    return mod,balanced,lex


def cue_hashes(lex,rows,blind):
    hints={}
    for case,label in rows.items():
        repeated=[]
        for kind in ("first","opposing"):
            early,late=label["roles"][kind]
            cue=blind["queries"][early["query"]][1]
            opposite=blind["queries"][late["query"]][1]
            assert cue==opposite
            repeated.append(sha256(lex.packed(cue)).hexdigest())
        assert len(set(repeated))==2
        hints[case]=repeated
    return hints


def graph_with_cues(mod,cases,hints):
    revised={case:dict(row,family_bindings=[*("role:"+x for x in row["family_bindings"]),
                *("cue:"+h for h in hints[case])]) for case,row in cases.items()}
    return mod.paired_component_indices(revised)


def counts(rows):
    n=len(rows)
    dense=sum(row["dense"] for row in rows)
    lexical=sum(row["lexical"] for row in rows)
    moved=Counter(("both" if row["lexical"] else "dense_only") if row["dense"] else
                         ("lexical_only" if row["lexical"] else "neither") for row in rows)
    return {"pairs":n,"dense_correct":dense,"lexical_correct":lexical,"paired_contingency":moved,
            "dense_vs_lexical_pp":100*(dense-lexical)/n if n else None}


def analyze(rows,component,seed):
    rows_by_group=defaultdict(list)
    for row in rows:
        rows_by_group[component[row["case"]]].append(row)
    top=max(map(len,rows_by_group.values()))
    sizes=Counter(map(str,map(len,rows_by_group.values())))
    delta_size=np.asarray([[sum(int(r["dense"])-int(r["lexical"]) for r in rows_by_group[key]),len(rows_by_group[key])]
                              for key in sorted(rows_by_group)],dtype=np.int64)
    if len(delta_size)>1:
        rnd=np.random.default_rng(seed)
        sampled=rnd.integers(len(delta_size),size=(DRAW_COUNT,len(delta_size)))
        weighted=delta_size[sampled].sum(axis=1)
        percentile=np.percentile(100*weighted[:,0]/weighted[:,1],[2.5,97.5]).tolist()
        unit_equal_mean=float(np.mean(100*delta_size[:,0]/delta_size[:,1]))
    else:
        percentile=None
        unit_equal_mean=None
    dropped=[]
    biggest=[]
    for target,section in sorted(rows_by_group.items()):
        rest=[row for cluster,values in rows_by_group.items() if cluster!=target for row in values]
        measure=counts(rest)
        if len(section)==top:
            biggest.append({"largest_component_only":counts(section),"excluding_largest_component":measure})
        if measure["dense_vs_lexical_pp"] is not None:
            dropped.append(measure["dense_vs_lexical_pp"])
    return {"component_count":len(rows_by_group),"component_size_histogram":dict(sizes),"maximum_component_size":top,
        "conditional_role_component_bootstrap_95pct_pp":percentile,"component_equal_weight_pp":unit_equal_mean,
        "leave_one_component_out_effect_range_pp":[min(dropped),max(dropped)] if dropped else None,
        "largest_component_removal_each_if_tied":biggest}


def main(output):
    mod,balanced,lex=model()
    blind=balanced.projection(lex,"blind-inputs.json.gz")
    estimates,identities={},{}
    for i,(block,(n,d,l)) in enumerate(BLOCKS.items()):
        values,cases=mod.load_block(lex,block)
        rows,_,_=mod.summarize(values,cases,{"kind":"all_gtr"})
        summary=counts(rows)
        assert summary["pairs"]==n and summary["dense_correct"]==d and summary["lexical_correct"]==l
        hashes=cue_hashes(lex,cases,blind)
        group1=mod.paired_component_indices(cases)
        group2=graph_with_cues(mod,cases,hashes)
        assert len(set(group2.values()))<=len(set(group1.values()))
        estimates[block]={"strict_four_decisions":summary,"registered_role_families_same_as_cascade":analyze(rows,group1,SEED+2*i),
            "registered_roles_plus_exact_normalized_authored_cue_collisions":analyze(rows,group2,SEED+2*i+1)}
        identities[block]={"roles":set(f for item in cases.values() for f in item["family_bindings"]),
                           "cue_hashes":set(h for items in hashes.values() for h in items),
                           "case_ids":set(cases)}
    x,y=(identities[name] for name in BLOCKS)
    overlaps={kind:len(x[kind]&y[kind]) for kind in x}
    assert overlaps["roles"]==0 and overlaps["case_ids"]==0
    descriptive=estimates["late_role_purged"]["strict_four_decisions"]["dense_vs_lexical_pp"]-estimates["discovery"]["strict_four_decisions"]["dense_vs_lexical_pp"]
    lex.write_new(output,{"protocol":"kam-ld06-debian-balanced-frozen-gtr-conditional-family-influence-v1",
        "analysis_sha256":lex.digest(Path(__file__)),"observed_dense_aggregate_sha256":OBSERVED_DENSE,
        "blocks":estimates,"later_minus_discovery_descriptive_differential_pp":descriptive,
        "cross_block_candidate_assessment_overlap":overlaps,
        "uncertainty_scope":"A fixed two-block developmental comparison. Role-family graphs exactly repeat the cascade grouping. Expanded graphs add any equal normalized query from either role within each block. Resampling is conditional on one dated block and ignores wider writer/candidate/background effects. Two blocks do not define a transfer sampling distribution.",
        "new_labels_gpu_or_source_access":0,"threshold_selection_or_retuning":0})


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"aggregate-receipt.json")
    main(p.parse_args().output)
