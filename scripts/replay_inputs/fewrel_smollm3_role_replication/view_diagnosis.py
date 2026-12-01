"""Retrospective mirrored-view policy comparisons from the sealed natural logits."""
import argparse
import itertools
from pathlib import Path
from statistics import mean

import numpy as np

import replicate
native=replicate.native
HERE=Path(__file__).resolve().parent
SPEC=HERE/"view-protocol.json"

NAMES={
 (0,0):"subject_earlier_first",
 (0,1):"subject_earlier_second",
 (1,0):"object_earlier_first",
 (1,1):"object_earlier_second",
}

POLICIES={}
for indices in NAMES:
    POLICIES[NAMES[indices]]=(indices,)
for name,conditions in {
 "subject_layout_mirror":((0,0),(0,1)), "object_layout_mirror":((1,0),(1,1)),
 "earlier_first_role_mirror":((0,0),(1,0)), "earlier_second_role_mirror":((0,1),(1,1)),
 "diagonal_literal":((0,0),(1,1)),"diagonal_reversed":((0,1),(1,0)),
 "all_four":tuple(NAMES),
}.items():
    POLICIES[name]=conditions


def combine(rows):
    m=np.asarray([rows[t] for t in NAMES]).reshape(2,2)
    s=(m[0,0]+m[0,1]+m[1,0]+m[1,1])/4
    r=(m[0,0]+m[0,1]-m[1,0]-m[1,1])/4
    l=(m[0,0]-m[0,1]+m[1,0]-m[1,1])/4
    inter=(m[0,0]-m[0,1]-m[1,0]+m[1,1])/4
    assert abs(mean([m[0,0],m[1,1]])-s-inter)<1e-10
    assert abs(mean([m[0,1],m[1,0]])-s+inter)<1e-10
    return s,r,l,inter


def flags(scores, labels, reader, arm):
    outcome={p:[] for p in POLICIES}
    components=[]
    duplicate_errors=0
    widths=[]
    for record in scores:
        rows={}
        goals=set()
        for case in record["rows"]:
            position=reader[case["id"]]
            truth=labels[case["id"]]
            s0,s1=position["candidate_spans"]
            role=int(position["asked_role"]=="object")
            layout=int(s0[0]>s1[0])
            sign=(1-2*role)*(1-2*layout)
            assert case["aligned_sign"]==sign
            goal=1 if truth["head_first"] else -1
            assert sign*goal==1-2*truth["gold_slot"]
            goals.add(goal)
            assert (role,layout) not in rows
            rows[role,layout]=float(case["a_minus_b"])*sign
        assert set(rows)==set(NAMES) and len(goals)==1
        goal=goals.pop()
        widths.append(record["maximum_tokens"])
        for name,views in POLICIES.items():
            outcome[name].append(mean(rows[view] for view in views)*goal>0)
        s,r,l,c=combine(rows)
        components.append([s*goal,abs(s),abs(r),abs(l),abs(c),abs(c)<abs(s)])
        if arm=="assignment":
            duplicate_errors += int(rows[0,0]!=rows[1,1])+int(rows[0,1]!=rows[1,0])
    group={n:np.asarray(ok,dtype=np.int8).reshape(-1,2).min(1) for n,ok in outcome.items()}
    comp=np.asarray(components).mean(0)
    return (group,{"sources":len(scores),"maximum_prompt_tokens_range":[min(widths),max(widths)],
      "average_gold_full_signal":float(comp[0]),"mean_absolute_full_signal":float(comp[1]),
      "mean_absolute_role":float(comp[2]),"mean_absolute_layout":float(comp[3]),
      "mean_absolute_interaction":float(comp[4]),"signal_dominates_interaction_fraction":float(comp[5]),
      "assignment_duplicate_logit_gap_mismatch":duplicate_errors if arm=="assignment" else None})


def summarize(args):
    source,work=args.source,args.work
    spec, manifest=native.input_lock(source)
    outputs=work/"sealed-natural-scores.json"
    reader=args.blind/"blind-natural.json"
    opening=native.load(work/"score-receipt.json")
    assert native.digest(outputs)==opening["raw_sha256"]
    assert native.digest(reader)==native.load(args.blind/"input-seal.json")["case_sha256"]
    guidance={}
    answers={}
    inputs=native.load(reader)
    for fam,entries in inputs.items():
        guidance[fam]={r["id"]:r for e in entries for group in e["groups"] for r in group}
        folder=source/("p22-sensitivity" if fam=="kinship" else "primary")
        p=folder/f"labels-{fam}.jsonl"
        assert native.digest(p)==manifest["artifact_commitments"][p.relative_to(source).as_posix()]["sha256"]
        answers[fam]={r["id"]:r for r in native.rows(p) if r["id"] in guidance[fam]}
        assert len(answers[fam])==len(guidance[fam])==128
    arrays,counts={},{}
    for fam,models in native.load(outputs).items():
        arrays[fam]={}
        counts[fam]={}
        for arm,logits in models.items():
            vals,parts=flags(logits,answers[fam],guidance[fam],arm)
            arrays[fam][arm]=vals
            counts[fam][arm]=parts|{"policy_accuracy":{k:float(v.mean()) for k,v in vals.items()}}
    rng=np.random.default_rng(487102)
    primary=[f for f in ("creation","institution","place")]
    indexes=rng.integers(0,16,size=(8192,3,16))
    normalized_summary={}
    for arm in ("generic","role_phrase","assignment"):
        table={}
        for name,views in POLICIES.items():
            pairs=np.stack([arrays[f][arm][name] for f in primary])
            comparison=pairs-np.stack([arrays[f][arm]["all_four"] for f in primary])
            resample=np.take_along_axis(comparison[None,:,:],indexes,axis=-1).mean((1,2))
            delta=float(comparison.mean())
            ci=np.quantile(resample,(.025,.975)).tolist()
            table[name]={"views":len(views),"correct_pairs":int(pairs.sum()),"total":48,
                         "macro_pair_em":float(pairs.mean()),"point_gap_vs_four":delta,
                         "conditional_interval_vs_four":ci,
                         "eligible_for_fresh_timing_qualification":len(views)==2 and delta>=-.05 and ci[0]>=-.05}
        normalized_summary[arm]=table
    base=native.load(args.base_outcome)
    for f in counts:
        for arm in counts[f]:
            assert counts[f][arm]["policy_accuracy"]["all_four"]==base["scores"][f][arm]["pooled_complete_pair_em"]
    payload={"parent_seal_sha256":native.digest(work/"score-receipt.json"),
             "protocol_sha256":native.digest(SPEC),"fixed_family_metrics":normalized_summary,
             "per_family":counts,"raw_view_logits_reused":True}
    native.write(args.output,payload)
    for needle,info in normalized_summary["role_phrase"].items():
        print(needle,info["correct_pairs"],info["conditional_interval_vs_four"],info["eligible_for_fresh_timing_qualification"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ("work","source","blind","base-outcome","output"):
        ap.add_argument(f"--{field}",type=Path,required=True)
    summarize(ap.parse_args())
