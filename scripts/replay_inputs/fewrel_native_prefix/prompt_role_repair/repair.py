"""Fresh FewRel diagnosis of two natural alternatives to abstract role wording."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
CORE=HERE.parent/"native.py"
SPEC=HERE/"protocol.json"
SOURCE=HERE/"contexts.json"
MODULE=importlib.util.spec_from_file_location("frozen_native_fewrel",CORE)
native=importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(native)
ARMS=("generic","role_phrase","assignment")


def fingerprint(text):
    return sha256(text.encode()).hexdigest()


def edit_prompt(row, arm):
    reference, align=native.render(row,literal=True)
    if arm=="generic":
        return reference,align
    label=row["relation_label"]
    names=native.load(SOURCE)[label]["role_names"]
    role_index=int(row["asked_role"]=="object")
    first, _, _=reference.partition("Which marked mention")
    if arm=="role_phrase":
        return reference.replace(f"Which marked mention is the {row['asked_role']} of this relation?",
                                 f"Which marked mention is {names[role_index]}?"),align
    assert arm=="assignment"
    marker=("Span One","Span Two")
    indices={tuple(key):index for index,key in enumerate(sorted(row["candidate_spans"]))}
    options=[]
    for option in row["candidate_spans"]:
        requested=indices[tuple(option)]
        head=requested ^ role_index
        options.append(f"{marker[head]} is {names[0]}. {marker[head^1]} is {names[1]}.")
    return (first+"Which option assigns both roles as stated in the sentence?\n"
            + f"A. {options[0]}\nB. {options[1]}\nAnswer with exactly A or B."),align


def encode(runner, view, arm):
    prompt,direction=edit_prompt(view,arm)
    chat=runner.tokenizer.apply_chat_template([{"role":"user","content":prompt}],
                                              tokenize=False,add_generation_prompt=True)
    ids=runner.tokenizer.encode(chat,add_special_tokens=False)
    for label,idx in zip(("A","B"),runner.labels.tolist(),strict=True):
        assert runner.tokenizer.encode(chat+label,add_special_tokens=False)==ids+[idx]
    return ids,direction


def score(runner, views, arm):
    rows=[encode(runner,row,arm) for row in views]
    ids=[x[0] for x in rows]
    logits=runner.score(ids,"full-batch")
    gap=logits[:,0]-logits[:,1]
    signs=[r[1] for r in rows]
    assert sorted(signs)==[-1,-1,1,1]
    return {"rows":[{"id":r["id"],"a_minus_b":float(g),"aligned_sign":int(s)}
                     for r,g,s in zip(views,gap,signs,strict=True)],"maximum_tokens":max(map(len,ids))}


def synthetic(meta):
    def tokenize(text):
        return re.findall(r"\w+|[^\w\s]",text)
    glossary={label:gloss for label,gloss,*_ in native.load(meta).values()}
    canary={}
    for relation,row in native.load(SOURCE).items():
        sources=[]
        for index, (sentence,head,tail) in enumerate(row["examples"]):
            tokens=tokenize(sentence)
            spans=[]
            for entity in (head,tail):
                needle=tokenize(entity)
                matches=[n for n in range(len(tokens)) if tokens[n:n+len(needle)]==needle]
                assert len(matches)==1
                start=matches[0]
                spans.append([start,start+len(needle)])
            assert (spans[0][0]<spans[1][0])==(index==0)
            all_views=[]
            for role_index,role in enumerate(("subject","object")):
                for layout in (False,True):
                    all_views.append({"asked_role":role,"candidate_spans":spans[::-1] if layout else spans,
                                      "id":f"{fingerprint(relation)[:9]}-{index}-{role}-{int(layout)}",
                                      "relation_label":relation,"relation_gloss":glossary[relation],"tokens":tokens})
            sources.append({"views":all_views,"true_earlier":1 if index==0 else -1})
        canary[relation]={"examples":sources}
    return canary


def cells(scores,truth):
    aligned, slot, positions, raw_pass, pooled_pass=[],Counter(),Counter(),[],[]
    for result, target in zip(scores,truth,strict=True):
        assert target in (1,-1)
        for row in result["rows"]:
            g=row["a_minus_b"]
            slot["A" if g>0 else "B" if g<0 else "tie"]+=1
        canonical=[r["a_minus_b"]*r["aligned_sign"] for r in result["rows"]]
        pooled=mean(canonical)
        positions["earlier" if pooled>0 else "later" if pooled<0 else "tie"]+=1
        signed=[v*target for v in canonical]
        aligned.extend(signed)
        raw_pass.append(all(a>0 for a in signed))
        pooled_pass.append(pooled*target>0)
    return {"sources":len(scores),"raw_all_four_view_source_em":mean(raw_pass),
            "pooled_source_em":mean(pooled_pass),"raw_view_nll":float(np.logaddexp(0.,-np.asarray(aligned)).mean()),
            "raw_point_accuracy":mean(x>0 for x in aligned),"raw_slots":dict(slot),"pooled_head_order":dict(positions),
            "raw_complete_pair_em":mean(a and b for a,b in zip(raw_pass[::2],raw_pass[1::2])),
            "pooled_complete_pair_em":mean(a and b for a,b in zip(pooled_pass[::2],pooled_pass[1::2])),
            "pooled_flags":[a and b for a,b in zip(pooled_pass[::2],pooled_pass[1::2])]}


def pair_choices(source, original, work):
    spec, manifest=native.input_lock(source)
    lock=native.load(SPEC)
    assert native.digest(original/"score-seal.json")==lock["original_reader_seal_sha256"]
    assert native.digest(CORE)==native.load(original/"input-lock.json")["reader_code_sha256"]
    old_path=original/"blind-case-pairs.json"
    assert native.digest(old_path)==native.load(original/"input-lock.json")["sha256"]
    excluded={row["pair"] for p in native.load(old_path).values() for row in p}
    repeat={}
    for family in lock["natural"]["families"]:
        directory=source/("p22-sensitivity" if family=="kinship" else "primary")
        labels=directory/f"labels-{family}.jsonl"
        assert native.digest(labels)==manifest["artifact_commitments"][labels.relative_to(source).as_posix()]["sha256"]
        pairs={}
        for r in native.rows(labels):
            if r["pair_id"] not in excluded:
                pairs.setdefault(r["pair_id"],{}).setdefault(r["source_id"],[]).append(r["id"])
        selected=sorted(pairs,key=lambda x:fingerprint(lock["natural"]["salt"]+"|"+x))[:16]
        assert len(selected)==16
        reader=directory/f"reader-literal-{family}.jsonl"
        assert native.digest(reader)==manifest["artifact_commitments"][reader.relative_to(source).as_posix()]["sha256"]
        views={r["id"]:r for r in native.rows(reader)}
        repeat[family]=[
            {"pair_id":p,"groups":[[views[i] for i in ids] for _,ids in sorted(pairs[p].items())]}
            for p in selected
        ]
    path=work/"blind-natural.json"
    native.write(path,repeat)
    native.write(work/"input-seal.json",{"core_sha256":native.digest(CORE),"case_sha256":native.digest(path),
                     "protocol_sha256":native.digest(SPEC),"repair_code_sha256":native.digest(Path(__file__)),
                     "canaries_sha256":native.digest(SOURCE),"excluded_prior_pairs":len(excluded),
                     "fresh_pairs":sum(map(len,repeat.values())),"physical_data_target_fields_visible_in_reader":False})


def compare_generated(work, model, meta):
    frozen=native.load(work/"input-seal.json")
    assert frozen["canaries_sha256"]==native.digest(SOURCE)
    assert frozen["repair_code_sha256"]==native.digest(Path(__file__))
    assert frozen["protocol_sha256"]==native.digest(SPEC)
    tool=native.Runner(model)
    fixture=synthetic(meta)
    assert len(fixture)==10
    truth=[item["true_earlier"] for record in fixture.values() for item in record["examples"]]
    outcomes={}
    for arm in ARMS:
        predictions=[score(tool,item["views"],arm) for record in fixture.values() for item in record["examples"]]
        a=cells(predictions,truth)
        a.pop("pooled_flags")
        outcomes[arm]=a
    baseline=outcomes["generic"]["pooled_complete_pair_em"]
    passed={arm:outcomes[arm]["pooled_complete_pair_em"]>=.6 and
                outcomes[arm]["pooled_complete_pair_em"]-baseline>=.2-1e-12 for arm in ARMS if arm!="generic"}
    path=work/"generated-gate.json"
    native.write(path,{"fixture_pairs":10,"compound_gate_passes":any(passed.values()),"arm_gates":passed,
                       "outcomes":outcomes,"input_seal_sha256":native.digest(work/"input-seal.json"),
                       "model":tool.runtime})
    print({arm:r["pooled_complete_pair_em"] for arm,r in outcomes.items()},passed)


def compare_natural(work,model):
    gate=work/"generated-gate.json"
    proof=native.load(gate)
    assert proof["compound_gate_passes"]
    lock=work/"input-seal.json"
    assert proof["input_seal_sha256"]==native.digest(lock)
    frozen=native.load(lock)
    path=work/"blind-natural.json"
    assert frozen["case_sha256"]==native.digest(path)
    assert frozen["repair_code_sha256"]==native.digest(Path(__file__))
    tool=native.Runner(model)
    started=perf_counter()
    report={}
    for family,pairs in native.load(path).items():
        report[family]={}
        for arm in ARMS:
            report[family][arm]=[score(tool,s,arm) for pair in pairs for s in pair["groups"]]
        print("Scored fresh",family,len(pairs),flush=True)
    file=work/"sealed-natural-scores.json"
    native.write(file,report)
    native.write(work/"score-receipt.json",{"raw_sha256":native.digest(file),"gate_sha256":native.digest(gate),
                  "wall_seconds":perf_counter()-started,"preopened_natural_role_targets":False})


def summarize(work,source,output):
    receipt=native.load(work/"score-receipt.json")
    path=work/"sealed-natural-scores.json"
    assert receipt["raw_sha256"]==native.digest(path)
    assert receipt["gate_sha256"]==native.digest(work/"generated-gate.json")
    _, source_manifest=native.input_lock(source)
    result={}
    primary={arm:[] for arm in ARMS}
    for family, arms in native.load(path).items():
        directory=source/("p22-sensitivity" if family=="kinship" else "primary")
        labels=directory/f"labels-{family}.jsonl"
        assert native.digest(labels)==source_manifest["artifact_commitments"][labels.relative_to(source).as_posix()]["sha256"]
        y={row["id"]:row for row in native.rows(labels)}
        result[family]={}
        for arm,scores in arms.items():
            truth=[]
            for row in scores:
                views=row["rows"]
                target={1 if y[v["id"]]["head_first"] else -1 for v in views}
                assert len(target)==1
                direction=target.pop()
                assert all(direction*v["aligned_sign"]==(1-2*y[v["id"]]["gold_slot"]) for v in views)
                truth.append(direction)
            metrics=cells(scores,truth)
            flags=metrics.pop("pooled_flags")
            if family!="kinship":
                primary[arm].append(flags)
            result[family][arm]=metrics
    rng=np.random.default_rng(106720)
    common=rng.integers(0,16,size=(4096,3,16))
    inference={}
    for arm,rows in primary.items():
        if arm=="generic":
            continue
        contrast=np.asarray(rows,dtype=int)-np.asarray(primary["generic"],dtype=int)
        stat=np.take_along_axis(contrast[None,:,:],common,axis=-1).mean((1,2))
        inference[arm]={"mean_pooled_pair_difference":float(np.mean(contrast)),
                        "conditional_95pct":np.quantile(stat,(.025,.975)).tolist()}
    native.write(output,{"scores":result,"paired_fixed_family":inference,
                          "score_receipt_sha256":native.digest(work/"score-receipt.json")})
    print(inference)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("select","canary","natural","summarize"))
    for arg in ("source","original","work","model","meta","output"):
        parser.add_argument(f"--{arg}",type=Path,required=arg=="work")
    args=parser.parse_args()
    if args.stage=="select":
        args.work.mkdir(parents=True)
        pair_choices(args.source,args.original,args.work)
    elif args.stage=="canary":
        compare_generated(args.work,args.model,args.meta)
    elif args.stage=="natural":
        compare_natural(args.work,args.model)
    else:
        summarize(args.work,args.source,args.output)
