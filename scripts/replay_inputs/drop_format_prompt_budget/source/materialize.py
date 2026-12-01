"""Freeze E153 disjoint native publisher-dev prompts and its separate author gold."""
from argparse import ArgumentParser
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from zipfile import ZipFile

BASE=Path(__file__).resolve().parent
STAGE=BASE/"stage-v1"
sys.path.insert(0,str(STAGE))
from common import ids,plan,read,sha,token_sha,write


def inject(name,path):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def run(args):
    from transformers import AutoTokenizer
    import tokenizers,transformers
    import official_drop
    from numeric_diagnostic import reference_set
    spec=plan()
    assert read(BASE/"preparation-lock.json")=={p:sha(BASE/p) for p in (
        "DESIGN.md","materialize.py","numeric_diagnostic.py","stage-v1/common.py","stage-v1/protocol.json")}
    assert (tokenizers.__version__,transformers.__version__)==(spec["runtime"]["tokenizers"],spec["runtime"]["transformers"])
    assert sha(STAGE/"official_drop.py")==spec["official_scorer_sha256"]
    assert sha(BASE/"numeric_diagnostic.py")==spec["signed_parser_sha256"]
    source=args.prior/"scorer-private-v1"/"source-identity.json"
    assert sha(source)==spec["prior_source_membership_sha256"]
    old=read(source)
    reserved={x["component_digest"] for panel in old.values() for x in panel.values()}
    assert len(reserved)==spec["old_components_to_remove"]
    prior_stage=args.prior/"stage-v1"
    previous=read(prior_stage/"source-seal.json")
    assert sha(prior_stage/"source-seal.json")=="ed11684450b90079b8637b21f65f0686e28871dd4e2e690d10f63c4335778356"
    scout=inject("source_scout",args.narrow/"scout.py")
    rules=read(args.narrow/"protocol.json")
    narrow_lock=args.narrow/"execution-lock.json"
    assert sha(narrow_lock)==spec["prior_scout_execution_sha256"]
    assert read(narrow_lock)=={n:sha(args.narrow/n) for n in ("protocol.json","scout.py")}
    census=inject("source_census",args.prior/"census.py")
    assert sha(args.prior/"census.py")=="388438eef23e44fe9b301564afe6ba260cd82492624ed1b7fbf6ead63e919372"
    qkeys=set()
    for role,receipt in previous["panels"].items():
        old_prompt=prior_stage/f"{role}-prompts.json"
        assert sha(old_prompt)==receipt["sha256"]
        qkeys.update(tuple(scout.words(x["question"])) for x in read(old_prompt))
    official=args.narrow/"official-drop.zip"
    pin=rules["official_archive"]
    assert official.stat().st_size==pin["bytes"] and sha(official)==pin["sha256"]==spec["archive_sha256"]
    with ZipFile(official) as z,z.open(pin["member"]) as member:
        raw=json.load(member)
    groups,_=scout.qualify_components(raw)
    domain=spec["component_domain"]
    def canonical(g):
        return "\0".join(sorted(g))
    ordered=sorted(groups,key=lambda g:scout.key(domain,"group",canonical(g)))
    selected=[g for g in ordered if scout.key(spec["prior_component_domain"],"source-component",canonical(g)) not in reserved]
    assert len(ordered)-len(selected)==len(reserved)
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    hashes={k:sha(args.tokenizer/k) for k in previous["tokenizer_sha256"]}
    assert hashes==previous["tokenizer_sha256"]
    candidates={"history":[],"nfl":[]}
    summary=Counter()
    assigned_questions=set(qkeys)
    for group in selected:
        pairs=sorted(((d,r) for d in group for r in raw[d]["qa_pairs"] if census.scalar(r)),
              key=lambda x:scout.key(spec["question_domain"],"question",x[1]["query_id"]))
        if not pairs:
            continue
        domains={census.domain_of(d) for d,_ in pairs}
        assert len(domains)==1 and domains<=candidates.keys()
        label=domains.pop()
        for loc,row in pairs:
            question=row["question"]
            q=tuple(scout.words(question))
            if q in assigned_questions:
                summary["duplicate_normalized_question"]+=1
                continue
            p=raw[loc]["passage"]
            ts={v:ids(tokenizer,p,question,prompt) for v,prompt in spec["wording"].items()}
            if max(map(len,ts.values()))+spec["decode"]>spec["context"]:
                summary["whole_context_misses"]+=1
                continue
            key=scout.key(domain,"row",row["query_id"])
            packed={"id":key,"passage":p,"question":question,"domain":label,
                    "token_pins":{n:{"width":len(v),"sha256":token_sha(v)} for n,v in ts.items()}}
            y={"query_id":key,"answer":row["answer"],"validated_answers":row.get("validated_answers",[])}
            assert reference_set(y) and all(official_drop.answer_json_to_strings(g)[0] for g in (
                         [y["answer"]]+y["validated_answers"]))
            group_pin=scout.key(domain,"group",canonical(group))
            candidates[label].append((group_pin,packed,y))
            assigned_questions.add(q)
            break
    args.private.mkdir(mode=0o700)
    groups_seen=set()
    panels={}
    for part in ("timing","benchmark"):
        joined=[]
        for typ,n in spec["source_layout"][part].items():
            assert len(candidates[typ])>=n
            joined.extend(candidates[typ][:n])
            del candidates[typ][:n]
        joined.sort(key=lambda x:x[1]["id"])
        groupids={g for g,p,y in joined}
        assert len(groupids)==len(joined) and groupids.isdisjoint(groups_seen)
        groups_seen.update(groupids)
        x=args.stage/f"{part}-prompts.json"
        write(x,[p for _,p,_ in joined])
        minmax=[int(fn(v["width"] for _,p,_ in joined for v in p["token_pins"].values())) for fn in (min,max)]
        assert len(groupids)==sum(spec["source_layout"][part].values())
        panels[part]={"sha256":sha(x),"size":len(joined),"min_prompt_width":minmax[0],"max_prompt_width":minmax[1],
                      "group_commitment":scout.key(domain,"phase","".join(sorted(groupids)))}
        if part=="benchmark":
            y_gold=args.private/"gold.json"
            write(y_gold,{p["id"]:{"qa_pairs":[y]} for _,p,y in joined})
    assert len(groups_seen)==152
    write(args.stage/"source-seal.json",{"experiment":"E153","source_member":pin["member"],
          "source_archive_sha256":pin["sha256"],"protocol_sha256":sha(STAGE/"protocol.json"),
          "prior_membership_sha256":sha(source),"full_E144_components_excluded":len(reserved),
          "timing_benchmark_component_overlap":0,"new_rows_overlapping_previous_normalized_question":0,
          "timing_and_benchmark_questions_identical_count":0,"sealed_model_output_rows":0,
          "panels":panels,"fit_overlap_status":"exact pretraining or external corpus overlap was not established",
          "checkpoint_manifest_sha256":sha(STAGE/"checkpoints.json"),
          "tokenizer_sha256":hashes,"scorer_gold_sha256":sha(y_gold),
          "hidden_publisher_test_opened":False,"gold_present_in_inference_stage":False,
          "admission_dispositions":dict(summary),"leftover_by_domain":{d:len(k) for d,k in candidates.items()}})
    print("E153 source, timing/benchmark independence, and local scorer gold certified.",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("prior","narrow","tokenizer","stage","private"):
        p.add_argument(f"--{k}",type=Path,required=True)
    run(p.parse_args())
