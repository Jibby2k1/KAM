"""Materialize private DROP prompt and independent scorer files from locked public inputs."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from zipfile import ZipFile
import json

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/"stage-v1"))
from common import plan, sha, tokens, token_sha, write
from census import scalar,domain_of


def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(args):
    from transformers import AutoTokenizer
    import transformers, tokenizers
    import official_drop
    spec=plan()
    assert sha(BASE/"DESIGN.md")==spec["approved_design_sha256"]
    assert sha(BASE/"eligibility-census.json")==spec["eligible_capacity_census_sha256"]
    assert sha(args.narrow_root/"execution-lock.json")==spec["prior_scout_execution_sha256"]
    assert sha(BASE/"stage-v1"/"official_drop.py")==spec["numeric_scoring"]["sha256"]
    assert transformers.__version__==spec["runtime"]["transformers"]
    assert tokenizers.__version__==spec["runtime"]["tokenizers"]
    scout=import_file("drop_scout",args.narrow_root/"scout.py")
    assert scout.read(args.narrow_root/"execution-lock.json")=={
        n:sha(args.narrow_root/n) for n in ("protocol.json","scout.py")}
    prior=scout.read(args.narrow_root/"protocol.json")
    old=prior["components"]
    src=prior["official_archive"]
    archive=args.narrow_root/"official-drop.zip"
    assert sha(archive)==src["sha256"]==spec["archive_sha256"]
    with ZipFile(archive) as z,z.open(src["member"]) as f:
        rows=json.load(f)
    groups,_=scout.qualify_components(rows)
    canonical=lambda group:"\0".join(sorted(group))
    old_order=sorted(groups,key=lambda g:(scout.key(old["hash_salt"],"source-component",canonical(g)),sorted(g)))
    forbidden={canonical(g) for g in old_order[:old["roster_component_max"]]}
    assert len(forbidden)==spec["excluded_previous_roster_count"]
    groups=[g for g in groups if canonical(g) not in forbidden]
    ordered=sorted(groups,key=lambda g:(scout.key(spec["component_salt"],"source-component",canonical(g)),sorted(g)))
    t_files={"config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json"}
    tokenizer_files={p:sha(args.tokenizer/p) for p in sorted(t_files)}
    assert tokenizer_files["tokenizer.json"]=="c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    pool={d:[] for d in ("history","nfl")}
    rejects=Counter()
    for group in ordered:
        candidate=[(source,v) for source in group for v in rows[source]["qa_pairs"] if scalar(v)]
        if not candidate:
            continue
        domains={domain_of(source) for source,_ in candidate}
        assert len(domains)==1 and domains<=pool.keys()
        d=domains.pop()
        questions=sorted(candidate,key=lambda r:scout.key(spec["question_salt"],"question",r[1]["query_id"]))
        for source,row in questions:
            passage=rows[source]["passage"]
            ids=tokens(tok,passage,row["question"],spec)
            if len(ids)+spec["steps"]>spec["context"]:
                rejects["prompt_beyond_registered_capacity"]+=1
                continue
            identity=scout.key(spec["component_salt"],"prompt-id",row["query_id"])
            unit={"id":identity,"passage":passage,"question":row["question"],"domain":d,
                  "tokens":len(ids),"token_sha256":token_sha(ids)}
            answers=[row["answer"],*row.get("validated_answers",[])]
            try:
                usable=[official_drop.answer_json_to_strings(a)[0] for a in answers]
            except (KeyError,ValueError,IndexError) as exc:
                raise ValueError("The official scorer does not accept a publisher reference") from exc
            assert usable and all(answer for answer in usable) and usable[0][0].strip()
            references={"query_id":identity,"answer":row["answer"]}
            if row.get("validated_answers"):
                references["validated_answers"]=row["validated_answers"]
            provenance={"source_id":source,"publisher_question_id":row["query_id"],
                        "component_digest":scout.key(spec["component_salt"],"source-component",canonical(group)),
                        "passage_sha256":sha256(passage.encode()).hexdigest()}
            pool[d].append((unit,references,provenance))
            break
        else:
            rejects["all_questions_beyond_registered_capacity"]+=1
    assert args.stage.exists() and not args.private.exists()
    for part in ("timing","benchmark"):
        assert not (args.stage/f"{part}-prompts.json").exists()
    args.private.mkdir(mode=0o700)
    selected, gold, provenance={}, {}, {}
    old_ids=set()
    for phase in ("timing","benchmark"):
        chosen=[]
        for domain,n in spec["sample"][phase].items():
            assert len(pool[domain])>=n,"Source count or domain floor missed"
            chosen.extend(pool[domain][:n])
            del pool[domain][:n]
        chosen.sort(key=lambda a:a[0]["id"])
        isets={x[2]["component_digest"] for x in chosen}
        assert len(isets)==len(chosen) and isets.isdisjoint(old_ids)
        old_ids.update(isets)
        p=args.stage/f"{phase}-prompts.json"
        write(p,[x[0] for x in chosen])
        selected[phase]={"size":len(chosen),"sha256":sha(p),"max_width":max(x[0]["tokens"] for x in chosen),
                         "min_width":min(x[0]["tokens"] for x in chosen),
                         "component_sha256":sha256("".join(sorted(isets)).encode()).hexdigest()}
        provenance[phase]={x[0]["id"]:x[2] for x in chosen}
        if phase=="benchmark":
            gold={x[0]["id"]:{"qa_pairs":[x[1]]} for x in chosen}
    gp=args.private/"gold.json"
    write(gp,gold)
    write(args.private/"source-identity.json",provenance)
    write(args.stage/"source-seal.json",{"protocol_sha256":sha(BASE/"stage-v1"/"protocol.json"),
          "panels":selected,"archive_sha256":src["sha256"],"scorer_gold_sha256":sha(gp),
          "receipts":{"excluded_prior_components":len(forbidden),"timing_benchmark_components_overlap":0,
               "remaining_domains":{d:len(s) for d,s in pool.items()},"rejections":dict(rejects),
               "external_title_independence":"publisher does not provide stable title or page metadata; no blanket cross-corpus claim",
               "source_read":"publisher labeled development member only","prior_model_scores_opened":False,
               "held_answers_present_in_inference_stage":False},
          "tokenizer_sha256":tokenizer_files})
    print("Complete two disjoint private stages; gold retained separately.")


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    for n in ("narrow_root","tokenizer","stage","private"):
        ap.add_argument(f"--{n.replace('_','-')}",type=Path,required=True)
    run(ap.parse_args())
