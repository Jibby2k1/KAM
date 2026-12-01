"""Analyze exact sealed E144 outputs using the prospectively frozen numeric parser."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
import importlib.util
import json
from math import isclose
from pathlib import Path
from statistics import median

from parser import CATEGORIES,classify,fixture,reference_set,visible_candidates

BASE=Path(__file__).resolve().parent
PINNED={
    "terminal.json":"fb1e841081d224672ea3cf20814f118e500ddf4a7a37d798e289fb714d287998",
    "aggregate.json":"5459ae5d859a090de4b349528acd10fda8b52cfce07565fd298b5f5f091b1fc0",
    "source-seal.json":"ed11684450b90079b8637b21f65f0686e28871dd4e2e690d10f63c4335778356",
    "protocol.json":"f6af9f6fef36cc3cde7fe2847ef46524d5000e39a212a585fe6ff1c6861b075a",
    "eval_kam_pretrained.py":"e32f9094c0cac4a05c4ee3402de2b71a2504b5df04977458ba349915bb0e25d8",
    "official_drop.py":"589abfbb8a85760cdb3d30381068acb4545c82076311c2da5a112e283193e0a2",
    "config.json":"2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441",
}


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path,data):
    with path.open("x") as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")


def custody(run,stage,gold,lock):
    t=run/"terminal.json"
    assert sha(t)==PINNED["terminal.json"]
    ledger=read(t)
    assert ledger["status"]=="all-models-complete" and ledger["complete_models"]==7
    outputs={k:run/f"output-{k}.json" for k in ledger["output_sha256"]}
    # Authenticate every complete output before reading any per-item or gold contents.
    assert len(outputs)==7 and all(sha(v)==ledger["output_sha256"][k] for k,v in outputs.items())
    assert sha(run/"aggregate.json")==PINNED["aggregate.json"]
    for f in ("source-seal.json","protocol.json","eval_kam_pretrained.py","official_drop.py"):
        assert sha(stage/f)==PINNED[f]
    assert ledger["protocol_sha256"]==PINNED["protocol.json"]
    assert sha(run/"timing-admission.json")==ledger["admission_sha256"]
    assert read(run/"timing-admission.json")["go"] is True
    spec=read(stage/"protocol.json")
    seal=read(stage/"source-seal.json")
    assert sha(gold)==seal["scorer_gold_sha256"]
    assert sha(stage/"benchmark-prompts.json")==seal["panels"]["benchmark"]["sha256"]
    receipt={"matched_completion_files":len(outputs),"all_output_sha256":ledger["output_sha256"],
             "terminal_sha256":sha(t),"official_aggregate_sha256":sha(run/"aggregate.json"),
             "source_seal_sha256":sha(stage/"source-seal.json"),"gold_sha256":sha(gold),
             "execution_lock_sha256":sha(lock),"timing_pass":True,
             "completed_output_and_gold_deserializations_at_seal":0}
    return receipt,seal,spec,outputs


def official_scorer(path):
    src=importlib.util.spec_from_file_location("pinned_drop",path)
    ref=importlib.util.module_from_spec(src)
    src.loader.exec_module(ref)
    return ref


def counts(rows):
    out=Counter({k:0 for k in CATEGORIES})
    for cat,exact,unique,ceil,official,f1,tokens,stop in rows:
        out[cat]+=1
        out["official_em"]+=official
        out["official_f1_hundredths"]+=round(100*f1)
        out["strict_numeric_correct"]+=exact
        out["unique_numeric_correct"]+=unique
        out["hindsight_any_numeric_value_matches"]+=ceil
        out["unique_gains_over_official"]+=unique and not official
        out["official_hits_not_unique"]+=official and not unique
        out["budget_cap"]+=stop=="budget"
        out["eos"]+=stop=="eos"
        out["generated_tokens"]+=tokens
    out["examples"]=len(rows)
    out["strict_numeric_available"]=out["exact_scalar"]
    out["unique_numeric_available"]=out["exact_scalar"]+out["one_distinct_in_prose"]
    out["generated_token_median"]=median(r[6] for r in rows) if rows else None
    assert sum(out[x] for x in CATEGORIES)==len(rows)
    assert out["strict_numeric_correct"]<=out["strict_numeric_available"]<=out["unique_numeric_available"]<=len(rows)
    assert out["unique_numeric_correct"]<=out["hindsight_any_numeric_value_matches"]
    return dict(out)


def audit_stop(stage,model_config):
    fingerprints=read(stage/"checkpoints.json")["models"]["0-untouched-pretrained"]["model_fingerprints"]
    materials={k:d for d,k in (l.split() for l in fingerprints.splitlines())}
    assert materials["config.json"]==sha(model_config)==PINNED["config.json"]
    evidence=read(model_config)
    assert "generation_config.json" not in materials
    return {"base_model_config_sha256":sha(model_config),"base_config_declared_eos":evidence["eos_token_id"],
          "generation_config_file_registered_in_checkpoint_fingerprints":False,
          "effective_generation_config_eos_ids_attested":False,
          "returned_runtime_stop_labels_recorded":True,"historical_generator_sha256":PINNED["eval_kam_pretrained.py"]}


def analyze(args):
    lock=BASE/"execution-lock.json"
    assert read(lock)=={n:sha(BASE/n) for n in ("PROTOCOL.md","parser.py","analyze.py")}
    generated_fixture=fixture()
    custody_receipt,source,plan,outputs=custody(args.run,args.stage,args.gold,lock)
    args.work.mkdir(mode=0o700)
    write(args.work/"custody.json",custody_receipt)
    # The locked corpus is opened only after the output-file authentication and custody receipt.
    scorer=official_scorer(args.stage/"official_drop.py")
    refs=read(args.gold)
    official=read(args.run/"aggregate.json")
    prompt_order=[r["id"] for r in read(args.stage/"benchmark-prompts.json")]
    assert len(refs)==len(prompt_order)==256 and sorted(refs)==prompt_order
    number_refs={}
    native_refs={}
    for case,x in refs.items():
        q=x["qa_pairs"][0]
        assert q["query_id"]==case
        number_refs[case]=reference_set(q)
        native_refs[case]=tuple(values for a in [q["answer"],*q.get("validated_answers",[])]
                                  if (values:=scorer.answer_json_to_strings(a)[0]) and values[0].strip())
        assert native_refs[case]
    @lru_cache(maxsize=1024)
    def official_row(response, truths):
        scores=[scorer.get_metrics(response,t) for t in truths]
        return (int(max(x[0] for x in scores)),float(max(x[1] for x in scores)))
    checkpoints={}
    summary_records=defaultdict(list)
    for name,path in outputs.items():
        o=read(path)
        assert o["run"]==name and o["prompt_sha256"]==source["panels"]["benchmark"]["sha256"]
        assert [r["id"] for r in o["rows"]]==prompt_order
        records=[]
        for row in o["rows"]:
            response=row["completion"]
            assert response==response.strip() and set(row)=={"completion","generated","id","stop"}
            n,stop=row["generated"],row["stop"]
            assert type(n) is int and 0<=n<=plan["steps"] and stop in ("eos","budget")
            assert (stop=="budget")==(n==plan["steps"])
            c,x,y=classify(response)
            ref=number_refs[row["id"]]
            exact,right=int(x is not None and x in ref),int(y is not None and y in ref)
            upper=int(bool(visible_candidates(response)&ref))
            orig,f1=official_row(response,native_refs[row["id"]])
            records.append((c,exact,right,upper,orig,f1,n,stop))
        metric=counts(records)
        prior=official["models"][name]
        assert isclose(metric["official_em"]/256,prior["official_em_f1"][0],abs_tol=1e-15)
        assert isclose(metric["official_f1_hundredths"]/25600,prior["official_em_f1"][1],abs_tol=1e-14)
        assert metric["budget_cap"]==prior["cap_hits"] and metric["empty"]==prior["no_response"]
        checkpoints[name]={"whole":metric,
            "by_original_stop":{stop:counts([row for row in records if row[-1]==stop]) for stop in ("eos","budget")}}
        arm=name.rsplit("-",1)[-1]
        summary_records[arm].extend(records)
    pools={arm:{"whole":counts(rows),"by_original_stop":{s:counts([r for r in rows if r[-1]==s])
                 for s in ("eos","budget")}} for arm,rows in summary_records.items()}
    assert {k:x["whole"]["examples"] for k,x in pools.items()}=={"kam":768,"dot":768,"pretrained":256}
    result={"experiment":"E152","parser_source_sha256":sha(BASE/"parser.py"),
            "parser_custody_sha256":sha(args.work/"custody.json"),"stop_config_audit":audit_stop(args.stage,args.model_config),
            "checkpoints":checkpoints,"pooled":pools,"generated_parser_fixture":generated_fixture,
            "all_original_per_checkpoint_em_and_f1_recomputed_exactly":True,
            "source_gpus_run_for_diagnostic":0,"new_queries_or_model_forwards":0,"per_item_output_fields_exported":0}
    write(args.work/"aggregate.json",result)
    print("Verified exact source and completed count-only E152 diagnostic.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("run","stage","gold","model-config","work"):
        p.add_argument(f"--{name}",type=Path,required=True)
    analyze(p.parse_args())
