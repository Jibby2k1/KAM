#!/usr/bin/env python3
"""Separate evidence placement from moving original QASPER article tokens."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_kam_nq_lexical_localization import locate
from audit_kam_natural_data import digest, stable
from eval_kam_qasper_blind_layout import PROTOCOL as MOVE_PROTOCOL, WIDTH
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_open_answer import measure, publisher_grader
from prepare_kam_qasper_sufficiency import BATCH, DECODE_CAP, SEEDS, keyed, read

PROTOCOL = "kam-qasper-order-preserving-copy-v1"
ARMS = ("original","bm25-tail","uniform-tail","bm25-front")
COHORTS = ("supported_single","supported_multi","native_unanswerable")
PER_COHORT = 96
SHARD = 24
FIELDS = ("answer_f1","answer_em","abstained")


def inserted(tokens, point, payload):
    view = tokens[:point]+payload+tokens[point:]
    assert view[:point]+view[point+len(payload):]==tokens
    return view


def freeze(move, model, output):
    from prepare_kam_long_sparse import load_locked_tokenizer

    source=move/"qasper-layout-manifest.json"
    spec=read(source)
    assert spec["protocol"]==MOVE_PROTOCOL and spec["width"]==WIDTH
    tokenizer, token_file=load_locked_tokenizer(model)
    assert digest(token_file)==spec["tokenizer_sha256"]
    separators=tokenizer.encode("\n\n",add_special_tokens=False)
    extra=WIDTH+2*len(separators)
    choices=[]
    eligible_by_group={}
    for group in COHORTS:
        pool=[r for r in spec["cases"] if r["cohort"]==group and r["eligible"]
              and r["input_tokens"]+extra+DECODE_CAP<=8192]
        eligible_by_group[group]=len(pool)
        assert len(pool)>=PER_COHORT
        pool.sort(key=lambda r:stable(PROTOCOL+r["question_id"]))
        choices.extend(pool[:PER_COHORT])
    choices.sort(key=lambda r:(r["input_tokens"],r["question_id"]))
    assert len({r["paper_id"] for r in choices})==len(choices)==3*PER_COHORT
    n=len(choices)//BATCH
    audits=[min(range(i*n//6,(i+1)*n//6),key=lambda j:stable(PROTOCOL+choices[j*BATCH]["question_id"]))
            for i in range(6)]
    write_json(output,{"protocol":PROTOCOL,"move_manifest_sha256":digest(source),"contexts_sha256":spec["fixture_sha256"],
        "idf_sha256":spec["idf_sha256"],"grader_archive_sha256":spec["grader_archive_sha256"],"grader_sha256":spec["grader_sha256"],
        "choice":choices,"seeds":SEEDS,"arms":ARMS,"batch":BATCH,"papers_per_shard":SHARD,
        "eligible_by_group":eligible_by_group,"separators":separators,"added_tokens":extra,"audited_batches":audits})
    print("eligible",eligible_by_group,"chosen",len(choices),"added",extra,"audit",audits)


def run(work,move,original,qasper_fit,root,source,checkpoints,seed,shard):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens
    from eval_kam_verified_response_cache import benchmark_batch
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision
    from kam_ragged_cached_window import StaticRaggedWindowCache
    from prepare_kam_long_sparse import load_locked_tokenizer

    manifest=work/"qasper-copy-manifest.json"
    lock=read(manifest)
    assert lock["protocol"]==PROTOCOL and torch.cuda.get_device_name()==GPU
    assert lock["move_manifest_sha256"]==digest(move/"qasper-layout-manifest.json")
    contexts=move/"qasper-layout-cases.json"
    assert lock["contexts_sha256"]==digest(contexts) and lock["idf_sha256"]==digest(move/"nq-blind-idf.json")
    older=read(move/"qasper-layout-manifest.json")
    choices=lock["choice"]
    assert 0<=shard<len(choices)//SHARD
    lookup={r["question_id"]:r for r in read(contexts)}
    first=shard*SHARD
    picks=choices[first:first+SHARD]
    selected=[lookup[r["question_id"]] for r in picks]
    idf=read(move/"nq-blind-idf.json")
    frequency=Counter(idf["frequency"])
    tokenizer,token_file=load_locked_tokenizer(root)
    assert digest(token_file)==older["tokenizer_sha256"]
    separator=lock["separators"]
    assert tokenizer.encode("\n\n",add_special_tokens=False)==separator
    grader_source=original/"qasper-test-and-evaluator-v0.3.tgz"
    assert digest(grader_source)==lock["grader_archive_sha256"]
    grader,grader_hash=publisher_grader(grader_source)
    assert grader_hash==lock["grader_sha256"]
    results=[]
    with torch.inference_mode(),mixed_precision():
        _,model,stack,_,receipt=load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
        assert receipt["adapter_sha256"]==read(qasper_fit/"choice.json")["adapter_sha256"][str(seed)]
        stack.context(None,False)
        reader,cache=RaggedAttention(model),StaticRaggedWindowCache(model)
        reader.mode="tail-32"
        eos=torch.tensor(model.generation_config.eos_token_id,device="cuda").reshape(1,-1)
        warmed=set()
        for at in range(0,len(selected),BATCH):
            rows, commits=selected[at:at+BATCH],picks[at:at+BATCH]
            bodies={arm:[] for arm in ARMS}
            preparation={arm:0. for arm in ARMS}
            for row,expected in zip(rows,commits,strict=True):
                tokens,body=row["ids"],row["body"]
                assert (keyed(tokens),len(tokens),body)==(expected["input_sha256"],expected["input_tokens"],expected["body"])
                before=perf_counter()
                windows,_,where,_=locate(tokenizer,tokens,body,row["question"],idf["total"],frequency,WIDTH)
                a,b=windows[where]
                selected_payload=separator+tokens[a:b]+separator
                selection_cost=perf_counter()-before
                before=perf_counter()
                other=int(stable(PROTOCOL+":uniform:"+row["question_id"]),16)%len(windows)
                left,right=windows[other]
                uniform_payload=separator+tokens[left:right]+separator
                preparation["uniform-tail"]+=perf_counter()-before
                bodies["original"].append({"ids":tokens})
                for arm,point,payload in (("bm25-tail",body[1],selected_payload),
                    ("uniform-tail",body[1],uniform_payload),("bm25-front",body[0],selected_payload)):
                    before=perf_counter()
                    ids=inserted(tokens,point,payload)
                    preparation[arm]+=perf_counter()-before
                    if arm.startswith("bm25"):
                        preparation[arm]+=selection_cost
                    assert len(ids)-len(tokens)==lock["added_tokens"]
                    bodies[arm].append({"ids":ids})
            batch_number=(first+at)//BATCH
            audit=batch_number in lock["audited_batches"]
            turn=(batch_number+SEEDS.index(seed))%len(ARMS)
            stats={}
            for index,arm in enumerate(ARMS[turn:]+ARMS[:turn]):
                data,indices,cursor,lengths=batch_tokens(reader,bodies[arm])
                varied=("retried","uncached") if (batch_number+index)%2 else ("uncached","retried")
                values=benchmark_batch(model,stack,reader,cache,data,indices,cursor,lengths,eos,
                                       varied if audit else ("retried",),warmed)
                result=values["retried"]
                bits=None
                if audit:
                    baseline=values["uncached"]
                    bits={"matches":((baseline["ids"]==result["ids"]).all(dim=-1)&
                                     (baseline["counts"]==result["counts"])).tolist(),
                          "first_logits_bitwise":torch.equal(baseline["first_logits"],result["first_logits"])}
                data=[measure(grader,tokenizer.decode(ids[:n],skip_special_tokens=True),row["gold"])
                      for row,ids,n in zip(rows,result["ids"].tolist(),result["counts"].tolist(),strict=True)]
                stats[arm]={"metrics":data,"audit":bits,"first_mismatch":result["first_mismatch_step"],
                    "uncached_fallback":result["retry"]["second_mismatch_step"] is not None,
                    "route_seconds":preparation[arm],
                    **{k:result[k] for k in ("first_seconds","generation_seconds","peak_bytes")}}
            results.append({"ids":[r["question_id"] for r in rows],"arms":stats})
    write_json(work/f"qasper-copy-{seed}-{shard}.json",{"protocol":PROTOCOL,"seed":seed,"shard":shard,
        "adapter_sha256":receipt["adapter_sha256"],"grader_sha256":grader_hash,"manifest_sha256":digest(manifest),
        "source_sha256":digest(Path(__file__)),"device":GPU,"batches":results})


def summarize(work):
    path=work/"qasper-copy-manifest.json"
    spec=read(path)
    assert spec["protocol"]==PROTOCOL and tuple(spec["arms"])==ARMS
    cp=read(work/"qasper-choice.json")
    cases=spec["choice"]
    files, readings={},{seed:[] for seed in SEEDS}
    for seed,shard in product(SEEDS,range(len(cases)//SHARD)):
        f=work/f"qasper-copy-{seed}-{shard}.json"
        r=read(f)
        assert (r["seed"],r["shard"],r["protocol"])==(seed,shard,PROTOCOL)
        assert r["adapter_sha256"]==cp["adapter_sha256"][str(seed)] and r["manifest_sha256"]==digest(path)
        assert r["grader_sha256"]==spec["grader_sha256"]
        wanted=[x["question_id"] for x in cases[shard*SHARD:(shard+1)*SHARD]]
        assert [qid for b in r["batches"] for qid in b["ids"]]==wanted
        readings[seed].extend(r["batches"])
        files[f.stem]=digest(f)
    labels=np.array([r["cohort"] for r in cases])
    pap=np.array([r["paper_id"] for r in cases])
    group={"supported":labels!=COHORTS[-1],**{c:labels==c for c in COHORTS}}
    choice,metrics,receipt={}, {}, {}
    for arm in ARMS:
        rows=[b["arms"][arm] for records in readings.values() for b in records]
        choice[arm]={k:np.array([[x[k] for b in readings[seed] for x in b["arms"][arm]["metrics"]]
                                 for seed in SEEDS],dtype=float) for k in FIELDS}
        audit=[r["audit"] for r in rows if r["audit"] is not None]
        assert len(audit)==len(SEEDS)*len(spec["audited_batches"])
        receipt[arm]={"audited_total":len(audit)*BATCH,"exact_outputs":sum(sum(x["matches"]) for x in audit),
            "first_logits_bitwise":all(x["first_logits_bitwise"] for x in audit),
            "generation_time_p50_p95":np.quantile([r["generation_seconds"]+r["route_seconds"] for r in rows],(.5,.95)).tolist(),
            "first_compute_time_p50_p95":np.quantile([r["first_seconds"]+r["route_seconds"] for r in rows],(.5,.95)).tolist(),
            "peak_bytes_p50_p95":np.quantile([r["peak_bytes"] for r in rows],(.5,.95)).tolist()}

    def metrics_for(values):
        return {name:{k:article_ci(v[:,m],pap[m]) for k,v in values.items()} for name,m in group.items()}

    metrics={arm:metrics_for(data) for arm,data in choice.items()}
    deltas={control:metrics_for({k:v-choice[control][k] for k,v in choice["bm25-tail"].items()})
            for control in ("original","uniform-tail","bm25-front")}
    base=deltas["original"]
    f1=base["supported"]["answer_f1"]
    abst=base[COHORTS[-1]]["abstained"]
    evidence=deltas["uniform-tail"]["supported"]["answer_f1"]
    return {"protocol":PROTOCOL,"manifest_sha256":digest(path),"raw_sha256":files,"papers":len(cases),
        "metrics":metrics,"bm25_tail_minus":deltas,"serving_and_exactness":receipt,
        "passes_source_selection":evidence["article_mean"]>=.05 and evidence["article_bootstrap95_given_seeds"][0]>0,
        "passes_quality_guardrails":f1["article_mean"]>=-.02 and f1["article_bootstrap95_given_seeds"][0]>=-.05 and
            abst["article_mean"]>=-.02 and abst["article_bootstrap95_given_seeds"][0]>=-.05,
        "passes_fidelity":all(r["exact_outputs"]==r["audited_total"] and r["first_logits_bitwise"] for r in receipt.values())}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    for action, names in (("freeze",("move","model","output")),
                          ("run",("work","move","original","qasper_fit","root","source","checkpoints")),
                          ("summary",("work","output"))):
        c=sub.add_parser(action)
        for n in names:
            c.add_argument(n,type=Path)
        if action=="run":
            c.add_argument("--seed",type=int,choices=SEEDS,required=True)
            c.add_argument("--shard",type=int,required=True)
    args=cli.parse_args()
    if args.action=="freeze":
        freeze(args.move,args.model,args.output)
    elif args.action=="run":
        run(args.work,args.move,args.original,args.qasper_fit,args.root,args.source,args.checkpoints,args.seed,args.shard)
    else:
        write_json(args.output,summarize(args.work))
