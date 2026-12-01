"""Score four preregistered E153 cells from sealed token traces, with no new inference."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys

import numpy as np

BASE=Path(__file__).resolve().parent
STAGE=BASE/"stage-v1"
sys.path.insert(0,str(STAGE))
from common import ident,models,plan,read,sha,write
from runner import clipped
import official_drop
from numeric_diagnostic import classify,reference_set,fixture as numeric_fixture

CELLS=("short32","short96","numeric32","numeric96")
MEASURE=("official_em","official_f1","signed_exact","unique_numeric")


def official(pred,qa):
    refs=[official_drop.answer_json_to_strings(x)[0] for x in [qa["answer"],*qa.get("validated_answers",[])]]
    vals=[official_drop.get_metrics(pred,t) for t in refs if t and t[0].strip()]
    assert vals
    return [float(max(a[i] for a in vals)) for i in (0,1)]


def archive_check(root,stage,spec):
    path=root/"terminal.json"
    terminal=read(path)
    assert terminal["status"]=="complete" and terminal["completed_benchmark_checkpoints"]==7
    assert terminal["benchmark_prompts_deserialized"] and terminal["protocol_sha256"]==sha(stage/"protocol.json")
    files={k:root/f"output-{k}.json" for k in terminal["private_output_sha256"]}
    assert set(files)=={ident(x) for x in models(spec)}
    assert all(sha(p)==terminal["private_output_sha256"][k] for k,p in files.items())
    tp=root/"timing-admission.json"
    assert terminal["timing_admission_sha256"]==sha(tp)
    timing=read(tp)
    assert timing["go"] is True and timing["main_b8_batches"]==224
    assert timing["benchmark_prompts_deserialized_before_admission"] is False
    assert set(timing["checkpoints"])==set(files)
    t=spec["timing"]
    c=timing["checkpoints"]
    assert all(len(x["forced_96_worst_b8_s"])==t["repeats"] and x["historical_exact_prefix_cases"]==16
               and x["peak_allocated_mib"]<=t["max_peak_mib"] for x in c.values())
    main=t["slack"]*sum(max(x["forced_96_worst_b8_s"])*32+x["load_s"]+x["release_s"] for x in c.values())
    assert abs(timing["projected_main_s"]-main)<1e-8
    assert abs(timing["projected_all_in_s"]-(timing["preflight_wall_s"]+main+t["leave_s"]))<1e-8
    assert timing["projected_all_in_s"]<=t["allow_max_s"]
    return files,timing


def score_cases(tok,trace_cfg,data,truth,cap):
    eos=trace_cfg["effective_eos_ids"]
    assert eos and all(type(i) is int for i in eos)
    ordered=list(truth)
    scores=[]
    histories=Counter()
    outputs={}
    for k in ordered:
        t=data[k]
        assert set(t)=={"tokens","first_eos"}
        raw=t["tokens"]
        assert len(raw)<=96 and all(type(i) is int and i>=0 and i not in eos for i in raw)
        if t["first_eos"] is None:
            assert len(raw)==96
        else:
            stop=t["first_eos"]
            assert set(stop)=={"token_id","step"} and stop["token_id"] in eos and stop["step"]==len(raw)+1<=96
        tokens,flag=clipped(t,cap)
        s=tok.decode(tokens,skip_special_tokens=True).strip()
        outputs[k]=s
        histories[flag]+=1
        histories["decoded_empty"]+=not s
        histories["generated_tokens"]+=len(tokens)
        q=truth[k]["qa_pairs"][0]
        _,x,y=classify(s)
        targets=reference_set(q)
        scores.append([*official(s,q),float(x is not None and x in targets),float(y is not None and y in targets)])
    mat=np.asarray(scores,dtype=np.float64)
    with redirect_stdout(io.StringIO()):
        full=official_drop.evaluate_json(truth,outputs)
    assert np.allclose(mat[:,:2].mean(axis=0),full,atol=1e-15,rtol=0)
    return mat,dict(histories)


def stats(buffers,blocks,spec):
    g=spec["gates"]
    rng=np.random.default_rng(g["bootstrap_seed"])
    draws=g["bootstrap_draws"]
    ib=np.concatenate([rng.choice(b,size=(draws,len(b))) for b in blocks],axis=1)
    arms={"pretrained":["0-untouched-pretrained"]}
    for architecture in ("kam","dot"):
        arms[architecture]=[f"{s}-{spec['model']['recipe']}-{architecture}" for s in spec["model"]["seeds"]]
    values={a:{n:np.stack([buffers[k][n] for k in ids]) for n in CELLS} for a,ids in arms.items()}
    seed_indices={n:rng.integers(n,size=(draws,n)) for n in (1,3)}
    def report(a):
        sampled=np.concatenate([a[s[:,:,None],b[:,None,:],:].mean(axis=(1,2))
                   for s,b in zip(np.array_split(seed_indices[len(a)],32),np.array_split(ib,32),strict=True)])
        q=np.quantile(sampled,[.025,.975],axis=0).T
        return {"mean":dict(zip(MEASURE,a.mean(axis=(0,1)).tolist(),strict=True)),
                "intervals":dict(zip(MEASURE,q.tolist(),strict=True)),
                "per_seed":{m:a.mean(axis=1)[:,i].tolist() for i,m in enumerate(MEASURE)}}
    summary={}
    for arm,t in values.items():
        short32,short96,numeric32,numeric96=[t[k] for k in CELLS]
        v={"wording32":numeric32-short32,"wording96":numeric96-short96,
           "short_extension":short96-short32,"numeric_extension":numeric96-numeric32,
           "wording_by_budget":(numeric96-short96)-(numeric32-short32)}
        summary[arm]={"cells":{n:report(a) for n,a in t.items()},
                      "contrasts":{n:report(a) for n,a in v.items()}}
    base=summary["pretrained"]
    fuel=base["cells"]["numeric96"]["mean"]
    competent=fuel["official_em"]>=g["base_numeric96_official_floor"] and fuel["signed_exact"]>=g["base_numeric96_signed_floor"]
    def improves(label,minimum):
        x=base["contrasts"][label]
        return x["mean"]["official_em"]>=minimum and x["intervals"]["official_em"][0]>0 and x["mean"]["signed_exact"]>0
    paired=report(values["kam"]["numeric96"]-values["dot"]["numeric96"])
    pt=paired["mean"]["official_em"]
    lo,hi=paired["intervals"]["official_em"]
    effect=g["fixed_architecture_effect_margin"]
    decision="inconclusive"
    if not competent:
        decision="untouched-competence-gate-failed"
    elif pt>=effect and lo>0:
        decision="KAM-superiority"
    elif pt<=-effect and hi<0:
        decision="KAM-deficit"
    return {"arms":summary,"untouched_competence_passed":competent,
            "untouched_wording96_passed":improves("wording96",g["base_wording_effect_minimum"]),
            "untouched_numeric_extension_passed":improves("numeric_extension",g["base_extension_effect_minimum"]),
            "fixed_numeric96_kam_minus_dot":paired,"fixed_architecture_decision":decision}


def evaluate(args):
    from transformers import AutoTokenizer
    spec=plan()
    assert sha(STAGE/"official_drop.py")==spec["official_scorer_sha256"]
    assert sha(BASE/"numeric_diagnostic.py")==spec["signed_parser_sha256"]
    files,admission=archive_check(args.run,STAGE,spec)
    source=read(STAGE/"source-seal.json")
    assert sha(args.gold)==source["scorer_gold_sha256"]
    assert sha(STAGE/"benchmark-prompts.json")==source["panels"]["benchmark"]["sha256"]
    assert all(sha(args.tokenizer/k)==v for k,v in source["tokenizer_sha256"].items())
    tok=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    truth=read(args.gold)
    rows=read(STAGE/"benchmark-prompts.json")
    order=list(truth)
    assert order==[m["id"] for m in rows] and len(order)==128
    blocks=[np.asarray([i for i,row in enumerate(rows) if row["domain"]==name])
            for name in spec["source_layout"]["benchmark"]]
    assert sorted(map(len,blocks))==[42,86]
    checks=read(STAGE/"checkpoints.json")["models"]
    arrays,metrics={},{}
    for key,path in files.items():
        record=read(path)
        assert record["run"]==key and record["source_seal_sha256"]==sha(STAGE/"source-seal.json")
        assert record["selection_sha256"]==spec["selection_sha256"] and record["adapter_sha256"]==checks[key]["adapter_sha256"]
        assert record["runtime_gpu"]==spec["runtime"]["expected_gpu"] and len(record["b8_timings_s"])==32
        origins=record["original_effective_stop_config"]
        assert origins==admission["checkpoints"][key]["effective_stop_config"]
        assert origins["base_config_sha256"]==source["tokenizer_sha256"]["config.json"]
        arrays[key]={}
        metrics[key]={"cell_means":{},"stop_counts":{},"effective_stop_config":origins,
                      "b8_batch_p50_s":float(np.median(record["b8_timings_s"])),
                      "peak_allocated_mib":record["peak_allocated_mib"]}
        for wording in ("short","numeric"):
            b=record["token_traces"][wording]
            assert list(b)==order
            for cap in (32,96):
                label=f"{wording}{cap}"
                a,counts=score_cases(tok,origins,b,truth,cap)
                arrays[key][label]=a
                metrics[key]["cell_means"][label]=dict(zip(MEASURE,a.mean(axis=0).tolist(),strict=True))
                metrics[key]["stop_counts"][label]=counts
    return {"experiment":"E153","method":"one 96-token trace per reading and wording, reuse exact token prefix",
            "official_grader_exact_per_cell":True,"private_rows_exported":0,"held_components":128,
            "checkpoint_results":metrics,"paired_summary":stats(arrays,blocks,spec),
            "protocol_sha256":sha(STAGE/"protocol.json"),"raw_terminal_sha256":sha(args.run/"terminal.json")}


def fixture():
    from types import SimpleNamespace
    text=lambda ids,skip_special_tokens: {1:"−2",2:"the value is 7",3:"three"}[ids[0]] if ids else ""
    tok=SimpleNamespace(decode=text)
    traces={"a":{"tokens":[1]*32,"first_eos":{"step":33,"token_id":13}},
            "b":{"tokens":[2],"first_eos":{"step":2,"token_id":13}},
            "c":{"tokens":[3]*96,"first_eos":None}}
    y={k:{"qa_pairs":[{"query_id":k,"answer":{"number":v,"spans":[],"date":{}}}]}
       for k,v in zip(traces,("-2","7","3"),strict=True)}
    out32,c32=score_cases(tok,{"effective_eos_ids":[13]},traces,y,32)
    out96,c96=score_cases(tok,{"effective_eos_ids":[13]},traces,y,96)
    assert np.array_equal(out32,out96) and c32["budget"]==2 and c96["budget"]==1
    assert out32[:,2].tolist()==[1.,0.,0.] and out32[:,3].tolist()==[1.,1.,0.]
    assert numeric_fixture()["generated_cases"]==14
    return {"exact_author_grader_and_signed_parser_fixtures":True,"prefix_eos_at_33_is_budget_at_32":True,
            "natural_reference_or_model_rows_scored":0,"gpu_forwards":0}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--fixture",action="store_true")
    for n in ("run","gold","tokenizer"):
        p.add_argument(f"--{n}",type=Path)
    args=p.parse_args()
    write(args.output,fixture() if args.fixture else evaluate(args))
