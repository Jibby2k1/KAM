"""Apply the unmodified official DROP scorer to sealed local checkpoint completions."""
from argparse import ArgumentParser
import contextlib
from decimal import Decimal, InvalidOperation
import io
from pathlib import Path
import sys

import numpy as np

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/"stage-v1"))
from common import model_id, model_runs, plan, read, sha, write
import official_drop


def raw_score(pred,row):
    answers=[row["answer"],*row.get("validated_answers",[])]
    official=[official_drop.answer_json_to_strings(a)[0] for a in answers]
    pairs=[official_drop.get_metrics(pred,ans) for ans in official if ans and ans[0].strip()]
    assert pairs
    return tuple(max(float(p[i]) for p in pairs) for i in range(2))


def published_score(gold,answers):
    assert set(gold)==set(answers)
    vals=[raw_score(answers[k],v["qa_pairs"][0]) for k,v in gold.items()]
    ref_out=io.StringIO()
    with contextlib.redirect_stdout(ref_out):
        overall=official_drop.evaluate_json(gold,answers)
    result=np.asarray(vals,dtype=np.float64)
    assert np.allclose(result.mean(0),overall,rtol=0,atol=1e-15)
    return result


def decimal_sensitivity(pred,row):
    from census import SCALAR
    if SCALAR.fullmatch(pred) is None:
        return False
    try:
        a=Decimal(pred.replace(",",""))
        nums=(q.get("number","") for q in [row["answer"],*row.get("validated_answers",[])])
        return any(Decimal(g.strip().replace(",",""))==a for g in nums if isinstance(g,str) and SCALAR.fullmatch(g.strip()))
    except InvalidOperation:
        return False


def fixture():
    def numeric(case,num,alternates=()):
        q={"query_id":case,"answer":{"number":num,"spans":[],"date":{}}}
        q["validated_answers"]=[{"number":n,"spans":[],"date":{}} for n in alternates]
        return {"qa_pairs":[q]}
    payload={"zero":numeric("zero","0"),"decimal":numeric("decimal","42.5"),
             "alt":numeric("alt","17",("21",)),"other":numeric("other","42"),
             "prose":numeric("prose","32"),"negative":numeric("negative","-14"),
             "empty":numeric("empty","1"),"comma":numeric("comma","1234")}
    preds={"zero":"0.00","decimal":"42.50","alt":"21","other":"43",
           "prose":"32 yards","negative":"14","empty":"","comma":"1,234"}
    direct=published_score(payload,preds)
    analysis={"fixture_examples":len(preds),"full_author_evaluate_json_parity":True,
              "results":{n:pair.tolist() for n,pair in zip(payload,direct,strict=True)},
              "negative_sign_control_official":float(direct[5,0]),
              "negative_sign_control_strict_decimal":decimal_sensitivity(preds["negative"],payload["negative"]["qa_pairs"][0])}
    assert (direct[:3]==1).all() and (direct[3]==0).all() and direct[4,0]==0 and direct[4,1]>0
    assert not analysis["negative_sign_control_strict_decimal"]
    return analysis


def aggregate(args,spec):
    source=BASE/"stage-v1"
    assert sha(source/"official_drop.py")==spec["numeric_scoring"]["sha256"]
    seal=read(source/"source-seal.json")
    gold_file=args.gold
    assert sha(gold_file)==seal["scorer_gold_sha256"]
    gold=read(gold_file)
    prompts=read(source/"benchmark-prompts.json")
    assert sha(source/"benchmark-prompts.json")==seal["panels"]["benchmark"]["sha256"]
    order=list(gold)
    assert order==sorted(row["id"] for row in prompts)
    d={row["id"]:row["domain"] for row in prompts}
    blocks={name:np.array([i for i,k in enumerate(order) if d[k]==name]) for name in spec["sample"]["benchmark"]}
    assert {k:len(b) for k,b in blocks.items()}==spec["sample"]["benchmark"]
    t=read(args.run/"terminal.json")
    assert t["status"]=="all-models-complete" and t["complete_models"]==7
    assert t["protocol_sha256"]==sha(source/"protocol.json")
    assert t["admission_sha256"]==sha(args.run/"timing-admission.json")
    assert read(args.run/"timing-admission.json")["go"] is True
    pins=read(source/"checkpoints.json")
    values,receipt={},{}
    for k in [model_id(x) for x in model_runs(spec)]:
        out=args.run/f"output-{k}.json"
        assert sha(out)==t["output_sha256"][k]
        r=read(out)
        assert (r["run"],r["prompt_sha256"],r["selection_sha256"],r["adapter_sha256"],r["gpu"])==(
              k,seal["panels"]["benchmark"]["sha256"],spec["selection_sha256"],
              pins["models"][k]["adapter_sha256"],spec["runtime"]["expected_gpu"])
        rows=r["rows"]
        assert [x["id"] for x in rows]==order
        answers={x["id"]:x["completion"] for x in rows}
        assert all(a.strip()==a for a in answers.values())
        values[k]=measures=published_score(gold,answers)
        assert all(x["stop"] in ("budget","eos") and 0<=x["generated"]<=spec["steps"] for x in rows)
        strict=sum(decimal_sensitivity(answers[i],gold[i]["qa_pairs"][0]) for i in order)
        caps=np.array([x["stop"]=="budget" for x in rows])
        receipt[k]={"official_em_f1":measures.mean(0).tolist(),"strict_signed_decimal_sensitivity":strict/len(order),
                    "official_no_cap_credit_em_f1":np.where(caps[:,None],0.,measures).mean(0).tolist(),
                    "no_response":sum(not x for x in answers.values()),"cap_hits":int(caps.sum()),
                    "per_domain":{name:measures[index].mean(0).tolist() for name,index in blocks.items()},
                    "batches":len(r["benchmark_batch_s"]),"p50_batch_s":float(np.median(r["benchmark_batch_s"])),
                    "peak_allocated_mib":r["peak_allocated_mib"]}
    rng=np.random.default_rng(spec["primary"]["bootstrap_seed"])
    seeds=spec["model"]["seeds"]
    draws=spec["primary"]["draws"]
    sidx=rng.integers(len(seeds),size=(draws,len(seeds)))
    iidx=np.concatenate([rng.choice(block,size=(draws,len(block))) for block in blocks.values()],axis=1)
    kam,dot=(np.stack([values[f"{s}-{spec['model']['recipe']}-{arm}"] for s in seeds]) for arm in ("kam","dot"))
    delta=kam-dot
    sim=np.concatenate([delta[s[:, :, None],i[:,None,:],:].mean(axis=(1,2))
                       for s,i in zip(np.array_split(sidx,32),np.array_split(iidx,32),strict=True)])
    lo,hi=np.quantile(sim,[.025,.975],axis=0)
    margin=spec["primary"]["minimum_effect"]
    point=delta.mean(axis=(0,1))
    decision="inconclusive"
    if point[0]>=margin and lo[0]>0:
        decision="KAM-superiority"
    elif point[0]<=-margin and hi[0]<0:
        decision="KAM-deficit"
    return {"models":receipt,"baseline_untouched":values["0-untouched-pretrained"].mean(0).tolist(),
            "mean_kam":kam.mean(axis=(0,1)).tolist(),"mean_dot":dot.mean(axis=(0,1)).tolist(),
            "paired_delta_em_f1":point.tolist(),"paired_95pct_by_em_f1":np.stack((lo,hi),axis=1).tolist(),
            "per_seed_delta_em_f1":delta.mean(1).tolist(),"official_evaluate_json_crosscheck_all_models":True,
            "held_source_components":len(order),"benchmark_decision_em":decision,
            "KAM_noninferiority":bool(lo[0]>-margin),"KAM_equivalence":bool(lo[0]>=-margin and hi[0]<=margin),
            "protocol_sha256":sha(source/"protocol.json"),"terminal_sha256":sha(args.run/"terminal.json")}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--run",type=Path)
    p.add_argument("--gold",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    protocol=plan()
    assert sha(BASE/"stage-v1"/"official_drop.py")==protocol["numeric_scoring"]["sha256"]
    write(args.output,fixture() if args.fixture else aggregate(args,protocol))
