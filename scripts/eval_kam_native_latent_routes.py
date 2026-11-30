#!/usr/bin/env python3
"""Compare exact binary path mixtures with committed native endpoint retrieval."""

import argparse
from fractions import Fraction
from math import exp
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, rank, stable
from kam_math_kl_protocol import write_json
from prepare_kam_native_latent_routes import CORPORA, PROTOCOL
from run_kam_evidence_binding import GPU, read

ROUTES = ("direct","hard","mixture","certified","lexical")
LIMIT = 2304


def probability(margin):
    e=exp(-abs(margin))
    return Fraction(1/(1+e) if margin>=0 else e/(1+e))


def decide(value):
    return 1 if 2*value>1 else 0 if 2*value<1 else None


def resolve(first,conditions):
    prior=[1-first,first]
    chosen=int(first>Fraction(1,2))
    kept=prior[chosen]
    partial=kept*conditions[chosen]
    low,high=partial,partial+1-kept
    certificate=decide(low) if low>Fraction(1,2) else decide(high) if high<Fraction(1,2) else None
    combined=sum(weight*r for weight,r in zip(prior,conditions,strict=True))
    mixture=decide(combined)
    if certificate is not None:
        assert certificate==mixture
    return {"chosen":chosen,"hard":decide(conditions[chosen]),"mixture":mixture,
            "certified":certificate if certificate is not None else mixture,"skipped":certificate is not None}


def prompts(tokenizer,question,docs,context,first):
    instruction=("Choose the earlier passage that contains the entity or relationship needed to answer the question."
                 if first else "Choose the endpoint passage that supplies the answer. Use earlier context if it identifies the relevant entity.")
    fixed=f"{instruction} Reply with the letter assigned to the right passage.\n\nQuestion:\n{question}\n\n"
    if context:
        fixed+="Earlier context:\n"+context+"\n\n"
    fixed+="Candidate passage 1:\n"+docs[0]+"\n\nCandidate passage 2:\n"+docs[1]
    encoded=[]
    for a in (1,2):
        prompt=f"{fixed}\n\nA means passage {a}. B means passage {3-a}.\n\nChoice:"
        chat=tokenizer.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True)
        encoded.append(tokenizer.encode(chat,add_special_tokens=False))
    assert len(encoded[0])==len(encoded[1])<=LIMIT
    return encoded


def run(work,root,corpus):
    import torch

    from eval_kam_pretrained import pad
    from kam_adapter_preservation import load_registered_model, model_identity

    path=work/"route-manifest.json"
    meta=read(path)
    assert meta["protocol"]==PROTOCOL and torch.cuda.get_device_name()==GPU
    source=work/f"route-{corpus}.json"
    pin=meta["panels"][corpus]
    assert digest(source)==pin["input_sha256"]
    records=read(source)
    assert [r["id"] for r in records]==pin["group_ids"]
    model,tokenizer=load_registered_model(root)
    codes=[tokenizer.encode(a,add_special_tokens=False) for a in ("A","B")]
    assert all(len(t)==1 for t in codes) and codes[0]!=codes[1]
    letters=[v[0] for v in codes]

    def forward(question,docs,context="",first=False):
        torch.cuda.synchronize()
        began=perf_counter()
        packed=prompts(tokenizer,question,docs,context,first)
        ids,mask=pad(packed,tokenizer.pad_token_id)
        pos=(mask.long().cumsum(-1)-1).clamp_min(0)
        hidden=model.model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state
        selected=model.lm_head(hidden[:,-1])[:,letters].float()
        (a0,b0),(a1,b1)=selected.tolist()
        ms=(perf_counter()-began)*1000
        margin=((b0-a0)-(b1-a1))/2
        return margin,ms

    outcomes=[]
    order=sorted(records,key=lambda r:stable(PROTOCOL+r["id"]))
    with torch.inference_mode():
        example=order[0]["questions"][0]
        forward(example["question"],example["early_candidates"],first=True)
        forward(example["question"],example["end_candidates"],example["early_candidates"][0])
        forward(example["question"],example["end_candidates"],"\n\n".join(example["early_candidates"]))
        for group in order:
            for sample in group["questions"]:
                question,early,endpoint=map(sample.get,("question","early_candidates","end_candidates"))
                taken,t_first=forward(question,early,first=True)
                p=probability(taken)
                priority=int(p>Fraction(1,2))
                cond=[None,None]
                conditional_time=[None,None]
                for i in (priority,1-priority):
                    cond[i],conditional_time[i]=forward(question,endpoint,early[i])
                direct,t_direct=forward(question,endpoint,"\n\n".join(early))
                r=[probability(v) for v in cond]
                selectors=resolve(p,r)
                p_route=[1-p,p]
                merged=selectors["mixture"]
                terms=[p_route[i]*(r[i] if merged==1 else 1-r[i]) for i in (0,1)]
                best_route=None if merged is None or terms[0]==terms[1] else int(terms[1]>terms[0])
                base=rank(question,early,limit=1)[0]
                lexical=rank(question+" "+early[base],endpoint,limit=1)[0]
                result={"id":sample["id"],"pair":group["id"],"family":group["family"],"gold":sample["gold"],
                        "linked_end_foil":group.get("linked_end_foil"),"bridge":taken,"conditional":cond,
                        "direct":direct,"mixture_explaining_route":best_route,
                        "decision":{arm:selectors[arm] for arm in ("hard","mixture","certified")},
                        "chosen_earlier":selectors["chosen"],"skipped":selectors["skipped"],"lexical":[base,lexical],
                        "milliseconds":{"bridge":t_first,"conditional":conditional_time,"direct":t_direct}}
                outcomes.append(result)
    assert {r["id"] for r in outcomes}==set(pin["question_ids"])
    write_json(work/f"latent-route-{corpus}.json",
               {"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"manifest_sha256":digest(path),
                "gpu":GPU,"model":model_identity(root)[:2],"rows":outcomes})


def summary(work):
    from collections import Counter
    from eval_kam_squad_answerability_transfer import article_ci

    meta=work/"route-manifest.json"
    spec=read(meta)
    outputs,raw={},{}
    for corpus in CORPORA:
        path=work/f"latent-route-{corpus}.json"
        receipt=read(path)
        assert receipt["protocol"]==PROTOCOL and receipt["source_sha256"]==digest(Path(__file__))
        assert receipt["manifest_sha256"]==digest(meta)
        rows=receipt["rows"]
        assert {r["id"] for r in rows}==set(spec["panels"][corpus]["question_ids"])
        raw[path.stem]=digest(path)
        gold=np.asarray([row["gold"] for row in rows])
        outcomes={arm:[] for arm in ROUTES}
        timings={arm:[] for arm in ROUTES if arm!="lexical"}
        for row in rows:
            p=probability(row["bridge"])
            replay=resolve(p,[probability(v) for v in row["conditional"]])
            assert all(replay[k]==v for k,v in row["decision"].items()) and replay["skipped"]==row["skipped"]
            for arm in ("hard","mixture","certified"):
                outcomes[arm].append(row["decision"][arm])
            outcomes["direct"].append(decide(probability(row["direct"])))
            outcomes["lexical"].append(row["lexical"][1])
            ms=row["milliseconds"]
            one=ms["bridge"]+ms["conditional"][replay["chosen"]]
            both=ms["bridge"]+sum(ms["conditional"])
            for arm,value in (("direct",ms["direct"]),("hard",one),("mixture",both),
                              ("certified",one if replay["skipped"] else both)):
                timings[arm].append(value)
        accuracy={arm:np.asarray([prediction==target for prediction,target in zip(options,gold[:,1],strict=True)])
                  for arm,options in outcomes.items()}
        chose=np.asarray([r["chosen_earlier"] for r in rows])==gold[:,0]
        explain=np.asarray([r["mixture_explaining_route"] for r in rows])==gold[:,0]
        linked=np.asarray([r["linked_end_foil"] for r in rows])
        cohorts={"all":np.ones(len(rows),dtype=bool)}
        if corpus=="hotpot":
            cohorts|={"linked":linked==True,"unlinked":linked==False}
        families=np.asarray([r["family"] for r in rows])
        result={}
        for key,keep in cohorts.items():
            if not keep.any():
                continue
            values={arm:float(x[keep].mean()) for arm,x in accuracy.items()}
            difference=accuracy["mixture"].astype(float)-accuracy["hard"]
            stats=article_ci(difference[None,keep],families[keep])
            skipped=int(sum(r["skipped"] for r,k in zip(rows,keep,strict=True) if k))
            n=int(keep.sum())
            result[key]={"num_questions":n,"endpoint":values,"mixture_minus_hard":stats,
                         "first_hop":float(chose[keep].mean()),"hard_complete_path":float((chose&accuracy["hard"])[keep].mean()),
                         "mixture_complete_path":float((explain&accuracy["mixture"])[keep].mean()),
                         "alternative_skips":skipped,"skip_rate":skipped/n}
        main=result["all"]
        assert outcomes["certified"]==outcomes["mixture"]
        outputs[corpus]={"cohorts":result,"marginal_status":dict(Counter(r["skipped"] for r in rows)),
                         "p50_read_ms":{k:median(v) for k,v in timings.items()},
                         "paired_median_certified_speed_gain":median(1-a/b for a,b in zip(timings["certified"],timings["mixture"],strict=True)),
                         "size_qualified":spec["panels"][corpus]["meets_size"],"quality_pass":spec["panels"][corpus]["meets_size"]
                        and main["mixture_minus_hard"]["pair_mean"]>=.05
                        and main["mixture_minus_hard"]["article_bootstrap95_given_seeds"][0]>0,
                        "certificate_pass":main["skip_rate"]>=.30}
    return {"protocol":PROTOCOL,"manifest_sha256":digest(meta),"raw_sha256":raw,"corpora":outputs}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    infer=sub.add_parser("run")
    infer.add_argument("work",type=Path)
    infer.add_argument("model",type=Path)
    infer.add_argument("corpus",choices=CORPORA)
    aggregate=sub.add_parser("summary")
    aggregate.add_argument("work",type=Path)
    aggregate.add_argument("output",type=Path)
    a=p.parse_args()
    if a.mode=="run":
        run(a.work,a.model,a.corpus)
    else:
        write_json(a.output,summary(a.work))
