#!/usr/bin/env python3
"""Route dense response-query keys with visible lexical cues at a fixed budget."""

import argparse
from collections import Counter
from itertools import accumulate
from math import fsum, log1p
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable, words
from eval_kam_evidence_state_swaps import CORPORA, experiment_cases
from eval_kam_multilayer_evidence_probe import VIEWS
from eval_kam_squad_answerability_transfer import article_ci
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, read

PROTOCOL = "kam-lexical-dense-keys-v1"
POLICIES = ("full-tail", "position-only", "lexical", "oracle", "protected")
BUDGET = 2048
BLOCK = 256
HEAD = 128
TAIL = 256
DENSE = 8
READOUTS = ("original-margin", "full-width")
WORD_SKIP = frozenset("a an and are as at be by for from had has have how in is it of on or that the to was were what when where who which with".split())


def positions_only(blocks):
    # Hash coordinates rather than document identity or content.
    return sorted(range(len(blocks)),key=lambda i:stable(f"{PROTOCOL}:{len(blocks)}:{i}"))


def bm25(question, texts):
    query = sorted(set(words(question))-WORD_SKIP)
    counts=[Counter(words(text)) for text in texts]
    if not counts:
        return []
    freq=Counter(word for row in counts for word in query if row[word])
    weight={word:log1p((len(counts)-freq[word]+.5)/(freq[word]+.5)) for word in query}
    avg=max(1.,sum(sum(row.values()) for row in counts)/len(counts))
    scores=[]
    for row in counts:
        length=.3+.9*sum(row.values())/avg
        scores.append(fsum(weight[t]*row[t]*2.2/(row[t]+length) for t in query))
    return sorted(range(len(counts)),key=lambda i:(-scores[i],i))


def question_text(tokenizer, ids):
    tail=tokenizer.decode(ids[-768:],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    start,marker,remaining=tail.rpartition("\n\nQuestion: ")
    question=remaining.split("<|eot_id|>",1)[0]
    assert start and marker and question.strip() and "<|" not in question
    return question.strip()


def select(ids, witness, mode, tokenizer):
    length=len(ids)
    if mode=="full-tail" or length<=BUDGET:
        return list(range(length))
    fixed=set(range(HEAD))|set(range(length-TAIL,length))
    potential=[range(lo,min(lo+BLOCK,length-TAIL)) for lo in range(HEAD,length-TAIL,BLOCK)]
    if mode=="position-only":
        order=positions_only(potential)
    else:
        surfaces=tokenizer.batch_decode([ids[r.start:r.stop] for r in potential],clean_up_tokenization_spaces=False)
        order=bm25(question_text(tokenizer,ids),surfaces)
    if mode=="oracle":
        fixed.update(sorted(witness-fixed)[:BUDGET-len(fixed)])
    empty=BUDGET-len(fixed)
    if empty:
        others=[i for k in order for i in potential[k] if i not in fixed]
        fixed.update(others[:empty])
    selected=sorted(fixed)
    assert len(selected)==min(length,BUDGET) and selected[-DENSE:]==list(range(length-DENSE,length))
    return selected


def run(work,qasper,natural,root,source,checkpoints,corpus,seed):
    import torch

    from eval_kam_qasper_abstention import canonical_margin
    from eval_kam_qasper_open_answer import BatchAttention, RaggedAttention, batch_tokens, packing
    from eval_kam_qasper_sufficiency import unembed
    from kam_answer_abstention_fit import RUNS, load_trained
    from kam_live_token_factorial import GPU
    from kam_pretrained_adapters import mixed_precision
    from prepare_kam_long_sparse import load_locked_tokenizer

    cases=experiment_cases(work,qasper,natural,corpus)
    manifest=work/"multilayer-evidence-manifest.json"
    lock=natural/"qasper-full-width-lock.json"
    readout=read(lock)
    selected=read(qasper/"choice.json")
    assert torch.cuda.get_device_name()==GPU and readout["checkpoint_sha256"]==selected["adapter_sha256"]
    with torch.inference_mode():
        _,model,stack,_,identity=load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
        assert identity["adapter_sha256"]==selected["adapter_sha256"][str(seed)]
        stack.context(None,False)
        tokenizer,tokenfile=load_locked_tokenizer(root)
        assert digest(tokenfile)==read(qasper/"manifest.json")["source_inputs"]["tokenizer_sha256"]
        abstain=tokenizer.encode("INSUFFICIENT",add_special_tokens=False)[0]
        weights=torch.tensor(readout["weights"],dtype=torch.float32,device="cuda")
        reader=RaggedAttention(model)

        def forward(data,indices,position):
            with mixed_precision():
                hidden=model.model(input_ids=data,use_cache=False).last_hidden_state[indices,position]
            logits=unembed(model,hidden)
            return torch.stack((canonical_margin(logits,abstain),hidden.float()@weights),dim=1)

        def evaluate(data,indices,cursor,lengths,rows,witness,arm):
            width=data.size(1)
            starts=[n-DENSE for n in lengths]
            hints=witness if arm=="oracle" else [frozenset()]*len(rows)
            choices=[] if arm=="protected" else [select(row["ids"],known,arm,tokenizer)
                                                 for row,known in zip(rows,hints,strict=True)]
            if choices:
                counts=[len(x) for x in choices]
                key_ids=[b*width+p for b,positions in enumerate(choices) for p in positions]
                key_map=(torch.tensor(key_ids,device="cuda",dtype=torch.long),
                         torch.tensor([0,*accumulate(counts)],device="cuda",dtype=torch.int32),max(counts))
                queries={"budgeted":packing(width,starts,lengths)}
                spans=list(zip(starts,lengths,strict=True))
            else:
                key_map,queries=(),{}
                spans=[(n,n) for n in lengths]
            mark="protected" if arm=="protected" else "budgeted"
            reader.mode=mark
            reader.plan=BatchAttention(tuple(lengths),width,key_map,queries,
                         {mark:torch.tensor(spans,dtype=torch.int32,device="cuda")})
            return forward(data,indices,cursor-1), choices

        output=[]
        for start in range(0,len(cases),BATCH):
            samples=cases[start:start+BATCH]
            witness=[{i for record in r["edit_ranges"] for i in range(*record["removed"])} for r in samples]
            assert all(witness)
            by_view={}
            for vi,view in enumerate(VIEWS):
                rows=[row|{"ids":row["views"][view]} for row in samples]
                data,indices,cursor,lengths=batch_tokens(reader,rows)
                cut=(start//BATCH+vi+SEEDS.index(seed))%len(POLICIES)
                arms={}
                with reader.installed():
                    for arm in POLICIES[cut:]+POLICIES[:cut]:
                        if start==0:
                            evaluate(data,indices,cursor,lengths,rows,witness,arm)
                        torch.cuda.synchronize()
                        began=perf_counter()
                        values,choices=evaluate(data,indices,cursor,lengths,rows,witness,arm)
                        scores=values.tolist()
                        seconds=perf_counter()-began
                        geometry=[{"kept":len(x),"witness_tokens":len(w),"kept_witness":len(w.intersection(x))}
                                  for x,w in zip(choices,witness,strict=True)] if choices else []
                        assert torch.isfinite(values).all()
                        arms[arm]={"scores":scores,"selected":geometry,"seconds":seconds}
                by_view[view]=arms
            output.append({"titles":[row["title_sha256"] for row in samples],"views":by_view})
    write_json(work/f"lexical-dense-{corpus}-{seed}.json",
               {"protocol":PROTOCOL,"corpus":corpus,"seed":seed,"gpu":GPU,"source_sha256":digest(Path(__file__)),
                "manifest_sha256":digest(manifest),"readout_sha256":digest(lock),"checkpoint_sha256":identity["adapter_sha256"],
                "batches":output})


def summary(work):
    source=work/"multilayer-evidence-manifest.json"
    spec=read(source)
    probe=work/"qasper-full-width-lock.json"
    locked=read(probe)
    results,hashes={},{}
    for corpus in CORPORA:
        titles=np.asarray(spec["cohorts"]["test"] if corpus=="qasper" else spec["natural_titles"])
        batches=[]
        for seed in SEEDS:
            file=work/f"lexical-dense-{corpus}-{seed}.json"
            raw=read(file)
            assert (raw["protocol"],raw["corpus"],raw["seed"])==(PROTOCOL,corpus,seed)
            assert raw["manifest_sha256"]==digest(source) and raw["readout_sha256"]==digest(probe)
            assert raw["checkpoint_sha256"]==locked["checkpoint_sha256"][str(seed)] and raw["source_sha256"]==digest(Path(__file__))
            assert [x for b in raw["batches"] for x in b["titles"]]==titles.tolist()
            hashes[file.stem]=digest(file)
            batches.append(raw["batches"])
        effects,arms={},{}
        for arm in POLICIES:
            s=np.array([[[item for b in shard for item in b["views"][view][arm]["scores"]]
                         for shard in batches] for view in VIEWS])
            assert s.shape==(2,len(SEEDS),len(titles),len(READOUTS))
            effects[arm]=s[0]-s[1]
            rows=[b["views"][v][arm] for shard in batches for b in shard for v in VIEWS]
            sham=[x for b in batches[0] for x in b["views"]["sham"][arm]["selected"]]
            finite_fields={"mean_witness_recall":float(np.mean([r["kept_witness"]/r["witness_tokens"] for r in sham])),
                           "all_witness_fraction":float(np.mean([r["kept_witness"]==r["witness_tokens"] for r in sham]))} if sham else {}
            arms[arm]={"edit_margin":{label:article_ci(effects[arm][...,i],titles) for i,label in enumerate(READOUTS)},
                       "prefill_ms_p50_p95":(1000*np.quantile([x["seconds"] for x in rows],(.5,.95))).tolist(),
                       **finite_fields}
        direct={col:{label:article_ci(effects["lexical"][...,i]-effects[col][...,i],titles)
                      for i,label in enumerate(READOUTS)} for col in ("position-only","full-tail","oracle")}
        score=direct["position-only"]["original-margin"]
        bound=direct["full-tail"]["original-margin"]["article_bootstrap95_given_seeds"][0]
        results[corpus]={"arms":arms,"lexical_minus":direct,"passes":score["article_mean"]>=.2 and
                         score["article_bootstrap95_given_seeds"][0]>0 and bound>-.2}
    return {"protocol":PROTOCOL,"manifest_sha256":digest(source),"raw_sha256":hashes,"corpora":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest="mode",required=True)
    infer=cmd.add_parser("run")
    for field in ("work","qasper","natural","model","source","checkpoints"):
        infer.add_argument(field,type=Path)
    infer.add_argument("corpus",choices=CORPORA)
    infer.add_argument("seed",type=int,choices=SEEDS)
    agg=cmd.add_parser("summary")
    agg.add_argument("work",type=Path)
    agg.add_argument("output",type=Path)
    a=p.parse_args()
    if a.mode=="run":
        run(a.work,a.qasper,a.natural,a.model,a.source,a.checkpoints,a.corpus,a.seed)
    else:
        write_json(a.output,summary(a.work))
