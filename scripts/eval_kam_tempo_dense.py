#!/usr/bin/env python3
"""Exact GPU dense search and fixed rank fusion on the three frozen TEMPO domains."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_scifact_verification import DEVICE
from kam_math_kl_protocol import write_json
from kam_tempo_temporal_retrieval import (
    CLUSTERED, EXPECTED, FETCH, LINK, REVISION, TAG, evaluate_ranked, rrf, source_paths, verify_file,
)


PROTOCOL = "kam-tempo-retrieval-dense-v1"
QUERY_LIMIT = 512
DOCUMENT_LIMIT = 512
DOCUMENT_BATCH = 128
DOC_BLOCK = 2048
VIEWS = ("lexical","dense","rrf")


def freeze(work):
    lexical = json.loads((work/"tempo-summary.json").read_bytes())
    expected = {}
    for domain in EXPECTED:
        path = work/f"tempo-{domain}-lexical.json"
        identity = lexical["raw_sha256"][path.stem]
        assert digest(path)==identity
        expected[domain]=identity
    write_json(work/"tempo-dense-manifest.json",{"protocol":PROTOCOL,"revision":REVISION,
        "source_sha256":digest(Path(__file__)),"lexical_summary_sha256":digest(work/"tempo-summary.json"),
        "lexical_receipts":expected,"text_max_positions":{"query":QUERY_LIMIT,"document":DOCUMENT_LIMIT},
        "rank_cut":FETCH,"domain_files":{k:v[2] for k,v in EXPECTED.items()}})


def run(work,assets,binding,domain):
    import torch
    from eval_kam_scifact_verification import lock_encoder
    from run_kam_natural_feasibility import Encoder
    from html import unescape

    assert torch.cuda.get_device_name()==DEVICE
    torch.set_float32_matmul_precision("highest")
    lock = work/"tempo-dense-manifest.json"
    pin = json.loads(lock.read_bytes())
    assert pin["protocol"]==PROTOCOL and pin["source_sha256"]==digest(Path(__file__))
    assert pin["rank_cut"]==FETCH and pin["revision"]==REVISION
    frozen = work/f"tempo-{domain}-lexical.json"
    assert digest(frozen)==pin["lexical_receipts"][domain]
    original = json.loads(frozen.read_bytes())
    qnum,dnum,sums = EXPECTED[domain]
    assert tuple(pin["domain_files"][domain])==sums and original["missing_gold_edges"]==0
    sources = source_paths(work,domain)
    queries=verify_file(sources["examples"],qnum,sums[0]).read().to_pylist()
    queries=sorted(queries,key=lambda row:row["id"])
    assert [q["id"] for q in queries]==[r["id"] for r in original["records"]]
    documents=verify_file(sources["documents"],dnum,sums[2])
    encoder_path,encoder_pin=lock_encoder(assets,binding)
    encoder=Encoder(encoder_path,batch=DOCUMENT_BATCH)
    matrix=torch.empty((dnum,384),device="cuda",dtype=torch.float32)
    labels=[]
    torch.cuda.synchronize()
    began=perf_counter()
    for batch in documents.iter_batches(batch_size=DOC_BLOCK,columns=["id","content"]):
        group=batch.to_pylist()
        text=[row["content"] or "" for row in group]
        encoded=encoder(text,"passage",max_length=DOCUMENT_LIMIT).float()
        assert encoded.shape==(len(group),384) and torch.isfinite(encoded).all()
        begin,end=len(labels),len(labels)+len(group)
        matrix[begin:end].copy_(encoded)
        labels.extend(row["id"] for row in group)
    torch.cuda.synchronize()
    index_time=perf_counter()-began
    assert len(labels)==len(set(labels))==dnum
    payload=[TAG.sub(" ",LINK.sub(" ",unescape(q["query"]))) for q in queries]
    prefixed=[f"query: {text}" for text in payload]
    widths=[len(row) for row in encoder.tokenizer(prefixed,add_special_tokens=True,verbose=False)["input_ids"]]

    def retrieve(query_text,exclude):
        encoded=encoder([query_text],"query",max_length=QUERY_LIMIT)[0].float()
        scores=matrix.mv(encoded)
        consistent=torch.argsort(scores,descending=True,stable=True)[:FETCH+len(exclude)].tolist()
        outcomes=[labels[i] for i in consistent]
        return {"full-corpus":outcomes[:FETCH],"publisher-filter":[doc for doc in outcomes if doc not in exclude][:FETCH]}

    warm=retrieve(payload[0],set(queries[0]["negative_ids"]))
    assert all(len(w)==FETCH for w in warm.values())
    output=[]
    for text,q,row in zip(payload,queries,original["records"],strict=True):
        excluded=set(q["negative_ids"])
        assert set(q["gold_ids"])==set(row["gold"]) and not (set(row["gold"])&excluded)
        torch.cuda.synchronize()
        start=perf_counter()
        ranks=retrieve(text,excluded)
        torch.cuda.synchronize()
        latency=perf_counter()-start
        gold=set(row["gold"])
        steps=[set(s) for s in row["step_gold"]]
        estimates={}
        lists={}
        for scope in CLUSTERED:
            lexical=row["ranking"]["whole"][scope]
            dense=ranks[scope]
            hybrid=rrf([lexical,dense])
            ordered={"lexical":lexical,"dense":dense,"rrf":hybrid}
            all_items=set(lexical)|set(dense)
            estimates[scope]={mode:evaluate_ranked(predictions,gold,steps) for mode,predictions in ordered.items()}
            estimates[scope]["top40_union"]={"recall":len(all_items&gold)/len(gold),
                "all_steps":int(all(all_items&s for s in steps)) if steps else None}
            lists[scope]=ordered
        output.append({"id":q["id"],"gold":row["gold"],"steps":row["step_gold"],"ranks":lists,
                       "measures":estimates,"gpu_turn_seconds":latency})
    write_json(work/f"tempo-{domain}-dense.json",{"protocol":PROTOCOL,"domain":domain,"gpu":DEVICE,
        "manifest_sha256":digest(lock),"source_sha256":digest(Path(__file__)),"encoder_pin":encoder_pin,
        "tokens_512":sum(n<=QUERY_LIMIT for n in widths),"indexed_docs":dnum,"gpu_index_seconds":index_time,
        "gpu_index_array_bytes":matrix.numel()*matrix.element_size(),"torch":str(torch.__version__),"rows":output})


def summarize(work,output):
    lock = work/"tempo-dense-manifest.json"
    parameters=json.loads(lock.read_bytes())
    assert parameters["protocol"]==PROTOCOL and parameters["source_sha256"]==digest(Path(__file__))
    rng=np.random.default_rng(911774)
    by_domain={}
    checks={lock.stem:digest(lock)}
    for domain,(qnum,dnum,_) in EXPECTED.items():
        f=work/f"tempo-{domain}-dense.json"
        data=json.loads(f.read_bytes())
        assert (data["protocol"],data["domain"],data["gpu"],data["indexed_docs"])==(PROTOCOL,domain,DEVICE,dnum)
        assert data["source_sha256"]==parameters["source_sha256"] and data["manifest_sha256"]==digest(lock)
        checks[f.stem]=digest(f)
        rows=data["rows"]
        assert len(rows)==len({r["id"] for r in rows})==qnum
        panel={"documents":dnum,"queries":qnum,"queries_fit_512":data["tokens_512"],
               "gpu_index_seconds":data["gpu_index_seconds"],"gpu_index_gib":data["gpu_index_array_bytes"]/2**30,
               "gpu_online_p50_p95_ms":(1000*np.quantile([r["gpu_turn_seconds"] for r in rows],[.5,.95])).tolist(),
               "scope":{}}
        for scope in CLUSTERED:
            cells={}
            for name,cohort,metrics in (
                    ("all",rows,("ndcg","any_gold","all_gold","recall")),
                    ("step",[r for r in rows if r["steps"]],("step_coverage","all_steps"))):
                draws=rng.integers(len(cohort),size=(15000,len(cohort)))
                result={"questions":len(cohort),"measures":{}}
                for metric in metrics:
                    numerics={mode:np.asarray([r["measures"][scope][mode]["10"][metric] for r in cohort]) for mode in VIEWS}
                    result["measures"][metric]={}
                    for mode,values in numerics.items():
                        contrast=values-numerics["lexical"]
                        result["measures"][metric][mode]={"mean":float(values.mean()),
                            "paired_change":float(contrast.mean()),
                            "paired_ci95":np.quantile(contrast[draws].mean(axis=1),[.025,.975]).tolist()}
                if name=="step":
                    result["all_steps_in_lexical_plus_dense_top40_pool"]=float(np.mean(
                        [r["measures"][scope]["top40_union"]["all_steps"] for r in cohort]))
                cells[name]=result
            panel["scope"][scope]=cells
        primary=panel["scope"]["full-corpus"]["step"]["measures"]["all_steps"]
        panel["primary_pass"]={name:primary[name]["paired_change"]>=.05 and primary[name]["paired_ci95"][0]>0
                               for name in ("dense","rrf")}
        by_domain[domain]=panel
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":checks,"manifest_sha256":digest(lock),
        "source_sha256":digest(Path(__file__)),"domains":by_domain})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest="phase",required=True)
    for mode,fields in (("freeze",("work",)),("run",("work","assets","binding")),("summary",("work","output"))):
        cmd=commands.add_parser(mode)
        for f in fields:
            cmd.add_argument(f,type=Path)
        if mode=="run":
            cmd.add_argument("--domain",required=True,choices=tuple(EXPECTED))
    a=cli.parse_args()
    if a.phase=="freeze":
        freeze(a.work)
    elif a.phase=="run":
        run(a.work,a.assets,a.binding,a.domain)
    else:
        summarize(a.work,a.output)
