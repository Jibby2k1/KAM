#!/usr/bin/env python3
"""Exact GPU dense search and fixed rank fusion on the three frozen TEMPO domains."""

import argparse
from collections import Counter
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


PROTOCOL = "kam-tempo-retrieval-dense-v2"
ORIGINAL_PROTOCOL = "kam-tempo-retrieval-dense-v1"
QUERY_LIMIT = 512
DOCUMENT_LIMIT = 512
DOCUMENT_BATCH = 128
DOC_BLOCK = 2048
PROBE_CHARS = 16384
MAX_PREFIX_CHARS = 1048576
FULL_PARITY_CHARS = 262144
BOUNDARIES = " \n\t\r.,!?;:/+-_='()"
VIEWS = ("lexical","dense","rrf")


def model_ids(codec,text):
    return codec(f"passage: {text}",add_special_tokens=True,truncation=True,max_length=DOCUMENT_LIMIT)["input_ids"]


def bounded_document(codec,text,initial=PROBE_CHARS):
    """Stop at a complete word boundary after filling the registered token context."""
    if len(text)<=initial:
        return text
    cap=initial
    while cap<=MAX_PREFIX_CHARS:
        if cap>=len(text):
            return text
        end=max(text.rfind(mark,0,cap) for mark in BOUNDARIES)
        if end>0:
            prefix=text[:end+1]
            if len(model_ids(codec,prefix))==DOCUMENT_LIMIT:
                return prefix
        cap*=2
    raise ValueError(f"could not verify a complete filling token prefix for a {len(text)} character document")


def audit_cpu(work,encoder):
    from transformers import AutoTokenizer

    codec=AutoTokenizer.from_pretrained(encoder,local_files_only=True)
    identity=encoder/"tokenizer.json"
    config=json.loads(identity.read_bytes())
    assert config["model"]["type"]=="WordPiece"
    assert config["normalizer"]["type"]=="BertNormalizer"
    assert config["pre_tokenizer"]["type"]=="BertPreTokenizer"
    assert all(not x["lstrip"] and not x["rstrip"] for x in config["added_tokens"])
    probes=("élan—word 中文\n"*3000,"[UNK] [CLS] ancient timeline 1649.\r\n"*1000,
            "a"*19000+" "+("letters clustered across complete words "*640))
    assert all(model_ids(codec,text)==model_ids(codec,bounded_document(codec,text)) for text in probes)
    report={}
    for domain,(_,count,sums) in EXPECTED.items():
        source=source_paths(work,domain)["documents"]
        reader=verify_file(source,count,sums[2])
        stats=Counter()
        lengths=[]
        for packet in reader.iter_batches(batch_size=DOC_BLOCK,columns=["content"],use_threads=False):
            for value in packet.column(0):
                text=value.as_py() or ""
                if len(text)<=PROBE_CHARS:
                    continue
                matched=bounded_document(codec,text)
                extended=bounded_document(codec,text,2*PROBE_CHARS)
                assert model_ids(codec,matched)==model_ids(codec,extended)
                stats["two_prefix_lengths_agree"]+=1
                if matched!=text:
                    stats["reduced_documents"]+=1
                if len(text)<=FULL_PARITY_CHARS:
                    assert model_ids(codec,matched)==model_ids(codec,text)
                    stats["matches_unshortened_text"]+=1
                lengths.append((len(text),len(matched)))
        report[domain]={**dict(stats),"largest_text_chars":max(n for n,_ in lengths),
                        "largest_encoder_input_chars_in_audit":max(n for _,n in lengths)}
    write_json(work/"tempo-dense-bounded-tokenizer.json",{"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),
        "tokenizer_sha256":digest(identity),"synthetic_exact_controls":len(probes),"domains":report})


def freeze(work):
    lexical = json.loads((work/"tempo-summary.json").read_bytes())
    expected = {}
    for domain in EXPECTED:
        path = work/f"tempo-{domain}-lexical.json"
        identity = lexical["raw_sha256"][path.stem]
        assert digest(path)==identity
        expected[domain]=identity
    audit=work/"tempo-dense-bounded-tokenizer.json"
    stamps=json.loads(audit.read_bytes())
    assert stamps["protocol"]==PROTOCOL and stamps["source_sha256"]==digest(Path(__file__))
    original=work/"tempo-dense-original-manifest.json"
    prior=json.loads(original.read_bytes())
    assert prior["protocol"]==ORIGINAL_PROTOCOL and prior["lexical_receipts"]==expected
    assert prior["rank_cut"]==FETCH and prior["revision"]==REVISION
    assert prior["text_max_positions"]=={"query":QUERY_LIMIT,"document":DOCUMENT_LIMIT}
    write_json(work/"tempo-dense-manifest.json",{"protocol":PROTOCOL,"revision":REVISION,
        "source_sha256":digest(Path(__file__)),"lexical_summary_sha256":digest(work/"tempo-summary.json"),
        "bounded_tokenizer_receipt_sha256":digest(audit),
        "original_manifest_sha256":digest(original),
        "lexical_receipts":expected,"text_max_positions":{"query":QUERY_LIMIT,"document":DOCUMENT_LIMIT},
        "rank_cut":FETCH,"domain_files":{k:v[2] for k,v in EXPECTED.items()}})


def run(work,assets,binding,domain):
    import torch
    from resource import RUSAGE_SELF, getrusage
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
    audit=work/"tempo-dense-bounded-tokenizer.json"
    proof=json.loads(audit.read_bytes())
    assert pin["bounded_tokenizer_receipt_sha256"]==digest(audit)
    assert proof["tokenizer_sha256"]==digest(encoder_path/"tokenizer.json")
    matrix=torch.empty((dnum,384),device="cuda",dtype=torch.float32)
    labels=[]
    clipped=0
    torch.cuda.synchronize()
    began=perf_counter()
    for batch in documents.iter_batches(batch_size=DOC_BLOCK,columns=["id","content"],use_threads=False):
        group=batch.to_pylist()
        raw=[row["content"] or "" for row in group]
        text=[bounded_document(encoder.tokenizer,body) for body in raw]
        clipped+=sum(a!=b for a,b in zip(raw,text,strict=True))
        encoded=encoder(text,"passage",max_length=DOCUMENT_LIMIT).float()
        assert encoded.shape==(len(group),384) and torch.isfinite(encoded).all()
        begin,end=len(labels),len(labels)+len(group)
        matrix[begin:end].copy_(encoded)
        labels.extend(row["id"] for row in group)
        if begin//DOC_BLOCK%64==0:
            print(domain,end,dnum,"host_rss_kib",getrusage(RUSAGE_SELF).ru_maxrss,flush=True)
    torch.cuda.synchronize()
    index_time=perf_counter()-began
    assert len(labels)==len(set(labels))==dnum
    assert clipped==proof["domains"][domain]["reduced_documents"]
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
        "gpu_index_array_bytes":matrix.numel()*matrix.element_size(),"host_peak_rss_kib":getrusage(RUSAGE_SELF).ru_maxrss,
        "bounded_documents":clipped,"torch":str(torch.__version__),"rows":output})


def summarize(work,output):
    lock = work/"tempo-dense-manifest.json"
    parameters=json.loads(lock.read_bytes())
    assert parameters["protocol"]==PROTOCOL and parameters["source_sha256"]==digest(Path(__file__))
    rng=np.random.default_rng(911774)
    by_domain={}
    checks={lock.stem:digest(lock)}
    audit=work/"tempo-dense-bounded-tokenizer.json"
    assert digest(audit)==parameters["bounded_tokenizer_receipt_sha256"]
    checks[audit.stem]=digest(audit)
    original=work/"tempo-dense-original-manifest.json"
    assert digest(original)==parameters["original_manifest_sha256"]
    prior=json.loads(original.read_bytes())
    assert prior["protocol"]==ORIGINAL_PROTOCOL and prior["lexical_receipts"]==parameters["lexical_receipts"]
    assert prior["domain_files"]==parameters["domain_files"]
    checks[original.stem]=digest(original)
    expected={"v1":(ORIGINAL_PROTOCOL,digest(original),prior["source_sha256"]),
              "v2":(PROTOCOL,digest(lock),parameters["source_sha256"])}
    for domain,(qnum,dnum,_) in EXPECTED.items():
        f=work/f"tempo-{domain}-dense.json"
        data=json.loads(f.read_bytes())
        assert (data["domain"],data["gpu"],data["indexed_docs"])==(domain,DEVICE,dnum)
        identity=(data["protocol"],data["manifest_sha256"],data["source_sha256"])
        implementation=next(version for version,stamp in expected.items() if identity==stamp)
        checks[f.stem]=digest(f)
        rows=data["rows"]
        assert len(rows)==len({r["id"] for r in rows})==qnum
        panel={"documents":dnum,"queries":qnum,"queries_fit_512":data["tokens_512"],
               "gpu_index_seconds":data["gpu_index_seconds"],"gpu_index_gib":data["gpu_index_array_bytes"]/2**30,
               "tokenizer_run":implementation,"host_peak_rss_kib":data.get("host_peak_rss_kib"),
               "bounded_documents":data.get("bounded_documents",0),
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
    for mode,fields in (("audit",("work","encoder")),("freeze",("work",)),("run",("work","assets","binding")),
                        ("summary",("work","output"))):
        cmd=commands.add_parser(mode)
        for f in fields:
            cmd.add_argument(f,type=Path)
        if mode=="run":
            cmd.add_argument("--domain",required=True,choices=tuple(EXPECTED))
    a=cli.parse_args()
    if a.phase=="audit":
        audit_cpu(a.work,a.encoder)
    elif a.phase=="freeze":
        freeze(a.work)
    elif a.phase=="run":
        run(a.work,a.assets,a.binding,a.domain)
    else:
        summarize(a.work,a.output)
