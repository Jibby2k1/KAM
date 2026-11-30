#!/usr/bin/env python3
"""Audit score and shortlist certificates from low-bit reconstruction on real Llama states."""

import argparse
from itertools import product
from pathlib import Path

from audit_kam_natural_data import digest, stable
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, SEEDS, keyed, read

PROTOCOL = "kam-quantized-mass-audit-v1"
CORPORA = ("qasper","natural-questions")
BANDS = ((2048,4096),(4096,8128))
LABELS = ("supported","native-null")
MARKS = (.9,.95,.99)
METHODS = ("key-int4","key-int8","both-int4","both-int8")


def freeze(qasper,native,output):
    qp, nq = qasper/"manifest.json", native/"nq-native-layout-manifest.json"
    rows = {CORPORA[0]:[(r,"native-null" if r["cohort"]=="native_unanswerable" else "supported")
                       for r in read(qp)["cases"]["test"]],
            CORPORA[1]:[(p[k],label) for p in read(nq)["pairs"]
                        for k,label in zip(("supported","unanswerable"),LABELS,strict=True)]}
    inputs = {CORPORA[0]:{"spec_sha256":digest(qp),"tokens_sha256":read(qp)["files_sha256"]["test"]},
              CORPORA[1]:{"spec_sha256":digest(nq),"tokens_sha256":read(nq)["fixture_sha256"]}}
    panels = {}
    for corpus in CORPORA:
        chosen=[]
        for (low,high), label in product(BANDS,LABELS):
            pool = []
            for row, group in rows[corpus]:
                if group==label and low<row["input_tokens"]<=high:
                    rid = row["question_id"] if corpus==CORPORA[0] else row["id"]
                    pool.append({"id":rid,"label":label,"input_tokens":row["input_tokens"],
                                 "input_sha256":row["input_sha256"]})
            ranked=sorted(pool,key=lambda row:stable(PROTOCOL+corpus+row["id"]))
            assert len(ranked)>=4
            chosen.extend(ranked[:4])
        assert len({r["id"] for r in chosen})==16
        panels[corpus]=sorted(chosen,key=lambda r:(r["input_tokens"],r["id"]))
    write_json(output,{"protocol":PROTOCOL,"contexts_by_corpus":panels,"sources":inputs,"seeds":SEEDS,
                       "sample_points":("quarter","half","three_quarters","final_prompt"),
                       "bits":(4,8),"mass_thresholds":MARKS})


def run(work,qasper,native,qasper_fit,root,source,checkpoints,corpus,seed):
    import torch

    from eval_kam_qasper_open_answer import RaggedAttention,batch_tokens,project
    from kam_answer_abstention_fit import RUNS,load_trained
    from kam_backbone_block_attention import BLOCK, QUERY_TILE, block_routes
    from kam_live_token_factorial import GPU

    def reconstruct(x,bits):
        positive=(1<<(bits-1))-1
        maximum=x.abs().amax(dim=-1,keepdim=True)
        scale=torch.where(maximum>0,maximum/positive,1.)
        approximation=(x/scale).round().clamp(-positive,positive)*scale
        return approximation,(x-approximation).norm(dim=-1),approximation.norm(dim=-1)

    def collect(q,k,route,lengths,scaling):
        b,heads,width,dim=q.shape
        b0,kv,w0,d0=k.shape
        assert (b,width,dim)==(b0,w0,d0) and heads%kv==0 and b==BATCH
        share=heads//kv
        positions=torch.tensor([(n//4,n//2,(3*n)//4,n-1) for n in lengths],dtype=torch.long,device=q.device)
        count=positions.size(1)
        queries=q.gather(2,positions[:,None,:,None].expand(b,heads,count,dim))
        queries=queries.double().reshape(b,kv,share,count,dim)
        keys=k.double()

        def dot(a,b):
            return scaling*torch.einsum("bhgqd,bhtd->bhgqt",a,b).reshape(q.size(0),heads,count,width)

        def error(qnorm,knorm):
            return torch.einsum("bhgq,bht->bhgqt",qnorm,knorm).reshape(q.size(0),heads,count,width)

        all_keys=torch.arange(width,device=q.device)
        causal=all_keys<=positions[:,:,None]
        causal=causal[:,None].expand(b,heads,count,width)
        tiles=positions//QUERY_TILE
        keep=route.gather(2,tiles[:,None,:,None].expand(b,heads,count,route.size(-1)))
        selected=keep[...,None].eq(all_keys//BLOCK).any(dim=-2)&causal
        omitted=causal&~selected
        actual=dot(queries,keys)
        assert actual.dtype==torch.float64 and torch.isfinite(actual[causal]).all()
        kept=actual.masked_fill(~selected,-torch.inf).logsumexp(dim=-1)
        real_missing=actual.masked_fill(~omitted,-torch.inf).logsumexp(dim=-1)
        actual_mass=torch.sigmoid(kept-real_missing)
        actual_top=actual.masked_fill(~causal,-torch.inf).topk(4,dim=-1).indices.sort(dim=-1).values
        norm_q,norm_k=queries.norm(dim=-1),keys.norm(dim=-1)

        def threshold_counts(mass):
            return {str(threshold):(mass>=threshold).sum(dim=(0,1)).tolist() for threshold in MARKS}

        report={"sample_count_by_position":[b*heads]*count,"actual_mass":threshold_counts(actual_mass),
                "actual_mass_median":[float(actual_mass[...,i].median()) for i in range(count)],"methods":{}}
        for depth in (4,8):
            reconstructed_k,err_k,norm_approx_k=reconstruct(keys,depth)
            reconstructed_q,err_q,norm_approx_q=reconstruct(queries,depth)
            for label,approx,eps in (
                ("key",dot(queries,reconstructed_k),scaling*error(norm_q,err_k)),
                ("both",dot(reconstructed_q,reconstructed_k),scaling*torch.minimum(
                    error(err_q,norm_k)+error(norm_approx_q,err_k),
                    error(err_q,norm_approx_k)+error(norm_q,err_k))),
            ):
                observed=(actual-approx).abs()
                assert ((eps-observed)[causal]>=-1e-10).all(), (depth,label)
                upper=(approx+eps).masked_fill(~omitted,-torch.inf).logsumexp(dim=-1)
                lower=(approx-eps).masked_fill(~selected,-torch.inf).logsumexp(dim=-1)
                certified_mass=torch.sigmoid(kept-upper)
                all_quantized=torch.sigmoid(lower-upper)
                assert (certified_mass<=actual_mass+1e-10).all() and (all_quantized<=actual_mass+1e-10).all()
                candidates=approx.masked_fill(~causal,-torch.inf).topk(4,dim=-1).indices
                least=(approx-eps).gather(-1,candidates).amin(dim=-1)
                still_causal=causal.clone().scatter_(-1,candidates,False)
                greatest=(approx+eps).masked_fill(~still_causal,-torch.inf).amax(dim=-1)
                exact_set=(candidates.sort(dim=-1).values==actual_top).all(dim=-1)
                certified=least>greatest
                assert not (certified&~exact_set).any()
                report["methods"][f"{label}-int{depth}"]={"mass_retained_exact":threshold_counts(certified_mass),
                    "mass_both_bounded":threshold_counts(all_quantized),"top4_match":exact_set.sum(dim=(0,1)).tolist(),
                    "top4_certified":certified.sum(dim=(0,1)).tolist(),
                    "score_error_mean":float(observed[causal].mean()),
                    "score_error_bound_mean":float(eps[causal].mean())}
        return report

    class MassAudit(RaggedAttention):
        def forward(self,module,q,k,v,mask,dropout=0.,scaling=None,**kwargs):
            assert scaling==q.size(-1)**-.5 and module.layer_idx not in self.results
            routes=block_routes(q,k,keep_first=True)
            self.results[module.layer_idx]=collect(q,k,routes,self.prompt_lengths,scaling)
            return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)

    lock=work/"quantized-mass-manifest.json"
    spec=read(lock)
    device=torch.cuda.get_device_name()
    assert spec["protocol"]==PROTOCOL and device==GPU and corpus in CORPORA
    if corpus==CORPORA[0]:
        source_spec,fixture=qasper/"manifest.json",qasper/"test.json"
        identity={r["question_id"]:r for r in read(fixture)}
    else:
        source_spec,fixture=native/"nq-native-layout-manifest.json",native/"nq-native-layout-cases.json"
        identity={r["id"]:r for p in read(fixture) for r in p.values()}
    assert spec["sources"][corpus]=={"spec_sha256":digest(source_spec),"tokens_sha256":digest(fixture)}
    rows=[identity[r["id"]] for r in spec["contexts_by_corpus"][corpus]]
    for row,record in zip(rows,spec["contexts_by_corpus"][corpus],strict=True):
        assert len(row["ids"])==record["input_tokens"] and keyed(row["ids"])==record["input_sha256"]
    packets=[]
    with torch.inference_mode():
        _,model,stack,_,receipt=load_trained(root,source,checkpoints,RUNS.index((seed,"answer_and_abstention")))
        assert receipt["adapter_sha256"]==read(qasper_fit/"choice.json")["adapter_sha256"][str(seed)]
        stack.context(None,False)
        attention=MassAudit(model)
        attention.mode="tail-32"
        with attention.installed():
            for at in range(0,len(rows),BATCH):
                data,indices,cursor,lengths=batch_tokens(attention,rows[at:at+BATCH])
                attention.prompt_lengths=lengths
                attention.results={}
                logits=project(model,data,indices,cursor-1)
                assert torch.isfinite(logits).all() and set(attention.results)==set(range(model.config.num_hidden_layers))
                packets.append({"lengths":lengths,"layers":attention.results})
    write_json(work/f"quantized-mass-{corpus}-{seed}.json",{"protocol":PROTOCOL,"corpus":corpus,"seed":seed,
        "device":device,"manifest_sha256":digest(lock),"source_sha256":digest(Path(__file__)),
        "adapter_sha256":receipt["adapter_sha256"],"batches":packets})


def summarize(work):
    manifest=work/"quantized-mass-manifest.json"
    spec=read(manifest)
    lock=read(work/"qasper-choice.json")
    hashes, summaries={}, {}
    for corpus in CORPORA:
        rows=[]
        for seed in SEEDS:
            path=work/f"quantized-mass-{corpus}-{seed}.json"
            packet=read(path)
            assert (packet["protocol"],packet["corpus"],packet["seed"])==(PROTOCOL,corpus,seed)
            assert packet["manifest_sha256"]==digest(manifest) and packet["adapter_sha256"]==lock["adapter_sha256"][str(seed)]
            assert [n for b in packet["batches"] for n in b["lengths"]]==[r["input_tokens"] for r in spec["contexts_by_corpus"][corpus]]
            assert all(len(b["layers"])==32 for b in packet["batches"])
            rows.extend(cell for b in packet["batches"] for cell in b["layers"].values())
            hashes[path.stem]=digest(path)
        positions=spec["sample_points"]
        counts={str(m):[sum(r["actual_mass"][str(m)][i] for r in rows) for i in range(len(positions))] for m in MARKS}
        choices={}
        for mode in METHODS:
            cells=[r["methods"][mode] for r in rows]
            scheme={}
            for mass_type in ("mass_retained_exact","mass_both_bounded"):
                qualified={str(threshold):[sum(r[mass_type][str(threshold)][i] for r in cells)
                                             for i in range(len(positions))] for threshold in MARKS}
                scheme[mass_type]={key:{"counts":value,"proportion_of_true":sum(value)/max(1,sum(counts[key]))}
                                   for key,value in qualified.items()}
            choices[mode]=scheme | {field:[sum(r[field][i] for r in cells) for i in range(len(positions))]
                                    for field in ("top4_match","top4_certified")}
        summaries[corpus]={"total_rows":[sum(r["sample_count_by_position"][i] for r in rows)
                                        for i in range(len(positions))],
                          "reference_mass_counts":counts,"methods":choices}
    return {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"raw_sha256":hashes,
            "query_positions":spec["sample_points"],"corpora":summaries}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    for action, fields in (("freeze",("qasper","native","output")),
                           ("run",("work","qasper","native","qasper_fit","root","source","checkpoints")),
                           ("summary",("work","output"))):
        entry=sub.add_parser(action)
        for field in fields:
            entry.add_argument(field,type=Path)
        if action=="run":
            entry.add_argument("corpus",choices=CORPORA)
            entry.add_argument("seed",type=int,choices=SEEDS)
    args=cli.parse_args()
    if args.action=="freeze":
        freeze(args.qasper,args.native,args.output)
    elif args.action=="run":
        run(args.work,args.qasper,args.native,args.qasper_fit,args.root,args.source,args.checkpoints,args.corpus,args.seed)
    else:
        write_json(args.output,summarize(args.work))
