#!/usr/bin/env python3
"""Evaluate two fused attention partitions without copying the shared KV prefix."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter

from audit_kam_natural_data import digest
from benchmark_kam_shared_prefix_mirroring import LENGTHS, PROTOCOL as PARENT
from kam_adapter_preservation import model_identity
from kam_math_kl_protocol import write_json
from run_kam_evidence_binding import read

PROTOCOL = "kam-shared-kv-partition-v1"
ARMS = ("batched", "copy-kv", "shared-kv")


def split_attention(q, k, v, shared_k, shared_v, scale):
    import torch

    batch, heads, width, dim = q.shape
    assert batch==2 and shared_k.size(0)==shared_v.size(0)==1
    joined=q.transpose(0,1).reshape(1,heads,batch*width,dim).contiguous()
    flash=torch.ops.aten._scaled_dot_product_flash_attention.default
    old, old_lse, *_=flash(joined,shared_k,shared_v,0.,False,False,scale=scale)
    live, live_lse, *_=flash(q,k,v,0.,True,False,scale=scale)
    prefix=old.reshape(heads,batch,width,dim).transpose(0,1)
    log_old=old_lse[...,:batch*width].float().reshape(heads,batch,width).transpose(0,1)
    log_live=live_lse[...,:width].float()
    p=torch.sigmoid(log_old-log_live)[...,None]
    return (live.float()+p*(prefix.float()-live.float())).to(q.dtype)


def kernel_check():
    import torch
    from torch.nn.functional import scaled_dot_product_attention
    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch.manual_seed(261108)
    audit=[]
    for earlier,n in ((37,7),(351,17),(4088,19),(8192,32)):
        shapes=[(2,32,n,128), (2,8,n,128), (2,8,n,128), (1,8,earlier,128), (1,8,earlier,128)]
        q,k,v,old_k,old_v=[torch.randn(shape,device="cuda",dtype=torch.bfloat16) for shape in shapes]
        correct=split_attention(q,k,v,old_k,old_v,None)
        combined_k=torch.cat((old_k.expand(2,-1,-1,-1),k),dim=-2)
        combined_v=torch.cat((old_v.expand(2,-1,-1,-1),v),dim=-2)
        valid=torch.arange(earlier+n,device="cuda")[None,:]<=earlier+torch.arange(n,device="cuda")[:,None]
        with sdpa_kernel(SDPBackend.MATH):
            target=scaled_dot_product_attention(q.float(),combined_k.float(),combined_v.float(),
                                                attn_mask=valid,enable_gqa=True)
        torch.testing.assert_close(correct.float(),target,rtol=.05,atol=.008)
        replace=k.clone()
        replace[1].fill_(100)
        changed=split_attention(q,replace,v,old_k,old_v,None)
        assert torch.equal(correct[0],changed[0])
        audit.append({"prefix":earlier,"suffix":n,"max_abs_fp32_error":float((correct.float()-target).abs().max()),
                      "no_cross_branch_read":True})
    return audit


class SharedReader:
    def __init__(self, model):
        from transformers.models.llama.modeling_llama import ALL_ATTENTION_FUNCTIONS

        assert model.config._attn_implementation=="sdpa"
        self.hooks=ALL_ATTENTION_FUNCTIONS
        self.original=self.hooks["sdpa"]
        self.layers=model.config.num_hidden_layers

    @contextmanager
    def installed(self):
        self.keys={}
        self.prefill=True
        self.hooks["sdpa"]=self.forward
        try:
            yield
        finally:
            self.hooks["sdpa"]=self.original
            self.keys.clear()

    def forward(self,module,q,k,v,mask,dropout=0.,scaling=None,**kwargs):
        n=module.layer_idx
        assert mask is None and dropout==0. and module.is_causal
        if self.prefill:
            assert q.size(0)==1 and n not in self.keys
            self.keys[n]=k,v
            return self.original(module,q,k,v,mask,dropout=dropout,scaling=scaling,**kwargs)
        assert len(self.keys)==self.layers
        old_k,old_v=self.keys[n]
        return split_attention(q,k,v,old_k,old_v,scaling).transpose(1,2).contiguous(),None


def run(work,root,expected,pilot):
    import torch
    from kam_adapter_preservation import load_registered_model

    path=work/"mirror-manifest.json"
    info=read(path)
    file=work/"mirror-inputs.json"
    assert info["protocol"]==PARENT and digest(file)==info["inputs_sha256"]
    assert torch.cuda.get_device_name()==expected
    rows=read(file)
    assert [r["id"] for r in rows]==[r["id"] for r in info["panels"]]
    model,tokenizer=load_registered_model(root)
    pins=[tokenizer.encode(c,add_special_tokens=False) for c in ("A","B")]
    assert all(len(code)==1 for code in pins)
    ids=[p[0] for p in pins]
    shared=SharedReader(model)

    def logits(hidden):
        return model.lm_head(hidden[:,-1])[:,ids].float()

    def read_arm(arm,prefix,suffix,whole,positions):
        if arm=="batched":
            return logits(model.model(input_ids=whole,use_cache=False).last_hidden_state)
        if arm=="copy-kv":
            values=model.model(input_ids=prefix,use_cache=True).past_key_values
            assert values.get_seq_length()==prefix.shape[1]
            values.batch_repeat_interleave(2)
            return logits(model.model(input_ids=suffix,past_key_values=values,use_cache=True).last_hidden_state)
        with shared.installed():
            model.model(input_ids=prefix,use_cache=False)
            shared.prefill=False
            last=model.model(input_ids=suffix,position_ids=positions,use_cache=False).last_hidden_state
            return logits(last)

    observed={}
    with torch.inference_mode():
        audit=kernel_check()
        for length in LENGTHS:
            result=[]
            for i,row in enumerate(rows[:2] if pilot else rows):
                prefix=torch.tensor([row["prefixes"][str(length)]],device="cuda")
                suffix=torch.tensor(row["suffixes"],device="cuda")
                whole=torch.cat((prefix.expand(2,-1),suffix),dim=1)
                assert whole.shape==(2,length)
                positions=torch.arange(prefix.size(1),length,device="cuda")[None,:]
                if i==0:
                    for arm in ARMS:
                        read_arm(arm,prefix,suffix,whole,positions)
                measured={name:[] for name in ARMS}
                for rep in range(1 if pilot else 3):
                    cut=(i+rep)%len(ARMS)
                    for arm in ARMS[cut:]+ARMS[:cut]:
                        torch.cuda.synchronize()
                        base=torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        start=perf_counter()
                        value=read_arm(arm,prefix,suffix,whole,positions)
                        score=value.tolist()
                        seconds=perf_counter()-start
                        assert torch.isfinite(value).all()
                        measured[arm].append({"time_ms":seconds*1000,"allocated_bytes":torch.cuda.max_memory_allocated()-base,
                                              "ab":score})
                result.append({"id":row["id"],"labels":row["labels"],"arms":measured})
            observed[str(length)]=result
    tag="l4" if "L4" in expected else "rtx6000"
    file=work/f"shared-kv-{tag}{'-pilot' if pilot else ''}.json"
    write_json(file,{"protocol":PROTOCOL,"gpu":expected,"source_sha256":digest(Path(__file__)),
                     "manifest_sha256":digest(path),"model":model_identity(root)[:2],"kernel_audit":audit,"outcomes":observed})


def summary(work):
    import numpy as np

    reports,raw={},{}
    for chip in ("rtx6000","l4"):
        path=work/f"shared-kv-{chip}.json"
        if not path.exists():
            continue
        packet=read(path)
        assert packet["source_sha256"]==digest(Path(__file__)) and packet["protocol"]==PROTOCOL
        raw[path.stem]=digest(path)
        elapsed={}
        for length,table in packet["outcomes"].items():
            labels=np.array([row["labels"] for row in table])*2-1
            results,clocks,mem,folded={},{},{},{}
            base=None
            for arm in ARMS:
                node=[[r for r in row["arms"][arm]] for row in table]
                clocks[arm]=[median(r["time_ms"] for r in line) for line in node]
                mem[arm]=median(median(r["allocated_bytes"] for r in line) for line in node)
                scores=np.asarray([[r["ab"] for r in line] for line in node])
                if base is None:
                    base=scores
                margin=(scores[...,1]-scores[...,0])*labels[:,None,:]
                folded[arm]=margin.mean(axis=-1)
                same=np.sign(folded[arm])==np.sign(folded["batched"])
                results[arm]={"p50_p95_ms":np.quantile(clocks[arm],(.5,.95)).tolist(),"peak_allocated_p50":mem[arm],
                              "decisions_matching_batch":int(same.sum()),"count":same.size,
                              "max_abs_ab_logit_error":float(np.abs(scores-base).max())}
            reduction=median(1-a/b for a,b in zip(clocks["shared-kv"],clocks["copy-kv"],strict=True))
            less=1-mem["shared-kv"]/mem["copy-kv"]
            elapsed[length]={"arms":results,"paired_time_gain_over_copy":reduction,"peak_savings_over_copy":less,
                             "passes":reduction>=.05 and less>=.1 and
                             results["shared-kv"]["decisions_matching_batch"]==results["shared-kv"]["count"]}
        reports[chip]={"summary_by_length":elapsed,"kernel_audit":packet["kernel_audit"]}
    assert reports
    return {"protocol":PROTOCOL,"raw_sha256":raw,"devices":reports}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    c=p.add_subparsers(dest="mode",required=True)
    infer=c.add_parser("run")
    infer.add_argument("work",type=Path)
    infer.add_argument("model",type=Path)
    infer.add_argument("device")
    infer.add_argument("--pilot",action="store_true")
    agg=c.add_parser("summary")
    agg.add_argument("work",type=Path)
    agg.add_argument("output",type=Path)
    a=p.parse_args()
    if a.mode=="run":
        run(a.work,a.model,a.device,a.pilot)
    else:
        write_json(a.output,summary(a.work))
