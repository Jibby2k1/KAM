#!/usr/bin/env python3
"""Compare fixed- and runtime-length Triton kernel specialization."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_kam_causal_proxy_tiles import samples
from benchmark_kam_sparse_live_read import profile
from eval_kam_backbone_shortlist import load
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_backbone_block_attention_runtime import QUERY_TILE, block_attention
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_query_window_flash import WindowAttention
from prepare_kam_long_sparse import load_locked_tokenizer

PROTOCOL = "kam-runtime-prefill-length-v1"
MODES = ("protected","tail")
ENGINES = ("fixed-length","runtime-length")


def read(path):
    return json.loads(path.read_text())


def reference(path):
    spec=spec_from_file_location("kam_backbone_block_attention_static",path)
    module=module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module.block_attention


def options(name,width):
    if name=="protected":
        return {"keep_first":True}
    start=(width-256)//QUERY_TILE*QUERY_TILE
    return {"keep_first":True,"flash_queries":(start,width)}


def length_cases(manifest, count):
    chosen=sorted({r["lengths"][0] for r in manifest["selected"]})
    assert len(chosen)>=count
    return [chosen[i*(len(chosen)-1)//(count-1)] for i in range(count)]


@torch.inference_mode()
def kernels(work, ref):
    fixed=reference(ref)
    manifest_path=work/"quality-manifest.json"
    manifest=read(manifest_path)
    lengths=length_cases(manifest,24)
    torch.manual_seed(182049)
    names={name: f for name,f in zip(ENGINES,(fixed,block_attention),strict=True)}
    synthetic={n:samples(1,n) for n in lengths}
    # Trigger native CUDA library initialization outside either timed compile run.
    q,k,v=synthetic[lengths[0]]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        F.scaled_dot_product_attention(q,k,v,enable_gqa=True,is_causal=True)
    torch.cuda.synchronize()
    cold, binaries, stored, quality = {},{},{},{}
    for label, func in names.items():
        location=work/f"triton-{label}-cold"
        location.mkdir()
        os.environ["TRITON_CACHE_DIR"]=str(location)
        cold[label]={a:[] for a in MODES}
        for width, sample in synthetic.items():
            for arm in MODES:
                cfg=options(arm,width)
                start=perf_counter()
                out,routes=func(*sample,record_routes=True,**cfg)
                torch.cuda.synchronize()
                cold[label][arm].append((perf_counter()-start)*1000)
                key=f"{width}-{arm}"
                if label==ENGINES[0]:
                    stored[key]=(out,routes)
                else:
                    expected,expected_route=stored.pop(key)
                    quality[key]={"same_output":torch.equal(expected,out),"same_route":torch.equal(expected_route,routes)}
                    assert all(quality[key].values()),key
        binaries[label]=len(list(location.rglob("*.cubin")))
    timings={}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for width in lengths:
            sample=synthetic[width]
            for arm in MODES:
                cfg=options(arm,width)
                timings[f"{width}-{arm}"]=profile({a:lambda f=f:f(*sample,**cfg) for a,f in names.items()},repeats=15)
    write_json(work/"dynamic-kernels.json",{"protocol":PROTOCOL,"gpu":GPU,"reference_sha256":digest(ref),
        "manifest_sha256":digest(manifest_path),"lengths":lengths,"cold_wall_ms":cold,"compiled_kernels":binaries,
        "parity":quality,"warm":timings})


class RuntimeLengthAttention(WindowAttention):
    def forward(self,module,q,k,v,mask,dropout=0.0,scaling=None,**kwargs):
        if mask is not None or dropout or not module.is_causal or q.size(-2)!=k.size(-2):
            raise ValueError("Runtime-length benchmark requires strictly causal unpadded prefill")
        return self.engine(q,k,v,scaling,**options(self.mode,q.size(-2))),None


@torch.inference_mode()
def model_benchmark(root, source, work, ref):
    model,stack,_,_,checkpoint,attention=load(root,source,work,SEEDS[0],RuntimeLengthAttention)
    fixed=reference(ref)
    manifest_path, input_path=(work/f"quality-{n}.json" for n in ("manifest","inputs"))
    manifest=read(manifest_path)
    assert manifest["inputs_sha256"]==digest(input_path)
    tok,_=load_locked_tokenizer(root)
    labels=[tok.encode(a,add_special_tokens=False) for a in ("A","B","C","D")]
    assert all(len(a)==1 for a in labels)
    proj=model.lm_head.weight.index_select(0,torch.tensor([a[0] for a in labels],device="cuda"))
    data=read(input_path)
    named={name:f for name,f in zip(ENGINES,(fixed,block_attention),strict=True)}
    widths=length_cases(manifest,8)
    outputs={}
    with attention.installed():
        for width in widths:
            idx=next(i for i,row in enumerate(manifest["selected"]) if row["lengths"][0]==width)
            ids=torch.tensor([data[idx]["full"][0]],device="cuda")
            mask=torch.ones_like(ids,dtype=torch.bool)
            for arm in MODES:
                attention.mode=arm
                def action(engine):
                    attention.engine=engine
                    return next_logits(model,stack,ids,mask,projection=proj)[0]
                assert torch.equal(action(fixed),action(block_attention))
                timings=profile({a:lambda f=f:action(f) for a,f in named.items()},repeats=15)
                outputs[f"{width}-{arm}"]={"logits_checked":4,"timings":timings}
    write_json(work/"dynamic-model.json",{"protocol":PROTOCOL,"gpu":GPU,"seed":SEEDS[0],"checkpoint_sha256":checkpoint,
        "reference_sha256":digest(ref),"manifest_sha256":digest(manifest_path),"widths":widths,"outcomes":outputs})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","source","work","reference"):
        cli.add_argument(name,type=Path)
    cli.add_argument("mode",choices=("kernels","model"))
    a=cli.parse_args()
    assert torch.cuda.get_device_name()==GPU
    if a.mode=="kernels":
        # The standalone tail path uses the same forced backend as frozen Llama.
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            kernels(a.work,a.reference)
    else:
        model_benchmark(a.root,a.source,a.work,a.reference)
