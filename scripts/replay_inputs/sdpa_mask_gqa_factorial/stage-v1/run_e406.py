"""Generated fixed-target GPU SDPA dispatch and arithmetic comparison."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.nn.attention import SDPBackend, sdpa_kernel


HERE=Path(__file__).resolve().parent
STUDY="kam-e406-sdpa-mask-gqa-factorial-v1"
WIDTHS=(64,128,256,512)
GPU={"NVIDIA L4","NVIDIA RTX PRO 6000 Blackwell Server Edition","NVIDIA RTX PRO 6000 Blackwell"}
B=8
MASKS=("implicit-causal","explicit-one-padded-peer")
HEADS=("native-grouped","repeated-kv")
KERNELS=("auto","MATH","EFFICIENT_ATTENTION")


def guard(ok,message):
    if not ok:
        raise ValueError(message)


def tensor_bits(a,b):
    return (a.shape==b.shape and a.dtype==b.dtype and
            torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))


def full_inputs(width,device="cuda"):
    g=torch.Generator(device=device).manual_seed(406019+width)
    q=torch.randn(B,32,width,128,device=device,dtype=torch.bfloat16,generator=g)
    k,v=(torch.randn(B,8,width,128,device=device,dtype=torch.bfloat16,generator=g) for _ in (0,1))
    expanded=(k.repeat_interleave(4,dim=1),v.repeat_interleave(4,dim=1))
    triangle=torch.arange(width,device=device)[:,None]>=torch.arange(width,device=device)[None,:]
    allowed=triangle[None,None].expand(B,1,width,width).clone()
    allowed[-1,0,:,:3]=False
    # As in the SDPA compatibility path, an unobservable all-masked padded query row receives a finite mask.
    allowed[-1,0,:3,:]=True
    additive=torch.zeros_like(allowed,dtype=torch.bfloat16).masked_fill(~allowed,torch.finfo(torch.bfloat16).min)
    guard(torch.equal(allowed[0,0],triangle) and not torch.equal(allowed[-1,0],triangle),"target causal mask changed")
    return q,k,v,expanded,additive


def observe(call,baseline):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True) as prof:
        value=call()
        torch.cuda.synchronize()
    guard(tensor_bits(value[0],baseline),"profiler altered generated target")
    aten=Counter()
    cuda=Counter()
    for event in prof.events():
        key=event.name
        if key.startswith("aten::_") and ("attention" in key or "_sdp" in key):
            aten[key]+=1
        if ("attention" in key.lower() or "fmha" in key.lower()) and str(event.device_type).endswith("CUDA"):
            # Kernel names include physical templates and no input values.
            cuda[key[:250]]+=1
    guard(aten,"no selected SDPA backend operation observed")
    return {"aten_selected":dict(aten),"cuda_attention_kernel_events":dict(cuda)}


def sync_time(call):
    timings=[]
    for _ in range(32):
        torch.cuda.synchronize()
        start=perf_counter()
        call()
        torch.cuda.synchronize()
        timings.append(perf_counter()-start)
    guard(all(isfinite(t) and t>0 for t in timings),"invalid synchronized operator clocks")
    return median(timings)


def sample(width):
    q,k,v,big,explicit=full_inputs(width)
    rows=[]
    anchor=None
    for backend,mask,head in product(KERNELS,MASKS,HEADS):
        provided=None if mask==MASKS[0] else explicit
        expanded=head==HEADS[1]
        kk,vv=big if expanded else (k,v)
        def call():
            return scaled_dot_product_attention(q,kk,vv,attn_mask=provided,dropout_p=0.,
                                                 is_causal=provided is None,enable_gqa=not expanded)
        options=[SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.CUDNN_ATTENTION,SDPBackend.MATH]
        context=sdpa_kernel(options if backend=="auto" else [getattr(SDPBackend,backend)])
        identity={"backend_policy":backend,"mask":mask,"head_path":head,"key_heads":kk.shape[1]}
        with context:
            try:
                first=call()[0].contiguous()
                torch.cuda.synchronize()
            except RuntimeError as error:
                guard(any(flag in str(error).lower() for flag in ("no available kernel","no viable backend",
                                                                  "no viable","not supported","not implemented")),
                      "unexpected physical SDPA failure")
                rows.append(identity|{"supported":False})
                continue
            guard(tensor_bits(first,call()[0]) and torch.isfinite(first).all().item(),"generated B8 target repeat")
            if anchor is None:
                guard((backend,mask,head)==(KERNELS[0],MASKS[0],HEADS[0]),"default base path absent")
                anchor=first.clone()
            summary=observe(call,first)
            rel=(first.float()-anchor.float()).abs()
            rows.append(identity|{"supported":True,"target_elements":first.numel(),"repeat_exact":True,
                 "target_bit_mismatches_vs_implicit_native":int((first.view(torch.int16)!=anchor.view(torch.int16)).sum()),
                 "max_abs_vs_implicit_native":float(rel.max()),
                 "median_sync_operator_seconds":sync_time(call),**summary})
    return {"width":width,"rows":rows}


def run(args):
    here=HERE
    manifest=here/"E406_STAGE.sha256"
    guard(sha256(manifest.read_bytes()).hexdigest()==args.stage_sha256,"bad SDPA source manifest")
    for row in manifest.read_text().splitlines():
        pin,name=row.split(maxsplit=1)
        path=here/name
        guard(path.resolve().parent==here and sha256(path.read_bytes()).hexdigest()==pin,"bad SDPA stage member")
    guard(torch.cuda.device_count()==1 and torch.__version__=="2.8.0+cu128" and torch.version.cuda=="12.8",
          "unexpected generated PyTorch path")
    label=torch.cuda.get_device_name(0)
    guard(label in GPU or ("RTX PRO 6000" in label and args.device=="rtx"),"device family differs")
    guard((args.device=="l4")==("L4" in label),"job device mismatch")
    torch.set_num_threads(1)
    start=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        result=[sample(w) for w in WIDTHS]
    record={"study":STUDY,"stage_sha256":args.stage_sha256,"cuda":torch.version.cuda,"torch":torch.__version__,
            "gpu":label,"no_real_model_native_source_or_answer_key_accessed":True,"results":result,
            "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"application_s":perf_counter()-start}
    raw=(json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    with args.output.open("xb") as file:
        file.write(raw)
    print(sha256(raw).hexdigest())


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("l4","rtx"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--stage-sha256",required=True)
    run(parser.parse_args())
