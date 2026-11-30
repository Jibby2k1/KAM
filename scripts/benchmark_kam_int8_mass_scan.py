#!/usr/bin/env python3
"""Time a tensor-core INT8 partition certificate against a direct Flash read on real states."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton
import triton.language as tl

from audit_kam_natural_data import digest
from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, packed, packing, project
from kam_backbone_block_attention import BLOCK, HEAD_DIM, QUERY_TILE, block_routes
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import BATCH, keyed, read

PROTOCOL = "kam-int8-mass-scan-v1"
LAYERS = (0, 15, 31)
DEVICES = ("NVIDIA RTX PRO 6000 Blackwell Server Edition","NVIDIA L4")
MODES = ("flash-ready","flash-pack-and-read","int8-ready","int8-quantize-query","int8-quantize-both",
         "int8-with-quantization-and-routes")


@triton.jit
def _quantize_rows(Input, Codes, Stats, Dim: tl.constexpr):
    row=tl.program_id(0)
    idx=tl.arange(0,Dim)
    values=tl.load(Input+row*Dim+idx).to(tl.float32)
    peak=tl.max(tl.abs(values),0)
    scale=tl.where(peak>0,peak*(1.0/127.0),1.0)
    raw=values/scale
    rounded=tl.where(raw<0.,-1.,1.)*tl.floor(tl.abs(raw)+.5)
    code=tl.minimum(tl.maximum(rounded,-127.),127.).to(tl.int8)
    reconstruction=code.to(tl.float32)*scale
    error=values-reconstruction
    tl.store(Codes+row*Dim+idx,code)
    tl.store(Stats+row*4,scale)
    tl.store(Stats+row*4+1,tl.sqrt(tl.sum(values*values,0)))
    tl.store(Stats+row*4+2,tl.sqrt(tl.sum(reconstruction*reconstruction,0)))
    tl.store(Stats+row*4+3,tl.sqrt(tl.sum(error*error,0)))


@triton.jit
def _lse2_rows(x,mask):
    masked=tl.where(mask,x,-float("inf"))
    maximum=tl.max(masked,1)
    finite=maximum!=-float("inf")
    safe=tl.where(finite,maximum,0.)
    total=tl.sum(tl.exp2(masked-safe[:,None]),1)
    return safe+tl.log2(total)


@triton.jit
def _partition_chunks(Q,K,QStats,KStats,Start,Routes,Parts,
                      Heads:tl.constexpr,KV:tl.constexpr,Width:tl.constexpr,Chunks:tl.constexpr,
                      Dim:tl.constexpr,Rows:tl.constexpr,Keys:tl.constexpr,Slots:tl.constexpr,
                      Scale2:tl.constexpr):
    batch=tl.program_id(0)
    head=tl.program_id(1)
    chunk=tl.program_id(2)
    group=head//(Heads//KV)
    i=tl.arange(0,Rows)
    j=chunk*Keys+tl.arange(0,Keys)
    d=tl.arange(0,Dim)
    qrow=(batch*Heads+head)*Rows+i
    krow=(batch*KV+group)*Width+j
    q=tl.load(Q+qrow[:,None]*Dim+d[None,:])
    k=tl.load(K+krow[None,:]*Dim+d[:,None],j[None,:]<Width,0)
    product=tl.dot(q,k,out_dtype=tl.int32).to(tl.float32)
    qs=tl.load(QStats+4*qrow)
    qn=tl.load(QStats+4*qrow+1)
    qh=tl.load(QStats+4*qrow+2)
    qe=tl.load(QStats+4*qrow+3)
    ks=tl.load(KStats+4*krow,j<Width,0.)
    kn=tl.load(KStats+4*krow+1,j<Width,0.)
    kh=tl.load(KStats+4*krow+2,j<Width,0.)
    ke=tl.load(KStats+4*krow+3,j<Width,0.)
    logit=(product*qs[:,None])*ks[None,:]
    error=tl.minimum(qe[:,None]*kn[None,:]+qh[:,None]*ke[None,:],
                     qe[:,None]*kh[None,:]+qn[:,None]*ke[None,:])
    # Cushion checked against direct FP64 states in the benchmark.
    error+= (1.0+tl.abs(logit)+qn[:,None]*kn[None,:])*(1.0/32768.0)
    low=(logit-error)*Scale2
    high=(logit+error)*Scale2
    start=tl.load(Start+batch)
    causal=(j[None,:]<=start+i[:,None])&(j[None,:]<Width)
    keep=tl.full((Rows,),False,tl.int1)
    for slot in tl.static_range(Slots):
        keep|=tl.load(Routes+qrow*Slots+slot)==chunk
    retained=_lse2_rows(low,causal&keep[:,None])
    omitted=_lse2_rows(high,causal&~keep[:,None])
    address=((batch*Heads+head)*Chunks+chunk)*2*Rows
    tl.store(Parts+address+i,retained)
    tl.store(Parts+address+Rows+i,omitted)


@triton.jit
def _partition_result(Parts,Out,Chunks:tl.constexpr,Limit:tl.constexpr,Rows:tl.constexpr):
    h=tl.program_id(0)
    i=tl.program_id(1)
    j=tl.arange(0,Limit)
    ptr=(h*Chunks+j)*2*Rows+i
    a=tl.load(Parts+ptr,j<Chunks,-float("inf"))
    b=tl.load(Parts+ptr+Rows,j<Chunks,-float("inf"))
    ax=tl.max(a,0)
    bx=tl.max(b,0)
    sx=tl.sum(tl.exp2(a-ax),0)
    safe_b=tl.where(bx==-float("inf"),0.0,bx)
    sy=tl.sum(tl.exp2(b-safe_b),0)
    kept=ax+tl.log2(sx)
    omitted=safe_b+tl.log2(sy)
    tl.store(Out+h*Rows+i,1.0/(1.0+tl.exp2(omitted-kept)))


def packed_vectors(tensor):
    source=tensor.contiguous()
    dim=source.size(-1)
    codes=torch.empty_like(source,dtype=torch.int8)
    stats=torch.empty((*source.shape[:-1],4),dtype=torch.float32,device=source.device)
    _quantize_rows[(source.numel()//dim,)](source,codes,stats,dim,num_warps=4)
    return codes,stats


def certificate(queries,keys,starts,selected,scale):
    q,qs=queries
    k,ks=keys
    batch,heads,rows,dim=q.shape
    _,kv,width,_=k.shape
    chunks=triton.cdiv(width,BLOCK)
    parts=torch.empty((batch,heads,chunks,2,rows),dtype=torch.float32,device=q.device)
    output=torch.empty((batch,heads,rows),dtype=torch.float32,device=q.device)
    _partition_chunks[(batch,heads,chunks)](q,k,qs,ks,starts,selected,parts,
        heads,kv,width,chunks,dim,rows,BLOCK,selected.size(-1),scale*1.4426950408889634,num_warps=4)
    _partition_result[(batch*heads,rows)](parts,output,chunks,triton.next_power_of_2(chunks),rows,num_warps=4)
    return output


def time_calls(cases,n=24):
    results={}
    for fn in cases.values():
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    for label,fn in cases.items():
        ticks=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(n)]
        for start,stop in ticks:
            start.record()
            fn()
            stop.record()
        torch.cuda.synchronize()
        gpu=sorted(1000*a.elapsed_time(b) for a,b in ticks)
        elapsed=[]
        for _ in range(8):
            start=perf_counter()
            fn()
            torch.cuda.synchronize()
            elapsed.append(1e6*(perf_counter()-start))
        results[label]={"gpu_p50_us":median(gpu),"gpu_p95_us":gpu[(95*n+99)//100-1],
                        "synchronized_wall_p50_us":median(elapsed)}
    return results


def compare(q,k,v,lengths,scale,rotation):
    b,heads,width,dim=q.shape
    assert b==BATCH and dim==HEAD_DIM and QUERY_TILE==32 and width%BLOCK==0
    starts=torch.tensor([n-QUERY_TILE for n in lengths],device=q.device)
    positions=starts[:,None]+torch.arange(QUERY_TILE,device=q.device)
    qt=q.gather(2,positions[:,None,:,None].expand(b,heads,QUERY_TILE,dim)).contiguous()
    key_indices,key_cu,key_max=packing(width,[0]*b,lengths)
    query_cu=torch.arange(b+1,device=q.device,dtype=torch.int32)*QUERY_TILE

    def selected_routes():
        routes=block_routes(q,k,keep_first=True)
        return routes.gather(2,(positions//QUERY_TILE)[:,None,:,None].expand(b,heads,QUERY_TILE,routes.size(-1))).contiguous()

    route=selected_routes()
    qcode,kcode=packed_vectors(qt),packed_vectors(k)
    qa=qt.transpose(1,2).flatten(0,1).contiguous()
    ka,va=packed(k,key_indices),packed(v,key_indices)

    def flash(qry,keys,values):
        return torch.ops.aten._flash_attention_forward.default(
            qry,keys,values,query_cu,key_cu,QUERY_TILE,key_max,0.,True,False,scale=scale)[0]

    mode_fns={"flash-ready":lambda:flash(qa,ka,va),
        "flash-pack-and-read":lambda:flash(qt.transpose(1,2).flatten(0,1).contiguous(),
                                           packed(k,key_indices),packed(v,key_indices)),
        "int8-ready":lambda:certificate(qcode,kcode,starts,route,scale),
        "int8-quantize-query":lambda:certificate(packed_vectors(qt),kcode,starts,route,scale),
        "int8-quantize-both":lambda:certificate(packed_vectors(qt),packed_vectors(k),starts,route,scale),
        "int8-with-quantization-and-routes":lambda:certificate(packed_vectors(qt),packed_vectors(k),starts,selected_routes(),scale)}

    def fp64_dot(a,b):
        kv=b.size(1)
        return torch.einsum("bhgqd,bhtd->bhgqt",a.reshape(BATCH,kv,heads//kv,QUERY_TILE,dim),b).reshape(
            BATCH,heads,QUERY_TILE,width)*scale

    real=fp64_dot(qt.double(),k.double())
    qhat=qcode[0].double()*qcode[1][...,0,None].double()
    khat=kcode[0].double()*kcode[1][...,0,None].double()
    approx=fp64_dot(qhat,khat)
    qnorm=qt.double().norm(dim=-1)[...,None]
    qhatnorm=qhat.norm(dim=-1)[...,None]
    qerr=(qt.double()-qhat).norm(dim=-1)[...,None]
    kv=k.size(1)
    knorm=k.double().norm(dim=-1).repeat_interleave(heads//kv,dim=1)[:,:,None]
    khatnorm=khat.norm(dim=-1).repeat_interleave(heads//kv,dim=1)[:,:,None]
    kerr=(k.double()-khat).norm(dim=-1).repeat_interleave(heads//kv,dim=1)[:,:,None]
    eps=scale*torch.minimum(qerr*knorm+qhatnorm*kerr,qerr*khatnorm+qnorm*kerr)
    offsets=torch.arange(width,device=q.device)
    causal=(offsets<=positions[:,:,None])[:,None]
    kept=route[...,None].eq(offsets//BLOCK).any(dim=-2)&causal
    missed=causal&~kept

    def mass(lo,hi):
        return torch.sigmoid(lo.masked_fill(~kept,-torch.inf).logsumexp(dim=-1)-
                             hi.masked_fill(~missed,-torch.inf).logsumexp(dim=-1))

    realized=mass(real,real)
    mathematical=mass(approx-eps,approx+eps)
    measured=mode_fns["int8-ready"]().double()
    assert torch.isfinite(measured).all()
    assert (measured<=mathematical+2e-6).all() and (measured<=realized+2e-6).all()
    order=MODES[rotation:]+MODES[:rotation]
    timing=time_calls({mode:mode_fns[mode] for mode in order})
    return {"lengths":lengths,"physical_width":width,"timing":timing,
        "n_rows":measured.numel(),"float64_true_95":int((realized>=.95).sum()),
        "float64_certified_95":int((mathematical>=.95).sum()),
        "int8_gpu_certified_95":int((measured>=.95).sum()),
        "max_conservatism_difference":float((mathematical-measured).abs().max()),
        "false_certified_95":int(((measured>=.95)&(realized<.95)).sum())}


@torch.inference_mode()
def run(work,qasper,qasper_fit,root,source,checkpoints,device):
    from kam_answer_abstention_fit import RUNS,load_trained

    assert torch.cuda.get_device_name()==device
    manifest=work/"quantized-mass-manifest.json"
    lock=read(manifest)
    assert lock["protocol"]=="kam-quantized-mass-audit-v1"
    assert lock["sources"]["qasper"]=={"spec_sha256":digest(qasper/"manifest.json"),
                                      "tokens_sha256":digest(qasper/"test.json")}
    doc={r["question_id"]:r for r in read(qasper/"test.json")}
    cases=lock["contexts_by_corpus"]["qasper"]
    assert len(cases)==16
    panels=(cases[:BATCH],cases[-BATCH:])
    sample_seed=731201
    _,model,stack,_,receipt=load_trained(root,source,checkpoints,RUNS.index((sample_seed,"answer_and_abstention")),
                                        expected_device=device)
    assert receipt["adapter_sha256"]==read(qasper_fit/"choice.json")["adapter_sha256"][str(sample_seed)]
    stack.context(None,False)

    class Observe(RaggedAttention):
        def forward(self,module,q,k,v,mask,dropout=0.,scaling=None,**kwargs):
            layer=module.layer_idx
            if layer in LAYERS:
                assert layer not in self.metrics and scaling==HEAD_DIM**-.5
                self.metrics[layer]=compare(q,k,v,self.lengths,scaling,(layer+self.arm)%len(MODES))
            return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)

    audit=Observe(model)
    audit.mode="tail-32"
    outputs=[]
    with audit.installed():
        for index,panel in enumerate(panels):
            rows=[doc[s["id"]] for s in panel]
            assert all(keyed(row["ids"])==s["input_sha256"] and len(row["ids"])==s["input_tokens"]
                       for row,s in zip(rows,panel,strict=True))
            data,indices,cursor,lengths=batch_tokens(audit,rows)
            audit.metrics={}
            audit.lengths=lengths
            audit.arm=index
            _=project(model,data,indices,cursor-1)
            assert set(audit.metrics)==set(LAYERS)
            outputs.append({"ids":[s["id"] for s in panel],"lengths":lengths,"layer_results":audit.metrics})
    slug="rtx" if device==DEVICES[0] else "l4"
    write_json(work/f"int8-mass-scan-{slug}.json",{"protocol":PROTOCOL,"device":device,"seed":sample_seed,
        "source_sha256":digest(Path(__file__)),"manifest_sha256":digest(manifest),
        "adapter_sha256":receipt["adapter_sha256"],"conditions":outputs})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("work","qasper","qasper_fit","root","source","checkpoints"):
        cli.add_argument(name,type=Path)
    cli.add_argument("device",choices=DEVICES)
    args=cli.parse_args()
    run(args.work,args.qasper,args.qasper_fit,args.root,args.source,args.checkpoints,args.device)
