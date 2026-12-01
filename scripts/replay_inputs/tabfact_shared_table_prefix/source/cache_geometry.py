"""Exact geometry, independent cache metadata, and cache fidelity fixtures."""
from collections import Counter
from hashlib import file_digest,sha256
import json
from math import fsum
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def ensure(flag,message):
    if not flag:
        raise ValueError(message)


def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p,value):
    with p.open("x") as f:
        json.dump(value,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


def plan():
    return read(ROOT/"protocol.json")


def prefix(rows):
    ensure(rows and min(map(len,rows))>=2,"Empty or unscoreable prompt")
    for i,parts in enumerate(zip(*rows)):
        if len(set(parts))!=1:
            return rows[0][:i]
    return rows[0][:min(map(len,rows))-1]


def batches(item):
    p=item["table_prefix"]
    out=[[p+row for row in group] for group in item["suffix_batches"]]
    ensure(prefix([x for b in out for x in b])==p,"Committed table prefix is not the exact common prefix")
    return p,out


def open_panel(part,cfg):
    p=ROOT/f"private-{part}-inputs.json"
    want=cfg["phase"][part]
    ensure(sha(p)==want["sha256"],"Frozen phase source bytes differ")
    rows=read(p)
    ensure(len(rows)==want["tables"],"Table phase count differs")
    info=Counter()
    identities=set()
    for item in rows:
        ensure(set(item)=={"table_prefix","suffix_batches"},"Unexpected row fields in unlabeled wire")
        ensure(len(item["table_prefix"])>=64 and len(item["suffix_batches"])>=2,"Table geometry below pinned floor")
        p,b=batches(item)
        ensure(all(len(group)==4 for group in b[:-1]) and len(b[-1]) in (2,4),"Noncanonical B4/B2 grouping")
        ensure(all(0<len(s) and isinstance(s,list) for g in item["suffix_batches"] for s in g),"Empty suffix")
        ensure(all(len(s)<=4096 and all(type(i) is int and i>=0 for i in s) for g in b for s in g),
               "Embedded token or width is invalid")
        identities.add(sha256(json.dumps(item,sort_keys=True,separators=(",",":")).encode()).hexdigest())
        for group in b:
            info[f"b{len(group)}"]+=1
            info["views"]+=len(group)
    ensure(len(identities)==want["tables"] and dict(info)=={k:want[k] for k in info},
          "Duplicate or miscounted source tables")
    ensure(info["views"]==want["views"] and info["b4"]==want["b4"] and info["b2"]==want["b2"],
          "Source work counts differ")
    return rows,identities


def trusted_geometry(cfg):
    source=ROOT/"geometry-aggregate.json"
    ensure(sha(source)==cfg["geometry_sha256"],"Geometry audit lock differs")
    g=read(source)
    ensure(g["source_seal_sha256"]==cfg["geometry_source_seal_sha256"] and g["geometry_passed"]
          and not g["labels_and_model_outputs_opened"],"Geometry admission or blinding boundary differs")
    for phase,row in cfg["phase"].items():
        ensure(g["blinded_gpu_replay_sha256"][phase]==row["sha256"],"Phase pin is not the audited pin")
    return g


def padded(torch,rows,pad_id,device):
    width=max(map(len,rows))
    lens=list(map(len,rows))
    ensure(min(lens)>0,"A suffix has no final readout")
    encoded=[[pad_id]*(width-n)+v for v,n in zip(rows,lens,strict=True)]
    valid=[[False]*(width-n)+[True]*n for n in lens]
    return torch.tensor(encoded,device=device,dtype=torch.long),torch.tensor(valid,device=device,dtype=torch.bool)


def mask_with_prefix(torch,suffix_mask,p):
    return torch.cat((torch.ones((suffix_mask.shape[0],p),dtype=torch.bool,device=suffix_mask.device),
                      suffix_mask),dim=1)


def ids_from_mask(mask,width):
    return (mask.long().cumsum(-1)-1).clamp_min(0)[:,-width:]


def layers(cache,count,p,batch=1):
    from transformers.cache_utils import DynamicCache,DynamicLayer
    ensure(type(cache) is DynamicCache and not cache.offloading and len(cache.layers)==count,
           "Expected resident exact DynamicCache")
    for lay in cache.layers:
        ensure(type(lay) is DynamicLayer and lay.is_initialized and lay.keys.shape==lay.values.shape
               and lay.keys.ndim==4 and lay.keys.shape[0]==batch and lay.get_seq_length()==p,
               "Unexpected dynamic layer or length")
    return cache.layers


def fork(cache,batch):
    from transformers.cache_utils import DynamicCache,DynamicLayer
    ensure(batch in (2,4),"Unexpected requested cache batch")
    out=DynamicCache()
    branched=[]
    for src in cache.layers:
        layer=DynamicLayer()
        layer.is_initialized=True
        layer.dtype,layer.device=src.dtype,src.device
        layer.keys=src.keys.expand(batch,-1,-1,-1)
        layer.values=src.values.expand(batch,-1,-1,-1)
        branched.append(layer)
    out.layers=branched
    return out


def data_ptr(t):
    return t.untyped_storage().data_ptr()


def raw_bf16_equal(torch,a,b):
    return a.shape==b.shape and a.dtype==b.dtype==torch.bfloat16 and torch.equal(
           a.contiguous().view(torch.int16),b.contiguous().view(torch.int16))


def snapshot(cache):
    return [(l.keys,l.values,data_ptr(l.keys),data_ptr(l.values),l.keys.clone(),l.values.clone())
             for l in cache.layers]


def unchanged(torch,cache,copies):
    for l,row in zip(cache.layers,copies,strict=True):
        k,v,pk,pv,ck,cv=row
        ensure(l.keys is k and l.values is v and data_ptr(l.keys)==pk and data_ptr(l.values)==pv
              and raw_bf16_equal(torch,l.keys,ck) and raw_bf16_equal(torch,l.values,cv),
              "Reusable prefix metadata, pointer, or raw bits changed")


def alias(source,view,batch):
    ensure(source.layers is not view.layers,"Shared cache layer list")
    for s,l in zip(source.layers,view.layers,strict=True):
        ensure(s is not l and l.keys.stride(0)==l.values.stride(0)==0
               and s.keys.shape[0]==1 and l.keys.shape[0]==batch
               and data_ptr(s.keys)==data_ptr(l.keys) and data_ptr(s.values)==data_ptr(l.values),
               "Branch metadata or initial prefix alias is wrong")


def valid_vision(torch,actual,valid,p):
    batch,total=valid.shape
    w=total-p
    qphys=torch.arange(p,total)[None,:]
    expected=(torch.arange(total)[None,None,:]<=qphys[:,:,None]) & valid.detach().cpu()[:,None,:]
    keep=valid[:,-w:].detach().cpu()
    if actual is None:
        ensure(bool(valid.all()) and (p==0 or w==1),"Implicit SDPA hiding needed padding or offset mask")
    else:
        ensure(actual.ndim==4 and actual.shape[0] in (1,batch) and actual.shape[1]==1
               and actual.shape[2] in (1,w) and actual.shape[3]==total,"Unexpected SDPA mask dimensions")
        actual=actual.detach().cpu()
        offer=actual if actual.dtype==torch.bool else actual==0
        observed=offer.expand(batch,1,w,total)[:,0]
        ensure(torch.equal(observed[keep],expected[keep]),"Valid cached/full query accesses forbidden key")
    return int(keep.sum())*total


def cpu_fixture(cfg):
    import torch
    from transformers import LlamaConfig
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask
    config=LlamaConfig(num_hidden_layers=2,hidden_size=48,intermediate_size=64,num_attention_heads=6,num_key_value_heads=3,
                      vocab_size=128)
    config._attn_implementation="sdpa"
    gen=torch.Generator().manual_seed(cfg["generated_seed"])
    output=[]
    for case in cfg["shapes"]:
        p,ls=case["prefix"],case["suffix"]
        b,w=len(ls),max(ls)
        cache=DynamicCache(config=config)
        for layer in range(2):
            k,v=[torch.randn((1,3,p,8),generator=gen).to(torch.bfloat16) for _ in range(2)]
            k.view(torch.int16)[0,0,0,0]=-32768
            cache.update(k,v,layer)
        layers(cache,2,p)
        original=snapshot(cache)
        count=0
        _,m=padded(torch,[[5]*n for n in ls],0,"cpu")
        mask=mask_with_prefix(torch,m,p)
        pos=ids_from_mask(mask,w)
        ensure(all(row[-n:]==list(range(p,p+n)) for row,n in zip(pos.tolist(),ls,strict=True)),"Cached RoPE IDs invalid")
        _,fullm=padded(torch,[[5]*(p+n) for n in ls],0,"cpu")
        fullpos=ids_from_mask(fullm,p+w)
        ensure(all(row[-(p+n):]==list(range(p+n)) for row,n in zip(fullpos.tolist(),ls,strict=True)),
               "Full RoPE IDs invalid")
        full_causal=create_causal_mask(config,torch.zeros((b,p+w,48),dtype=torch.bfloat16),fullm,None,fullpos)
        checks=valid_vision(torch,full_causal,fullm,0)
        for repeat in range(2):
            branch=fork(cache,b)
            alias(cache,branch,b)
            lengths=layers(branch,2,p,b)
            ensure(all(x.get_mask_sizes(w)==(p+w,0) for x in lengths)
                   and branch.get_query_offset(0)==p,"Forked cache has wrong mask geometry")
            causal=create_causal_mask(config,torch.zeros((b,w,48),dtype=torch.bfloat16),mask,branch,pos)
            checks+=valid_vision(torch,causal,mask,p)
            for layer in range(2):
                new=tuple(torch.randn((b,3,w,8),generator=gen).to(torch.bfloat16) for _ in range(2))
                ext=branch.update(*new,layer)
                for k,(actual,delta) in enumerate(zip(ext,new,strict=True)):
                    base=original[layer][k]
                    expected=torch.cat((base.repeat(b,1,1,1),delta),dim=-2)
                    ensure(raw_bf16_equal(torch,actual,expected) and data_ptr(actual)!=data_ptr(base)
                           and actual.is_contiguous(),"Appended BF16 branch differs from explicit copy")
                    count+=actual.numel()
            unchanged(torch,cache,original)
        output.append({"batch":b,"prefix":p,"suffix_min":min(ls),"suffix_max":w,
                       "expected_causal_cells_checked":checks,"exact_raw_append_values":count,
                       "metadata_and_prefix_bits_unchanged":True})
    return {"passed":True,"shapes":output,"original_raw_value_owners_remain_batch_one":True,"gpu_invocations":0}
