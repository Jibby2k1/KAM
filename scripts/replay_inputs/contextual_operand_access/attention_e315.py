"""Scoped final-query-only edit under the exact archived E301 Flash call."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from itertools import permutations

import numpy as np
import torch
from torch.nn import functional as original_functional

import model_e301 as inherited


RECORD=46
BITS=44
TASK_EQUAL=47
TASK_FIRST=48
READ=49
MEASURES=('native_target_mass','native_sham_mass','native_target_rank','native_sham_rank',
          'actual_target_mass','actual_sham_mass','actual_target_rank','actual_sham_rank')


def require(ok,message):
    if not ok:
        raise ValueError(message)


def nearest_sham(targets, other):
    require(len(targets) in (1,2) and len(other)==4,'unexpected typed address layout')
    return min(permutations(sorted(other),len(targets)), key=lambda assignment:(sum(abs(a-b) for a,b in zip(targets,assignment,strict=True)),assignment))


@dataclass(frozen=True)
class Layout:
    target:np.ndarray
    sham:np.ndarray
    active:np.ndarray
    oracle:np.ndarray
    shape:dict


def derive_layout(x):
    groups,count,width=x.shape
    require(count==8 and width>=24,'a complete grouped source panel is required')
    target=np.empty((groups,8,2),dtype=np.int64)
    sham=target.copy(); active=np.empty_like(target,dtype=bool)
    oracle=np.empty((groups,8),dtype=np.uint8)
    differences={'equality':[],'first_alias':[]}
    for g,block in enumerate(x):
        template=None
        for j,word in enumerate(block):
            slots=tuple(int(i+2) for i in np.flatnonzero(word==RECORD))
            raw=tuple(int(word[k-1]) for k in slots)
            require(len(slots)==len(set(raw))==6 and all(32<=a<=43 for a in raw) and all(k<width-4 for k in slots),
                    'independent literal record shape mismatch')
            by_alias=dict(zip(raw,slots,strict=True))
            task,first,second,read=map(int,word[-4:])
            require(first in by_alias and second in by_alias and first!=second and read==READ and
                    task==(TASK_EQUAL if j<4 else TASK_FIRST),'invalid literal last-query alias identity')
            selected=(by_alias[first],by_alias[second]); other=tuple(k for k in slots if k not in selected)
            identity=(selected,other)
            require(template is None or template==identity,'operand position movement within a quartet context')
            template=identity
            truth=tuple(int(word[i])-BITS for i in selected)
            require(all(v in (0,1) for v in truth) and (truth[0],truth[1])==((j%4)//2,j%2),'independent named-bit parse failed')
            n=2 if task==TASK_EQUAL else 1
            t=selected[:n]; s=nearest_sham(t,other)
            target[g,j]=t if n==2 else (t[0],t[0]);sham[g,j]=s if n==2 else (s[0],s[0]);active[g,j]=[True,n==2]
            oracle[g,j]=int(truth[0]==truth[1]) if n==2 else truth[0]
            if j in (0,4):
                differences['equality' if n==2 else 'first_alias'].extend(b-a for a,b in zip(t,s,strict=True))
    from collections import Counter
    meta={key:{'compared_slots':len(seq),'signed_sham_minus_target_position_histogram':dict(sorted(Counter(map(str,seq)).items())),
               'absolute_offset_histogram':dict(sorted(Counter(map(str,map(abs,seq))).items())),
               'exact_signed_zero_count':seq.count(0)} for key,seq in differences.items()}
    h=sha256()
    for array in (target,sham,active):
        h.update(array.astype('<i8' if array.dtype!=bool else 'u1').tobytes())
    meta['position_commitment_sha256']=h.hexdigest()
    return Layout(target,sham,active,oracle,meta)


def fp32_read(q,k,v,scale,target,sham,active,kind='capture',side=None,bias=0.):
    """Compute explicit FP32 last-row scores and matching support-only counterfactuals."""
    with torch.autocast(device_type=q.device.type,enabled=False):
        key=k.float(); query=q[...,-1:,:].float()
        geometric=(query@key.transpose(-1,-2)).squeeze(-2)*scale
        base=geometric.softmax(-1)
        chosen=target if side=='target' else sham
        scores=geometric
        if kind=='hard':
            axis=torch.arange(key.shape[-2],device=q.device)
            membership=((axis[None,:,None]==chosen[:,None,:])&active[:,None,:]).any(-1)
            probability=membership.float()/active.sum(-1,keepdim=True)
            probability=probability[:,None].expand(-1,key.shape[1],-1)
            rank=probability
        elif kind=='biased' and bias!=0.:
            axis=torch.arange(key.shape[-2],device=q.device)
            membership=((axis[None,:,None]==chosen[:,None,:])&active[:,None,:]).any(-1)
            scores=geometric+membership[:,None,:]*bias
            probability=scores.softmax(-1)
            rank=scores
        else:
            probability=base
            rank=scores
        read=(probability.unsqueeze(-2)@v.float()).squeeze(-2) if kind!='capture' else None
    return read,geometric,base,rank,probability


def mass_rank(key,probability,values,active):
    """Rank begins at one and breaks an exact tie by lower original position."""
    b,h,w=probability.shape
    indices=key[:,None,:].expand(b,h,2)
    active=active[:,None,:]
    strength=probability.gather(-1,indices)
    focal=values.gather(-1,indices)
    keys=torch.arange(w,device=key.device)[None,None,:,None]
    rank=((values[...,None]>focal[:,:,None,:])|
          ((values[...,None]==focal[:,:,None,:])&(keys<indices[:,:,None,:]))).sum(-2)+1
    return (strength*active).sum(-1), (rank*active).sum(-1)/active.sum(-1)


def telemetry(target,sham,active,before,before_prob,after,actual_prob,*,same):
    p=(*mass_rank(target,before_prob,before,active),*mass_rank(sham,before_prob,before,active))
    if same:
        q=p
    else:
        q=(*mass_rank(target,actual_prob,after,active),*mass_rank(sham,actual_prob,after,active))
    # Tuple order is interleaved by role; store a fixed reporting order grouped by metric.
    return torch.stack((p[0],p[2],p[1],p[3],q[0],q[2],q[1],q[3]),dim=-1)


class FunctionalProxy:
    def __init__(self,method):
        self.intercept=method

    def __getattr__(self,name):
        return getattr(original_functional,name)

    def scaled_dot_product_attention(self,*args,**kwargs):
        return self.intercept(*args,**kwargs)


class Intervention:
    def __init__(self,blocks,kind,side=None,bias=0.,*,capture=True,verify_layout=False):
        self.blocks=frozenset(blocks)
        self.kind=kind
        self.side=side
        self.bias=bias
        self.capture=capture
        self.verify_layout=verify_layout
        self.targets=None
        self.shams=None
        self.active=None
        self.audit={}
        self.records={0:[],1:[]}

    def set_batch(self,target,sham,active):
        self.targets,self.shams,self.active=target,sham,active

    def attend(self,i,q,k,v,*args,**kwargs):
        require(not args and set(kwargs)=={'is_causal','scale'} and kwargs['is_causal'] is True and
                q.shape==k.shape==v.shape and q.ndim==4 and q.dtype==k.dtype==v.dtype and
                self.targets.shape==self.shams.shape==self.active.shape==(q.shape[0],2),
                'unexpected original attention argument or row shape')
        native=original_functional.scaled_dot_product_attention(q,k,v,**kwargs)
        patched=i in self.blocks
        kind=self.kind if patched else 'capture'
        out,geometric,base,ranks,weights=fp32_read(q,k,v,kwargs['scale'],self.targets,self.shams,self.active,kind,self.side,self.bias)
        if self.capture:
            self.records[i].append(telemetry(self.targets,self.shams,self.active,geometric,base,ranks,weights,
                same=not patched or self.kind=='shadow' or (self.kind=='biased' and self.bias==0.)))
        result=native
        if patched:
            result=native.clone(memory_format=torch.preserve_format)
            result[...,-1,:].copy_(out.to(native.dtype))
        if self.verify_layout and i not in self.audit:
            require(inherited.bit_exact(native[...,:-1,:],result[...,:-1,:]) and native.stride()==result.stride() and
                    native.dtype==result.dtype,'attention nonterminal row or original read layout changed')
            self.audit[i]={'qkv_shape':list(q.shape),'qkv_dtype':str(q.dtype),'native_read_dtype':str(native.dtype),
                           'replacement_pre_cast_dtype':str(out.dtype) if out is not None else None,'read_stride':list(native.stride()),
                           'changed_terminal_only':True,'same_physical_shape':True,'intervened':patched}
        return result


@contextmanager
def scoped(model,intervention):
    """Temporarily proxy only the functional namespace of the original attention module."""
    require(inherited.F is original_functional,'unexpected inherited attention namespace')
    require(all('forward' not in block.attn.__dict__ for block in model.blocks),'attention instance already overridden')
    saved=[]
    for i,block in enumerate(model.blocks):
        attn=block.attn; call=attn.forward
        def wrapper(x,ordinal=i,original=call):
            require(inherited.F is original_functional,'overlapping attention scopes')
            count=0
            def inserted(*args,**kwargs):
                nonlocal count
                count+=1
                return intervention.attend(ordinal,*args,**kwargs)
            inherited.F=FunctionalProxy(inserted)
            try:
                result=original(x)
                require(count==1,'expected one original Flash call per block')
                return result
            finally:
                inherited.F=original_functional
        attn.forward=wrapper
        saved.append(attn)
    try:
        yield
    finally:
        for attn in saved:
            del attn.forward
        require(inherited.F is original_functional,'functional proxy was not restored')
