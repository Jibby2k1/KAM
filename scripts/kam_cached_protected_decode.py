"""Single-layer protected decode prototype with complete-group proxy caching."""
import math

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from kam_backbone_block_attention import BLOCK, BUDGET, GROUP, HEAD_DIM, QUERY_TILE, _mean_keys, _routes


@triton.jit(do_not_specialize=["position"])
def _cached_read_one(Q,K,V,Route,Out,position,T:tl.constexpr,H:tl.constexpr,KV:tl.constexpr,
                     QB:tl.constexpr,QH:tl.constexpr,KB:tl.constexpr,KH:tl.constexpr,KT:tl.constexpr,
                     VB:tl.constexpr,VH:tl.constexpr,VT:tl.constexpr,B:tl.constexpr,TS:tl.constexpr,
                     D:tl.constexpr,SLOTS:tl.constexpr,SCALE:tl.constexpr):
    head,batch = tl.program_id(0),tl.program_id(1)
    kv = head // (H//KV)
    tile = position//TS
    row = tile*TS+tl.arange(0,TS)
    channel = tl.arange(0,D)
    q1 = tl.load(Q+batch*QB+head*QH+channel)
    # Keep the prefill dot shape and the original within-tile row for numerical parity.
    q = tl.broadcast_to(q1[None,:],(TS,D))
    maximum = tl.full((TS,),float("-inf"),tl.float32)
    normalizer = tl.full((TS,),0,tl.float32)
    numerator = tl.full((TS,D),0,tl.float32)
    route_start = ((batch*H+head)*T+tile)*SLOTS
    for i in range(tl.minimum(position//B+1,SLOTS)):
        block = tl.load(Route+route_start+i)
        j = block*B+tl.arange(0,B)
        keys = tl.load(K+batch*KB+kv*KH+j[None,:]*KT+channel[:,None],j[None,:]<=position,0)
        values = tl.load(V+batch*VB+kv*VH+j[:,None]*VT+channel[None,:],j[:,None]<=position,0)
        score = tl.dot(q,keys)*SCALE
        score = tl.where((j[None,:]<=row[:,None]) & (j[None,:]<=position),score,float("-inf"))
        updated = tl.maximum(maximum,tl.max(score,axis=1))
        shift = tl.exp2(maximum-updated)
        weights = tl.exp2(score-updated[:,None])
        normalizer = normalizer*shift+tl.sum(weights,axis=1)
        numerator = tl.dot(weights.to(tl.bfloat16),values,numerator*shift[:,None])
        maximum = updated
    output_row = tl.broadcast_to(Out+(batch*H+head)*D+channel[None,:],(TS,D))
    tl.store(output_row,numerator/normalizer[:,None],row[:,None]==position)


class ProtectedCache:
    def __init__(self,q,k,v,initial):
        batch, heads, width, dim = q.shape
        kv = k.size(1)
        assert q.is_cuda and q.dtype==k.dtype==v.dtype==torch.bfloat16
        assert k.shape==v.shape and k.shape[-2:]==(width,dim) and k.size(0)==batch
        assert dim==HEAD_DIM and heads%kv==0 and 0<initial<width
        assert q.stride(-1)==k.stride(-1)==v.stride(-1)==1
        self.keys=torch.empty((batch,kv,width,dim),device=q.device,dtype=q.dtype)
        self.values=torch.empty_like(self.keys)
        self.keys[:,:,:initial].copy_(k[:,:,:initial])
        self.values[:,:,:initial].copy_(v[:,:,:initial])
        self.means=torch.zeros((batch,kv,triton.cdiv(width,GROUP),dim),device=q.device,dtype=q.dtype)
        self.routes=torch.empty((batch,heads,triton.cdiv(width,QUERY_TILE),BUDGET),device=q.device,dtype=torch.int32)
        self.output=torch.empty((batch,heads,dim),device=q.device,dtype=q.dtype)
        self.initial=initial
        self.initialize_means()
        if initial%QUERY_TILE:
            start=initial//QUERY_TILE*QUERY_TILE
            self.refresh(q[:,:,start],start)

    @property
    def extra_bytes(self):
        return sum(t.numel()*t.element_size() for t in (self.means,self.routes,self.output))

    def initialize_means(self):
        batch, kv, _, dim = self.keys.shape
        groups = self.initial//GROUP
        if groups:
            _mean_keys[(groups,kv,batch)](self.keys,self.means,groups*GROUP,self.means.size(2),kv,
                                         *self.keys.stride()[:3],GROUP,dim,num_warps=4)

    def refresh(self, q, start):
        batch, kv, width, dim = self.keys.shape
        heads, tiles = self.routes.shape[1:3]
        nmeans = self.means.size(2)
        nproxy = max(16,triton.next_power_of_2(nmeans))
        dot_dim, stages = (32,1) if nproxy>256 else (dim,3)
        # Run the same program group as prefill. The requested output row uses
        # this seed, and the unused rows in the group are refreshed on demand.
        offset = start//QUERY_TILE//16
        _routes[(1,heads,batch)](q,self.means,self.routes,self.routes,width,nmeans,tiles,heads,kv,
                                 *q.stride()[:2],0,16,BLOCK,BLOCK//GROUP,QUERY_TILE,nproxy,
                                 dim,dot_dim,BUDGET,True,(),False,0,offset,False,num_warps=4,num_stages=stages)

    def step(self,q,k,v,position):
        batch, kv, _, dim = self.keys.shape
        heads, tiles = self.routes.shape[1:3]
        self.keys[:,:,position].copy_(k)
        self.values[:,:,position].copy_(v)
        if (position+1)%GROUP==0:
            group = position//GROUP
            _mean_keys[(1,kv,batch)](self.keys[:,:,group*GROUP:],self.means[:,:,group:],GROUP,
                                      self.means.size(2),kv,*self.keys.stride()[:3],GROUP,dim,num_warps=4)
        if position%QUERY_TILE==0:
            self.refresh(q,position)
        _cached_read_one[(heads,batch)](q,self.keys,self.values,self.routes,self.output,position,
            tiles,heads,kv,*q.stride()[:2],*self.keys.stride()[:3],*self.values.stride()[:3],
            BLOCK,QUERY_TILE,HEAD_DIM,BUDGET,(1/math.sqrt(dim))*math.log2(math.e),num_warps=4)
        return self.output


class FlashCache:
    def __init__(self,k,v,initial):
        self.keys=torch.empty(k.shape,device=k.device,dtype=k.dtype)
        self.values=torch.empty_like(self.keys)
        self.keys[:,:,:initial].copy_(k[:,:,:initial])
        self.values[:,:,:initial].copy_(v[:,:,:initial])

    def step(self,q,k,v,position):
        self.keys[:,:,position].copy_(k)
        self.values[:,:,position].copy_(v)
        return F.scaled_dot_product_attention(q[:,:,None,:],self.keys[:,:,:position+1],
            self.values[:,:,:position+1],enable_gqa=True,is_causal=False)[:,:,0,:]
