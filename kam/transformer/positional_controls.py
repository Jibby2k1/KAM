"""Matched positional controls for the small causal decoder."""

from math import log

import torch
from torch import nn
from torch.nn import functional as F


def angles(width, minimum, maximum):
    if width % 2:
        raise ValueError("A rotary dimension needs complete adjacent pairs")
    frequency=torch.exp(torch.arange(0,width,2,dtype=torch.float32)*(-log(10000.)/width))
    return torch.arange(minimum,maximum,dtype=torch.float32)[:,None]*frequency


class TranslatedSinusoid(nn.Module):
    def __init__(self,width,minimum=-128,maximum=512):
        super().__init__()
        t=angles(width,minimum,maximum)
        table=torch.stack((t.sin(),t.cos()),dim=-1).flatten(-2)
        self.register_buffer("table",table,persistent=False)
        self.minimum=minimum
        self.offset=0

    def forward(self,x):
        rows=torch.arange(x.size(1),device=x.device)+self.offset-self.minimum
        return x+self.table[rows].to(dtype=x.dtype)


class RotaryCausalAttention(nn.Module):
    def __init__(self,original,minimum=-128,maximum=512):
        super().__init__()
        if not original.batch_first or original.dropout != 0 or original._qkv_same_embed_dim is not True:
            raise ValueError("Expected the small decoder's standard causal self-attention")
        self.original=original
        self.heads=original.num_heads
        self.width=original.head_dim
        self.minimum=minimum
        self.offset=0
        phase=angles(self.width,minimum,maximum)
        self.register_buffer("sin",phase.sin(),persistent=False)
        self.register_buffer("cos",phase.cos(),persistent=False)

    def forward(self,query,key,value,*,attn_mask,need_weights=False):
        if key is not query or value is not query or need_weights or attn_mask is None:
            raise ValueError("This control is only for causal self-attention")
        batch,length,_=query.shape
        def project(x):
            return x.reshape(batch,length,self.heads,self.width).transpose(1,2)
        q,k,v=map(project,F.linear(query,self.original.in_proj_weight,self.original.in_proj_bias).chunk(3,dim=-1))
        rows=torch.arange(length,device=query.device)+self.offset-self.minimum
        cos=self.cos[rows].to(dtype=q.dtype)
        sin=self.sin[rows].to(dtype=q.dtype)

        def rotate(x):
            a,b=x[...,0::2],x[...,1::2]
            return torch.stack((a*cos-b*sin,a*sin+b*cos),dim=-1).flatten(-2)

        h=F.scaled_dot_product_attention(rotate(q),rotate(k),v,is_causal=True)
        return self.original.out_proj(h.transpose(1,2).reshape(batch,length,-1)),None
