"""Matched causal self-attention around the existing ModernDecoder projection weights."""
import torch
from torch import nn
from torch.nn import functional as F


CELLS = {'identity': (False,False), 'query': (True,False), 'key': (False,True), 'both': (True,True)}


def norm_preserving_silu(x):
    with torch.autocast(device_type=x.device.type,enabled=False):
        y=x.float()
        transformed=F.silu(y)
        original_norm=torch.linalg.vector_norm(y,dim=-1,keepdim=True)
        transformed_norm=torch.linalg.vector_norm(transformed,dim=-1,keepdim=True)
        valid=transformed_norm>0
        divisor=torch.where(valid,transformed_norm,torch.ones_like(transformed_norm))
        shaped=transformed*(original_norm/divisor)
        return torch.where(valid,shaped,y).to(x.dtype)


class FixedCausalQK(nn.Module):
    """Fixed transform cells reuse the standard fused parameter tensors and causal SDPA."""

    def __init__(self, original, cell):
        super().__init__()
        if not (isinstance(original,nn.MultiheadAttention) and original.batch_first and
                original._qkv_same_embed_dim and original.dropout==0 and not original.add_zero_attn and
                original.bias_k is original.bias_v is None and original.in_proj_bias is not None):
            raise ValueError('Expected the pinned bank-free ModernDecoder self-attention')
        self.original=original
        self.shape_query,self.shape_key=CELLS[cell]

    def projections(self, query):
        batch,length,_=query.shape
        h,d=self.original.num_heads,self.original.head_dim
        raw=F.linear(query,self.original.in_proj_weight,self.original.in_proj_bias)
        q,k,v=(part.reshape(batch,length,h,d).transpose(1,2) for part in raw.chunk(3,dim=-1))
        return q,k,v

    def conditioned(self,q,k,v):
        return (norm_preserving_silu(q) if self.shape_query else q,
                norm_preserving_silu(k) if self.shape_key else k,v)

    def forward(self,query,key,value,*,attn_mask,need_weights=False):
        if key is not query or value is not query or need_weights or attn_mask is None:
            raise ValueError('Matched Q/K ablation is restricted to the fixed causal self-attention caller')
        b,t,d=query.shape
        if attn_mask.dtype!=torch.bool or attn_mask.shape!=(t,t):
            raise ValueError('Expected the source ModernDecoder triangular mask geometry')
        # The pinned ModernDecoder always supplies the strict upper-triangular exclusion mask.
        # Using SDPA's causal flag retains that allowed-key set and permits the same fused backend.
        q,k,v=self.conditioned(*self.projections(query))
        h=F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,is_causal=True)
        return self.original.out_proj(h.transpose(1,2).reshape(b,t,d)),None


def install(model,cell):
    if model.memory_layers:
        raise ValueError('This source gate uses the bank-free causal context path')
    for block in model.blocks:
        block.attn=FixedCausalQK(block.attn,cell)
    return model
