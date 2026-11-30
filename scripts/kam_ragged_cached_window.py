"""Experimental per-request prefix cache for the 32-query Flash reader."""

from itertools import accumulate

import torch
from torch.nn import functional as F

from benchmark_kam_full_cached_decode import CachedAdapters
from eval_kam_qasper_open_answer import RaggedAttention
from kam_exact_sparse_readout import exact_sparse_read
from kam_pretrained_adapters import HEADS, WIDTH


class RaggedWindowCache(RaggedAttention):
    def __init__(self, model):
        super().__init__(model)
        self.mode = "tail-32"
        self.cache = {}
        self.positions = None

    def reset(self, plan, device):
        self.plan = plan
        self.cache.clear()
        self.positions = None
        batch = len(plan.ends)
        self.rows = torch.arange(batch,device=device)
        self.query_cu = torch.arange(batch+1,device=device,dtype=torch.int32)
        self.prepare_capacity(plan,device,batch)

    def prepare_capacity(self, plan, device, batch):
        self.indices = torch.arange(batch*plan.physical_width,device=device).view(batch,plan.physical_width)

    def advance(self, positions, stops):
        assert len(stops) == len(self.plan.ends) and positions.shape == (len(stops),)
        assert all(0 < stop <= end for stop,end in zip(stops,self.plan.ends,strict=True))
        self.positions = positions
        self.prepare_prefix(stops)

    def prepare_prefix(self, stops):
        self.key_indices = torch.cat([self.indices[row,:end] for row,end in enumerate(stops)])
        self.key_cu = torch.tensor([0,*accumulate(stops)],device=self.positions.device,dtype=torch.int32)
        self.key_max = max(stops)

    def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
        layer = module.layer_idx
        if self.positions is None:
            assert layer not in self.cache
            self.cache[layer] = tuple(x.transpose(1,2).clone(memory_format=torch.contiguous_format) for x in (k,v))
            return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)
        assert mask is None and not dropout and q.size(-2) == k.size(-2) == 1 and module.is_causal
        keys, values = self.cache[layer]
        keys[self.rows,self.positions] = k[:,:,0]
        values[self.rows,self.positions] = v[:,:,0]
        return self.read_prefix(q[:,:,0].contiguous(),keys,values,scaling)[:,None],None

    def read_prefix(self, q, keys, values, scaling):
        return torch.ops.aten._flash_attention_forward.default(
            q,keys.flatten(0,1).index_select(0,self.key_indices),
            values.flatten(0,1).index_select(0,self.key_indices),self.query_cu,self.key_cu,1,self.key_max,
            0.,True,False,scale=scaling)[0]


class StaticRaggedWindowCache(RaggedWindowCache):
    """Use the same physical batch layout with independent logical prefix lengths."""

    def prepare_capacity(self, plan, device, batch):
        self.key_cu = self.query_cu * plan.physical_width

    def prepare_prefix(self, stops):
        self.used_lengths = self.positions.to(torch.int32) + 1
        self.key_max = max(stops)

    def read_prefix(self, q, keys, values, scaling):
        return torch.ops.aten._flash_attention_forward.default(
            q,keys.flatten(0,1),values.flatten(0,1),self.query_cu,self.key_cu,1,self.key_max,
            0.,True,False,scale=scaling,seqused_k=self.used_lengths)[0]


class RaggedCachedAdapters(CachedAdapters):
    def reset(self):
        self.position = None
        self.cache.clear()

    def advance(self, positions, rows):
        self.position = positions
        self.rows = rows
        self.bounds = positions.to(torch.int32)

    def forward(self, adapter, x):
        if self.position is None:
            return super().forward(adapter,x)
        z = adapter.down(F.rms_norm(x,(x.shape[-1],)))
        q,k,v = adapter.qkv(z).chunk(3,dim=-1)
        q = q + adapter.query_out(adapter.query_in(z))
        q,k,v = (r.unflatten(-1,(HEADS,WIDTH//HEADS)).transpose(1,2) for r in (q,k,v))
        assert q.size(-2) == 1
        keys, values = self.cache[adapter]
        keys[self.rows,:,self.position] = k[:,:,0]
        values[self.rows,:,self.position] = v[:,:,0]
        mixed = exact_sparse_read(q,keys,values,causal=True,positions=self.bounds)
        return x + adapter.up(adapter.out(mixed.transpose(1,2).reshape_as(z))).to(x.dtype)
