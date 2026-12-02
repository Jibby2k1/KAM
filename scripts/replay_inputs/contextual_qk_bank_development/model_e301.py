"""Matched ModernDecoder shell, contextual Q/K maps, and memory residual."""
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F

from kam.memory.sparse_kam import SparseMemoryConfig, SparseSeparableMemory
from kam.transformer.config import TransformerConfig
from kam.transformer.decoder import ModernDecoder
from kam.transformer.positional_controls import angles


class ProjectionResidual(nn.Module):
    def __init__(self, width, rank, nonlinear):
        super().__init__()
        self.down=nn.Linear(width,rank,bias=True)
        self.up=nn.Linear(rank,width,bias=False)
        nn.init.zeros_(self.up.weight)
        self.nonlinear=nonlinear

    def forward(self,x):
        inner=self.down(x)
        return x+self.up(F.silu(inner) if self.nonlinear else inner)


class ProjectedAttention(nn.Module):
    def __init__(self,stock,p,geometry):
        super().__init__()
        self.stock=stock
        self.heads=p['n_heads']
        self.head=p['head_width']
        self.floor=p['norm_floor']
        self.scale=p['sdpa_scale']
        self.query=ProjectionResidual(p['d_model'],p['rank'],geometry in ('q-silu','qk-silu'))
        self.key=ProjectionResidual(p['d_model'],p['rank'],geometry=='qk-silu')
        phase=angles(self.head,0,80)
        self.register_buffer('cosine',phase.cos(),persistent=False)
        self.register_buffer('sine',phase.sin(),persistent=False)
        self.probe=None

    def reshape(self,x):
        b,t,_=x.shape
        return x.reshape(b,t,self.heads,self.head).transpose(1,2)

    def normalized(self,x):
        x=x.float()
        norm=x.norm(dim=-1,keepdim=True)
        return x/norm.clamp_min(self.floor),norm

    def rotated(self,x,dtype):
        width=x.shape[-2]
        c,s=self.cosine[:width],self.sine[:width]
        left,right=x[...,0::2],x[...,1::2]
        return torch.stack((left*c-right*s,left*s+right*c),dim=-1).flatten(-2).to(dtype)

    def forward(self,x):
        packed=F.linear(x,self.stock.in_proj_weight,self.stock.in_proj_bias)
        raw_q,raw_k,raw_v=packed.chunk(3,dim=-1)
        q,qnorm=self.normalized(self.reshape(self.query(raw_q)))
        k,knorm=self.normalized(self.reshape(self.key(raw_k)))
        q,k=self.rotated(q,packed.dtype),self.rotated(k,packed.dtype)
        v=self.reshape(raw_v)
        if self.probe is not None:
            self.probe.append((q.detach(),k.detach(),qnorm.detach(),knorm.detach()))
        read=F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=self.scale)
        return self.stock.out_proj(read.transpose(1,2).reshape(x.shape))


class ExtraSwiGLU(nn.Module):
    def __init__(self,width,extra):
        super().__init__()
        self.in_proj=nn.Linear(width,2*extra)
        self.out_proj=nn.Linear(extra,width,bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self,h):
        a,b=self.in_proj(h).chunk(2,dim=-1)
        return self.out_proj(F.silu(a)*b)


class ContextualDecoder(ModernDecoder):
    """All additions use the same order and preserve the original base FF GEMMs."""
    def __init__(self,p,seed,arm):
        spec=p['model']
        family,geometry=arm.split('-',1)
        config=TransformerConfig(d_model=spec['d_model'],n_heads=spec['n_heads'],n_layers=spec['n_layers'],
                                 d_ff=spec['d_ff'],vocab_size=spec['vocab'],max_seq_len=80,dropout=0.)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            super().__init__(config)
            self.position=nn.Identity()
            self.lm_head=nn.Linear(config.d_model,spec['n_labels'],bias=False)
            for block in self.blocks:
                block.attn=ProjectedAttention(block.attn,spec,geometry)
            self.extras=nn.ModuleList()
            if family=='bank':
                for i in range(spec['n_layers']):
                    memory=SparseSeparableMemory(SparseMemoryConfig(d_model=config.d_model,num_supports=spec['bank_supports'],
                             top_k=spec['bank_top_k'],expert_mode='vector',include_global=True),seed=seed+311+i)
                    memory.router.validate_generated_indices=False
                    self.memory_layers.append(memory)
            elif family=='wide':
                for _ in self.blocks:
                    self.extras.append(ExtraSwiGLU(config.d_model,spec['extra_width']))
            else:
                raise ValueError('unknown decoder family')
        self.bank=(family=='bank')

    def forward(self,tokens,*,clamp=False,all_tokens=False):
        x=self.token_embedding(tokens)
        for i,block in enumerate(self.blocks):
            x=x+block.attn(block.norm_attn(x))
            n=block.norm_ff(x)
            base=x+block.ff(n)
            if self.bank:
                auxiliary=torch.zeros_like(base) if clamp else self.memory_layers[i](base)
            else:
                auxiliary=self.extras[i](n)
            x=base+auxiliary
        return self.lm_head(self.final_norm(x if all_tokens else x[:,-1]))


def parameter_count(model):
    return sum(value.numel() for value in model.parameters())


def parameter_pin(model,shared=False):
    pin=sha256()
    for key,value in model.state_dict().items():
        if shared and key.startswith(('memory_layers.','extras.')):
            continue
        pin.update(f'{key}|{tuple(value.shape)}|{value.dtype}\n'.encode())
        pin.update(value.detach().contiguous().cpu().numpy().tobytes())
    return pin.hexdigest()


def bit_exact(a,b):
    return (a.shape == b.shape and a.dtype == b.dtype and
            torch.equal(a.reshape(-1).contiguous().view(torch.uint8), b.reshape(-1).contiguous().view(torch.uint8)))


def probe(model,tokens):
    for block in model.blocks:
        block.attn.probe=[]
    with torch.no_grad():
        model(tokens)
    result=[]
    for block in model.blocks:
        q,k,qraw,kraw=block.attn.probe[0]
        block.attn.probe=None
        q,k=q.float(),k.float()
        n=tokens.shape[1]
        lower=torch.ones((n,n),device=q.device,dtype=torch.bool).tril()
        with torch.autocast(device_type=q.device.type,enabled=False):
            scores=(torch.matmul(q,k.transpose(-1,-2))*block.attn.scale)[...,lower]
        result.append({'query_post_rotary_norm_mean':float(q.norm(dim=-1).mean()),
                       'key_post_rotary_norm_mean':float(k.norm(dim=-1).mean()),
                       'query_max_unit_norm_error':float((q.norm(dim=-1)-1.).abs().max()),
                       'key_max_unit_norm_error':float((k.norm(dim=-1)-1.).abs().max()),
                       'query_raw_norm_mean':float(qraw.mean()),'key_raw_norm_mean':float(kraw.mean()),
                       'query_floor_hits':int((qraw<block.attn.floor).sum()),'key_floor_hits':int((kraw<block.attn.floor).sum()),
                       'causal_score_std':float(scores.std()),'causal_score_abs_max':float(scores.abs().max()),
                       'fixed_sdpa_score_scale':block.attn.scale})
    return result
