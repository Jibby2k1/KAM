"""Joint feature learning with a causal prefix ridge readout."""

from dataclasses import replace
from hashlib import sha256

import torch
from torch import nn

from kam.memory.sparse_kam import SparseMemoryConfig, SparseSeparableMemory
from kam.transformer.config import TransformerConfig
from kam.transformer.decoder import ModernDecoder


CUES = 4
FEATURES = 4
LEVELS = 9
STEPS_PER_EPISODE = 24
RIDGE = 0.25
COEFFICIENT_PRIOR = (0.70, -0.40, 0.30, -0.25)
ROLE_PARAMETERS = {
    "fit": (0.5,0.25), "validation": (0.5,0.25), "test": (0.5,0.25),
    "shifted": (0.8,0.4), "generated_fixture": (0.5,0.25),
}


def episode_generator(seed, role):
    prefix=f"kam-e290/prefix-ridge/{role}/{seed}"
    pin=int.from_bytes(sha256(prefix.encode()).digest()[:8],"big") & ((1<<63)-1)
    return torch.Generator(device="cpu").manual_seed(pin)


def angles_and_targets(seed, role, episodes, episode_length=STEPS_PER_EPISODE):
    coefficient_sd, observation_sd = ROLE_PARAMETERS[role]
    generator = episode_generator(seed,role)
    sign_ids = torch.randint(2,(episodes,episode_length,CUES),generator=generator)
    values = torch.randint(LEVELS,(episodes,episode_length,FEATURES),generator=generator)
    read = torch.full((episodes,episode_length,1),2+LEVELS,dtype=torch.long)
    tokens = torch.cat((sign_ids, values+2, read),dim=-1)
    signs = 2*sign_ids-1
    scalars = (values - ((LEVELS-1)/2)) / ((LEVELS-1)/2)
    factors = torch.stack((signs[...,0]*signs[...,1], signs[...,2]*signs[...,3]),dim=-1)
    signed = scalars * factors.repeat_interleave(2,dim=-1)
    true_features = normalize(signed)
    prior = torch.tensor(COEFFICIENT_PRIOR,dtype=torch.float32)
    coefficients = prior + coefficient_sd*torch.randn(episodes,FEATURES,generator=generator)
    noise = observation_sd*torch.randn(episodes,episode_length,generator=generator)
    targets = (true_features * coefficients[:,None,:]).sum(-1)+noise
    return tokens, targets, true_features, normalize(scalars)


def normalize(features):
    return features / features.norm(dim=-1,keepdim=True).clamp_min(1e-6)


def batch_solve(features, y, prior, ridge=RIDGE):
    """Use strictly earlier observations in the Gram and right-hand side."""
    outer = features.unsqueeze(-1)*features.unsqueeze(-2)
    response = features*y.unsqueeze(-1)
    gram = torch.cat((torch.zeros_like(outer[:,:1]), outer[:,:-1].cumsum(dim=1)),dim=1)
    rhs = torch.cat((torch.zeros_like(response[:,:1]), response[:,:-1].cumsum(dim=1)),dim=1)
    background = torch.eye(features.shape[-1],device=features.device,dtype=features.dtype)
    matrix = ridge*background+gram
    value = ridge*prior+rhs
    factor, info = torch.linalg.cholesky_ex(matrix)
    answer = torch.cholesky_solve(value.unsqueeze(-1),factor).squeeze(-1)
    return (features*answer).sum(dim=-1), info


def copy_common_path(reference, wide):
    common = reference.state_dict()
    current = wide.state_dict()
    wide.load_state_dict({name:w for name,w in common.items()
                          if name in current and w.shape == current[name].shape},strict=False)
    normal = reference.blocks[0].ff
    widened = wide.blocks[0].ff
    normal_size = normal.out_proj.weight.shape[1]
    wide_size = widened.out_proj.weight.shape[1]
    with torch.no_grad():
        widened.in_proj.weight[:normal_size].copy_(normal.in_proj.weight[:normal_size])
        widened.in_proj.weight[wide_size:wide_size+normal_size].copy_(normal.in_proj.weight[normal_size:])
        widened.in_proj.bias[:normal_size].copy_(normal.in_proj.bias[:normal_size])
        widened.in_proj.bias[wide_size:wide_size+normal_size].copy_(normal.in_proj.bias[normal_size:])
        widened.out_proj.weight.zero_()
        widened.out_proj.weight[:,:normal_size].copy_(normal.out_proj.weight)


class AdaptiveReader(nn.Module):
    def __init__(self, encoder, adaptive):
        super().__init__()
        self.encoder = encoder
        self.prior = nn.Parameter(torch.zeros(FEATURES))
        self.adaptive = adaptive

    def forward(self, tokens, y):
        both = tokens.flatten(0,1)
        logits = self.encoder(both)[:,-1]
        feature = normalize(logits.reshape(*tokens.shape[:-1],FEATURES))
        # An observation with four scalar zeros has no true feature direction.
        nonzero = (tokens[...,CUES:CUES+FEATURES] != (2+(LEVELS-1)//2)).any(dim=-1,keepdim=True)
        feature = feature*nonzero
        if self.adaptive:
            return batch_solve(feature,y,self.prior)
        info = torch.zeros_like(y,dtype=torch.int32)
        return (feature*self.prior).sum(dim=-1), info


def construct(seed, bank, adaptive, device="cpu"):
    cfg = TransformerConfig(d_model=32, n_heads=4, n_layers=1, d_ff=64, vocab_size=2+LEVELS+1,
                            max_seq_len=CUES+FEATURES+1, positional_encoding="learned")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        anchor = ModernDecoder(cfg)
        anchor.lm_head = nn.Linear(cfg.d_model,FEATURES,bias=False)
        if bank:
            mem = SparseSeparableMemory(SparseMemoryConfig(d_model=32,num_supports=16,top_k=4),seed=seed+7)
            mem.router.validate_generated_indices=False
            anchor.memory_layers.append(mem)
            encoder = anchor
        else:
            encoder = ModernDecoder(replace(cfg,d_ff=75))
            encoder.lm_head = nn.Linear(cfg.d_model,FEATURES,bias=False)
            copy_common_path(anchor,encoder)
    return AdaptiveReader(encoder,adaptive).to(device)
