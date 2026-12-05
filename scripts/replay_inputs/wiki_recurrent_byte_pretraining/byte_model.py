"""Matched local and recurrent residual inputs for causal byte prediction."""
from dataclasses import replace
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F

import raw_base

ARCH = ("dot", "kam", "live_qk")
FRONTS = ("local6", "local16", "recurrent")
SEEDS = (881431, 881449, 881461)
AGES = (0, 64, 256, 1024, 4096)
WIDTH, BATCH, VOCAB = 128, 32, 256
FRONT_SIZE = dict(zip(FRONTS, (6144, 5984, 6104), strict=True))
CONFIG = replace(raw_base.CFG, vocab_size=VOCAB, max_seq_len=WIDTH)


class FrontEnd(nn.Module):
    def __init__(self, embedding, front):
        super().__init__()
        self.base = embedding
        width = embedding.embedding_dim
        self.lags = 6 if front == "local6" else 16
        self.reduce = nn.Linear(width, 11, bias=False) if front == "local16" else nn.Identity()
        self.recurrent = nn.GRU(width, 28, batch_first=True) if front == "recurrent" else None
        size = 28 if self.recurrent else (6 * width if front == "local6" else 16 * 11)
        self.project = nn.Linear(size, width, bias=False)
        nn.init.zeros_(self.project.weight)
        self.capture = False
        self.contribution = None
        self.patch = None

    def forward(self, inputs):
        embed = self.base(inputs)
        if self.recurrent:
            with torch.autocast(embed.device.type, enabled=False):
                hidden, _ = self.recurrent(embed.float())
            previous = F.pad(hidden[:, :-1], (0, 0, 1, 0))
        else:
            history = F.pad(self.reduce(embed), (0, 0, self.lags, 0))
            previous = torch.cat([history[:, self.lags - lag:self.lags - lag + inputs.shape[1]]
                                  for lag in range(1, self.lags + 1)], dim=-1)
        contribution = self.project(previous)
        if self.patch is not None:
            pos, values = self.patch
            contribution = contribution.clone()
            contribution[:, pos] = values
        self.contribution = contribution if self.capture else None
        return embed + contribution


def build_body(seed, arm):
    raw_base.CFG = CONFIG
    return raw_base.build(seed, arm)


def build(seed, arm, front):
    net = build_body(seed, arm)
    net.token_embedding = FrontEnd(net.token_embedding, front)
    return net


def initial_sha(net):
    h = sha256()
    for name, v in net.state_dict().items():
        h.update(name.encode() + b"\0")
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def suffix_logits(net, x, positions):
    # An actual shorter causal pass with the original absolute positions.
    embedding = net.token_embedding(x)
    x = embedding + net.position.table[positions].to(embedding.dtype)
    causal_mask = torch.triu(torch.ones((x.shape[1], x.shape[1]), device=x.device, dtype=torch.bool), diagonal=1)
    for i, block in enumerate(net.blocks):
        x = block(x, causal_mask)
        if net.memory_layers:
            x = x + net.memory_layers[i](x, return_diagnostics=False)
    return net.lm_head(net.final_norm(x))


def fixture():
    tokens = torch.randint(VOCAB, (2, 29), generator=torch.Generator().manual_seed(91852))
    for arm in ARCH:
        body = build_body(SEEDS[0], arm).eval()
        for front in FRONTS:
            net = build(SEEDS[0], arm, front).eval()
            mixer = net.token_embedding
            actual = sum(x.numel() for x in mixer.parameters()) - body.token_embedding.weight.numel()
            assert actual == FRONT_SIZE[front]
            with torch.no_grad():
                torch.testing.assert_close(net(tokens), body(tokens), rtol=0, atol=0)
                mixer.project.weight.normal_(0., .2)
                native = net(tokens)
                changed = tokens.clone()
                changed[:, 16:] = (changed[:, 16:] + 1) % VOCAB
                torch.testing.assert_close(net(changed)[:, :16], native[:, :16], rtol=1e-6, atol=1e-6)
                pos = torch.arange(tokens.shape[1])[None].expand_as(tokens)
                torch.testing.assert_close(suffix_logits(net, tokens, pos), native, rtol=0, atol=0)
                mixer.capture = True
                mixer(tokens)
                first = mixer.contribution.clone()
                mixer(changed)
                assert torch.equal(mixer.contribution[:, :17], first[:, :17])
                assert (mixer.contribution[:, 17:] != first[:, 17:]).any()
