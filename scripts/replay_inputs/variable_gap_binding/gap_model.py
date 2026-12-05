"""Matched causal front ends for raw variable-gap retrieval."""

import torch
from torch import nn
from torch.nn import functional as F

import raw_labels as raw


FRONTS = ("local", "recurrent")


class FrontEnd(nn.Module):
    def __init__(self, embedding, front):
        super().__init__()
        self.base = embedding
        width = embedding.embedding_dim
        if front == "local":
            self.encoder = None
            self.project = nn.Linear(6 * width, width, bias=False)
        else:
            self.encoder = nn.GRU(width, 28, batch_first=True)
            self.project = nn.Linear(28, width, bias=False)
        nn.init.zeros_(self.project.weight)
        self.capture = False
        self.contribution = None
        self.patch = None

    def forward(self, inputs):
        embed = self.base(inputs)
        if self.encoder is None:
            history = F.pad(embed, (0, 0, 6, 0))
            length = inputs.shape[1]
            previous = torch.cat([history[:, 6 - lag : 6 - lag + length] for lag in range(1, 7)], -1)
        else:
            # cuDNN handles native FP32 GRU on every HPG worker.
            # The shared decoder and the projection still run under common AMP.
            with torch.autocast(embed.device.type, enabled=False):
                hidden, _ = self.encoder(embed.float())
            previous = F.pad(hidden[:, :-1], (0, 0, 1, 0))
        contribution = self.project(previous)
        if self.patch is not None:
            positions, replacement = self.patch
            contribution = contribution.clone()
            contribution[torch.arange(len(inputs), device=inputs.device), positions] = replacement
        self.contribution = contribution if self.capture else None
        return embed + contribution


def build(seed, arm, front):
    model = raw.build(seed, arm)
    model.token_embedding = FrontEnd(model.token_embedding, front)
    return model


def fixtures():
    x = torch.randint(96, (3, 96), generator=torch.Generator().manual_seed(879314))
    for arm in raw.ARCH:
        old = raw.build(raw.SEEDS[0], arm).eval()
        variants = [build(raw.SEEDS[0], arm, f).eval() for f in FRONTS]
        counts = [sum(p.numel() for p in net.token_embedding.parameters())
                  - sum(p.numel() for p in old.token_embedding.parameters()) for net in variants]
        assert counts == [6144, 6104]
        with torch.no_grad():
            for net in variants:
                torch.testing.assert_close(net(x), old(x), atol=0, rtol=0)
                front = net.token_embedding
                front.project.weight.normal_(0, .1)
                front.capture = True
                front(x)
                baseline = front.contribution.clone()
                near = x.clone()
                near[:, 13:] = (near[:, 13:] + 1) % 96
                front(near)
                torch.testing.assert_close(front.contribution[:, :14], baseline[:, :14], atol=0, rtol=0)
                assert (baseline[:, 0] == 0).all()
                assert torch.linalg.norm(front.contribution[:, 14:] - baseline[:, 14:]) > 0
