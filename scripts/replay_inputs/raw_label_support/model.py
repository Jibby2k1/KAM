"""Explicit data-flow separation between table addressing and payload reading."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from inherited_qk import norm_preserving_silu
from panel import A, ANSWER, FIELD_COUNT, QUESTION

KINDS = ("dot", "silu", "product")
ARMS = tuple(f"{kind}_{target}" for kind in KINDS for target in ("answer", "aux"))


def parse(words, records=4):
    """Read typed fields from the token sequence, without a gold address."""
    # A first-field symbol uniquely starts a record in the generated prefix.
    indices = torch.nonzero(words[:, :-4] < FIELD_COUNT, as_tuple=False)
    owners, starts = indices[:, 0], indices[:, 1]
    batch = words.shape[0]
    target = torch.arange(batch, device=words.device).repeat_interleave(records)
    assert torch.equal(owners, target)
    x = words[owners, starts].reshape(batch, records)
    y = words[owners, starts + 1].reshape(batch, records) - FIELD_COUNT
    value = words[owners, starts + 2].reshape(batch, records) - A
    query = words[:, -3:-1] - words.new_tensor((0, FIELD_COUNT))
    assert ((words[:, -4] == QUESTION) & (words[:, -1] == ANSWER)).all()
    assert ((y >= 0) & (y < FIELD_COUNT)).all()
    assert ((value == 0) | (value == 1)).all()
    assert ((query >= 0) & (query < FIELD_COUNT)).all()
    return torch.stack((x, y), dim=-1), query, value


class Reader(nn.Module):
    def __init__(self, arm, width=16):
        super().__init__()
        kind, supervision = arm.split("_")
        self.width = width
        self.query = nn.Parameter(torch.randn(2, FIELD_COUNT, width) / math.sqrt(width))
        self.key = nn.Parameter(torch.randn(2, FIELD_COUNT, width) / math.sqrt(width))
        self.payload = nn.Embedding(2, width)
        self.output = nn.Linear(width, 2)
        self.aux = (supervision == "aux")
        self.register_buffer("shape", torch.tensor(kind == "silu"), persistent=False)
        self.register_buffer("product", torch.tensor(kind == "product"), persistent=False)

    def _directions(self, vectors):
        shaped = norm_preserving_silu(vectors)
        return F.normalize(torch.where(self.shape, shaped, vectors), dim=-1, eps=1e-12)

    def field_affinity(self):
        query = self._directions(self.query)
        key = self._directions(self.key)
        return query @ key.transpose(-1, -2)

    def route(self, keys, query, field_mask=(True, True)):
        axes = torch.arange(2, device=keys.device)
        qs = self._directions(self.query[axes, query])
        ks = self._directions(self.key[axes, keys])
        field = (qs[:, None] * ks).sum(-1)
        field = field * field.new_tensor(field_mask)
        additive = field.sum(-1)
        interaction = field.prod(-1)
        return 4.0 * (additive + torch.where(self.product, interaction, torch.zeros_like(interaction)))

    def read(self, scores, values):
        p = scores.softmax(-1)
        return self.output((p[:, :, None] * self.payload(values)).sum(1))

    def forced(self, row_value):
        return self.output(self.payload(row_value))

    def forward(self, keys, query, values, field_mask=(True, True)):
        scores = self.route(keys, query, field_mask)
        return self.read(scores, values), scores
