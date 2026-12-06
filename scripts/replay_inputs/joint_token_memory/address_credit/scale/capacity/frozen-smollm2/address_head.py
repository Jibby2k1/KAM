"""Frozen-backbone geometric read with matched trainable address projections."""
import math

import torch
from torch import nn
from torch.nn import functional as F

CAP = -math.expm1(-.15)
NEAR_SLOTS = 16
FAR_SLOTS = 8
TEMPERATURE = 10.


class AddressHead(nn.Module):
    def __init__(self, width, nonlinear=False):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.query.weight)
        nn.init.eye_(self.key.weight)
        self.nonlinear = nonlinear

    def forward(self, query, keys, near, far):
        q, k = self.query(query), self.key(keys)
        s = F.normalize(q.float(), dim=-1) @ F.normalize(k.float(), dim=-1).transpose(-1, -2)
        if self.nonlinear:
            s = s + .25 * (F.normalize(q.float().square(), dim=-1) @
                           F.normalize(k.float().square(), dim=-1).transpose(-1, -2))
        s = s.float() * TEMPERATURE
        near_ids = s.masked_fill(~near, -torch.inf).topk(NEAR_SLOTS, dim=-1).indices
        far_ids = s.masked_fill(~far, -torch.inf).topk(FAR_SLOTS, dim=-1).indices
        selected = torch.cat((near_ids, far_ids), dim=-1)
        vote = s.gather(-1, selected).softmax(-1)
        return s, selected, vote


def geometry(position, query_positions):
    age = query_positions[..., None] - position
    near = (age > 0) & (age <= 128)
    far = age > 128
    return near, far


def target_read(body, lexical, gate, votes, chosen_values, truth):
    hit = chosen_values == truth[..., None]
    estimate = (1 - CAP) * body + CAP * (votes * hit).sum(-1)
    return lexical + gate * (estimate - lexical)


def address_objective(scores, causal, taught_gold, eligible):
    denominator = scores.masked_fill(~causal, -1e9).logsumexp(-1)
    numerator = scores.masked_fill(~taught_gold, -1e9).logsumexp(-1)
    loss = torch.where(eligible, denominator - numerator, 0.)
    return loss.sum() / eligible.sum().clamp_min(1)


def fixture():
    generator = torch.Generator().manual_seed(88257)
    heads = [AddressHead(10, nonlinear=mode) for mode in (False, True)]
    assert [sum(p.numel() for p in m.parameters()) for m in heads] == [200, 200]
    queries = torch.randn(2, 4, 10, generator=generator)
    keys = torch.randn(2, 300, 10, generator=generator)
    position = torch.arange(1, 301)
    current = torch.arange(265, 269)
    near, far = geometry(position, current)
    tokens = torch.randint(40, (2, 300), generator=generator)
    truth = torch.randint(40,(2,4),generator=generator)
    lexical = torch.rand(2,4,40,generator=generator).softmax(-1)
    body = torch.rand(2,4,40,generator=generator).softmax(-1)
    gate = torch.full((2,4),.25)
    for head in heads:
        logits, chosen, vote = head(queries,keys,near,far)
        for mask, ix in ((near,chosen[...,:16]),(far,chosen[...,16:])):
            assert mask.expand(2,-1,-1).gather(-1,ix).all()
        edited=keys.clone()
        edited[:,265:] = 53 * torch.randn(2,35,10,generator=generator)
        _, replay, score = head(queries,edited,near,far)
        torch.testing.assert_close(replay[:,:2],chosen[:,:2],rtol=0,atol=0)
        torch.testing.assert_close(score[:,:2],vote[:,:2],rtol=0,atol=0)
        chosen_tokens=tokens[:,None,:].expand(-1,4,-1).gather(-1,chosen)
        row=F.one_hot(chosen_tokens,40).float()
        full_geo=(1-CAP)*body+CAP*(row*vote[...,None]).sum(-2)
        full=lexical+gate[...,None]*(full_geo-lexical)
        torch.testing.assert_close(full.sum(-1),torch.ones_like(gate))
        extract=lambda table:table.gather(-1,truth[...,None]).squeeze(-1)
        p=target_read(extract(body),extract(lexical),gate,vote,chosen_tokens,truth)
        torch.testing.assert_close(p,extract(full))
        torch.testing.assert_close(target_read(extract(body),extract(lexical),gate*0,vote,chosen_tokens,truth),
                                   extract(lexical),atol=0,rtol=0)
        exists=(tokens[:,None,:]==truth[...,None]) & (near|far)
        penalty=address_objective(logits,near|far,exists,exists.any(-1))
        (-p.log().mean()+.10*penalty).backward()
        assert all(g.grad is not None and torch.isfinite(g.grad).all() and g.grad.norm()>0
                   for g in head.parameters())
    print("Both heads match parameter counts and pass causal selection, normalization, and gradient checks.")


if __name__ == "__main__":
    torch.set_num_threads(3)
    fixture()
