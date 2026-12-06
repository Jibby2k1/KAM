"""Shared causal shortlist and final-state adapter for stronger receiver pilots."""
import torch
from torch import nn
from torch.nn import functional as F

from joint_factor_receiver import JointFactorReceiver

NEAR = 16
FAR = 8
NEAR_SPAN = 128
HISTORY = 16
RANK = 48


class StrongerReceiver(nn.Module):
    def __init__(self, width, mode, seed, train_states, rank=RANK):
        super().__init__()
        self.readout = JointFactorReceiver(mode)
        self.query = nn.Linear(width, rank, bias=False)
        self.key = nn.Linear(width, rank, bias=False)
        self.down = nn.Linear(width, 32, bias=False)
        self.up = nn.Linear(32, width, bias=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            nn.init.orthogonal_(self.query.weight)
            with torch.no_grad():
                self.key.weight.copy_(self.query.weight)
            nn.init.normal_(self.down.weight, std=width**-.5)
            nn.init.zeros_(self.up.weight)
        for module in (self.query, self.key, self.down, self.up):
            module.requires_grad_(train_states)

    def adjust_states(self, states):
        adapted = self.up(F.silu(self.down(states.float())))
        return states + adapted.to(states.dtype)

    def cache(self, tokens, bank, states, embedded, *, lexical_dose=.08, global_dose=.10):
        """Use exclusive prefix keys and first-party lexical occurrence weights."""
        _, seq = tokens.shape
        targets = states.size(1)
        current = torch.arange(seq-targets, seq, device=tokens.device)[:, None]
        locations = torch.arange(1, seq-1, device=tokens.device)[None, :]
        age = current - locations
        near = (age > 0) & (age <= NEAR_SPAN)
        far = age > NEAR_SPAN
        assert bool((near.sum(-1) >= NEAR).all() and (far.sum(-1) >= FAR).all())
        j = locations.flatten()
        lo = (j-HISTORY).clamp_min(0)
        right = F.pad(embedded.float().cumsum(1), (0, 0, 1, 0))
        prefix = (right[:, j]-right[:, lo])/(j-lo).float()[:, None]
        keys = F.normalize(self.key(prefix).float(), dim=-1)
        queries = F.normalize(self.query(states.float()).float(), dim=-1)
        scores = torch.bmm(queries, keys.transpose(1, 2)).float()
        choices = torch.cat((scores.masked_fill(~near, -torch.inf).topk(NEAR, dim=-1).indices,
                             scores.masked_fill(~far, -torch.inf).topk(FAR, dim=-1).indices), -1)
        loc = choices+1
        row = torch.arange(len(tokens), device=tokens.device)[:, None, None]
        new = tokens[row, loc]
        vote = (10*scores.gather(-1, choices)).softmax(-1)

        old_loc, depth = bank.long().unbind(-1)
        valid = (depth > 0) & (old_loc >= 0) & (old_loc < current)
        old = tokens[row, old_loc.clamp(0, seq-1)]
        recency = (current-old_loc).clamp_min(1).float().log2()
        weight = (.70*depth-.35*recency).masked_fill(~valid, -1e9).softmax(-1)*valid
        return dict(new=new, new_w=vote, location=loc, old=old, valid=valid, old_w=weight,
                    old_alpha=lexical_dose*valid.any(-1), gate=torch.full_like(scores[..., 0], global_dose))


def native_states(model, tokens, context, targets):
    """Map each of the final targets to its preceding state at the original positions."""
    end = tokens.size(1)-1
    start = end-context
    if not 0 <= start <= end-targets:
        raise ValueError("invalid context or target span")
    pos = torch.arange(start, end, device=tokens.device)[None, :]
    decoded = model.model(input_ids=tokens[:, start:end], position_ids=pos,
                          use_cache=False).last_hidden_state
    return decoded[:, -targets:]


def score(model, head, tokens, bank, context, targets, *, lexical_dose=.08, global_dose=.10):
    states = head.adjust_states(native_states(model, tokens, context, targets))
    lp = model.lm_head(states).float().log_softmax(-1)
    embedded = model.get_input_embeddings()(tokens)
    info = head.cache(tokens, bank, states, embedded, lexical_dose=lexical_dose, global_dose=global_dose)
    p, zero_correction = head.readout(lp, info, tokens[:, -targets:])
    return p, zero_correction, lp, info
