"""Probability reallocation confined to retrieved vocabulary entries."""
import torch


def support_preserving_target(base_target, candidate_base, candidate_tokens, votes, target, gate):
    """Return target probability and the base mass on unique retrieved tokens.

    Each candidate can be an occurrence of the same vocabulary item. Its base
    probability is counted once, while its retrieval vote adds to that item's mass.
    All base probabilities describe the same original receiver distribution.
    """
    positions = torch.arange(candidate_tokens.shape[-1], device=candidate_tokens.device)
    equal = candidate_tokens[..., :, None] == candidate_tokens[..., None, :]
    earlier = positions[:, None] > positions[None, :]
    first = ~(equal & earlier).any(dim=-1)
    support_mass = (candidate_base * first).sum(dim=-1)
    correct = candidate_tokens == target[..., None]
    vote_mass = (votes * correct).sum(dim=-1)
    shifted = base_target + gate * (support_mass * vote_mass - base_target)
    result = torch.where(correct.any(dim=-1), shifted, base_target)
    return result, support_mass


def fixture():
    g = torch.Generator().manual_seed(917431)
    base = torch.rand(3, 8, 97, generator=g, dtype=torch.float64).softmax(-1)
    tokens = torch.randint(37, (3, 8, 24), generator=g)
    tokens[..., 7] = tokens[..., 1]
    votes = torch.rand(3, 8, 24, generator=g, dtype=torch.float64).softmax(-1)
    target = torch.randint(95, (3, 8), generator=g)
    target[0] = tokens[0, :, 7]
    target[1] = 96
    gate = torch.rand(3, 8, generator=g, dtype=torch.float64)
    lookup = base.gather(-1, tokens)
    truth = base.gather(-1, target[..., None]).squeeze(-1)
    trial, checked_mass = support_preserving_target(truth, lookup, tokens, votes, target, gate)

    dense_support = torch.zeros_like(base,dtype=torch.bool).scatter_(-1,tokens,True)
    dense_votes = torch.zeros_like(base).scatter_add_(-1,tokens,votes)
    mass = (dense_support * base).sum(-1)
    dense = torch.where(dense_support, base + gate[..., None] * (mass[..., None] * dense_votes - base), base)
    torch.testing.assert_close(dense.sum(-1), torch.ones_like(gate), atol=1e-14, rtol=0)
    torch.testing.assert_close(dense[~dense_support], base[~dense_support], atol=0, rtol=0)
    torch.testing.assert_close(checked_mass,mass,atol=1e-14,rtol=0)
    torch.testing.assert_close(trial,dense.gather(-1,target[...,None]).squeeze(-1),atol=1e-14,rtol=0)
    torch.testing.assert_close(trial[1],truth[1],atol=0,rtol=0)
    assert torch.all(dense >= 0)
    score = votes.detach().log().requires_grad_()
    pred,_ = support_preserving_target(truth, lookup, tokens, score.softmax(-1), target, gate)
    (-pred.log().mean()).backward()
    assert torch.isfinite(score.grad).all() and score.grad[0].abs().sum() > 0
    assert score.grad[1].abs().sum() == 0
    print("Dense and sparse probabilities agree with duplicate candidates, exact outside-support identity, and finite gradients.")


if __name__ == "__main__":
    fixture()
