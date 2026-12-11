"""Exercise the same query read used in the next comparison."""
import torch

from query_head import QueryForecast, training_loss
from state_forecast import WIDTH


def make(kind):
    model = QueryForecast(kind, state_kind="mean")
    with torch.no_grad():
        model.history.weight.zero_()
        model.history.weight[:2, 0] = 1
        model.query.weight.zero_()
        model.query.weight[[0, 2], 0] = 1
    return model


def fixture():
    history = torch.tensor([-1., -1., 1., 1.])
    context = torch.tensor([-1., 1., -1., 1.])
    prefix = torch.zeros(4, 64, WIDTH)
    prefix[..., 0] = history[:, None]
    query = torch.zeros(4, 1, WIDTH * 2)
    query[..., 0] = context[:, None]
    candidate = torch.zeros(4, 1, 2, WIDTH)
    candidate[..., 0, :3] = torch.tensor([1., -1., -1.])
    candidate[..., 1, :3] = -candidate[..., 0, :3]
    short = torch.full((4, 1, 2), .25)
    a, p = make("additive"), make("product")
    assert sum(x.numel() for x in a.parameters()) == sum(x.numel() for x in p.parameters())
    ad, pr = (m(prefix, query, candidate, short) for m in (a, p))
    assert torch.equal(ad[..., 0], ad[..., 1])
    assert torch.equal((pr[..., 0] > pr[..., 1]).flatten(), history*context > 0)
    a0, p0 = (m(prefix, query, candidate, short, use_history=False) for m in (a, p))
    assert torch.equal(a0, p0)
    target = torch.nn.functional.one_hot((history*context < 0).long(), 2)[:, None]
    teacher = target.float()
    for objective in ("teacher", "tokens"):
        assert training_loss(pr, short, teacher, target, objective) < training_loss(
            ad, short, teacher, target, objective)
    outside = torch.zeros_like(target)
    assert training_loss(pr, short, teacher, outside, "tokens") == 0
    print("Matched query read passes the four-view product, query-only and fixed-support fixtures.")


if __name__ == "__main__":
    fixture()
