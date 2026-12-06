"""Matched order-sensitive finite leaky state for retrieval-prefix features."""
import torch
from torch import nn

PREFIX=16


class PrefixState(nn.Module):
    def __init__(self,mode,span=PREFIX,persistence=.80):
        super().__init__()
        if mode not in ("mean","recent","control"):
            raise ValueError(f"Unsupported prefix aggregation: {mode}")
        if not 0 < persistence < 1:
            raise ValueError("Persistence must lie in (0, 1).")
        self.span=span
        decay=persistence**torch.arange(span-1,-1,-1,dtype=torch.float)
        # A deterministic, nonmonotone assignment with the same mass/profile.
        # Interleave the oldest and newest remaining lag by construction.
        left=torch.arange(0,span//2)
        right=torch.arange(span-1,span//2-1,-1)
        if span%2:
            left=torch.cat((left,torch.tensor([span//2])))
        permutation=torch.stack((left[:span//2],right[:span//2]),dim=1).reshape(-1)
        if span%2:
            permutation=torch.cat((permutation,left[-1:]))
        selections = {"mean":torch.ones_like(decay),"recent":decay,"control":decay[permutation]}
        z=selections[mode]
        self.register_buffer("lag_weight",z/z.sum(),persistent=False)

    def forward(self,embeddings):
        if embeddings.size(-2)!=self.span:
            raise ValueError("Prefix length differs from the configured window.")
        return torch.einsum("...td,t->...d",embeddings.float(),self.lag_weight.float())


def fixture():
    torch.manual_seed(220)
    tokens=torch.randn(3,4,16,11,requires_grad=True)
    norms=[PrefixState(k) for k in ("mean","recent","control")]
    mean,recent,sham=norms
    a, b, c = (f(tokens) for f in norms)
    torch.testing.assert_close(a,mean(tokens.flip(-2)))
    assert (b-recent(tokens.flip(-2))).abs().max()>.1
    assert (b-c).abs().max()>.1
    torch.testing.assert_close(recent.lag_weight.sort().values,sham.lag_weight.sort().values)
    torch.testing.assert_close(recent.lag_weight.sum(),torch.tensor(1.))
    scan=torch.zeros_like(b)
    for item in tokens.unbind(-2):
        scan=.80*scan+item
    expected=scan/sum(.80**i for i in range(tokens.size(-2)))
    torch.testing.assert_close(b,expected,rtol=1e-5,atol=2e-7)
    b.mean().backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    odd=PrefixState("control",span=7)
    assert len(odd.lag_weight.unique())==7
    print("Permutation-invariant and ordered controls, persistence, and finite-horizon equivalence passed.")


if __name__=="__main__":
    fixture()
