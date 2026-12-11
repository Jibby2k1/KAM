"""Differentiable dense reference for a support-mass-conserving receiver."""

import torch


def conserving_read(native, copy, support, amount):
    """Mix conditional scores inside support and preserve native scores outside."""
    native_inside = (native * support).sum(-1, keepdim=True)
    copy_inside = (copy * support).sum(-1, keepdim=True)
    denominator = torch.where(copy_inside > 0, copy_inside, 1.)
    candidate = copy * native_inside / denominator
    active = support & (copy_inside > 0)
    return torch.where(active, native + amount * (candidate - native), native)


def audit():
    generator = torch.Generator().manual_seed(11239)
    p_logits = torch.randn(5, 12, generator=generator, dtype=torch.float64, requires_grad=True)
    q_logits = torch.randn(5, 12, generator=generator, dtype=torch.float64, requires_grad=True)
    amount = torch.rand(5, 1, generator=generator, dtype=torch.float64, requires_grad=True)
    support = torch.arange(12).expand(5,12) % 3 == 0
    support[1] = False
    p, q = p_logits.softmax(-1),q_logits.softmax(-1)
    mixture = conserving_read(p,q,support,amount)
    torch.testing.assert_close(mixture.sum(-1),p.sum(-1),atol=1e-14,rtol=0)
    torch.testing.assert_close((mixture*support).sum(-1),(p*support).sum(-1),atol=1e-14,rtol=0)
    assert torch.equal(mixture[~support],p[~support]) and torch.equal(mixture[1],p[1])
    assert torch.equal(conserving_read(p,q,support,torch.zeros_like(amount)),p)
    def gradients(loss):
        return torch.autograd.grad(loss,(p_logits,q_logits,amount),retain_graph=True,allow_unused=True)
    miss = gradients(-mixture[:,1].log().mean())  # token 1 is outside support in every row
    original = gradients(-p[:,1].log().mean())
    assert torch.equal(miss[0],original[0]) and not miss[1].any() and not miss[2].any()
    hit = gradients(-mixture[0,0].log())
    assert hit[1][0].abs().sum()>0 and hit[2][0].abs().sum()>0
    zero_copy = conserving_read(p,torch.where(support,0.,q),support,amount)
    assert torch.equal(zero_copy,p)
    return {"identical_complement_probability":True,"identical_complement_native_gradient":True,
            "zero_copy_gradient_on_misses":True,"hit_gradients_reach_both_components":True,
            "zero_amount_exact":True,"empty_support_exact":True,"rows":len(p),"classes":p.shape[-1]}


if __name__ == "__main__":
    import json
    print(json.dumps(audit(),sort_keys=True))
