"""Matched factorized and global-mixture receiver corrections for joint training."""
import math

import torch
from torch import nn

CAP = -math.expm1(-.15)
EPS = 1e-30


class JointFactorReceiver(nn.Module):
    """Both modes use 16 parameters and have the original read at initialization."""

    def __init__(self, mode):
        super().__init__()
        assert mode in ("factorized","mixture")
        self.mode = mode
        self.set_correction = nn.Linear(7,1)
        self.token_correction = nn.Linear(8,1,bias=False)
        nn.init.zeros_(self.set_correction.weight)
        nn.init.zeros_(self.set_correction.bias)
        nn.init.zeros_(self.token_correction.weight)

    def forward(self, lp, cache, target):
        p_body=lp.gather(-1,target[...,None]).squeeze(-1).float().exp()
        ids=cache["new"]
        old=cache["old"]
        alpha=cache["old_alpha"].float()
        g=cache["gate"].float()
        old_vote=cache["old_w"].float()*cache["valid"]
        new_vote=cache["new_w"].float()
        hit=ids==target[...,None]
        inside=hit.any(-1)
        exact_old=(old==target[...,None])*old_vote
        lexical=(1-alpha)*p_body+alpha*exact_old.sum(-1)
        same=ids[..., :, None]==ids[..., None, :]
        pos=torch.arange(ids.shape[-1],device=ids.device)
        active=~(same & (pos[:,None]>pos[None,:])).any(-1)
        retrieved=(same*new_vote[...,None,:]).sum(-1)*active
        short=lp.gather(-1,ids).float().exp()
        lexical_on=((1-alpha[...,None])*short+alpha[...,None]*
                    (((ids[...,None]==old[...,None,:])*old_vote[...,None,:]).sum(-1)))*active
        body_on=short*active
        global_on=(1-g[...,None])*lexical_on+g[...,None]*((1-CAP)*body_on+CAP*retrieved)
        lex_mass=lexical_on.sum(-1)
        global_mass=global_on.sum(-1).clamp(0,1)
        global_cond=global_on/global_mass.clamp_min(EPS)[...,None]
        sums=retrieved.topk(2,dim=-1).values
        entropy=-(retrieved*retrieved.clamp_min(EPS).log()).sum(-1)
        n_active=active.float().mean(-1)
        cues=torch.stack((lex_mass,global_mass,sums[...,0],sums[...,0]-sums[...,1],
                          entropy/4,n_active,alpha),-1)
        price=torch.stack(((lexical_on/lex_mass.clamp_min(EPS)[...,None]).clamp_min(EPS).log()/10,
                           retrieved.clamp_min(EPS).log()/10,
                           (pos+1).expand_as(ids).float()/len(pos),
                           global_cond.clamp_min(EPS).log()/10),-1)
        interaction=price*cues[...,None,[2,4,5,6]]
        token_delta=self.token_correction(torch.cat((price,interaction),-1)).squeeze(-1).float()
        delta=self.set_correction(cues).squeeze(-1).float()
        odds=(2*torch.tanh(delta/2)).exp()
        global_target=(1-g)*lexical+g*((1-CAP)*p_body+CAP*(retrieved*hit).sum(-1))

        if self.mode=="factorized":
            logits=(global_cond.clamp_min(EPS).log()+token_delta).masked_fill(~active,-torch.inf)
            vote=logits.softmax(-1)
            denominator=1+global_mass*(odds-1)
            selected_target=global_mass*odds/denominator*(vote*hit).sum(-1)
            corrected=torch.where(inside,selected_target,global_target/denominator)
        else:
            logits=(retrieved.clamp_min(EPS).log()+token_delta).masked_fill(~active,-torch.inf)
            vote=logits.softmax(-1)
            next_gate=g*odds/(1+g*(odds-1))
            expert=(1-CAP)*p_body+CAP*(vote*hit).sum(-1)
            corrected=lexical+next_gate*(expert-lexical)
        return corrected,global_target


def fixture():
    torch.set_num_threads(2)
    generator=torch.Generator().manual_seed(82501)
    lp=torch.randn(3,4,39,generator=generator).log_softmax(-1)
    ids=torch.randint(26,(3,4,24),generator=generator)
    ids[...,8]=ids[...,0]
    old=torch.randint(39,(3,4,24),generator=generator)
    valid=torch.arange(24).expand_as(ids)<8
    cache=dict(new=ids,old=old,valid=valid,
               old_w=torch.rand(3,4,24,generator=generator).masked_fill(~valid,-torch.inf).softmax(-1),
               old_alpha=.15*torch.rand(3,4,generator=generator),
               gate=torch.rand(3,4,generator=generator),
               new_w=torch.rand(3,4,24,generator=generator).softmax(-1))
    targets=torch.stack((ids[...,0],torch.full_like(ids[...,0],38)))
    results={}
    for mode in ("factorized","mixture"):
        read=JointFactorReceiver(mode)
        assert sum(p.numel() for p in read.parameters())==16
        for y in targets:
            actual,original=read(lp,cache,y)
            torch.testing.assert_close(actual,original,rtol=0,atol=2e-7)
        with torch.no_grad():
            for p in read.parameters():
                p.add_(.17*torch.randn(p.shape,generator=generator))
        full=torch.stack([read(lp,cache,torch.full_like(ids[...,0],i))[0] for i in range(lp.shape[-1])],-1)
        assert bool((full>0).all())
        torch.testing.assert_close(full.sum(-1),torch.ones_like(full[...,0]),rtol=0,atol=1e-6)
        hit=read(lp,cache,targets[0])[0]
        miss=read(lp,cache,targets[1])[0]
        (-hit.log().mean()-miss.log().mean()).backward()
        assert all(torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in read.parameters())
        results[mode]=full.detach()
    assert not torch.allclose(*results.values())
    print("Matched 16 parameters, original initialization, normalized duplicate-aware reads, and finite gradients passed.")


if __name__=="__main__":
    fixture()
