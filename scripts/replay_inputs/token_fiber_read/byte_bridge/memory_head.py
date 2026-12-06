"""Small differentiable copy head for causal byte next-token pretraining."""
import torch
from torch import nn
from torch.nn import functional as F

from byte_bank import candidates

MODES=("local","fixed","record","group")
MIX_WEIGHT=.03324692364810315


class ByteMemory(nn.Module):
    def __init__(self, mode):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        self.correction=nn.Parameter(torch.zeros(6)) if mode in ("record","group") else None

    def forward(self, logits, inputs, targets, bank=None):
        assert logits.shape==(*inputs.shape,256) and targets.shape==inputs.shape
        local=F.log_softmax(logits.float(),dim=-1)
        gold=local.gather(2,targets.unsqueeze(2)).squeeze(2)
        if self.mode=="local":
            return -gold
        value,age,depth=candidates(inputs) if bank is None else bank
        valid=depth>0
        active=valid.any(2)
        log_age=torch.log1p(age.float()/8.)
        anchor=.75*depth-.40*log_age
        anchor=torch.where(valid,anchor,-10000.)
        if self.correction is not None:
            match_depth=depth.float()/4.
            recency=1.-log_age/5.54907608489522
            local_rank=(local.gather(2,value)-local.max(2,keepdim=True).values).div(16.).clamp(-2.,0.)
            # Cumulative counts are evaluated at the current byte, never at the target.
            prefix=F.one_hot(inputs,256).cumsum(1).gather(2,value)
            prefix_frequency=torch.log1p(prefix.float())/4.859812404361672
            features=torch.stack((match_depth,recency,local_rank,prefix_frequency,
                                  match_depth*recency,match_depth*local_rank),dim=-1)
            adjustment=features@self.correction.float()
            if self.mode=="group":
                matched=(value[:,:,:,None]==value[:,:,None,:])&valid[:,:,:,None]&valid[:,:,None,:]
                anchor_weight=torch.softmax(anchor,dim=2)*valid
                share=matched*anchor_weight[:,:,None,:]
                total=share.sum(3)
                adjustment=(share*adjustment[:,:,None,:]).sum(3)/torch.where(total>0,total,1.)
            anchor=torch.where(valid,anchor+adjustment,-10000.)
        current=torch.softmax(anchor,dim=2)*valid
        mass=(current*(value==targets.unsqueeze(2))).sum(2)
        mixture=MIX_WEIGHT*active
        return -(gold.exp()*(1.-mixture)+mixture*mass).log()


def smoke():
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(349614)
    inputs=torch.randint(16,(5,41),generator=g)
    targets=torch.cat([inputs[:,1:],torch.randint(16,(5,1),generator=g)],1)
    logits=torch.randn(5,41,256,generator=g).requires_grad_()
    models={k:ByteMemory(k) for k in MODES}
    losses={k:model(logits,inputs,targets) for k,model in models.items()}
    assert all(torch.isfinite(t).all() for t in losses.values())
    torch.testing.assert_close(losses["local"],-logits.log_softmax(2).gather(2,targets[:,:,None]).squeeze(2))
    a,b=models["record"],models["group"]
    torch.testing.assert_close(losses["fixed"],losses["record"],rtol=0,atol=0)
    torch.testing.assert_close(losses["fixed"],losses["group"],rtol=0,atol=0)
    r=torch.autograd.grad(losses["record"].mean(),a.correction,retain_graph=True)[0]
    q=torch.autograd.grad(losses["group"].mean(),b.correction,retain_graph=True)[0]
    torch.testing.assert_close(r,q,rtol=1e-5,atol=3e-8)
    for k,model in models.items():
        optimizer=torch.optim.Adam([logits,*model.parameters()],lr=.001)
        optimizer.zero_grad()
        before=model(logits,inputs,targets).mean()
        before.backward()
        optimizer.step()
        after=model(logits,inputs,targets).mean()
        assert after<before,k
    print("Four training arms pass causal forward, anchor and first-gradient parity, and one Adam step.")


if __name__=="__main__":
    smoke()
