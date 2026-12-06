"""Check exact full reader parity and the absence of padding or empty-slot reads."""
import torch

from fixture_stronger import ToyDecoder
from stronger_receiver import StrongerReceiver, native_states
from visible_stronger import full_read, visible_cache


def main():
    torch.set_num_threads(2)
    torch.manual_seed(5)
    model=ToyDecoder().requires_grad_(False)
    raw=torch.randint(43,(2,176))
    targets=16
    states=native_states(model,raw,150,targets)
    embedding=model.emb(raw)
    lp=model.lm_head(states).log_softmax(-1)
    bank=torch.zeros((2,targets,24,2),dtype=torch.long)
    current=torch.arange(raw.size(1)-targets,raw.size(1))
    bank[...,0,0],bank[...,0,1]=current-2,2
    bank[...,1,0],bank[...,1,1]=current-130,4
    for mode in ("factorized","mixture"):
        head=StrongerReceiver(24,mode,29,False,rank=12)
        with torch.no_grad():
            for p in head.readout.parameters():
                p.add_(.5*torch.randn_like(p))
        real=head.cache(raw,bank,states,embedding)
        all_visible=visible_cache(head,raw,bank,states,embedding,torch.zeros(2,dtype=torch.long),.08,.1)
        for k,v in real.items():
            torch.testing.assert_close(v,all_visible[k],atol=0,rtol=0)
        dist=full_read(head.readout,lp,all_visible)
        truth=raw[:,-targets:]
        actual, _=head.readout(lp,real,truth)
        torch.testing.assert_close(dist.gather(-1,truth[...,None]).squeeze(-1),actual,atol=2e-7,rtol=0)
        left=torch.tensor([160,168])
        partial=visible_cache(head,raw,bank,states,embedding,left,.08,.1)
        changed=torch.where(torch.arange(raw.size(1))[None,:]<left[:,None],(raw+19)%43,raw)
        audit=visible_cache(head,changed,bank,states,model.emb(changed),left,.08,.1)
        prob=full_read(head.readout,lp,partial)
        torch.testing.assert_close(prob,full_read(head.readout,lp,audit),atol=0,rtol=0)
        torch.testing.assert_close(prob.sum(-1),torch.ones_like(truth,dtype=torch.float32),atol=3e-7,rtol=0)
        assert bool((prob>0).all())
        assert bool((~partial["new_valid"] | ((partial["location"]<current[:,None])&
                                             (partial["location"]>left[:,None,None]))).all())
        assert bool((partial["new_w"][~partial["new_valid"]]==0).all())
        empty=~partial["new_valid"].any(-1)&~partial["valid"].any(-1)
        assert bool(empty.any())
        torch.testing.assert_close(prob[empty],lp.exp()[empty],atol=0,rtol=0)
    print("Trained read parity, exact padding invariance, no invalid votes, and normalized fallback passed.")


if __name__=="__main__":
    main()
