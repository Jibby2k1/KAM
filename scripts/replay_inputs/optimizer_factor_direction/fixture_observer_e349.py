"""Exercise the observational hook against the real E340 step on generated CPU tensors."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, main

import torch

from replay_e349 import exact_opt, observed


def prior_norm(params):
    return float(torch.stack([v.detach().double().square().sum() for v in params]).sum().sqrt())


def prior_pin(model):
    h=sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(3,4,bias=True)
        self.prior = torch.nn.Parameter(torch.tensor(.75))


def predictor(model,x,_y,_unused):
    z=model.encoder(x)
    f=torch.nn.functional.normalize(z,dim=-1)
    return f[...,0]*model.prior+f[...,2],f,torch.zeros((1,),dtype=torch.int32)


class ObserverParity(TestCase):
    @classmethod
    def setUpClass(cls):
        archive=Path(__file__).resolve().parents[1]/'factor_gradient_balance_e340'/'training-stage-v1'
        sys.path.insert(0,str(archive))
        cls.module=import_module('step_e340')
        cls.policy=import_module('balance_e340')
        cls.config=import_module('source_e340').plan()

    def test_all_three_objectives_preserve_actual_adamw_state(self):
        req=SimpleNamespace(reader=SimpleNamespace(predictor=predictor),adaptive=None,lock=self.config)
        parent=SimpleNamespace(norm=prior_norm)
        x=torch.tensor([[1.,-.5,.25],[.75,.125,-.25],[-1.,.125,.125]])
        y=torch.tensor([-.125,.333,.75])
        t=torch.tensor([[-.8,.03,.5,.4],[.65,.2,-.15,-.7],[0.,.75,-.05,.65]])
        exercised=set()
        for arm in self.policy.ARMS:
            torch.manual_seed(34917)
            plain=Fake()
            tap=Fake()
            tap.load_state_dict(plain.state_dict())
            opts=[torch.optim.AdamW(m.parameters(),lr=.003) for m in (plain,tap)]
            cnt=[self.policy.CounterAudit(),self.policy.CounterAudit()]
            for i in range(4):
                self.module.train_step(plain,predictor,opts[0],(x,y,t),None,arm,self.config,cnt[0])
                selected,actual = observed(parent,self.module,req,tap,opts[1],(x,y,t),arm,cnt[1],i)
                exact_opt(plain,opts[0],tap,opts[1],SimpleNamespace(weight_pin=prior_pin))
                self.assertEqual(selected['step'],i)
                self.assertEqual(actual['symmetric_gate_reason'],selected['decision_reason'])
                self.assertIn('actual_AdamW_step',selected['measurement']['directions'])
                if selected['applied_policy_weights'] is not None:
                    exercised.add(arm)
            self.assertEqual(cnt[0].report(),cnt[1].report())
        self.assertEqual(exercised,{'balanced','reversed'})


if __name__=='__main__':
    torch.set_num_threads(1)
    main(verbosity=2)
