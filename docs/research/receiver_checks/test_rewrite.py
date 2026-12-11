"""CPU tests on a bf16 residual chain with a known block-27 write."""
from contextlib import nullcontext
from types import SimpleNamespace
import json
import unittest

import numpy as np
import torch
from torch import nn

from interventions import Reader, examine, permute
from reduce_rewrite import decide, matrices, summarize, weights


class Block(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i

    def forward(self, h):
        h = h.clone()
        if self.i == 24:
            h[:, -1, 1] = h[:, 0, 1]
        if self.i == 27:
            h[:, -1, 0] = h[:, -1, 1]
        return (h, None) if self.i % 2 == 0 else h


class Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block(i) for i in range(1, 33)])
        self.norm = nn.RMSNorm(16,eps=1.e-5)
        self.norm.variance_epsilon = 1.e-5

    def forward(self, input_ids, use_cache):
        h = torch.zeros((*input_ids.shape, 16),dtype=self.norm.weight.dtype)
        h[:, 0, 1] = torch.where(input_ids[:,0] == 1, 1., -1.)
        h[:, :, 2] = 1.
        for layer in self.layers:
            out = layer(h)
            h = out[0] if isinstance(out,tuple) else out
        return SimpleNamespace(last_hidden_state=self.norm(h))


class Checks(unittest.TestCase):
    def test_rewrite(self):
        body = Chain().bfloat16()
        head = nn.Linear(16, 4, bias=False).bfloat16()
        with torch.no_grad():
            head.weight.zero_()
            head.weight[2,0] = 1.
        model = SimpleNamespace(model=body,lm_head=head)
        reader = Reader(model, SimpleNamespace(context=lambda *args:None),SimpleNamespace(), nullcontext)
        row = dict(target=[2],alternate=[3],full=[1,0,2],swap=[0,0,2])
        y = float(torch.tensor(1./np.sqrt(3./16+1.e-5)).bfloat16())
        parent = dict(native=y,swap=-y,layers={"24":{"gains":dict(full=2*y,complement=2*y)}})
        out = examine(reader,row,"flash",parent)
        self.assertEqual(out["trajectory"][24]["numerator_drop"], 0.)
        self.assertEqual(out["trajectory"][26]["numerator_drop"], 0.)
        self.assertEqual(out["trajectory"][27]["numerator_drop"], 2.)
        self.assertEqual(out["interventions"][26]["projected"], 0.)
        self.assertGreater(out["interventions"][28]["projected"], 1.)
        self.assertEqual(out["interventions"][28]["without_axis"], 0.)
        self.assertLess(abs(out["final_rounding"]), .1)
        self.assertFalse(any(layer._forward_hooks for layer in body.layers))
        with self.assertRaises(AssertionError):
            examine(reader,row,"flash",{**parent,"native":y+1.})
        a = json.loads(json.dumps(out))
        stats = matrices([[a]*24 for _ in range(3)])
        s = summarize(stats, weights([1]*16+[2]*4))
        self.assertTrue(decide(s))
        s["interventions"]["28"]["projected_minus_permuted"]["interval"][0] = -.1
        self.assertFalse(decide(s))

    def test_dose(self):
        x = torch.arange(8192,dtype=torch.float32)
        torch.testing.assert_close(permute(x).norm(), x.norm(), atol=1.e-5, rtol=1.e-5)
        groups = [1]*16+[2]*4
        w = weights(groups)
        np.testing.assert_allclose(w.sum(1),1.)
        np.testing.assert_array_equal(w[:, -2],w[:, -1])


if __name__ == "__main__":
    unittest.main()
