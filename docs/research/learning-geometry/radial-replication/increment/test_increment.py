"""Synthetic CPU audit, including the actual prior and decoder on generated tokens."""
import numpy as np
import torch
from unittest.mock import patch
import increment as inc
from prior import Prior, build
from train import make


def check_mixtures():
    C = torch.tensor([[.67, .2, .13], [.60, .25, .15], [.63, .2, .17]], dtype=torch.float32)
    U = torch.tensor([[.57, .2, .23], [.55, .30, .15], [.60, .15, .25]], dtype=torch.float32)
    D = torch.tensor([[.1, .75, .15], [.2, .66, .14], [.1, .7, .2]], dtype=torch.float64)
    A = torch.tensor([[.4, .3, .3], [.2, .75, .05], [.33, .48, .19]], dtype=torch.float64)
    R = torch.tensor([[.5, .49, .01], [.4, .15, .45], [.55, .17, .28]], dtype=torch.float64)
    class Counts:
        data = {"base": U[None]}
        def lookup(self, x, fold):
            return C[x]
    def mock(m, _, w, a):
        return None, m[w[:, :-1]].log()
    def panel(n):
        w = torch.randint(3, (n, 8))
        return w, torch.zeros_like(w[:, :-1], dtype=torch.bool)
    dev = panel(35)
    panels = [panel(n) for n in [33, 4, 7]]
    rare = torch.tensor([True, False, False])
    with patch.object(inc, "forward", mock):
        out = inc.evaluate_increment([(x, None, 1) for x in (D, A, R)], Counts(), dev, panels, rare)
    words = torch.cat([p[0] for p in panels]).numpy()
    np.testing.assert_array_equal(out["nrare"], (words[:, 1:] == 0).sum(1))
    for k, c in enumerate((C, U)):
        c = c.double().numpy()
        c /= c.sum(-1, keepdims=True)
        d = D.numpy()
        w = dev[0].numpy()
        def picked(p, data):
            return p[data[:, :-1], data[:, 1:]]
        weight = out["weight"][k]
        assert 0.0 < weight < 1.0
        b = (1-weight)*c + weight*d
        assert abs((picked(d-c, w)/picked(b, w)).mean()) < 1e-12
        estimates = []
        for candidate in (A, R):
            p = (1-weight)*c + weight*(d+candidate.numpy())/2
            raw = np.array([np.linalg.lstsq(((v-u)/np.sqrt(y))[:, None], (x-u)/np.sqrt(y),
                                            rcond=None)[0][0] for u,v,x,y in zip(c,d,p,b)])
            t = raw.clip(0, 1)
            q = c + t[:, None]*(d-c)
            estimates.append((p, q, ((p-q)**2/b).sum(1)))
        all_p = (c,d,b,A.numpy(),R.numpy(),*(p for p,_,_ in estimates),*(q for _,q,_ in estimates))
        nll = -np.log(np.stack([picked(p, words) for p in all_p], axis=-1))
        np.testing.assert_allclose(out["losses"][k], nll.mean(1), rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["rare_losses"][k], (nll*(words[:,1:]==0)[...,None]).mean(1),
                                   rtol=0, atol=1e-12)
        norms = np.stack([r[w[:,:-1]] for _,_,r in estimates])
        np.testing.assert_allclose(out["thresholds"][k], np.quantile(norms,[.2,.4,.6,.8]),
                                   rtol=0, atol=1e-12)
    c = np.array([.7,.3])
    assert inc._weight(c,c)==0 and inc._weight(c,c/2)==0 and inc._weight(c/2,c)==1
    print("Synthetic interior shares verified by development slopes. Endpoint tests passed.")
    print("Both count references, all nine losses, rare-loss contributions and quintiles match NumPy.")


def check_decoder():
    w = np.random.default_rng(3).integers(2046, size=(60,151))
    counts = Prior([build(w, 2)], "cpu")
    def model(seed, arch):
        m = make(192,arch,seed,'cpu')
        m.flag = torch.nn.Parameter(torch.zeros(192))
        return m, torch.nn.Linear(192,1), 1.02
    def panel(n):
        return torch.randint(2046, (n,151)), torch.rand(n,150)>.5
    dev = panel(3)
    panels = [panel(1),panel(3),panel(1)]
    rare = torch.arange(2046) % 4 == 1
    models = [model(101,'dot'), model(102,'dot'), model(102,'radial')]
    out = inc.evaluate_increment(models, counts, dev, panels, rare)
    expected = dict(weight=(2,),thresholds=(2,4),nrare=(5,),losses=(2,5,9),
                    rare_losses=(2,5,9),bins=(2,5,2,5,3),clip=(2,5,2,4))
    assert {k:v.shape for k,v in out.items()} == expected
    for a in (0.,1.):
        with patch.object(inc, "_development_weights", return_value=np.array([a,a])):
            out = inc.evaluate_increment(models, counts, dev, panels, rare)
        if a==0:
            assert np.count_nonzero(out["thresholds"])==0
            assert (out["bins"][...,0,0]==150).all()
        else:
            np.testing.assert_array_equal(out["losses"][0,:,5:7],out["losses"][1,:,5:7])
    print("Synthetic 2,046-class decoder and prior passed, including forced zero and unit shares.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(49411)
    check_mixtures()
    check_decoder()
