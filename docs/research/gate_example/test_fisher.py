"""Generated unlabeled prefixes."""
import json
from types import SimpleNamespace
import numpy as np
from scipy.special import expit, logit, xlogy
import torch
import matched_gate as fit
import gate_information as fisher
from token_law import prepare, tilted
from test_fit import make


def normalizer():
    """Test the gradient and Hessian of the logarithm of the memory normalizer."""
    # Include a missing row and a singleton. Both have zero covariance.
    x = torch.tensor([[0., 1.], [1., -1.], [-2., 1.], [3., .5],
                      [-1., 2.], [2., -2.]], dtype=torch.float64)
    row = torch.tensor([0, 0, 0, 2, 3, 3])
    p = x.new_tensor([.1, .2, .7, 1., .4, .6])
    theta = x.new_tensor([.35, -.47], requires_grad=True)
    q, z = tilted(p, x @ theta, row, 4)
    for i in range(4):
        mask = row == i
        direct = p[mask] * torch.exp(x[mask] @ theta)
        if mask.any():
            torch.testing.assert_close(z[i], direct.sum().log())
            torch.testing.assert_close(q[mask], direct / direct.sum())
        else:
            assert z[i].item() == 0.
        grad, = torch.autograd.grad(z[i], theta, create_graph=True)
        hessian = torch.stack([torch.autograd.grad(v, theta, retain_graph=True)[0]
                               for v in grad])
        mean = q[mask] @ x[mask]
        centered = x[mask] - mean
        cov = (centered.T * q[mask]) @ centered
        torch.testing.assert_close(grad, mean, atol=2e-14, rtol=0)
        torch.testing.assert_close(hessian, cov, atol=2e-14, rtol=0)
    shifted, z2 = tilted(p, x @ theta + 1000., row, 4)
    torch.testing.assert_close(shifted, q, atol=2e-13, rtol=0)
    torch.testing.assert_close(z2-z, x.new_tensor([1000., 0., 1000., 1000.]))


def synthetic_panel(n=174, vocab=43):
    torch.manual_seed(2336)
    r = torch.rand((n, vocab), dtype=torch.float64)
    S = r > .47
    S[:2] = False
    S[2:4] = True
    p = (torch.randn_like(r)*1.6).softmax(1)
    b = (p*S).sum(1)
    raw = S * (.001 + torch.rand_like(p))
    raw = raw / raw.sum(1, keepdim=True).clamp_min(1e-15)
    alpha = (.01 + .18*torch.rand(n, dtype=torch.float64)) * S.any(1)
    stock = (1-alpha[:, None])*p + alpha[:, None]*raw
    i, j = S.nonzero(as_tuple=True)
    panel = SimpleNamespace(native_dist=p, stock_dist=stock, raw=raw, alpha=alpha,
        support=S, row=i, token=j, mass=b, corrected=p[i, j],
        stock_in=(stock*S).sum(1), stock_out=(stock*~S).sum(1),
        features=torch.randn((len(i), 6), dtype=torch.float64))
    data = prepare(panel, torch.linspace(-.71, .86, 6, dtype=torch.float64))
    return panel, data


def test():
    normalizer()
    # Params are serialized exactly as when passed from the CPU fit.
    params = json.loads(json.dumps(fit.train(make(2100, 0), make(1310, 80)), allow_nan=False))
    panel, data = synthetic_panel()
    metrics, probs, errors = fisher.evaluate(panel, data, params)
    assert set(probs) == {*fit.FITTED, "projected"}
    valid = data["valid"].numpy()
    S = data["support"].numpy()
    n, v = S.shape
    p = panel.native_dist.numpy()
    h = data["conditional"].numpy()*S
    k = data["conditional"].numpy()*~S
    b = panel.mass.numpy()
    stock = panel.stock_dist.numpy()
    raw = panel.raw.numpy()
    a0 = panel.alpha.numpy()
    x, z = data["x"].numpy(), data["z"].numpy()
    idx = np.arange(n)
    y = np.random.default_rng(4).integers(0, v, n)
    tape = dict(z=z, b=b, a0=a0, s=(stock*S).sum(1), x=x, valid=valid,
                hit=S[idx, y], p=p[idx, y], h=h[idx, y], k=k[idx, y],
                copy=raw[idx, y], stock=stock[idx, y])
    prediction = fit.predict(tape, params)
    design = fit._design(tape, params["stats"])
    n_negative = 0
    for arm in fit.FITTED:
        m = metrics[arm]
        assert all(t.dtype == torch.float64 and (t[~data["valid"]] == 0).all() for t in m.values())
        law = probs[arm].numpy()
        np.testing.assert_allclose(law[idx, y], prediction[arm]["prob"], atol=2e-14, rtol=0)
        np.testing.assert_allclose((law*S).sum(1), prediction[arm]["mass"], atol=2e-14, rtol=0)
        gate = params["heads"][arm]
        t = (z if arm == "free" else logit(np.where(valid, a0, .5))) + gate["strength"] * np.clip(
            design @ gate["beta"], -8., 8.)
        g = expit(t[valid])[:, None]
        L = {"free": k, "lower": b[:, None]*h + (1-b[:, None])*k, "convex": p, "raw": p}[arm][valid]
        U = (raw if arm == "raw" else h)[valid]
        q = (1-g)*L + g*U
        # Independent checks by direct probability derivatives and mixture-component KL.
        np.testing.assert_allclose(law[valid], q, atol=2e-14, rtol=0)
        dq = g*(1-g)*(U-L)
        info = ((dq*dq)/q).sum(1)
        H = (dq/q)**2 - (1-2*g)*dq/q
        neg = (q*(H < 0)).sum(1)
        mi = ((1-g)*xlogy(L, L/q) + g*xlogy(U, U/q)).sum(1)
        for key, expected in (("complete", (g*(1-g)).ravel()), ("fisher", info),
                              ("negative", neg), ("mi", mi)):
            np.testing.assert_allclose(m[key].numpy()[valid], expected, atol=3e-13, rtol=0)
        n_negative += int((neg > 0).sum())
    assert n_negative > 0
    projection = probs["projected"].numpy()
    np.testing.assert_allclose(projection[~valid], probs["free"].numpy()[~valid], atol=2e-14)
    ratio = np.where(~S, projection / p, 0.).max(1)
    np.testing.assert_allclose(projection[valid], np.maximum(
        ratio[:, None]*p, S*probs["free"].numpy())[valid], atol=2e-14, rtol=0)
    print("ok", int(valid.sum()), "eligible prefixes,", n_negative, "negative-curvature cases,",
          "maximum residual", max(errors.values()))


if __name__ == "__main__":
    test()
