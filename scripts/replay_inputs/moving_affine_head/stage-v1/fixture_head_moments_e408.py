"""Generated CPU checks against stock torch AdamW and complete history replay."""

from decimal import Decimal, localcontext
import json
import math

import torch

from head_moments_e408 import HeadMoments


F64 = torch.float64
BASE = {
    "lr": 0.031,
    "betas": (0.83, 0.992),
    "eps": 1e-8,
    "weight_decay": 0.17,
}


def decimal(value):
    return Decimal.from_float(float(value))


def values(tensor):
    return tensor.detach().double().tolist()


def assert_close(actual, wanted, *, atol=3e-13, rtol=3e-13):
    wanted = torch.as_tensor(wanted, dtype=actual.dtype)
    torch.testing.assert_close(actual, wanted, atol=atol, rtol=rtol)


def state_values(opt):
    return tuple(values(getattr(opt, name)) for name in ("mW", "mc", "vW", "vc", "CWc"))


def gradient(iteration, shape, *, dtype=F64):
    count, width = shape
    W = [[((iteration * 17 + row * 11 + col * 7) % 41 - 20) * 0.03125
          for col in range(width)] for row in range(count)]
    c = [((iteration * 19 + row * 3) % 29 - 14) * 0.0625 for row in range(count)]
    return torch.tensor(W, dtype=dtype), torch.tensor(c, dtype=dtype)


def actual_autograd(weight, bias, gW, gc):
    weight.grad = bias.grad = None
    ((weight * gW).sum() + (bias * gc).sum()).backward()
    assert torch.equal(weight.grad, gW) and torch.equal(bias.grad, gc)


def make_head(weight, bias, origin, dtype=F64, **options):
    W = torch.nn.Parameter(torch.tensor(weight, dtype=dtype))
    c = torch.nn.Parameter(torch.tensor(bias, dtype=dtype))
    W0 = torch.tensor(origin, dtype=dtype)
    return W, c, W0, HeadMoments(torch, W, c, W0, **{**BASE, **options})


def history_replay(past, mu, betas):
    """Replay each observation anew in the current coordinates at 80-digit precision."""
    beta1, beta2 = map(decimal, betas)
    dimension = len(past[0][0]), len(past[0][0][0])
    with localcontext() as ctx:
        ctx.prec = 80

        def moment(beta, entries):
            return sum((Decimal(1) - beta) * beta ** (len(past) - 1 - i) * x
                       if i != len(past) - 1 else (Decimal(1) - beta) * x
                       for i, x in enumerate(entries))

        rows, width = dimension
        first, second, cross, current_first, current_second = [], [], [], [], []
        cb1, cb2 = [], []
        for out in range(rows):
            gs = [decimal(b[out]) for _, b in past]
            cb1.append(moment(beta1, gs))
            cb2.append(moment(beta2, [x * x for x in gs]))
            w1, w2, wc, remap1, remap2 = [], [], [], [], []
            for inp in range(width):
                weight_events = [decimal(matrix[out][inp]) for matrix, _ in past]
                moved = [a - b * decimal(mu[inp]) for a, b in zip(weight_events, gs, strict=True)]
                w1.append(moment(beta1, weight_events))
                w2.append(moment(beta2, [x * x for x in weight_events]))
                wc.append(moment(beta2, [a * b for a, b in zip(weight_events, gs, strict=True)]))
                remap1.append(moment(beta1, moved))
                remap2.append(moment(beta2, [x * x for x in moved]))
            first.append(w1)
            second.append(w2)
            cross.append(wc)
            current_first.append(remap1)
            current_second.append(remap2)
    return {
        "mW": first, "mc": cb1, "vW": second, "vc": cb2, "CWc": cross,
        "current_mW": current_first, "current_vW": current_second,
    }


def verify_moments(opt, past, mu):
    reference = history_replay(past, values(mu), (opt.beta1, opt.beta2))
    for field in ("mW", "mc", "vW", "vc", "CWc"):
        actual = getattr(opt, field)
        expected = reference[field]
        as_floats = [[float(x) for x in row] for row in expected] if actual.ndim == 2 else list(map(float, expected))
        assert actual.dtype == F64
        assert_close(actual, as_floats, atol=2e-15, rtol=8e-13)
    mapped = opt.coordinate_moments(mu)
    for field in ("mW", "vW"):
        assert_close(getattr(mapped, field),
                     [[float(x) for x in row] for row in reference["current_" + field]],
                     atol=5e-14, rtol=8e-13)
    assert torch.equal(mapped.mc, opt.mc) and torch.equal(mapped.vc, opt.vc)
    return reference


def test_torch_equivalence(mu):
    W, c, W0, opt = make_head([[0.125, 1.3, -0.2], [-0.375, 0.7, 0.9]],
                              [0.19, -0.42], [[-0.125, 0.5, -0.2], [-0.25, 0.3, 0.8]])
    ref_w = torch.nn.Parameter(W.detach().clone())
    ref_b = torch.nn.Parameter(c.detach() + (W.detach() - W0) @ mu)
    baseline = torch.optim.AdamW([ref_w, ref_b], **BASE, foreach=False, fused=False)
    past = []
    max_weight, max_bias = 0.0, 0.0
    for index in range(1, 21):
        gW, gc = gradient(index, W.shape)
        actual_autograd(W, c, gW, gc)
        ref_w.grad, ref_b.grad = gW - gc[:, None] * mu, gc.clone()
        baseline.step()
        opt.step(mu)
        past.append((values(gW), values(gc)))
        moved = opt.coordinate_moments(mu)
        verify_moments(opt, past, mu)
        expected = ref_b.detach() - (ref_w.detach() - W0) @ mu
        max_weight = max(max_weight, float((W.detach() - ref_w.detach()).abs().max()))
        max_bias = max(max_bias, float((c.detach() - expected).abs().max()))
        assert_close(W, ref_w.detach())
        assert_close(c, expected)
        assert_close(opt.coordinate_bias(mu), ref_b.detach())
        assert_close(moved.mW, baseline.state[ref_w]["exp_avg"])
        assert_close(moved.vW, baseline.state[ref_w]["exp_avg_sq"])
        assert_close(moved.mc, baseline.state[ref_b]["exp_avg"])
        assert_close(moved.vc, baseline.state[ref_b]["exp_avg_sq"])
    return {"steps": opt.step_count, "max_weight_abs": max_weight, "max_effective_bias_abs": max_bias}


def decimal_step(W, c, W0, mu, moments, settings, index, dtype):
    """Update after a full replay, with independent scalar arithmetic and casts."""
    lr, decay, eps = (decimal(settings[k]) for k in ("lr", "weight_decay", "eps"))
    beta1, beta2 = map(decimal, settings["betas"])
    with localcontext() as ctx:
        ctx.prec = 80
        bias1, bias2 = Decimal(1) - beta1 ** index, Decimal(1) - beta2 ** index
        mu = list(map(decimal, mu))
        W0 = [list(map(decimal, row)) for row in W0]
        W = [list(map(decimal, row)) for row in W]
        c = list(map(decimal, c))

        def offset(weights, baseline):
            return sum((x - y) * u for x, y, u in zip(weights, baseline, mu, strict=True))

        def instruction(parameter, m, v):
            return (parameter * (Decimal(1) - lr * decay)
                    - lr * m / bias1 / ((v / bias2).sqrt() + eps))

        current_b = [cv + offset(row, origin) for cv, row, origin in zip(c, W, W0, strict=True)]
        new_w = [[instruction(value, m, v) for value, m, v in zip(row, em, ev, strict=True)]
                 for row, em, ev in zip(W, moments["current_mW"], moments["current_vW"], strict=True)]
        new_b = [instruction(value, m, v) for value, m, v in
                 zip(current_b, moments["mc"], moments["vc"], strict=True)]
        rounded_w = torch.tensor([[float(x) for x in row] for row in new_w], dtype=dtype)
        round_before = [list(map(decimal, row)) for row in values(rounded_w)]
        rounded_c = torch.tensor([float(cv - offset(row, origin)) for cv, row, origin in
                                  zip(new_b, round_before, W0, strict=True)], dtype=dtype)
        old_order_c = torch.tensor([float(cv - offset(row, origin)) for cv, row, origin in
                                    zip(new_b, new_w, W0, strict=True)], dtype=dtype)
    return rounded_w, rounded_c, old_order_c


def test_moving_offsets(dtype):
    W, c, W0, opt = make_head([[0.46875, -0.25, 0.09375], [-0.3125, 0.625, 0.375]],
                              [0.125, -0.0625], [[0.40625, -0.3125, 0.03125], [-0.25, 0.5, 0.25]],
                              dtype=dtype)
    offsets = ((2.0, -0.5, 0.125), (-3.0, 2.5, 0), (0, 0, 0),
               (8.0, -0.75, 0.5), (-16.0, 1.0, -2.0), (128.0, 0.25, -0.5),
               (-4.0, -2.25, 0.75), (0.1875, -0.25, 0))
    past, ordering_witnesses = [], 0
    max_weight, max_bias = 0.0, 0.0
    reference_W, reference_c = W.detach().clone(), c.detach().clone()
    for index, offset in enumerate(offsets, 1):
        mu = torch.tensor(offset, dtype=F64)
        versions = (W._version, c._version)
        before = (W.detach().clone(), c.detach().clone(), state_values(opt))
        test_x = torch.tensor([-0.125, 0.625, 0.5], dtype=F64)
        ref_out = W.detach().double() @ test_x + c.detach().double()
        declared_out = W0.double() @ test_x + (W.detach().double() - W0.double()) @ (test_x - mu) + opt.coordinate_bias(mu)
        assert_close(ref_out, declared_out, atol=2e-14, rtol=2e-14)
        opt.coordinate_moments(mu)
        assert (W._version, c._version) == versions and opt.step_count == index - 1
        assert torch.equal(W, before[0]) and torch.equal(c, before[1]) and state_values(opt) == before[2]

        gW, gc = gradient(index, W.shape, dtype=dtype)
        actual_autograd(W, c, gW, gc)
        past.append((values(gW), values(gc)))
        e = history_replay(past, offset, (opt.beta1, opt.beta2))
        wanted_W, wanted_c, wrong_order_c = decimal_step(values(reference_W), values(reference_c),
                                                          values(W0), offset, e, BASE, index, dtype)
        reference_W, reference_c = wanted_W, wanted_c
        opt.step(mu)
        verify_moments(opt, past, mu)
        if dtype == F64:
            assert_close(W, wanted_W)
            assert_close(c, wanted_c)
        else:
            assert torch.equal(W, wanted_W) and torch.equal(c, wanted_c)
        max_weight = max(max_weight, float((W.detach().double() - wanted_W.double()).abs().max()))
        max_bias = max(max_bias, float((c.detach().double() - wanted_c.double()).abs().max()))
        ordering_witnesses += int(not torch.equal(wanted_c, wrong_order_c))
    if dtype != F64:
        assert ordering_witnesses >= 2
    return {"steps": opt.step_count, "max_weight_abs": max_weight, "max_effective_bias_abs": max_bias,
            "cases_distinguishing_bias_storage_order": ordering_witnesses}


def test_numeric_gate():
    W, c, W0, opt = make_head([[0.5]], [0.125], [[0.5]])
    mu = torch.ones([1], dtype=F64)
    opt.vW.fill_(1.0)
    opt.vc.fill_(1.0)
    opt.CWc.fill_(math.nextafter(1.0, math.inf))
    observed = opt.coordinate_moments(mu)
    assert observed.audit["clamped_second_moment_entries"] == 1 and observed.vW.item() == 0.0
    assert 0 < observed.audit["maximum_clamped_second_moment"] <= observed.audit["maximum_absolute_second_moment_bound"]
    assert opt.CWc.item() > 1.0
    opt.CWc.fill_(1.25)
    actual_autograd(W, c, torch.ones_like(W), torch.ones_like(c))
    versions = (W._version, c._version)
    state = state_values(opt)
    try:
        opt.step(mu)
    except FloatingPointError as problem:
        assert "exceeded" in str(problem)
    else:
        raise AssertionError("accepted meaningful negative transported second moment")
    assert state_values(opt) == state and opt.step_count == 0 and opt.last_audit is None
    assert (W._version, c._version) == versions
    assert W.item() == 0.5 and c.item() == 0.125
    try:
        opt.step(torch.tensor([float("nan")], dtype=F64))
    except FloatingPointError as problem:
        assert "nonfinite" in str(problem)
    else:
        raise AssertionError("accepted nonfinite offset")
    assert state_values(opt) == state and opt.step_count == 0
    assert (W._version, c._version) == versions
    return observed.audit


def test_zero_learning_rate():
    W, c, _, opt = make_head([[2.0]], [0.125], [[0.125]], lr=0)
    prev = (W._version, c._version)
    actual_autograd(W, c, torch.ones_like(W), torch.zeros_like(c))
    opt.step(torch.tensor([2.0**48], dtype=F64))
    assert (W._version, c._version) == prev
    assert W.item() == 2.0 and c.item() == 0.125 and opt.step_count == 1
    return True


def main():
    torch.set_num_threads(1)
    out = {
        "device": "cpu",
        "generated_only": True,
        "torch_version": torch.__version__,
        "zero_offset_adamw": test_torch_equivalence(torch.zeros(3, dtype=F64)),
        "fixed_offset_adamw": test_torch_equivalence(torch.tensor([1.25, -0.375, 0.7], dtype=F64)),
        "moving_offset_fp64": test_moving_offsets(F64),
        "moving_offset_fp32": test_moving_offsets(torch.float32),
        "moving_offset_bfloat16": test_moving_offsets(torch.bfloat16),
        "tiny_negative_audit": test_numeric_gate(),
        "lr_zero_storage_identity": test_zero_learning_rate(),
        "passed": True,
    }
    print(json.dumps(out, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
