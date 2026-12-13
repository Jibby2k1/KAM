"""CPU fixtures with an independent rowwise NumPy least-squares reference."""

import numpy as np
import torch
from projection import project, audit_projection


def reference(C, D, P, B):
    # Solve the whitened segment fit by SVD for each row independently.
    v = C.shape[-1]
    out = []
    for c, d, p, b in zip(*(x.numpy().reshape(-1, v) for x in (C, D, P, B))):
        if np.array_equal(c, d):
            raw = 0.0
        else:
            x = (d - c)[:, None] / np.sqrt(b[:, None])
            raw = float(np.linalg.lstsq(x, (p - c) / np.sqrt(b), rcond=None)[0][0])
        t = min(1.0, max(0.0, raw))
        q = (1 - t) * c + t * d
        out.append((q, t, raw, np.dot((p - q) / b, p - q)))
    return [np.asarray(col).reshape(C.shape if i == 0 else C.shape[:-1])
            for i, col in enumerate(zip(*out))]


def verify(C, D, P, B):
    args = C, D, P, B
    saved = [x.clone() for x in args]
    out = project(*args)
    audit_projection(*args, out)
    for x, y in zip(args, saved):
        assert torch.equal(x, y)
    for actual, expected in zip(out, reference(*args)):
        assert actual.dtype == torch.float64 and actual.shape == expected.shape
        np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-11, atol=1e-12)
    q, t, raw, r2 = out
    # Convexity and KKT imply no other feasible distance can be smaller.
    for alt in np.linspace(0.0, 1.0, 17):
        error = ((P - ((1 - alt) * C + alt * D)).square() / B).sum(-1)
        assert (r2 <= error * (1 + 1e-11) + 1e-12).all()
    return q, t, raw, r2


def main():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(49411)
    def dist(shape):
        z = torch.randn((*shape, 2), generator=g, dtype=torch.float64)
        return (z * 1.4).softmax(-2)[..., 0]
    for shape in [(1,), (3,), (5, 13), (2, 3, 4, 11), (2, 5, 2046)]:
        C, D, X = (dist(shape) for _ in range(3))
        B = 0.65 * C + 0.35 * D
        q, t, raw, r2 = verify(C, D, 0.65 * C + 0.175 * (D + X), B)
        rev = project(D, C, 0.65 * C + 0.175 * (D + X), B)
        torch.testing.assert_close(rev[0], q, rtol=1e-11, atol=1e-12)
        torch.testing.assert_close(rev[-1], r2, rtol=1e-11, atol=1e-12)
        if shape[-1] > 1:
            torch.testing.assert_close(rev[1], 1 - t, rtol=1e-11, atol=1e-12)
        q, t, raw, r2 = verify(C, C, X, C)
        assert torch.equal(q, C) and (t == 0).all() and (raw == 0).all()
        for a in [0.0, 0.37, 1.0]:
            anchor = (1 - a) * C + a * D
            duplicate = (1 - a) * C + a * (D + D) / 2
            q, t, raw, r2 = verify(C, D, duplicate, anchor)
            torch.testing.assert_close(q, anchor, rtol=1e-11, atol=1e-12)
            assert (r2 < 1e-22).all()
        assert torch.equal(project(C, D, C, C)[0], C)
        assert torch.equal(project(C, D, D, D)[0], D)
    print("Passed CPU float64, strided rows, scalar outputs, 2,046 classes, reversal and duplicates.")
    C = torch.tensor([0.65, 0.2, 0.15], dtype=torch.float64).expand(3, 3)
    D = torch.tensor([0.2, 0.65, 0.15], dtype=torch.float64).expand_as(C)
    P = torch.tensor([[0.75, 0.1, 0.15], [0.35, 0.35, 0.30],
                      [0.1, 0.75, 0.15]], dtype=torch.float64)
    B = (C + D) / 2
    q, t, raw, r2 = verify(C, D, P, B)
    assert raw[0] < 0 and raw[2] > 1 and (r2 > 0).all()
    torch.testing.assert_close(t, t.new_tensor([0, 0.5, 1]))
    for bad in [(q, 1-t, raw, r2), (q, t, raw, r2+1), (P, t, raw, r2)]:
        try:
            audit_projection(C, D, P, B, bad)
        except AssertionError:
            continue
        raise AssertionError("Invalid output passed")
    # A feasible but nonoptimal estimate must be rejected specifically by KKT.
    for tau in [0.0, 0.2, 1.0]:
        f = torch.full_like(t, tau)
        wrong = (1 - tau) * C + tau * D
        distance = ((P - wrong).square() / B).sum(-1)
        try:
            audit_projection(C, D, P, B, (wrong, f, f, distance))
        except AssertionError as exc:
            assert "or interior" in str(exc)
            continue
        raise AssertionError("A non-optimal feasible estimate escaped the KKT check")
    print("Passed both clipping directions, interior KKT, restoration and invalid-output checks.")
    c = torch.tensor([1.0, 1e-190], dtype=torch.float64)
    d = torch.tensor([1.0, 2e-190], dtype=torch.float64)
    mid = (c+d)/2
    out = verify(c, d, mid, mid)
    assert abs(out[1].item()-0.5) < 1e-12
    tiny = torch.tensor([1e-190, 1.0], dtype=torch.float64)
    assert torch.equal(verify(c, tiny, tiny, (c+tiny)/2)[0], tiny)
    print("Passed tiny positive masses and nearly coincident endpoints.")


if __name__ == "__main__":
    main()
