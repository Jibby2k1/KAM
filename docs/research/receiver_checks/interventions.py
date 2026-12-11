"""Last-position edits and the final RMS readout in a common basis."""
import torch

DEPTHS = (26, 28, 30)
LAYERS = tuple(range(24, 33))


def project(axis, delta):
    return axis * (axis @ delta)


def permute(vector):
    rng = torch.Generator().manual_seed(620457)
    ix = torch.randperm(vector.numel(), generator=rng).to(vector.device)
    signs = (2*torch.randint(2, vector.shape, generator=rng)-1).to(vector.device)
    return vector[ix] * signs


class Reader:
    def __init__(self, model, stack, hook, precision):
        self.model, self.stack, self.hook = model, stack, hook
        self.precision = precision
        assert len(model.model.layers) == 32
        assert getattr(model.lm_head, "bias", None) is None

    def run(self, ids, labels, mode, *, edit=None, replace=None, trace=False):
        self.stack.context(None, False)
        self.hook.mode = mode
        x = torch.tensor([ids], device=self.model.lm_head.weight.device)
        states = {}

        def tap(layer):
            def apply(_module, _inputs, out):
                h = out[0] if isinstance(out, tuple) else out
                dest = None
                if layer == 24 and edit is not None:
                    dest = h[0, -1].float() + edit
                if replace is not None and layer == replace[0]:
                    dest = replace[1]
                if dest is not None:
                    h = h.clone()
                    h[0, -1] = dest.to(h.dtype)
                    out = (h, *out[1:]) if isinstance(out, tuple) else h
                if trace or dest is not None:
                    states[layer] = h[0, -1].float().clone()
                return out
            return apply

        active = LAYERS if trace else ((24,) if replace is None else (24, replace[0]))
        handles = [self.model.model.layers[i-1].register_forward_hook(tap(i)) for i in active]
        try:
            with self.precision():
                hidden = self.model.model(input_ids=x, use_cache=False).last_hidden_state[0, -1]
                logits = self.model.lm_head(hidden).float()
            return float(logits[labels[0]] - logits[labels[1]]), states
        finally:
            for handle in handles:
                handle.remove()


def readout(native, patched, weight, eps):
    n = torch.stack([native[j] for j in LAYERS]).double()
    c = torch.stack([patched[j] for j in LAYERS]).double()
    a, b = n @ weight, c @ weight
    dn = (n.square().mean(1) + eps).sqrt()
    dc = (c.square().mean(1) + eps).sqrt()
    projection = (a-b) / weight.norm()
    num = (a-b) / dn
    scale = b * (dn.reciprocal() - dc.reciprocal())
    total = a/dn - b/dc
    torch.testing.assert_close(num+scale, total, atol=1.e-10, rtol=1.e-10)
    terms = dict(native_numerator=a, patched_numerator=b, numerator_drop=a-b,
                 signed_axis_drop=projection, native_rms=dn, patched_rms=dc, rms_ratio=dc/dn,
                 numerator_effect=num, scale_effect=scale, ideal_effect=total)
    values = torch.stack(list(terms.values()), 1).tolist()
    return {j:dict(zip(terms, row, strict=True)) for j,row in zip(LAYERS, values, strict=True)}


@torch.inference_mode()
def examine(reader, row, mode, parent):
    stop, = row["target"]
    stale, = row["alternate"]
    labels = (row["full"][stop], stale)
    origin = row["full"][:stop]
    args = (origin, labels, mode)
    native, n = reader.run(*args, trace=True)
    swapped, s = reader.run(row["swap"][:stop], labels, mode, trace=True)
    assert native == parent["native"] and swapped == parent["swap"]
    weights = reader.model.lm_head.weight
    norm = reader.model.model.norm
    eps = getattr(norm, "variance_epsilon", None)
    if eps is None:
        eps = reader.model.config.rms_norm_eps
    assert eps > 0.
    a, b = labels
    w = (weights[a].float()-weights[b].float())*norm.weight.float()
    u = w/w.norm()
    w64 = (weights[a].double()-weights[b].double())*norm.weight.double()
    delta = s[24]-n[24]
    comp = delta - project(u, delta)
    assert abs(float(u @ comp)) <= max(2.e-5, 1.e-5*float(delta.norm()))
    assert reader.run(*args, edit=torch.zeros_like(delta))[0] == native
    full = native - reader.run(*args, edit=delta)[0]
    altered, c = reader.run(*args, edit=comp, trace=True)
    original = native - altered
    expected = parent["layers"]["24"]["gains"]
    assert full == expected["full"] and original == expected["complement"]
    trajectory = readout(n, c, w64, eps)
    results = {}
    for j in DEPTHS:
        d = c[j]-n[j]
        pair = project(u, d)
        perm = permute(pair)
        torch.testing.assert_close(perm.norm(), pair.norm(), rtol=1.e-5, atol=2.e-6)
        assert abs(float(u @ (d-pair))) <= max(2.e-5, 1.e-5*float(d.norm()))

        def repeat(destination):
            value, states = reader.run(*args, edit=comp, replace=(j, destination))
            assert torch.equal(states[24], c[24])
            return value, states[j]

        replay, same = repeat(c[j])
        assert replay == altered and torch.equal(same, c[j])
        restored, clean = repeat(n[j])
        assert restored == native and torch.equal(clean, n[j])
        values = dict(delta_norm=float(d.norm()), projected_precast_norm=float(pair.norm()),
                      permuted_precast_norm=float(perm.norm()))
        for key, movement in (("projected", pair), ("without_axis", d-pair), ("permuted", perm)):
            score, actual = repeat(n[j]+movement)
            values[key] = native-score
            values[key+"_actual_norm"] = float((actual-n[j]).norm())
        values["removal"] = original-values["without_axis"]
        values["projected_minus_permuted"] = values["projected"]-values["permuted"]
        results[j] = values
    return dict(full=full, complement=original, trajectory=trajectory, interventions=results,
                final_rounding=original-trajectory[32]["ideal_effect"])
