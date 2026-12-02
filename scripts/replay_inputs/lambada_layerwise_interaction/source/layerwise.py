"""Observe target-only BF16 boundaries and retain only blinded word scalars."""
from math import fsum

from common import require
from crossover import MODES
from decomposition import CENTERS, GRID, branch, historical
from geometry import raw_equal


STATS = ("rms2", "linf", "content_at_slot_a_rms2", "content_at_slot_b_rms2",
         "slot_at_content_a_rms2", "slot_at_content_b_rms2", "anchor_aa_rms2", "anchor_bb_rms2")
ENERGY = ("increment_rms2", "signed_earlier_cross_term", "energy_change", "attention_output_gap_rms2")


def layer_stage(i, boundary):
    return f"layer_{i:02d}.{boundary}"


def topology(layers):
    stages = ["embedding"]
    residual = ["embedding"]
    edges = []
    for i in layers:
        ingress, attention, post_attention, native, adapted = (
            layer_stage(i, boundary) for boundary in ("ingress", "attention_output", "post_attention",
                                                       "native_exit", "post_hook_exit"))
        stages.extend((ingress, attention, post_attention, native, adapted))
        previous = residual[-1]
        residual.extend((ingress, post_attention, native, adapted))
        edges.extend(((previous, ingress, None), (ingress, post_attention, attention),
                      (post_attention, native, None), (native, adapted, None)))
    tail = ("final_norm_input", "final_norm_output")
    stages.extend(tail)
    edges.extend(((residual[-1], tail[0], None), (tail[0], tail[1], None)))
    residual.extend(tail)
    return tuple(stages), tuple(residual), tuple(edges)


class TargetTrace:
    def __init__(self, dec, layers, verify_head=False):
        self.dec = dec
        self.layers = tuple(layers)
        self.stages = topology(layers)[0]
        self.verify_head = verify_head
        self.active = None
        self.handles = []

    def collect(self, name, value):
        if self.active is None or name not in self.expected:
            return
        b = self.active
        require(name not in self.values and value.dtype == self.dec.torch.bfloat16
                and value.ndim == 3 and value.shape[:2] == b.ids.shape,
                "Unexpected hook cardinality, BF16 dtype or teacher-forced shape")
        self.values[name] = value[b.target_rows, b.target_positions].detach()

    def out_hook(self, name):
        def hook(_module, _inputs, out):
            self.collect(name, out[0] if isinstance(out, tuple) else out)
        return hook

    def in_hook(self, name):
        def hook(_module, args, kw):
            if self.active is not None and name in self.expected:
                self.collect(name, args[0] if args else kw["hidden_states"])
        return hook

    def head_input(self, _module, args):
        if self.active is not None and "final_norm_output" in self.expected:
            require(len(args) == 1 and raw_equal(self.dec.torch, args[0], self.values["final_norm_output"]),
                    "Gathered head input differs from the captured final norm output")

    def __enter__(self):
        core = self.dec.model.model
        self.handles.append(core.embed_tokens.register_forward_hook(self.out_hook("embedding")))
        for i in self.layers:
            layer = core.layers[i]
            name = lambda stage: layer_stage(i, stage)
            self.handles.extend((
                layer.register_forward_pre_hook(self.in_hook(name("ingress")), with_kwargs=True),
                layer.self_attn.register_forward_hook(self.out_hook(name("attention_output"))),
                layer.post_attention_layernorm.register_forward_pre_hook(
                    self.in_hook(name("post_attention")), with_kwargs=True),
                layer.register_forward_hook(self.out_hook(name("native_exit")), prepend=True),
                layer.register_forward_hook(self.out_hook(name("post_hook_exit"))),
            ))
        self.handles.extend((core.norm.register_forward_pre_hook(self.in_hook("final_norm_input"), with_kwargs=True),
                             core.norm.register_forward_hook(self.out_hook("final_norm_output"))))
        if self.verify_head:
            self.handles.append(self.dec.model.lm_head.register_forward_pre_hook(self.head_input))
        return self

    def __exit__(self, *_):
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()

    def run(self, batch, mode):
        self.active = batch
        self.expected = self.stages if mode in MODES[2:] else ("embedding",)
        self.values = {}
        try:
            logits = self.dec.logits(batch, mode)
            require(set(self.values) == set(self.expected), "A requested frozen boundary was not observed")
            return logits, self.values
        finally:
            self.active = self.expected = self.values = None


def square_mean(x):
    return x.square().mean(-1)


def summarize_center(torch, captured, layers, counts, lock):
    stages, _, edges = topology(layers)
    aa, ab, ba, bb = (torch.stack([captured[g][stage] for stage in stages]).float() for g in GRID)
    r = (bb + aa) - (ba + ab)
    fields = torch.stack((square_mean(r), r.abs().amax(-1), square_mean(ab-aa), square_mean(bb-ba),
                          square_mean(ba-aa), square_mean(bb-ab), square_mean(aa), square_mean(bb)))
    index = {stage: i for i, stage in enumerate(stages)}
    earlier = r[[index[a] for a, _, _ in edges]]
    newer = r[[index[b] for _, b, _ in edges]]
    update = newer - earlier
    increment = square_mean(update)
    cross = 2 * (earlier * update).mean(-1)
    old, new = square_mean(earlier), square_mean(newer)
    change = new - old
    gap_rms2 = torch.zeros_like(change)
    flags = [i for i, (_, _, attn) in enumerate(edges) if attn is not None]
    gap_rms2[flags] = square_mean(update[flags] - r[[index[edges[i][2]] for i in flags]])
    closure = (change - increment - cross).abs() / torch.stack((torch.ones_like(change), old, new,
                                                                increment, cross.abs())).amax(0)
    energy = torch.stack((increment, cross, change, gap_rms2))
    require(bool(torch.isfinite(fields).all() & torch.isfinite(energy).all()), "Nonfinite hidden summary")
    limit = float(closure.amax())
    require(limit <= lock["scaled_energy_closure_tolerance"], "Increment energy cross-term identity outside float32 tolerance")
    scalar_stats = fields.detach().cpu().tolist()
    scalar_energy = energy.detach().cpu().tolist()
    rows = []
    lo = 0
    for n in counts:
        hi = lo + n
        data = [[max(v[lo:hi]) if j == STATS.index("linf") else fsum(v[lo:hi])/n for j, v in enumerate(col)]
                for col in zip(*scalar_stats, strict=True)]
        steps = [[fsum(v[lo:hi])/n for v in col] for col in zip(*scalar_energy, strict=True)]
        rows.append({"stages": data, "edges": steps})
        lo = hi
    require(lo == r.shape[1], "Packed target positions did not partition into words")
    return rows, limit


def suite(dec, batch, trace, lock):
    """Replay the E200 call order with one center's four gathered traces at a time."""
    torch = dec.torch
    old = {}
    base_embed = None

    def one(mode):
        logits, hidden = trace.run(batch, mode)
        old[mode] = historical(*dec.reduce(logits, batch.gold), batch)
        return hidden

    with torch.inference_mode():
        base_embed = one("full")["embedding"]
        require(raw_equal(torch, base_embed, one("local")["embedding"]), "Local embedding changed at scored predecessor")
        centers = {}
        maximum = 0.
        for center in CENTERS:
            captured = {}
            for grid in GRID:
                hidden = one(branch(center, grid))
                require(raw_equal(torch, base_embed, hidden["embedding"])
                        and raw_equal(torch, hidden["embedding"], hidden[layer_stage(0, "ingress")]),
                        "Transplant changed the target embedding or layer-zero input")
                captured[grid] = hidden
            rows, closure = summarize_center(torch, captured, trace.layers, batch.counts, lock)
            centers[center] = rows
            maximum = max(maximum, closure)
            del captured, hidden, rows
    result = [{"target_tokens": t, "context_tokens": ctx, "centers": {c: centers[c][i] for c in CENTERS}}
              for i, (t, ctx) in enumerate(zip(batch.counts, batch.contexts, strict=True))]
    return old, result, maximum
