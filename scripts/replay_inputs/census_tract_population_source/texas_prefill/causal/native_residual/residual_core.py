"""Untouched-Llama source-row interventions with exact represented row custody."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import math

import torch

from matched_source_dose import _one as calibrate_ray
from span_exchange import dose_geometry, same_outside
from up_exchange import copy_layout, exact_layout, same_words


LAYERS = (8, 16, 24)
HOSTS = ("left", "right")
SITES = ("target", "changed_nontarget")
PRIMARY_LAYER = 16
MIN_COSINE, RELATIVE_DOSE = 0.95, 0.05


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Snapshot:
    layout: tuple = field(repr=False)
    rows: torch.Tensor = field(repr=False)


@dataclass(frozen=True)
class DosePlan:
    eligible: bool
    target_frobenius: float | None
    specs: dict = field(repr=False)
    summaries: dict = field(repr=False)
    reason: str | None = None


class RowExchange:
    """Observe all registered post-block bank cuts or patch one registered cut."""

    def __init__(self, modules, row_spans, hidden):
        require(tuple(modules) == LAYERS and len({id(m) for m in modules.values()}) == len(LAYERS)
                and all(isinstance(m, torch.nn.Module) and not m.training for m in modules.values())
                and type(hidden) is int and hidden > 0, "unregistered post-block native boundaries")
        require(type(row_spans) is tuple and len(row_spans) == 4
                and all(type(lo) is int and type(hi) is int and 0 < lo < hi for lo, hi in row_spans)
                and all(a[1] == b[0] for a, b in zip(row_spans, row_spans[1:])), "exact table-row spans required")
        self.modules = modules
        self.row_spans = row_spans
        self.start, self.stop = row_spans[0][0], row_spans[-1][1]
        self.hidden = hidden
        self._running = False
        self._signature = {}

    def positions(self, slots):
        require(type(slots) is tuple and slots and tuple(sorted(set(slots))) == slots
                and all(type(i) is int and 0 <= i < 4 for i in slots), "invalid nominated physical rows")
        return tuple(i for slot in slots for i in range(*self.row_spans[slot]))

    def selected(self, snapshot, slots):
        index = torch.tensor([i-self.start for i in self.positions(slots)], dtype=torch.long, device=snapshot.rows.device)
        return snapshot.rows.index_select(1, index)

    def _output(self, value, layer, width):
        if isinstance(value, torch.Tensor):
            hidden, signature = value, ("tensor", ())
        else:
            require(type(value) is tuple and value and isinstance(value[0], torch.Tensor), "unexpected decoder output")
            hidden, signature = value[0], ("tuple", tuple(type(x) for x in value[1:]))
        require(self._signature.setdefault(layer, signature) == signature, "decoder output ABI changed at the fixed cut")
        require(hidden.shape == (1, width, self.hidden) and hidden.dtype == torch.bfloat16 and no_overlap(hidden),
                "unexpected native residual layout at the fixed cut")
        return hidden, signature

    @contextmanager
    def installed(self, width, *, depth=None, host=None, slots=None, words=None):
        require(not self._running and type(width) is int and self.stop < width
                and torch.is_inference_mode_enabled(), "unregistered or overlapping native residual observation")
        editing = depth is not None
        if editing:
            require(depth in LAYERS and isinstance(host, Snapshot) and isinstance(words, torch.Tensor),
                    "active residual edit is missing its fixed host, row bank, or depth")
            positions = self.positions(slots)
        else:
            require(host is None and slots is None and words is None, "passive capture may not accept edit tensors")
        active = (depth,) if editing else LAYERS
        banks, audits, hooks = {}, {}, []
        self._running = True
        try:
            for layer in active:
                def hook(_module, _args, value, layer=layer):
                    require(layer not in banks and layer not in audits, "repeated registered decoder hook")
                    hidden, signature = self._output(value, layer, width)
                    layout = exact_layout(hidden)
                    native = hidden[:, self.start:self.stop].clone()
                    require(bool(torch.isfinite(native).all()), "nonfinite captured native bank")
                    if not editing:
                        banks[layer] = Snapshot(layout, native)
                        return None
                    require(layout == host.layout and same_words(native, host.rows), "native host bank or tensor layout did not replay")
                    raw = self.selected(host, slots)
                    issued = words.to(device=hidden.device, non_blocking=False)
                    require(issued.dtype == torch.bfloat16 and issued.shape == raw.shape
                            and bool(torch.isfinite(issued).all()), "invalid issued native donor bank")
                    indices = torch.tensor(positions, device=hidden.device)
                    amended = copy_layout(hidden)
                    amended.index_copy_(1, indices, issued)
                    require(exact_layout(amended) == layout and same_words(amended.index_select(1, indices), issued)
                            and same_outside(hidden, amended, positions), "native bank edit changed unintended output words")
                    audits[layer] = dose_geometry(raw, issued) | {"unchanged_outside_exact": True, "issued_words_exact": True}
                    if signature[0] == "tensor":
                        return amended
                    replacement = (amended, *value[1:])
                    require(all(a is b for a, b in zip(value[1:], replacement[1:], strict=True)),
                            "decoder tuple tail changed")
                    return replacement

                hooks.append(self.modules[layer].register_forward_hook(hook))
            yield audits if editing else banks
            require(tuple(audits if editing else banks) == active, "missing or reordered registered decoder captures")
        finally:
            for handle in reversed(hooks):
                handle.remove()
            self._running = False


def no_overlap(tensor):
    if tensor.layout != torch.strided:
        return False
    covered = 1
    for stride, length in sorted((stride, length) for stride, length in zip(tensor.stride(), tensor.shape, strict=True)
                                 if length > 1):
        if stride < covered:
            return False
        covered += (length - 1) * stride
    return True


def dose_summary(plan):
    return {"status": plan.status,
            "numerator": None if plan.selected is None else plan.selected.numerator,
            "frobenius": None if plan.selected is None else plan.selected.frobenius,
            "full_frobenius": plan.full_frobenius, "cosine_to_full_ray": plan.cosine_to_full_ray,
            "relative_error": plan.relative_error, "dose_pass": plan.dose_pass, "angle_pass": plan.angle_pass,
            "same_as_host": plan.same_as_host, "fp32_endpoint_words_exact": plan.fp32_endpoint_words_exact}


@torch.no_grad()
def plan_equal_dose(rays):
    """Use each represented ray's own physical location and one within-pair radius."""
    require(type(rays) is dict and tuple(rays) == HOSTS
            and all(type(arms) is dict and tuple(arms) == SITES for arms in rays.values()),
            "the complete left/right target/control dose cell is required")
    norms, bare = {}, {}
    for host, arms in rays.items():
        norms[host], bare[host] = {}, {}
        for site, pair in arms.items():
            old, new = pair
            require(isinstance(old, torch.Tensor) and isinstance(new, torch.Tensor)
                    and old.dtype == new.dtype == torch.bfloat16 and old.ndim == 3 and old.shape == new.shape
                    and old.shape[0] == 1 and min(old.shape) > 0 and old.device == new.device
                    and bool(torch.isfinite(old).all() and torch.isfinite(new).all()), "physical BF16 ray inputs differ")
            old, new = old[0].detach().cpu(), new[0].detach().cpu()
            bare[host][site] = old, new
            norms[host][site] = float(torch.linalg.vector_norm(new.double()-old.double()))
    threshold = 0.5 * min(value for arms in norms.values() for value in arms.values())
    if not math.isfinite(threshold) or threshold <= 0.:
        return DosePlan(False, None, {}, {"literal_frobenius": norms}, "zero_or_nonfinite_literal_dose")
    specs, info = {}, {}
    for host, arms in bare.items():
        specs[host], info[host] = {}, {}
        for site, (old, new) in arms.items():
            match = calibrate_ray(old, new, threshold, min_cosine=MIN_COSINE, atol=0., rtol=RELATIVE_DOSE)
            info[host][site] = dose_summary(match)
            if match.words is not None:
                specs[host][site] = match.words.unsqueeze(0)
    all_valid = all(cell["dose_pass"] is True and cell["angle_pass"] is True and cell["same_as_host"] is False
                    and cell["fp32_endpoint_words_exact"] is True for arms in info.values() for cell in arms.values())
    if not all_valid:
        return DosePlan(False, threshold, {}, info, "unrepresentable_common_radius_or_direction")
    close_enough = all(abs(arms["target"]["frobenius"] - arms["changed_nontarget"]["frobenius"])
                       <= RELATIVE_DOSE * threshold for arms in info.values())
    if not close_enough:
        return DosePlan(False, threshold, {}, info, "within_host_radial_mismatch")
    return DosePlan(True, threshold, specs, info)


def native_report(logits, native, *, choices=(362, 426, 356)):
    words = native.checked_logits(logits)
    picked = words[list(choices)].detach().cpu()
    require(native.same_words(picked, picked.bfloat16().float()), "role score words are not native BF16 promotions")
    return {"choice_logits": picked.tolist(), "top1_token_id": int(words.argmax())}
