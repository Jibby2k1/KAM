"""Measure single-query value withdrawals on the exact native projected residual."""

from dataclasses import dataclass
from hashlib import sha256

import torch

import opportunity_contract as spec
from even_intervention import same_words


@dataclass(frozen=True)
class Withdrawal:
    delta: torch.Tensor
    retained_both: bool
    shared_background: bool
    backgroundless_heads: int


@dataclass(frozen=True)
class Cell:
    retained_both: bool
    shared_background: bool
    backgroundless_heads: int
    native_norm: float
    full_norms: tuple[float, float]


def ordered_sum(parts):
    """Sum the four gathered terms in increasing native position order."""
    return ((parts[:, 0] + parts[:, 1]) + parts[:, 2]) + parts[:, 3]


def withdrawal(tape, evidence, same_article):
    route, probabilities = tape.route, tape.final_weights
    n_heads, k = spec.old.HEADS, spec.old.TOP_K
    width = route.selected.size(-1)
    spec.require(route.selected.shape == route.allowed.shape == probabilities.shape == (1, n_heads, width)
                 and route.selected.dtype == route.allowed.dtype == torch.bool
                 and probabilities.dtype == torch.float32 and bool(route.allowed.all())
                 and bool((route.selected.sum(dim=-1) == k).all())
                 and bool(torch.isfinite(probabilities).all()) and bool((probabilities >= 0).all())
                 and bool((probabilities.masked_select(~route.selected) == 0).all())
                 and bool(((probabilities.double().sum(dim=-1) - 1.).abs() <= 2.**-20).all()),
                 "native final route, format or physical probabilities changed")
    spec.require(route.values.shape == (1, width, n_heads * 16) and route.values.dtype == torch.bfloat16
                 and bool(torch.isfinite(route.values).all()), "invalid native V operand")
    for role in (evidence, same_article):
        spec.require(len(role) >= 4 and list(role) == sorted(set(role))
                     and all(type(i) is int and 0 <= i < width - 1 for i in role), "source location is outside legal prefix")
    spec.require(set(evidence).isdisjoint(same_article), "source positions overlap")

    # nonzero reports physical selected indices in ascending row, then token order.
    indices = route.selected[0].nonzero()[:, 1].view(n_heads, k)
    p = probabilities[0].gather(-1, indices).double()
    v = route.values[0].unflatten(-1, (n_heads, 16)).transpose(0, 1)
    v = v.gather(1, indices.unsqueeze(-1).expand(n_heads, k, 16)).double()
    groups = tuple(torch.isin(indices, torch.as_tensor(role, device=indices.device))
                   for role in (evidence, same_article))
    background = ~(groups[0] | groups[1])
    background_p = torch.where(background, p, 0.)
    mass = ordered_sum(background_p)
    has_background = mass > 0.
    centroid = ordered_sum(background_p.unsqueeze(-1) * v)
    centroid = centroid / torch.where(has_background, mass, 1.).unsqueeze(-1)
    has_group = tuple((group & (p > 0)).any(dim=-1) for group in groups)
    delta = []
    for group in groups:
        kept = torch.where(group & has_background.unsqueeze(-1), p, 0.).unsqueeze(-1)
        delta.append(ordered_sum(kept * (centroid.unsqueeze(-2) - v)).unsqueeze(0))
    result = torch.stack(delta)
    spec.require(bool(torch.isfinite(result).all()), "nonfinite local withdrawal")
    return Withdrawal(result, all(bool(seen.any()) for seen in has_group),
                      all(bool((seen & has_background).any()) for seen in has_group), int((~has_background).sum()))


def project_checked(tape, final):
    early_calls = 0

    def verify_earlier_o_words(_module, args):
        nonlocal early_calls
        spec.require(len(args) == 1 and same_words(args[0][:, :-1], tape._out_input[:, :-1]),
                     "candidate changed unregistered O input words")
        early_calls += 1

    handle = tape._adapter.out.register_forward_pre_hook(verify_earlier_o_words)
    try:
        projected = tape.project(final)
    finally:
        handle.remove()
    spec.require(early_calls == 1 and projected.residual.dtype == torch.bfloat16,
                 "candidate did not complete one local BF16 projection")
    return projected


def require_stock_anchor(tape):
    spec.require(tape.final_x.dtype == tape.final_residual.dtype == torch.bfloat16
                 and tape.final_up.dtype == tape.final_out_input.dtype == torch.bfloat16
                 and tape.final_value.dtype == torch.float32 and tape.final_value.shape == (1, 4, 16)
                 and bool(torch.isfinite(tape.final_x).all()), "native write ABI is not the registered BF16 execution")
    from fixed_support_read import RoutedRead

    replay = tape.value_read(tape.final_weights, tape.route.values)
    tape.require_anchor(RoutedRead(tape.final_weights, replay), project_checked(tape, replay))


def anchor_digest(tape):
    """Fingerprint registered native words in memory between the two stock passes."""
    route = tape.route
    digest = sha256(b"kam-native-local-stock-words-v1:")
    fields = (route.scores, route.allowed, route.selected, route.query, route.keys, route.values,
              tape.final_weights, tape.final_value, tape.final_out_input, tape.final_up, tape.final_x, tape.final_residual)
    for tensor in fields:
        digest.update(repr((tensor.shape, tensor.stride(), tensor.storage_offset(), tensor.dtype)).encode())
        digest.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.digest()


def candidate(tape, direction, alpha):
    spec.require(0. <= alpha <= 1., "unexpected withdrawal scale")
    if alpha == 0. or not bool(direction.ne(0.).any()):
        return tape.final_residual
    source = tape.final_value
    changed = (source.double() + alpha * direction).float()
    # Preserve original words, including negative zero, for unchanged coordinates.
    value = torch.where(direction != 0., changed, source)
    return project_checked(tape, value).residual


def norm(vector):
    return float(torch.linalg.vector_norm(vector.double()))


def full_cell(tape, basis):
    stock = tape.final_residual.double()
    native_norm = norm(stock - tape.final_x.double())
    full_norms = tuple(norm(candidate(tape, direction, 1.).double() - stock)
                       for direction in basis.delta) if basis.shared_background else (0., 0.)
    return Cell(basis.retained_both, basis.shared_background, basis.backgroundless_heads, native_norm, full_norms)


def common_target(cells):
    spec.require(len(cells) == spec.CELLS, "needs all four stock states and both mirrors")
    retained = all(cell.retained_both for cell in cells)
    background = all(cell.shared_background for cell in cells)
    full = background and all(min(cell.full_norms) > 0. for cell in cells)
    target = .5 * min(min(cell.full_norms) for cell in cells)
    native = max(cell.native_norm for cell in cells)
    floor = full and native > 0. and target >= .01 * native
    return [retained, background, full, floor], target, native


def measure_match(stock, candidates, target, native):
    spec.require(target > 0. and native > 0. and len(candidates) == 2
                 and all(item.shape == stock.shape and item.dtype == stock.dtype == torch.bfloat16
                         and bool(torch.isfinite(item).all()) for item in candidates)
                 and bool(torch.isfinite(stock).all()), "invalid represented dose geometry")
    residual = stock.double()
    displacements = tuple(item.double() - residual for item in candidates)
    norms = tuple(norm(vector) for vector in displacements)
    scaled = tuple(value / target for value in norms)
    norm_gap = abs(norms[0] - norms[1]) / target
    norm_pass = (all(not same_words(item, stock) for item in candidates)
                 and all(.95 <= ratio <= 1.05 for ratio in scaled) and norm_gap <= .05)
    residual_norm = norm(residual)
    if not norm_pass or residual_norm == 0.:
        return norm_pass, False, None
    cosines = tuple(float((residual * delta).sum()) / (residual_norm * amount)
                    for delta, amount in zip(displacements, norms, strict=True))
    angle_gap = abs(cosines[0] - cosines[1])
    if angle_gap > .10:
        return True, False, None
    return True, True, dict(zip(spec.DIAGNOSTICS, (target / native, *scaled, norm_gap, angle_gap), strict=True))


def matched_cell(tape, basis, first, target, native):
    spec.require(target > 0. and min(first.full_norms) >= 2. * target, "scaled edit escaped registered full dose")
    candidates = tuple(candidate(tape, direction, target / full)
                       for direction, full in zip(basis.delta, first.full_norms, strict=True))
    return measure_match(tape.final_residual, candidates, target, native)


def metric_summary(rows):
    result = {}
    for name in spec.DIAGNOSTICS:
        values = [row[name] for row in rows]
        result[name] = {"count": len(values), "sum": sum(values, 0.),
                        "min": min(values, default=None), "max": max(values, default=None)}
    return result
