"""Generated-only prototype for a represented BF16 directional control."""

from collections import defaultdict
from dataclasses import dataclass

import torch

from fixed_route_attention import EPSILON, deterministic_axis, remove_plane, row_norm, unit


DOSE_RTOL = .01
MAX_TANGENTIAL_COSINE = .10
MAX_RADIAL_ERROR_OVER_DOSE = .05
MIN_TANGENTIAL_NORM_RATIO = .80
MAX_TANGENTIAL_NORM_RATIO = 1.20
ZERO, PARALLEL, IDEAL, BISECTED, FINER, SPARSE, COORDINATE, RELOCATED, FAILED = range(9)
METHODS = ("zero", "parallel", "ideal", "bisected", "finer", "sparse", "coordinate", "relocated", "failed")


@dataclass(frozen=True)
class Geometry:
    base: torch.Tensor
    donor: torch.Tensor
    radial: torch.Tensor
    parallel: torch.Tensor
    tangent_unit: torch.Tensor
    tangent_norm: torch.Tensor
    dose: torch.Tensor
    result_norm: torch.Tensor

    def subset(self, indices):
        return Geometry(self.base[indices], self.donor[indices], self.radial[indices], self.parallel[indices],
                        self.tangent_unit[indices], self.tangent_norm[indices], self.dose[indices],
                        self.result_norm[indices])


def component(vector, axis):
    return (vector * axis).sum(dim=-1, keepdim=True)


def represented_diagnostics(geometry, proposals):
    issued = proposals.double()
    offset = issued - geometry.base
    dose_error = (row_norm(offset) - geometry.dose).abs()
    result_error = (row_norm(issued) - geometry.result_norm).abs()
    radial_offset = component(offset, geometry.radial)
    tangent = offset - radial_offset * geometry.radial
    tangent_norm = row_norm(tangent)
    diagnostics = {
        "dose_relative_error": unit(dose_error, geometry.dose),
        "result_relative_error": unit(result_error, geometry.result_norm),
        "abs_tangential_cosine": component(unit(tangent, tangent_norm), geometry.tangent_unit).abs(),
        "radial_error_over_dose": unit(
            (radial_offset - component(geometry.parallel, geometry.radial)).abs(), geometry.dose),
        "tangential_norm_ratio": unit(tangent_norm, geometry.tangent_norm),
        "dose_matched": dose_error <= DOSE_RTOL * geometry.dose,
        "result_norm_matched": result_error <= DOSE_RTOL * geometry.result_norm,
        "distinct_from_donor": (issued != geometry.donor).any(dim=-1, keepdim=True),
    }
    return {name: value.squeeze(-1) for name, value in diagnostics.items()}


def credible_control(geometry, proposal):
    check = represented_diagnostics(geometry, proposal)
    return (torch.isfinite(proposal).all(dim=-1) & check["distinct_from_donor"]
            & check["dose_matched"] & check["result_norm_matched"]
            & (check["abs_tangential_cosine"] <= MAX_TANGENTIAL_COSINE)
            & (check["radial_error_over_dose"] <= MAX_RADIAL_ERROR_OVER_DOSE)
            & (check["tangential_norm_ratio"] >= MIN_TANGENTIAL_NORM_RATIO)
            & (check["tangential_norm_ratio"] <= MAX_TANGENTIAL_NORM_RATIO))


def rounded_ray(geometry, ray, scale):
    return (geometry.base + scale * ray).bfloat16()


def bracket_dose(geometry, ray):
    """Return the final endpoints from a bounded monotone dose search.

    Rounding fixes the represented base. As nonnegative scale increases,
    every rounded coordinate moves monotonically away from that base.
    A quantization jump can still skip the requested tolerance, so callers
    must check dose, result norm, and direction on the returned words.
    """
    low = torch.zeros_like(geometry.dose)
    high = torch.full_like(low, 2.)
    for _ in range(6):
        too_small = row_norm(rounded_ray(geometry, ray, high).double() - geometry.base) < geometry.dose
        if not bool(too_small.any()):
            break
        high = torch.where(too_small, high * 2, high)
    for _ in range(24):
        midpoint = (low + high) * .5
        too_small = row_norm(rounded_ray(geometry, ray, midpoint).double() - geometry.base) < geometry.dose
        low = torch.where(too_small, midpoint, low)
        high = torch.where(too_small, high, midpoint)
    return rounded_ray(geometry, ray, low), rounded_ray(geometry, ray, high)


def plane_axis(raw, geometry):
    axis = remove_plane(remove_plane(raw, geometry.radial, geometry.tangent_unit),
                        geometry.radial, geometry.tangent_unit)
    norm = row_norm(axis)
    valid = norm.squeeze(-1) > EPSILON
    return unit(axis, norm), valid


def signed_spacing(geometry, preferred_axis):
    x = geometry.base.bfloat16()
    infinity = torch.copysign(torch.full_like(x, torch.inf), preferred_axis.bfloat16())
    return (torch.nextafter(x, infinity).double() - geometry.base).abs()


def coordinate_proposal(geometry, fraction):
    """Search one or two BF16 coordinate edits using exact local geometric checks."""
    width = geometry.base.size(-1)
    signs = torch.tensor([1., -1.], device=geometry.base.device).view(1, 2, 1)
    if fraction == 0:
        first = torch.zeros_like(geometry.dose, dtype=torch.long)
        first_values = geometry.base[:, :1].bfloat16()
    else:
        magnitude = torch.minimum(signed_spacing(geometry, signs[0, :1]),
                                  signed_spacing(geometry, signs[0, 1:]))
        occupation = geometry.radial.square() + geometry.tangent_unit.square()
        score = occupation + (magnitude / geometry.dose).clamp(max=4.).square()
        ranked = torch.argsort(score, dim=-1, stable=True)[:, :8]
        first = ranked.repeat(1, 2)
        first_base = geometry.base.gather(-1, ranked).unsqueeze(1)
        first_values = (first_base + fraction * signs * geometry.dose.unsqueeze(1)).bfloat16().flatten(1)

    first_base = geometry.base.gather(-1, first)
    first_change = first_values.double() - first_base
    first_axial = first_change * geometry.radial.gather(-1, first)
    first_alignment = first_change * geometry.tangent_unit.gather(-1, first)
    x = geometry.base[:, None, None, :]
    target = geometry.dose[:, None, None, :]
    remaining = (geometry.dose.square() - first_change.square()).clamp_min(0.).sqrt()
    values = (x + signs.unsqueeze(1) * remaining[:, :, None, None]).bfloat16()
    second_change = values.double() - x

    displacement_sq = first_change[:, :, None, None].square() + second_change.square()
    axial = first_axial[:, :, None, None] + second_change * geometry.radial[:, None, None, :]
    alignment = (first_alignment[:, :, None, None] + second_change * geometry.tangent_unit[:, None, None, :]).abs()
    tangent = (displacement_sq - axial.square()).clamp_min(0.).sqrt()
    base_dot = (first_base * first_change)[:, :, None, None] + x * second_change
    norm = (row_norm(x).square() + 2 * base_dot + displacement_sq).clamp_min(0.).sqrt()
    desired_axial = component(geometry.parallel, geometry.radial)[:, None, None, :]
    target_norm = geometry.result_norm[:, None, None, :]
    target_tangent = geometry.tangent_norm[:, None, None, :]
    dose_error = (displacement_sq.sqrt() - target).abs()
    coordinates = torch.arange(width, device=first.device)
    separate = (coordinates != first[:, :, None, None]) | (first_change[:, :, None, None] == 0)
    eligible = (separate & torch.isfinite(values) & torch.isfinite(first_values)[:, :, None, None]
                & (dose_error <= DOSE_RTOL * target)
                & ((norm - target_norm).abs() <= DOSE_RTOL * target_norm)
                & (alignment <= MAX_TANGENTIAL_COSINE * tangent)
                & ((axial - desired_axial).abs() <= MAX_RADIAL_ERROR_OVER_DOSE * target)
                & (tangent >= MIN_TANGENTIAL_NORM_RATIO * target_tangent)
                & (tangent <= MAX_TANGENTIAL_NORM_RATIO * target_tangent))
    errors = torch.where(eligible, dose_error, torch.inf).flatten(1)
    best = errors.argmin(-1, keepdim=True)
    exists = errors.gather(-1, best).isfinite()
    first_choice = best // (2 * width)
    first_coordinate = first.gather(-1, first_choice)
    second_coordinate = best.remainder(width)
    answer = geometry.base.bfloat16()
    chosen_first = first_values.gather(-1, first_choice)
    chosen_second = values.flatten(1).gather(-1, best)
    answer.scatter_(-1, first_coordinate, torch.where(exists, chosen_first, answer.gather(-1, first_coordinate)))
    answer.scatter_(-1, second_coordinate, torch.where(exists, chosen_second, answer.gather(-1, second_coordinate)))
    return answer

def signed_relocation(geometry, row_ids, *, layer, receiver):
    """Move all true edits onto unused coordinates with identical |base|.

    Sign-aligning source and destination bases gives a signed permutation of
    both the donor result and its displacement. Norms are exact; the
    represented tangent must still pass the same independent audit.
    """
    proposals = geometry.base.bfloat16()
    for row, row_id in enumerate(row_ids.tolist()):
        before = geometry.base[row]
        after = geometry.donor[row]
        magnitudes = before.abs().tolist()
        edited = set(torch.where(after != before)[0].tolist())
        start = (131 * layer + 17 * receiver + 7 * row_id) % len(magnitudes)
        unused = defaultdict(list)
        for offset in range(len(magnitudes)):
            index = (start + offset) % len(magnitudes)
            if index not in edited:
                unused[magnitudes[index]].append(index)
        sources, destinations = [], []
        for index in sorted(edited):
            if not unused[magnitudes[index]]:
                break
            sources.append(index)
            destinations.append(unused[magnitudes[index]].pop())
        if len(sources) == len(edited):
            same_sign = torch.signbit(before[sources]) == torch.signbit(before[destinations])
            proposals[row, destinations] = torch.where(same_sign, after[sources], -after[sources]).bfloat16()
    return proposals

@torch.no_grad()
def calibrate_bf16_sham(base, donor, *, layer, receiver):
    """Propose a BF16 sham using only the two local represented endpoints.

    Base and donor have shape [mirrors, receivers, width]. The audit has one
    entry per local row. Rows with a zero or parallel displacement preserve the
    original prescribed degenerate behavior. Other uncalibrated rows return the
    exact base and are flagged as failures. They never count as matched controls.
    The rotated flag means the represented directional checks passed, and
    the method field distinguishes fixed-ray from lattice fallbacks.
    """
    if (base.ndim != 3 or base.shape != donor.shape or not base.numel()
            or base.dtype != torch.bfloat16 or donor.dtype != base.dtype or base.device != donor.device
            or not bool(torch.isfinite(base).all() and torch.isfinite(donor).all())):
        raise ValueError("calibration requires same-shape finite BF16 local endpoints")
    if type(layer) is not int or type(receiver) is not int or layer < 0 or receiver < 0:
        raise ValueError("layer and receiver salts must be nonnegative integers")

    dry = base.double()
    wet = donor.double()
    delta = wet - dry
    radial_norm = row_norm(dry)
    radial = unit(dry, radial_norm)
    parallel = component(delta, radial) * radial
    tangent = delta - parallel
    tangent_norm, dose = row_norm(tangent), row_norm(delta)
    tangent_unit = unit(tangent, tangent_norm)
    axis, has_axis = deterministic_axis(radial, tangent_unit, layer=layer, receiver=receiver)
    zero = dose.squeeze(-1) == 0
    parallel_only = ~zero & (radial_norm.squeeze(-1) > 0) & (tangent_norm.squeeze(-1) <= EPSILON * dose.squeeze(-1))

    width = base.shape[-1]
    geometry = Geometry(dry.reshape(-1, width), wet.reshape(-1, width), radial.reshape(-1, width),
                        parallel.reshape(-1, width), tangent_unit.reshape(-1, width), tangent_norm.reshape(-1, 1),
                        dose.reshape(-1, 1), row_norm(wet).reshape(-1, 1))
    axis = axis.reshape(-1, width)
    issued = base.reshape(-1, width).clone()
    method = torch.full((issued.size(0),), FAILED, dtype=torch.int64, device=base.device)
    method[zero.reshape(-1)] = ZERO
    method[parallel_only.reshape(-1)] = PARALLEL
    issued[parallel_only.reshape(-1)] = donor.reshape(-1, width)[parallel_only.reshape(-1)]

    def accept(indices, proposals, kind):
        passed = credible_control(geometry.subset(indices), proposals)
        fresh = passed & (method[indices] == FAILED)
        issued[indices[fresh]] = proposals[fresh]
        method[indices[fresh]] = kind

    def search(indices, axes, kind):
        if not indices.numel():
            return
        local = geometry.subset(indices)
        ray = local.parallel + local.tangent_norm * axes
        below, above = bracket_dose(local, ray)
        accept(indices, below, kind)
        accept(indices, above, kind)

    rows = torch.where((method == FAILED) & has_axis.reshape(-1))[0]
    local = geometry.subset(rows)
    accept(rows, (local.base + local.parallel + local.tangent_norm * axis[rows]).bfloat16(), IDEAL)
    rows = rows[method[rows] == FAILED]
    search(rows, axis[rows], BISECTED)

    rows = rows[method[rows] == FAILED]
    if rows.numel():
        local = geometry.subset(rows)
        preferred = axis[rows]
        spacing = signed_spacing(local, preferred)
        weight = (local.tangent_norm / width**.5 / spacing).clamp(max=1.)
        finer, valid = plane_axis(preferred * weight, local)
        search(rows[valid], finer[valid], FINER)

    rows = rows[method[rows] == FAILED]
    if rows.numel():
        local = geometry.subset(rows)
        spacing = signed_spacing(local, axis[rows])
        occupancy = local.radial.square() + local.tangent_unit.square()
        # Prefer axes that spend little of their direction in the two excluded
        # components and can resolve the requested dose on a fine lattice.
        score = occupancy + (spacing / local.tangent_norm).clamp(max=4.).square()
        rank = torch.argsort(score, dim=-1, stable=True)
        for count in (1, 2, 4, 8, 16):
            if count > width:
                break
            active = method[rows] == FAILED
            if not bool(active.any()):
                break
            candidates = rows[active]
            selected = rank[active, :count]
            signs = torch.where(axis[candidates].gather(-1, selected) >= 0, 1., -1.).double()
            seeds = torch.zeros_like(axis[candidates]).scatter_(-1, selected, signs)
            sparse, valid = plane_axis(seeds, geometry.subset(candidates))
            search(candidates[valid], sparse[valid], SPARSE)

    # Try independently salted members of the same orthogonal plane where the
    # first rounded ray had an unattainable dose or failed directional fidelity.
    for salt in (137, 269, 521):
        current = rows[method[rows] == FAILED]
        if not current.numel():
            break
        alternate, _ = deterministic_axis(radial, tangent_unit, layer=layer + salt, receiver=receiver)
        local = geometry.subset(current)
        preferred = alternate.reshape(-1, width)[current]
        weight = (local.tangent_norm / width**.5 / signed_spacing(local, preferred)).clamp(max=1.)
        finer, valid = plane_axis(preferred * weight, local)
        search(current[valid], finer[valid], FINER)

    for fraction in (0., .25, .375, .5, .625, .5**.5, .8125, .875, .9375):
        current = rows[method[rows] == FAILED]
        if not current.numel():
            break
        accept(current, coordinate_proposal(geometry.subset(current), fraction), COORDINATE)

    current = rows[method[rows] == FAILED]
    if current.numel():
        local = geometry.subset(current)
        accept(current, signed_relocation(local, current, layer=layer, receiver=receiver), RELOCATED)

    report = represented_diagnostics(geometry, issued)
    true_support = geometry.donor != geometry.base
    sham_support = issued.double() != geometry.base
    report["donor_changed_coordinates"] = true_support.sum(dim=-1)
    report["sham_changed_coordinates"] = sham_support.sum(dim=-1)
    report["shared_changed_coordinates"] = (true_support & sham_support).sum(dim=-1)
    report["method"] = method
    report["nonzero"] = method != ZERO
    report["parallel"] = method == PARALLEL
    report["rotated"] = (method >= IDEAL) & (method <= RELOCATED)
    report["failed"] = method == FAILED
    report["both_norms_matched"] = report["nonzero"] & report["dose_matched"] & report["result_norm_matched"]
    return issued.reshape_as(base), {name: values.reshape(base.shape[:-1]) for name, values in report.items()}
