"""Construct equal-angle controls for a protected first-order write direction."""

from dataclasses import dataclass
import math

import torch


RANK_FLOOR = 1e-6
ROW_NORM_FLOOR = 1e-7
TOLERANCE = 2e-9
BANDS = ("2k-4k", "4k-8k")


@dataclass(frozen=True)
class EvidenceDirections:
    full: torch.Tensor
    protected: torch.Tensor
    sham: torch.Tensor
    summary: dict


def require(condition, message):
    if not condition:
        raise ValueError(message)



def native_weight_covector(features, covectors):
    require(features.ndim == covectors.ndim == 2 and features.shape[0] == covectors.shape[0]
            and features.shape[1] == 64 and covectors.shape[1] == 4096
            and features.dtype == covectors.dtype == torch.bfloat16
            and features.device == covectors.device, "wrong native weight-gradient interface")
    output = torch.zeros((4096, 64), dtype=torch.float64, device=features.device)
    for start in range(0, features.shape[0], 512):
        stop = start + 512
        output.addmm_(covectors[start:stop].double().T, features[start:stop].double())
    require(torch.isfinite(output).all().item(), "nonfinite FP64 weight covector")
    return output.cpu()


def complement(value, parent):
    return value - parent @ (parent.T @ value)


def orthogonal_gaussian(ambient, parent, unit, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draw = complement(torch.randn(ambient, dtype=torch.float64, generator=generator), parent)
    draw -= torch.sum(draw * unit) * unit
    length = torch.linalg.vector_norm(draw)
    require(length.item() > 0, "failed to construct the fixed angular sham")
    return draw / length


def build_directions(present, removed, parent, bands, *, seed, require_rows=(5, 5)):
    """Return three unit descent matrices and finite initial covector diagnostics."""
    require(isinstance(present, torch.Tensor) and isinstance(removed, torch.Tensor)
            and isinstance(parent, torch.Tensor) and present.shape == removed.shape and present.ndim == 3
            and present.shape[1:] == parent.shape and parent.ndim == 2 and parent.shape[0] > parent.shape[1]
            and len(bands) == len(present) and set(bands) == set(BANDS)
            and all(x.dtype == torch.float64 and x.device.type == "cpu" and torch.isfinite(x).all().item()
                    for x in (present, removed, parent))
            and type(seed) is int and 0 <= seed < 2**63
            and len(require_rows) == 2 and all(type(size) is int and size > 0 for size in require_rows),
            "valid FP64 owner-local moments, parent and bands are required")
    rank = parent.shape[1]
    require((parent.T @ parent - torch.eye(rank, dtype=torch.float64)).abs().max().item() <= 1e-9,
            "parent basis must be orthonormal")
    scales = torch.tensor([.5 / bands.count(band) for band in bands], dtype=torch.float64)
    target = complement((present * scales[:, None, None]).sum(dim=0), parent)
    target_size = torch.linalg.vector_norm(target).item()
    require(target_size > 0., "present objective has no direction outside the parent span")
    unit = target / target_size

    complementary_rows = complement(removed, parent)
    norms = torch.linalg.vector_norm(complementary_rows.flatten(1), dim=1)
    kept = norms > norms.max() * ROW_NORM_FLOOR
    by_band = [sum(bool(keep) and observed == band for keep, observed in zip(kept, bands, strict=True))
               for band in BANDS]
    require(all(count >= least for count, least in zip(by_band, require_rows, strict=True)),
            "insufficient resolved removed-view covectors")
    normalized = complementary_rows[kept].flatten(1) / norms[kept, None]
    _, singular, right = torch.linalg.svd(normalized, full_matrices=False)
    resolved = singular > singular[0] * RANK_FLOOR
    space = right[resolved]
    residual = unit.flatten() - (space @ unit.flatten()) @ space
    length = torch.linalg.vector_norm(residual).item()
    require(length > 1e-8 and length <= 1. + TOLERANCE,
            "protected direction unresolved after nuisance projection")
    protected = (residual / length).reshape_as(unit)
    cosine = torch.sum(unit * protected).item()
    require(abs(cosine - length) <= TOLERANCE and -TOLERANCE <= cosine <= 1. + TOLERANCE,
            "projection and angle do not close")
    cosine = min(1., max(0., cosine))
    random_unit = orthogonal_gaussian(unit.shape, parent, unit, seed)
    sham = cosine * unit + math.sqrt(max(0., 1. - cosine**2)) * random_unit
    require(abs(torch.sum(unit * sham).item() - cosine) <= TOLERANCE,
            "the sham must match the training-gradient cosine")

    directions = (-unit, -protected, -sham)
    require(all(abs(torch.linalg.vector_norm(ray).item() - 1.) <= TOLERANCE
                and torch.linalg.vector_norm(parent.T @ ray).item() <= TOLERANCE for ray in directions),
            "direction violated unit radius or parent-complement fidelity")
    removed_slopes = [normalized @ ray.flatten() for ray in directions]
    maxima = [values.abs().max().item() for values in removed_slopes]
    require(maxima[1] <= 1.01e-5, "protected direction does not protect the resolved removed-view covectors")

    names = ("full", "protected", "sham")
    summary = {
        "resolved_removed_rows_by_width": dict(zip(BANDS, by_band, strict=True)),
        "nuisance_rank": int(resolved.sum()),
        "relative_nuisance_rank_floor": RANK_FLOOR,
        "removed_covector_relative_norm_floor": ROW_NORM_FLOOR,
        "norm_retained_after_projection": length,
        "protected_and_sham_cosine_with_full": cosine,
        "protected_angle_from_full_degrees": math.degrees(math.acos(cosine)),
        "present_complement_frobenius": target_size,
        "removed_normalized_slope_max_absolute": dict(zip(names, maxima, strict=True)),
        "removed_normalized_slope_rms": {
            name: torch.sqrt(values.square().mean()).item() for name, values in
            zip(names, removed_slopes, strict=True)},
        "present_relative_ideal_decrease": {
            name: -torch.sum(unit * ray).item() for name, ray in zip(names, directions, strict=True)},
    }
    return EvidenceDirections(*directions, summary)
