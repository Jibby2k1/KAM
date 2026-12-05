"""Prepare source-blind signed BF16 write matrices at one common dose."""

from itertools import combinations
import math

import torch

from matched_source_dose_fp64 import _one as match_represented_endpoint


TARGET_RADIUS = .05
RADIUS_GRID = (.05, .10, .20, .40)
ENDPOINT_RADIUS = .80
RELATIVE_DOSE = .05
MIN_COSINE = .98
MATCHED_PRESENT_ALIGNMENT = .02
DIRECTIONS = ("full", "protected", "sham")
SIGNS = (("plus", 1.), ("minus", -1.))


def require(check, message):
    if not check:
        raise ValueError(message)


def word_view(value):
    return value.contiguous().view(torch.int16)


@torch.no_grad()
def calibrate_weight(stock, direction, *, target=TARGET_RADIUS, endpoint_radius=ENDPOINT_RADIUS):
    require(isinstance(stock, torch.Tensor) and stock.ndim == 2 and stock.dtype == torch.bfloat16
            and stock.device.type == "cpu" and torch.isfinite(stock).all().item()
            and type(direction) is dict and set(direction) == set(DIRECTIONS)
            and math.isfinite(target) and math.isfinite(endpoint_radius) and 0. < target < endpoint_radius,
            "require a finite frozen BF16 weight and exact target radius")
    for ray in direction.values():
        require(isinstance(ray, torch.Tensor) and ray.shape == stock.shape and ray.dtype == torch.float64
                and ray.device.type == "cpu" and torch.isfinite(ray).all().item()
                and abs(torch.linalg.vector_norm(ray).item() - 1.) <= 2e-9,
                "the committed directions need exact underlying shape and unit norm")
    base = stock.double()
    original_words = word_view(stock)
    issued, audit = {}, {}
    for name in DIRECTIONS:
        for polarity, sign in SIGNS:
            key = f"{name}-{polarity}"
            ideal = sign * direction[name]
            endpoint = (base + endpoint_radius * ideal).to(torch.bfloat16)
            sample = match_represented_endpoint(stock, endpoint, target, min_cosine=MIN_COSINE,
                                                atol=0., rtol=RELATIVE_DOSE)
            require(sample.words is not None and sample.selected is not None and sample.dose_pass
                    and sample.angle_pass and sample.within_range and sample.same_as_host is False,
                    f"the {key} ray failed represented dose or endpoint fidelity")
            words = sample.words
            delta = words.double() - base
            actual = torch.linalg.vector_norm(delta).item()
            ideal_alignment = torch.sum(delta * ideal).item() / actual
            require(math.isfinite(actual) and ideal_alignment >= MIN_COSINE
                    and abs(actual - sample.selected.frobenius) <= 1e-12,
                    f"the {key} ray failed alignment to the chosen FP64 direction")
            issued[key] = words
            aligned = sign * torch.sum(delta * direction["full"]).item() / target
            audit[key] = {"frobenius": actual, "cosine_to_ideal": ideal_alignment,
                          "signed_present_alignment_per_target_radius": aligned,
                          "cosine_to_bf16_endpoint": sample.cosine_to_full_ray,
                          "chosen_dyadic_numerator": sample.selected.numerator,
                          "changed_bf16_words": int((word_view(words) != original_words).sum())}
    spread = max(row["frobenius"] for row in audit.values()) - min(row["frobenius"] for row in audit.values())
    require(spread <= RELATIVE_DOSE * target, "the joint six-way dose range differs by over five percent")
    require(all(not torch.equal(word_view(a), word_view(b)) for a, b in combinations(issued.values(), 2)),
            "two registered signed directions collapse to the same BF16 words")
    gap = {polarity: abs(audit[f"protected-{polarity}"]["signed_present_alignment_per_target_radius"] -
                         audit[f"sham-{polarity}"]["signed_present_alignment_per_target_radius"])
           for polarity, _ in SIGNS}
    require(max(gap.values()) <= MATCHED_PRESENT_ALIGNMENT,
            "protected and sham BF16 words do not match the present-objective alignment")
    return issued, {"target_frobenius": target, "endpoint_radius": endpoint_radius,
                    "joint_frobenius_spread": spread, "protected_sham_alignment_gap": gap,
                    "by_signed_ray": audit}


def smallest_common_radius(conditions):
    require(type(conditions) is dict and bool(conditions), "require complete registered physical conditions")
    diagnostics = {}
    for target in RADIUS_GRID:
        words, safe, failed = {}, {}, {}
        for name, (stock, direction) in conditions.items():
            try:
                words[name], safe[name] = calibrate_weight(stock, direction, target=target)
            except ValueError as problem:
                failed[name] = str(problem)
        diagnostics[str(target)] = {"passed_conditions": safe, "failed_conditions": failed}
        if not failed:
            return target, words, diagnostics
    return None, {}, diagnostics
