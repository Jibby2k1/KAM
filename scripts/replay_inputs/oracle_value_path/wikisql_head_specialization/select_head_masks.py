"""Geometry-only eight-head nomination and exact same-KV-group control search."""

from collections.abc import Mapping
from hashlib import sha256
from itertools import combinations, product
import json

import numpy as np


PLAN_SHA256 = "cb2c861a0354dec7786ea3c28d1fc0598fc9799a411ca266b0ddae1f289ffe6b"
FIT_IDS = (731201, 731211, 731221)
LAYERS = (9, 10, 11, 12)
QUERY_HEADS = 32
HEADS_PER_GROUP = 4
DOMAIN = b"kam-wikisql-head-sibling-v1\0"
ABS_MASS_LIMIT = 0.05
DOSE_LIMITS = (0.8, 1.25)
CONTROL_COUNT = 2
ENUMERATION_SIZE = (HEADS_PER_GROUP - 1) ** (len(LAYERS) * 2)
NORM_FIELDS = ("pre_norm", "post_norm")
PROFILE_FIELDS = ("projected_energy", "source_mass", *NORM_FIELDS)
Mask = tuple[tuple[int, int], ...]


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _validated_profile(profile):
    if not isinstance(profile, Mapping) or set(profile) != set(PROFILE_FIELDS):
        raise ValueError("profile must contain projected_energy, source_mass, pre_norm, and post_norm")
    expected = (len(LAYERS), QUERY_HEADS)
    checked = {}
    for name in PROFILE_FIELDS:
        values = np.asarray(profile[name], dtype=np.float64)
        is_norm = name in NORM_FIELDS
        shape = (*expected, QUERY_HEADS) if is_norm else expected
        if values.shape != shape or not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"{name} has invalid shape or nonfinite/negative geometry")
        if is_norm and not np.array_equal(values, values.swapaxes(-1, -2)):
            raise ValueError(f"{name} needs exactly symmetric pair means")
        if name == "source_mass" and np.any(values > 1):
            raise ValueError("source mass must be a probability")
        checked[name] = values
    return checked


def _group(head):
    return head // HEADS_PER_GROUP


def _validate_mask(mask) -> Mask:
    if not isinstance(mask, (list, tuple)) or len(mask) != len(LAYERS):
        raise ValueError("mask must contain one pair for each block 9 through 12")
    parsed = []
    for heads in mask:
        if not isinstance(heads, (list, tuple)) or len(heads) != 2:
            raise ValueError("every block must contain exactly two head IDs")
        left, right = heads
        if (type(left) is not int or type(right) is not int or
                not 0 <= left < right < QUERY_HEADS or _group(left) == _group(right)):
            raise ValueError("every head pair must be ascending with distinct KV groups")
        parsed.append((left, right))
    return tuple(parsed)


def _mask_digest(mask: Mask):
    return sha256(DOMAIN + _canonical(mask)).hexdigest()


def _nominate(profile) -> Mask:
    mask = []
    for energy in profile["projected_energy"]:
        ranked = sorted(range(QUERY_HEADS), key=lambda head: (-energy[head], head))
        first = ranked[0]
        second = next(head for head in ranked if _group(head) != _group(first))
        mask.append(tuple(sorted((first, second))))
    return tuple(mask)


def _summarize(profile, mask: Mask):
    by_layer = []
    for i, (layer, (left, right)) in enumerate(zip(LAYERS, mask, strict=True)):
        pair = {
            "block": layer,
            "heads": [left, right],
            "head_source_mass": [float(profile["source_mass"][i, h]) for h in (left, right)],
            "head_read_magnitude": [float(profile["pre_norm"][i, h, h]) for h in (left, right)],
            "head_projected_energy": [float(profile["projected_energy"][i, h]) for h in (left, right)],
            "pair_pre_norm": float(profile["pre_norm"][i, left, right]),
            "pair_post_norm": float(profile["post_norm"][i, left, right]),
        }
        by_layer.append(pair)
    return {
        "mask": [list(pair) for pair in mask],
        "mask_sha256": _mask_digest(mask),
        "by_block": by_layer,
        "mean_head_source_mass": float(np.mean([item["head_source_mass"] for item in by_layer])),
        "mean_pre_norm": float(np.mean([item["pair_pre_norm"] for item in by_layer])),
        "mean_post_norm": float(np.mean([item["pair_post_norm"] for item in by_layer])),
    }


def _matching_checks(reference, mass, pre, post):
    source_mass = reference["mean_head_source_mass"]
    base_pre, base_post = reference["mean_pre_norm"], reference["mean_post_norm"]
    low, high = DOSE_LIMITS
    return (
        (mass >= source_mass - ABS_MASS_LIMIT) & (mass <= source_mass + ABS_MASS_LIMIT),
        (base_pre > 0) & (pre >= low * base_pre) & (pre <= high * base_pre),
        (base_post > 0) & (post >= low * base_post) & (post <= high * base_post),
    )


def _balance(candidate, control):
    mass, pre, post = (control[key] for key in ("mean_head_source_mass", "mean_pre_norm", "mean_post_norm"))
    mass_pass, pre_pass, post_pass = _matching_checks(candidate, mass, pre, post)
    return {
        "absolute_head_source_mass_difference": abs(mass - candidate["mean_head_source_mass"]),
        "pre_norm_ratio": pre / candidate["mean_pre_norm"] if candidate["mean_pre_norm"] > 0 else None,
        "post_norm_ratio": post / candidate["mean_post_norm"] if candidate["mean_post_norm"] > 0 else None,
        "mass_pass": bool(mass_pass),
        "pre_norm_pass": bool(pre_pass),
        "post_norm_pass": bool(post_pass),
        "passed": bool(mass_pass and pre_pass and post_pass),
    }


def _siblings(head):
    start = _group(head) * HEADS_PER_GROUP
    return [h for h in range(start, start + HEADS_PER_GROUP) if h != head]


def _match(profile, candidate: Mask):
    reference = _summarize(profile, candidate)
    per_layer = [tuple(product(_siblings(left), _siblings(right))) for left, right in candidate]
    masks = np.asarray(list(product(*per_layer)), dtype=np.intp)
    if masks.shape != (ENUMERATION_SIZE, len(LAYERS), 2):
        raise AssertionError("sibling product cardinality changed")
    layers = np.arange(len(LAYERS))
    left, right = masks[:, :, 0], masks[:, :, 1]
    mass = np.mean(profile["source_mass"][layers[:, None], masks], axis=(1, 2))
    pre = np.mean(profile["pre_norm"][layers, left, right], axis=1)
    post = np.mean(profile["post_norm"][layers, left, right], axis=1)
    mass_pass, pre_pass, post_pass = _matching_checks(reference, mass, pre, post)
    joint = mass_pass & pre_pass & post_pass
    valid_count = int(np.count_nonzero(joint))
    controls = []
    if valid_count >= CONTROL_COUNT:
        passing_masks = (tuple(map(tuple, mask.tolist())) for mask in masks[joint])
        for mask in sorted(passing_masks, key=lambda value: (_mask_digest(value), value))[:CONTROL_COUNT]:
            item = _summarize(profile, mask)
            balance = _balance(reference, item)
            if not balance["passed"]:
                raise AssertionError("nominated sibling failed the scalar balance replay")
            controls.append({"geometry": item, "balance": balance})
    return {
        "candidate": reference,
        "controls": controls,
        "census": {"enumerated": ENUMERATION_SIZE, "pass_mass": int(np.count_nonzero(mass_pass)),
                   "pass_pre_norm": int(np.count_nonzero(pre_pass)), "pass_post_norm": int(np.count_nonzero(post_pass)),
                   "pass_all": valid_count},
        "passed": len(controls) == CONTROL_COUNT,
        "status": "matched" if controls else "zero_candidate_dose"
        if min(reference["mean_pre_norm"], reference["mean_post_norm"]) == 0 else "fewer_than_two_controls",
    }


def match_controls(profile, candidate):
    """Enumerate exactly 3**8 siblings of a registered donor mask on a recipient."""
    return _match(_validated_profile(profile), _validate_mask(candidate))


def evaluate_recipient(profile, candidate, controls):
    """Check the two already registered sibling masks against fresh recipient geometry."""
    profile = _validated_profile(profile)
    candidate = _validate_mask(candidate)
    controls = tuple(_validate_mask(mask) for mask in controls)
    if len(controls) != CONTROL_COUNT or len(set(controls)) != CONTROL_COUNT:
        raise ValueError("expected exactly two distinct frozen sibling masks")
    reference = _summarize(profile, candidate)
    items = []
    for mask in controls:
        if any(after == before or _group(after) != _group(before) for old, new in zip(candidate, mask, strict=True)
               for before, after in zip(old, new, strict=True)):
            raise ValueError("frozen control does not replace each head with a same-group sibling")
        item = _summarize(profile, mask)
        items.append({"geometry": item, "balance": _balance(reference, item)})
    return {"candidate": reference, "controls": items, "passed": all(x["balance"]["passed"] for x in items)}


def _overlap(left, right):
    head_by_layer = [len(set(a) & set(b)) for a, b in zip(left, right, strict=True)]
    group_by_layer = [len({_group(h) for h in a} & {_group(h) for h in b}) for a, b in zip(left, right, strict=True)]
    total = len(LAYERS) * 2
    shared = sum(head_by_layer)
    return {
        "shared_query_heads_in_blocks_9_to_12": head_by_layer,
        "shared_query_head_locations": shared,
        "shared_fraction_of_eight_sites": shared / total,
        "query_head_location_jaccard": shared / (2 * total - shared),
        "shared_kv_groups_in_blocks_9_to_12": group_by_layer,
    }


def select_masks(profiles):
    """Seal all three own and six ordered transfer matches into a safe receipt."""
    if not isinstance(profiles, Mapping) or set(profiles) != set(FIT_IDS) or any(type(key) is not int for key in profiles):
        raise ValueError("exactly the three frozen integer fit IDs are required")
    checked = {fit: _validated_profile(profiles[fit]) for fit in FIT_IDS}
    own = {fit: _nominate(profile) for fit, profile in checked.items()}
    comparisons = {}
    for recipient in FIT_IDS:
        comparisons[str(recipient)] = {str(donor): _match(checked[recipient], own[donor]) for donor in FIT_IDS}
    all_pass = all(item["passed"] for by_donor in comparisons.values() for item in by_donor.values())
    report = {
        "study": "kam-wikisql-head-sibling-selection-v1",
        "prospect_sha256": PLAN_SHA256,
        "blocks_one_based": list(LAYERS),
        "fixed_fit_ids": list(FIT_IDS),
        "geometry_only": True,
        "mask_domain": DOMAIN[:-1].decode("ascii"),
        "candidate_masks": {str(fit): _summarize(checked[fit], mask) for fit, mask in own.items()},
        "pairwise_candidate_overlap": {f"{a}:{b}": _overlap(own[a], own[b]) for a, b in combinations(FIT_IDS, 2)},
        "comparisons_by_recipient_then_donor": comparisons,
        "all_own_and_ordered_transfer_matches_passed": all_pass,
    }
    report["selection_sha256"] = sha256(DOMAIN + _canonical(report)).hexdigest()
    return report
