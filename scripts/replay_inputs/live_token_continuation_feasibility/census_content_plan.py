"""Combine exact content vetoes and position packing on already authenticated owner inputs."""
from dataclasses import dataclass
from hashlib import sha256
from collections.abc import Mapping

import numpy as np

import content_checks as content
import positional_pack as positions


DOMAIN_ORDER = positions.DOMAINS
AUDIT_STUDY = "kam-live-token-conditional-continuation-content-census-v1"


@dataclass(frozen=True)
class ContentPlan:
    """The audit can leave the owner stage. Plan and per-step digests stay owner-side."""
    audit: dict
    plan: positions.SharedPlan | None
    per_step_uint32_sha256: tuple[str, ...] | None
    packed_uint32_sha256: str | None


def occurrence_mask(legal, substring_width):
    """A substring is interesting only if at least one eligible window contains it."""
    count = legal.length
    result = np.zeros(count, dtype=bool)
    if not legal.words or not 1 <= substring_width <= legal.width:
        return result
    starts = np.arange(count - substring_width + 1)
    lower = np.maximum(0, starts + substring_width - legal.width)
    upper = np.minimum(starts, len(legal.words) - 1)
    prefix = np.concatenate(([0], np.cumsum(np.frombuffer(legal.words, dtype=np.uint8), dtype=np.int64)))
    result[:len(starts)] = (upper >= lower) & (prefix[upper + 1] > prefix[lower])
    return result


def domain_masks(tapes, consumed, vetoes):
    return {name: positions.legal_start_mask(len(tapes[name].words), consumed_spans=consumed[name],
            forbidden_occurrences=vetoes[name]) for name in DOMAIN_ORDER}


def pack_counts(masks):
    return {name: len(positions.earliest_finish(masks[name])) for name in DOMAIN_ORDER}


def collect_reserved(tapes, consumed, reservations):
    vetoes = dict((name, []) for name in DOMAIN_ORDER)
    masks = domain_masks(tapes, consumed, vetoes)
    stages = {"after_historical_positions": pack_counts(masks)}
    counts = {}
    for category, intervals in reservations:
        widths = sorted({reference.width for reference in intervals})
        allowed = {name: {width: occurrence_mask(masks[name], width) for width in widths}
                   for name in DOMAIN_ORDER}
        hits = content.find_reference_matches(tapes, intervals, legal_starts=allowed)
        counts[category] = {name: sum(len(array) for array in hits[name].values()) for name in DOMAIN_ORDER}
        for name in DOMAIN_ORDER:
            for width, found in hits[name].items():
                vetoes[name].extend((int(p), int(p) + width) for p in found)
        masks = domain_masks(tapes, consumed, vetoes)
        stages[f"after_reference:{category}"] = pack_counts(masks)
    return masks, vetoes, stages, counts


def packed_words(tapes, plan, ordinal):
    if type(ordinal) is not int or not 0 <= ordinal < plan.steps:
        raise ValueError("a registered suffix offset is required")
    rows = [tapes[name].words[start:start + plan.width] for name, matrix in zip(DOMAIN_ORDER, plan.starts, strict=True)
            for start in matrix[ordinal]]
    words = np.asarray(rows, dtype="<u4", order="C")
    if words.shape != (sum(positions.MIXTURE), plan.width):
        raise ValueError("the original native 4/2/2 batch arrangement changed")
    return words


def verify_masks(plan, masks):
    for name, matrix in zip(DOMAIN_ORDER, plan.starts, strict=True):
        starts = sorted(start for row in matrix for start in row)
        if any(not masks[name].words[start] for start in starts) or any(
                next_start < start + plan.width for start, next_start in zip(starts, starts[1:])):
            raise ValueError("selected windows must remain eligible and position-disjoint")


def assemble(tapes, consumed, reservations, *, admission_spec_sha256, steps=positions.UPDATES):
    """Read no files and emit no text. The owner wrapper authenticates all roles and source tapes."""
    if set(tapes) != set(DOMAIN_ORDER) or set(consumed) != set(DOMAIN_ORDER) or not isinstance(reservations, Mapping):
        raise ValueError("expected the original three native streams and named protected reference sets")
    if type(admission_spec_sha256) is not str or not positions.PIN.fullmatch(admission_spec_sha256) or type(steps) is not int or steps <= 0:
        raise ValueError("the frozen admission specification and update count are required")
    consumed = {name: tuple(consumed[name]) for name in DOMAIN_ORDER}
    reservations = [(name, tuple(intervals)) for name, intervals in reservations.items()]
    if not reservations or any(not isinstance(name, str) or not name or not intervals for name, intervals in reservations):
        raise ValueError("a named protected reference set cannot be empty")
    masks, vetoes, stages, hits = collect_reserved(tapes, consumed, reservations)
    repeat_allowed = {name: occurrence_mask(masks[name], 128) for name in DOMAIN_ORDER}
    repeats = content.find_repeated_128(tapes, repeat_allowed)
    for name in DOMAIN_ORDER:
        vetoes[name].extend((int(p), int(p) + 128) for p in repeats.starts[name])
    masks = domain_masks(tapes, consumed, vetoes)
    stages["after_exact_candidate_repeats"] = pack_counts(masks)
    audit = {"study": AUDIT_STUDY, "admission_spec_sha256": admission_spec_sha256,
             "protected_references_order": [name for name, _ in reservations], "window_tokens": positions.WINDOW,
             "required_positions_per_domain": dict(zip(DOMAIN_ORDER, (steps*n for n in positions.MIXTURE), strict=True)),
             "position_capacity_by_stage": stages, "exact_reference_hits": hits, "recurrent_classes": repeats.exact_class_count,
             "candidate_repeat_positions": {name: len(repeats.starts[name]) for name in DOMAIN_ORDER},
             "train_updates_run": 0, "article_outcomes_read": False, "row_words_or_positions_exposed": False}
    try:
        plan = positions.shared_plan(masks, admission_spec_sha256=admission_spec_sha256, steps=steps)
    except positions.InsufficientCapacity:
        return ContentPlan({**audit, "admitted": False, "windows_selected": False}, None, None, None)
    verify_masks(plan, masks)
    step_digests, selected_hashes = [], set()
    full_exposure = sha256()
    for ordinal in range(plan.steps):
        packed = packed_words(tapes, plan, ordinal)
        encoded = packed.tobytes()
        step_digests.append(sha256(encoded).hexdigest())
        full_exposure.update(encoded)
        for row in packed:
            stamp = sha256(row.tobytes()).digest()
            if stamp in selected_hashes:
                raise ValueError("duplicate complete token words despite fixed recurrence veto")
            selected_hashes.add(stamp)
    audit.update(admitted=True, windows_selected=True, shared_order_sha256=plan.schedule_sha256,
                 selected_distinct_windows=len(selected_hashes))
    return ContentPlan(audit, plan, tuple(step_digests), full_exposure.hexdigest())
