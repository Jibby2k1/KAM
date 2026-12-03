"""Pure shared arithmetic for the E707 signed finite write assay."""

from __future__ import annotations

import numpy as np


def target_margins(values, targets, fixed_rival):
    """Input has final payload coordinate after all seed/arm/source axes."""
    indices = np.broadcast_to(targets[..., None], (*values.shape[:-1], 1))
    saved = values.copy()
    np.put_along_axis(saved, indices, -np.inf, axis=-1)
    winner = saved.argmax(axis=-1)
    rival_ids = np.broadcast_to(fixed_rival[..., None], (*values.shape[:-1], 1))
    target = np.take_along_axis(values, indices, axis=-1)[..., 0].astype(np.float64)
    strongest = np.take_along_axis(values, winner[..., None], axis=-1)[..., 0].astype(np.float64)
    fixed = np.take_along_axis(values, rival_ids, axis=-1)[..., 0].astype(np.float64)
    return target - fixed, target - strongest, winner


def signed_components(baseline, minus, plus):
    toward = plus - baseline
    away = minus - baseline
    return {"odd": (toward - away)/2, "even": (toward + away)/2,
            "plus_minus_refit": toward, "minus_minus_refit": away}


def family_draws(effects, eligible, multiplicities):
    eligible_weights = multiplicities @ eligible.T.astype(np.int64)
    failed = eligible_weights == 0
    if failed.any():
        return None, failed
    weighted = np.where(eligible[..., None], effects, 0.0).transpose(1, 0, 2)
    total = (multiplicities @ weighted.reshape(eligible.shape[1], -1)).reshape(
        len(multiplicities), eligible.shape[0], effects.shape[-1])
    return (total / eligible_weights[..., None]).mean(axis=1), failed
