"""Aggregate finite signed responses and conventional payload outcomes."""

from __future__ import annotations

import numpy as np

from response_e707 import signed_components


def summarize_cell(values, family_mask):
    """Pool already averaged family values with separate model denominators."""
    points = [float(np.mean(values[i, family_mask[i]])) if np.any(family_mask[i]) else None
              for i in range(len(values))]
    overall = float(np.mean(points)) if all(point is not None for point in points) else None
    return {"equal_seed_mean": overall, "per_seed_mean": points}


def response_for_directions(margins, signed_arms):
    """Return [seed,direction,family,world] centred responses with direction fastest in arm tape."""
    minus = margins[:, [pair[0] for pair in signed_arms]]
    plus = margins[:, [pair[1] for pair in signed_arms]]
    return signed_components(margins[:, :1], minus, plus)


def strongest_summary(margins, rival_ids, fixed_rival, families, seeds, arms):
    outcomes = {}
    for idx, name in enumerate(arms):
        rivals = rival_ids[:,idx]
        delta = rivals != fixed_rival
        by_seed = {}
        for i, seed in enumerate(seeds):
            complete = families[i]
            selected = margins[i, idx, complete]
            positive = selected > 0.0
            by_seed[str(seed)] = {
                "families": int(complete.sum()),
                "strict_payload_views": int(positive.sum()),
                "mean_full_payload_margin": float(selected.mean()) if selected.size else None,
                "strict_payload_both_world_families": int(positive.all(axis=-1).sum()),
                "strongest_rival_changed_views": int(delta[i, complete].sum()),
            }
        outcomes[name] = by_seed
    return outcomes
