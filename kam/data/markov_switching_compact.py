"""Exact change-point inference with shared state for future boundaries."""

import numpy as np

from .markov_switching import checked_prefix


def compact_switch_predictive(prefix, states, concentration, switch_times, retained=.25):
    """Create a candidate's state only at its possible switch time.

    Unstarted candidates have the stationary likelihood and count state, so
    their priors can be summed with the no-change prior before a mixture read.
    """
    x = checked_prefix(prefix, states, concentration)
    schedule = tuple(switch_times)
    if not schedule or tuple(sorted(set(schedule))) != schedule or schedule[0] < 0 or not 0 < retained < 1:
        raise ValueError("Expected sorted unique nonnegative switch instants and a retention rate")
    batch, width = x.shape
    included = np.searchsorted(schedule, width - 1, side="right")
    stationary = np.full((batch, states, states), concentration)
    active = np.full((batch, included, states, states), concentration)
    stationary_log = np.zeros(batch)
    active_log = np.empty((batch, included))
    output = np.empty((batch, width, states))
    switched = np.empty((batch, width))
    batch_ids = np.arange(batch)
    rows = batch_ids[:, None]
    columns = np.arange(included)[None, :]
    next_switch = 0
    prior = (1. - retained) / len(schedule)
    log_prior = np.log(prior)
    for t in range(width):
        if next_switch < included and t == schedule[next_switch]:
            active_log[:, next_switch] = stationary_log + log_prior
            next_switch += 1

        current = x[:, t]
        state = stationary[batch_ids, current]
        q_stationary = state / state.sum(axis=1, keepdims=True)
        selected_columns = columns[:, :next_switch]
        if next_switch:
            state = active[rows, selected_columns, current[:, None]]
            q_active = state / state.sum(axis=-1, keepdims=True)
            combined = retained + (len(schedule) - next_switch) * prior
            mass = np.column_stack((stationary_log + np.log(combined), active_log[:, :next_switch]))
            weights = np.exp(mass - mass.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            output[:, t] = (weights[:, :1] * q_stationary
                            + np.einsum("bh,bhs->bs", weights[:, 1:], q_active))
            switched[:, t] = weights[:, 1:].sum(axis=1)
        else:
            output[:, t] = q_stationary
            switched[:, t] = 0.

        if t + 1 < width:
            arrived = x[:, t + 1]
            stationary_log += np.log(q_stationary[batch_ids, arrived])
            stationary[batch_ids, current, arrived] += 1.
            if next_switch:
                active_log[:, :next_switch] += np.log(q_active[rows, selected_columns, arrived[:, None]])
                active[rows, selected_columns, current[:, None], arrived[:, None]] += 1.
    return output, switched
