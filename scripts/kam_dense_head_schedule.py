"""Select full-attention head groups under a fixed model-wide dense budget."""
import numpy as np


def select_dense_heads(covariance, *, budget, group_width, max_mixed):
    """Minimize the summed layer error measured on calibration states."""
    layers, heads, right_heads = covariance.shape
    if heads != right_heads or group_width < 1 or heads % group_width or budget % group_width:
        raise ValueError("The error matrix and budget must align with complete head groups")
    groups = heads // group_width
    if groups > 16 or heads > 63:
        raise ValueError("Select grouped heads to keep exact subset enumeration bounded")
    if not 0 <= budget <= heads * layers or not 0 <= max_mixed <= layers:
        raise ValueError("The budget and mixed-layer allowance must fit the model")

    compact = (np.arange(2**groups, dtype=np.int64)[:, None] >> np.arange(groups)) & 1
    dense = np.repeat(compact, group_width, axis=1)
    bits = dense @ (1 << np.arange(heads, dtype=np.int64))
    counts = dense.sum(axis=1)
    sparse = 1.0 - dense
    error = np.einsum("mi,lij,mj->lm", sparse, covariance, sparse)
    states = {(0, 0): (0.0, ())}

    for layer, costs in enumerate(error):
        choices = []
        for count in range(0, heads + 1, group_width):
            matching = np.flatnonzero(counts == count)
            best = matching[np.argmin(costs[matching])]
            choices.append((int(bits[best]), count, int(0 < count < heads), float(costs[best])))

        remaining_heads = (layers - layer - 1) * heads
        next_states = {}
        for (used, mixed), (cost, allocations) in states.items():
            for bitmask, count, is_mixed, local_cost in choices:
                new_used, new_mixed = used + count, mixed + is_mixed
                if new_used > budget or new_used + remaining_heads < budget or new_mixed > max_mixed:
                    continue
                key = (new_used, new_mixed)
                candidate = cost + local_cost
                prior = next_states.get(key)
                if prior is None or candidate < prior[0]:
                    next_states[key] = (candidate, allocations + (bitmask,))
        states = next_states

    if not states:
        raise ValueError("No head allocation meets both constraints")
    _, (_, allocation) = min(states.items(), key=lambda item: (item[1][0], item[0][1], item[1][1]))
    assert sum(row.bit_count() for row in allocation) == budget
    assert sum(0 < row.bit_count() < heads for row in allocation) <= max_mixed
    return allocation
