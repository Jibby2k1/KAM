"""Check an exact reliability-conditioned recurrence against finite path enumeration."""
from itertools import product
from pathlib import Path
import json

import numpy as np


def update(prob, observation, reliability, hazard):
    forecast = hazard + (1 - 2 * hazard) * prob
    likelihood_one = np.where(observation == 1, reliability, 1 - reliability)
    likelihood_zero = 1 - likelihood_one
    number = forecast * likelihood_one
    return number / (number + (1 - forecast) * likelihood_zero)


def filter_prefix(observations, reliability, hazard):
    q = np.full(len(observations), .5)
    history = []
    for observed, strength in zip(observations.T, reliability.T, strict=True):
        q = update(q, observed, strength, hazard)
        history.append(q)
    return np.stack(history, axis=1)


def enumerate_conditioned(observations, reliability, hazard):
    outcome = []
    for age in range(1, len(observations) + 1):
        denom = 0.
        alive = 0.
        for states in product((0, 1), repeat=age):
            mass = .5
            for i, (s, y, r) in enumerate(zip(states, observations[:age], reliability[:age], strict=True)):
                if i:
                    mass *= (1 - hazard) if states[i - 1] == s else hazard
                mass *= r if s == y else 1 - r
            denom += mass
            alive += states[-1] * mass
        outcome.append(alive / denom)
    return np.array(outcome)


def fixture():
    obs = np.array(list(product((0, 1), repeat=6)), dtype=np.uint8)
    rng = np.random.default_rng(652981)
    confidence = rng.choice([.5, .6, .8, .97], size=obs.shape)
    trials = {}
    for hazard in (.025, .1, .25):
        calculated = filter_prefix(obs, confidence, hazard)
        direct = np.stack([enumerate_conditioned(y, r, hazard) for y, r in zip(obs, confidence, strict=True)])
        np.testing.assert_allclose(calculated, direct, atol=2e-14, rtol=0)
        q = np.array([.85, .85])
        restart = update(q, np.zeros(2), np.array([.5, .95]), hazard)
        forecast = hazard + (1 - 2 * hazard) * .85
        assert np.isclose(restart[0], forecast) and restart[1] < .3
        trials[str(hazard)] = {"max_probability_error": float(np.max(np.abs(calculated - direct))),
                               "forecast_from_pt85": forecast, "after_unreliable": float(restart[0]),
                               "after_reliable_contradiction": float(restart[1])}
    return {"prefixes": len(obs), "ages": obs.shape[1], "results": trials}


if __name__ == "__main__":
    p = Path("oracle-fixture.safe.json")
    p.write_text(json.dumps(fixture(), sort_keys=True, allow_nan=False) + "\n")
