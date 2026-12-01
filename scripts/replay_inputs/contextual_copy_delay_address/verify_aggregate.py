"""Independently verify lag choices, archived means and registered decisions."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near(lhs, rhs):
    assert abs(lhs - rhs) <= 1e-14, (lhs, rhs)


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("work", type=Path)
args = p.parse_args()
r = args.work
home = Path(__file__).resolve().parent
plan = load(home / "protocol.json")
execution = load(home / "execution-lock.json")
assert execution == {"code_sha256": sha(home / "lag_profile.py"), "protocol_sha256": sha(home / "protocol.json")}
seal = load(r / "input-seal.json")
assert seal["execution_sha256"] == sha(home / "execution-lock.json")
assert seal["phase_body_overlap"] == seal["model_forwards"] == 0
assert all(n == 0 for group in seal["previous_body_exact_overlaps"].values() for n in group.values())
cal = r / "calibration"
end = r / "confirmation"
lock = load(cal / "selection-seal.json")
assert lock["confirmation_forwards"] == 0
assert lock["calibration_archive_sha256"] == seal["arrays"]["calibration"]["file_sha256"]
assert lock["profile_sha256"] == sha(cal / "lag-means.json")
assert lock["rivals_sha256"] == sha(cal / "rivals.json")
assert lock["input_seal_sha256"] == sha(r / "input-seal.json")
before = load(cal / "lag-means.json")
after = load(end / "lag-means.json")
choices = load(cal / "rivals.json")
result = load(end / "result.json")
assert result["selection_seal_sha256"] == sha(cal / "selection-seal.json")
assert result["rival_sha256"] == sha(cal / "rivals.json")
assert result["confirmation_profile_sha256"] == sha(end / "lag-means.json")
assert result["confirmation_archive_sha256"] == seal["arrays"]["confirmation"]["file_sha256"]
assert result["new_fits"] == 0
assert result["primary_arm"] == plan["arm_scope"]["primary"]
lags, known, novel = (seal[key] for key in ("candidate_lags", "known_lags", "withheld_lags"))
assert len(lags) == 32 and len(known) == 24 and len(novel) == 8
assert set(known).isdisjoint(novel) and set(known + novel) == set(lags)
assert all(len(mat) == 32 and all(len(row) == 32 for row in mat) for mat in [*before.values(), *after.values()])
assert set(before) == set(after) == set(choices) == set(seal["checkpoint_origins"])
for model in before:
    for lag in lags:
        row = before[model][lag - 4]
        pick = lambda eligible: min(eligible, key=lambda d: (-row[d - 4], d))
        assert choices[model][str(lag)] == {
            "wrong_delay": pick([d for d in lags if d != lag]),
            "known_delay": pick(known) if lag in novel else None,
        }
for arm, outcome in result["arms"].items():
    m = outcome["metrics"]
    for sidx, seed in enumerate(plan["arm_scope"]["seeds"]):
        model = f"{arm}-{seed}"
        matrix = after[model]
        reg = choices[model]
        coupling = lambda query, delay: matrix[query - 4][delay - 4]
        known_right = mean(coupling(d, d) for d in known)
        known_wrong = mean(coupling(d, reg[str(d)]["wrong_delay"]) for d in known)
        novel_right = mean(coupling(d, d) for d in novel)
        novel_wrong = mean(coupling(d, reg[str(d)]["wrong_delay"]) for d in novel)
        novel_seen = mean(coupling(d, reg[str(d)]["known_delay"]) for d in novel)
        recalculated = {"known_requested": known_right, "known_wrong": known_wrong,
                        "known_requested_minus_wrong": known_right - known_wrong,
                        "novel_requested": novel_right, "novel_wrong": novel_wrong,
                        "novel_requested_minus_wrong": novel_right - novel_wrong,
                        "novel_known_rival": novel_seen,
                        "novel_known_rival_minus_requested": novel_seen - novel_right}
        for name, value in recalculated.items():
            near(value, m[name]["per_seed"][sidx])
    for label, stat in m.items():
        near(stat["mean"], mean(stat["per_seed"]))
        assert stat["positive_seeds"] == sum(v > 0 for v in stat["per_seed"])
        assert stat["paired_95pct"][0] <= stat["mean"] <= stat["paired_95pct"][1], label
    cfg = plan["confirmation"]
    positive = lambda s: s["mean"] >= cfg["minimum_gap"] and s["paired_95pct"][0] > 0
    competent = m["known_accuracy"]["mean"] >= cfg["minimum_known_accuracy"] and positive(m["known_requested_minus_wrong"])
    f, c = (m[name] for name in ("novel_known_rival_minus_requested", "novel_requested_minus_wrong"))
    fallback = (competent and m["novel_known_rival"]["mean"] >= cfg["minimum_coupling"]
                and positive(f) and f["positive_seeds"] >= cfg["minimum_positive_seeds"])
    compositional = (competent and m["novel_requested"]["mean"] >= cfg["minimum_coupling"]
                     and positive(c) and c["positive_seeds"] >= cfg["minimum_positive_seeds"])
    assert (outcome["known_competence"], outcome["known_lag_fallback"], outcome["compositional_address"]) == (
        competent, fallback, compositional)
    expected = ("known-lag-fallback" if fallback and not compositional else
                "compositional-address" if compositional and not fallback else "unresolved")
    assert outcome["status"] == expected
for timing in (lock["timing"], result["timing"]):
    assert timing["calls"] == 1536 and timing["token_visits"] == 4718592
    assert timing["workers"] == timing["runtime"]["torch_threads"] == timing["runtime"]["interop_threads"] == 1
print("Verified 192 calibration selections, 48 seed-level coupling values, 2 arm decisions and execution receipts.")
