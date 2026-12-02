"""Generated no-cluster fixtures for the E386 aggregate reducer."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import tempfile
import subprocess
import sys

import reduce_e386 as engine


def digest(value):
    return sha256(value.encode()).hexdigest()


def snapshot(index, outcome):
    norms = [(-.012, .01), (-.02498, -.0249), (-.009, 0.), (-.013, -.001)]
    magnitudes = [[0., 1., 0.], [.000003, .95, .2], [.000005, .9502, .1], [.000004, .9496, .2003]]
    arms = engine.ARMS
    geometry = {}
    for i, arm in enumerate(arms):
        geometry[arm] = dict(zip((engine.ERROR, engine.NORM_FIELD, engine.CHORD), magnitudes[i]))
        geometry[arm][engine.NORMALS] = list(norms[i])
    stock_late = -.0003
    return {
        "sample": index, "active_set": engine.ELIGIBLE[index % 3], "gradient_correlation": .31,
        engine.GEOMETRY: geometry,
        engine.CHANGES: {
            arm: [-.004, (-.002 if win else -0.), stock_late + (outcome[4] if arm == engine.PROJECTED else 0.)]
            for arm, win in zip(arms, outcome[:4])
        },
        engine.FLAGS: dict(zip(arms, outcome[:4])),
    }


def device(arch, by_seed):
    seed_records = {}
    for seed, outcomes in zip(engine.SEEDS, by_seed, strict=True):
        rows = [snapshot(i, x) for i, x in enumerate(outcomes)]
        counts = Counter(row["active_set"] for row in rows)
        rejected = engine.SAMPLES - len(rows)
        if rejected:
            exclusions = engine.REASONS[3:]
            counts.update(exclusions[i % len(exclusions)] for i in range(rejected))
        seed_records[str(seed)] = {
            "exact_native_optimizer_state_checks": engine.SAMPLES,
            "source_tape_sha256": digest("fixture tape " + str(seed)),
            "eligibility_scope_counts": dict(counts), "qualified_snapshots": rows,
        }
    return {
        "study": engine.STUDY, "stage_manifest_sha256": engine.STAGE, "protocol_sha256": engine.PROTOCOL,
        "E374_generated_sha256": engine.E374, "E376_sha256": engine.E376, "architecture": arch,
        "runtime": deepcopy(engine.RUNTIME), "all_fixed_sample_states_completed": True,
        "analysis_by_seed": seed_records, "fresh_probe_tape_sha256": digest("unseen generated input"),
        "generated_probe_episodes": 144, "all_token_sources_distinct": True,
        "allocator": {"allocated_bytes": 444444, "reserved_bytes": 535353}, "application_s": 54.2,
        "no_parent_fitted_checkpoints_native_or_held_inputs_read": True,
    }


def run_fixture(first, second):
    digests = {arch: sha256(engine.encode(panel)).hexdigest()
               for arch, panel in zip(engine.ARCHES, (first, second))}
    return engine.reduce(first, second, digests)


def reference_mixed(patterns):
    # Construct both differences and the harm distribution from arm flags, independently of reducer geometry.
    rng = Random(386271)
    boot = [[], [], []]
    for _ in range(4096):
        state_tapes = [[] for _ in patterns]
        for ids, rows in zip(state_tapes, patterns):
            for _ in rows:
                ids.append(rng.randrange(len(rows)))
        selected = [[rows[i] for i in ids] for rows, ids in zip(patterns, state_tapes)]
        for j, arm in enumerate((2, 3)):
            boot[j].append(mean(mean(int(row[1]) - int(row[arm]) for row in seed) for seed in selected))
        boot[-1].append(mean(mean(row[4] for row in seed) for seed in selected))

    def interpolated(values, quantile):
        order = sorted(values)
        position = (len(order) - 1) * quantile
        floor = int(position)
        alpha = position - floor
        return (1 - alpha) * order[floor] + alpha * order[floor + 1]

    return [[interpolated(column, p) for p in (.025, .975)] for column in boot[:2]], interpolated(boot[-1], .95)


def near(x, y):
    return abs(x - y) < 2e-15


def should_reject(first, second, change, reason):
    corrupted = deepcopy(second)
    change(corrupted)
    try:
        run_fixture(first, corrupted)
    except ValueError as exc:
        assert str(exc) == reason, (str(exc), reason)
    else:
        raise AssertionError(f"accepted {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # Tuple is (stock, projected, norm, sham, projected minus stock late nMSE).
    gain = (False, True, False, False, .00008)
    tie = (False, False, False, False, .00004)
    reverses = (True, False, True, True, .00010)
    near_harm = (False, True, False, False, .00025)
    all_win = (True, True, True, True, .00002)

    positive = [[gain] * n for n in (2, 2, 2, 2, 4)]
    negative_harm = [[near_harm] * 8 for _ in engine.SEEDS]
    mixed = [[gain] * 2, [gain, reverses], [gain, gain, tie],
             [gain, tie, (False, True, False, True, -.0001), gain], [all_win] * 8]
    too_few = [[gain] * 2 for _ in engine.SEEDS]
    seed_lacks = [[gain], *([[gain] * 8] * 4)]
    empty_seed = [[], *([[gain] * 8] * 4)]
    three_seed = [*([[gain] * 8] * 3), [tie] * 8, [tie] * 8]
    exact_gain = [[gain, *([tie] * 7)] for _ in range(4)] + [[tie] * 8]
    rare = [[gain, gain, reverses, *([tie] * 5)] for _ in range(4)] + [[tie] * 8]
    first = device(engine.ARCHES[0], positive)
    second = device(engine.ARCHES[1], positive)
    passed = run_fixture(first, second)
    assert passed["both_architectures_pass_mechanism_gate"] is True
    row = passed["summaries"][engine.ARCHES[0]]
    assert row["eligible_states"] == 12 and row["eligible_fraction"] == .3
    assert row["arms"][engine.NORM]["normal_2_sign_counts"]["zero"] == 12
    assert row["arms"][engine.STOCK]["strict_both_fresh_improvement_count"] == 0
    assert row["arms"][engine.SHAM]["both_actual_normals_negative"] == 12
    assert row["dual_fresh_improvement_contrasts"][engine.SHAM]["projected_minus_control_fraction"] == 1.
    assert row["exact_stock_model_optimizer_checks"] == 40

    checks = {
        "at_30_percent_two_per_seed_passes": True,
        "actual_geometry_signs_separate_from_fresh_outcome": True,
    }
    for name, patterns, expected in (
        ("harm_exceeds_allowance", negative_harm, (True, True, True, False)),
        ("too_few_aggregate", too_few, (False, True, True, True)),
        ("too_few_in_one_seed", seed_lacks, (True, False, True, True)),
        ("empty_seed_no_estimand", empty_seed, (True, False, False, None)),
        ("three_favorable_seed_signs", three_seed, (True, True, True, True)),
        ("nonpositive_lower_limit", rare, (True, True, True, True)),
    ):
        result = run_fixture(first, device(engine.ARCHES[1], patterns))
        row = result["summaries"][engine.ARCHES[1]]
        assert result["both_architectures_pass_mechanism_gate"] is False
        assert (row["eligible_at_least_30_percent"], row["at_least_two_eligible_in_every_seed"],
                bool(row["dual_fresh_improvement_contrasts"]),
                row["late_nmse_harm"]["upper_at_most_0_0002"] if row["late_nmse_harm"] else None) == expected
        if name == "three_favorable_seed_signs":
            for contrast in row["dual_fresh_improvement_contrasts"].values():
                assert contrast["strictly_favorable_seed_count"] == 3
                assert contrast["lower_strictly_above_zero"] is True
        if name == "nonpositive_lower_limit":
            for contrast in row["dual_fresh_improvement_contrasts"].values():
                assert contrast["point_at_least_0_10"] is True
                assert contrast["paired_two_sided_95_interval"][0] <= 0
                assert contrast["strictly_favorable_seed_count"] == 4
        checks[name] = True

    edge = run_fixture(first, device(engine.ARCHES[1], exact_gain))["summaries"][engine.ARCHES[1]]
    for contrast in edge["dual_fresh_improvement_contrasts"].values():
        assert contrast["projected_minus_control_fraction"] == .10
        assert contrast["point_at_least_0_10"] is True
    checks["practical_gain_boundary_is_inclusive"] = True

    uneven = run_fixture(first, device(engine.ARCHES[1], mixed))["summaries"][engine.ARCHES[1]]
    norm = uneven["dual_fresh_improvement_contrasts"][engine.NORM]
    expected_equal_seed = (1 + 0 + 2 / 3 + 3 / 4 + 0) / 5
    pooled = 7 / 19
    assert near(norm["projected_minus_control_fraction"], expected_equal_seed)
    assert not near(norm["projected_minus_control_fraction"], pooled)
    reference_intervals, reference_harm = reference_mixed(mixed)
    for index, arm in enumerate(engine.CONTROLS):
        actual = uneven["dual_fresh_improvement_contrasts"][arm]["paired_two_sided_95_interval"]
        assert all(near(a, b) for a, b in zip(actual, reference_intervals[index]))
    assert near(uneven["late_nmse_harm"]["one_sided_95_upper"], reference_harm)
    checks["uneven_equal_seed_and_paired_bootstrap_independent_oracle"] = True

    def seed_record(panel):
        return panel["analysis_by_seed"][str(engine.SEEDS[0])]

    def first_row(panel):
        return seed_record(panel)["qualified_snapshots"][0]

    cases = {
        "wrong_stage": (lambda p: p.update(stage_manifest_sha256="b" * 64), "study, architecture or stage provenance mismatch"),
        "wrong_runtime": (lambda p: p["runtime"].update(gpu="RTX"), "wrong physical runtime"),
        "bad_scope_attestation": (lambda p: p.update(all_token_sources_distinct=1), "missing completion or source-role attestation"),
        "bad_analysis_tape": (lambda p: seed_record(p).update(source_tape_sha256="b" * 64), "architecture pairing changed a generated tape"),
        "bad_probe_tape": (lambda p: p.update(fresh_probe_tape_sha256="b" * 64), "architecture pairing changed a generated tape"),
        "overlapping_probe": (lambda p: p.update(fresh_probe_tape_sha256=seed_record(p)["source_tape_sha256"]), "overlapping generated tape seals"),
        "broken_optimizer_parity_count": (lambda p: seed_record(p).update(exact_native_optimizer_state_checks=7), "wrong stock model/optimizer parity census"),
        "width_miscalculation": (lambda p: seed_record(p)["eligibility_scope_counts"].update({"zero-direction": 99}), "wrong exhaustive geometry census"),
        "extra_candidate": (lambda p: first_row(p).update(sample=8), "wrong candidate state"),
        "duplicated_state": (lambda p: seed_record(p)["qualified_snapshots"][1].update(sample=0), "duplicated or reordered eligible candidate states"),
        "geometry_correlation": (lambda p: first_row(p).update(gradient_correlation=.95), "eligible cosine outside range"),
        "geometry_projection": (lambda p: first_row(p)[engine.GEOMETRY][engine.PROJECTED][engine.NORMALS].__setitem__(0, -.0199), "rounded projected margin failed"),
        "geometry_norm": (lambda p: first_row(p)[engine.GEOMETRY][engine.NORM].update(relative_endpoint_norm=.96), "rounded control norm match failed"),
        "geometry_chord": (lambda p: first_row(p)[engine.GEOMETRY][engine.SHAM].update(relative_chord_from_stock=.204), "rounded sham chord match failed"),
        "outcome_sign_tie": (lambda p: first_row(p)[engine.FLAGS].update(stock=True), "incorrect strict joint-fresh sign"),
        "outcome_nonfinite": (lambda p: first_row(p)[engine.CHANGES][engine.STOCK].__setitem__(2, float("inf")), "nonfinite or nonnumeric scalar"),
        "device_allocator_cap": (lambda p: p["allocator"].update(reserved_bytes=4 * 1024**3 + 1), "allocator cap exceeded"),
        "device_wall_cap": (lambda p: p.update(application_s=420.1), "application cap exceeded"),
    }
    for key, (corrupt, reason) in cases.items():
        if key == "outcome_nonfinite":
            corrupted = deepcopy(second)
            corrupt(corrupted)
            try:
                engine.reduce(first, corrupted, passed["terminal_sha256_by_architecture"])
            except ValueError as exc:
                assert str(exc) == reason
            else:
                raise AssertionError("accepted nonfinite scalar")
        else:
            should_reject(first, second, corrupt, reason)
        checks["reject_" + key] = True

    with tempfile.TemporaryDirectory() as path:
        native = Path(path) / "generated-terminal.json"
        payloads = [(engine.encode(first), "f" * 64, "input SHA256 mismatch"),
                    (b'{"oops":3,"oops":4}', None, "duplicate JSON object key"),
                    (b'{"x":NaN}', None, "nonfinite JSON constant")]
        for raw, expected, reason in payloads:
            native.write_bytes(raw)
            try:
                engine.read_pinned(native, expected or sha256(raw).hexdigest())
            except ValueError as exc:
                assert str(exc) == reason
            else:
                raise AssertionError(f"accepted {reason}")
            checks["reject_" + reason.replace(" ", "_")] = True
        native.write_bytes(engine.encode(first))
        assert engine.read_pinned(native, passed["terminal_sha256_by_architecture"][engine.ARCHES[0]]) == first
        checks["pinned_valid_authentication"] = True

        other = Path(path) / "generated-t1.json"
        other.write_bytes(engine.encode(second))
        emitted = Path(path) / "aggregate.safe.json"
        pin0, pin1 = passed["terminal_sha256_by_architecture"].values()
        command = [sys.executable, engine.__file__, "--k4-terminal", str(native), "--k4-sha256", pin0,
                   "--t1-terminal", str(other), "--output", str(emitted), "--t1-sha256"]
        failure = subprocess.run(command + ["f" * 64], capture_output=True, text=True)
        assert failure.returncode != 0 and "input SHA256 mismatch" in failure.stderr and not emitted.exists()
        success = subprocess.run(command + [pin1], capture_output=True, text=True, check=True)
        assert emitted.read_bytes() == engine.encode(passed)
        assert success.stdout.strip() == sha256(emitted.read_bytes()).hexdigest()
        overwrite = subprocess.run(command + [pin1], capture_output=True, text=True)
        assert overwrite.returncode != 0 and emitted.read_bytes() == engine.encode(passed)
        checks["cli_authenticates_both_before_writing_and_never_overwrites"] = True

    result = {"study": engine.STUDY, "generated_only_fixture": True, "terminal_schema": "stage-v2",
              "checks": checks, "checks_passed": len(checks), "fixture_architectures": 2,
              "bootstraps_per_complete_architecture": engine.RESAMPLES, "registered_actual_terminals_opened": False,
              "fixture_reducer_source_sha256": sha256(Path(engine.__file__).read_bytes()).hexdigest()}
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(engine.encode(result))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
