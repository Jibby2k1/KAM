#!/usr/bin/env python3
"""Invented BF16 geometry and a three-seed custody/width gate test."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import matched_source_dose as helper
import reduce_feasibility as reduce
import summarize_feasibility as summarize


HIDDEN = 4
ROLE = "c" * 64
PINS = {"protocol_sha256": reduce.PROTOCOL_SHA256, "role_sha256": ROLE,
        "helper_sha256": sha256(Path(helper.__file__).read_bytes()).hexdigest()}


def expect_failure(operation, reason=None):
    try:
        operation()
    except (ValueError, OSError) as failure:
        assert reason is None or str(failure) == f"nq-matched-dose-{reason}", failure
    else:
        raise AssertionError(reason)


def invented_records(*, failures=None, shape_3d=True):
    if failures is None:
        failures = {}
    rows = []
    for i in range(16):
        bank = {}
        for arm in reduce.ARMS:
            bank[arm] = {}
            for age in reduce.AGES:
                bank[arm][age] = {}
                for group in reduce.BANKS:
                    bank[arm][age][group] = {}
                    for host in reduce.HOSTS:
                        sign = 1 if host == "removed" else -1
                        z = torch.tensor([[1., -1., .5, -.5], [.5, 0., 1., -.5]], dtype=torch.bfloat16)
                        end_x = z + torch.tensor([sign * 2., 0., 0., 0.], dtype=torch.bfloat16)
                        end_u = z + torch.tensor([0., sign * .5, 0., 0.], dtype=torch.bfloat16)
                        if (arm, age, group, host) == ("top4-silu", 256, "W", "removed"):
                            failure = failures.get(i)
                            if failure == "zero":
                                end_u = z.clone()
                            if failure == "rounds-away":
                                end_u = z.clone()
                                end_u[0, 0] = 1. + 2 ** -7
                            if failure == "nan":
                                end_u = z.clone()
                                end_u[0, 0] = float("nan")
                            if failure == "equal":
                                end_u = end_x.clone()
                        items = {"stock": z, "x": end_x, "u": end_u}
                        bank[arm][age][group][host] = {k: t.unsqueeze(0) for k, t in items.items()} if shape_3d else items
        rows.append({"id": sha256(f"invented-article-{i}".encode()).hexdigest(),
                     "width": 3000 + i if i < 8 else 5000 + i, "banks": bank})
    return rows


def report(seed, failures, local=False, shape_3d=True):
    records = invented_records(failures=failures, shape_3d=shape_3d)
    private, safe = summarize.summarize_seed(records, seed, hidden=HIDDEN, within_state_minimum_diagnostic=local, **PINS)
    assert records[0]["banks"]["top4-linear"][64]["W"]["removed"]["stock"].flatten()[0] == 1
    return seed, private, reduce.fingerprint(private), safe, reduce.fingerprint(safe)


def main():
    torch.set_num_threads(1)
    one, two, three = (report(seed, failures, shape_3d=seed != 731221)
                       for seed, failures in zip(reduce.SEEDS, ({0: "zero", 9: "rounds-away"}, {},
                                                               {1: "nan", 15: "equal"}), strict=True))
    assert one[1]["rows"][0]["first_failure"]["reason"] == "zero_full_endpoint"
    assert one[1]["rows"][9]["accepted"] is False
    assert one[3]["first_failure_articles"]["zero_full_endpoint"] == 1
    assert three[1]["rows"][1]["first_failure"]["reason"] == "nonfinite_full_endpoint"
    assert three[1]["rows"][15]["accepted"] is True
    assert three[3]["technical_counts"]["x_u_candidate_words_identical"] >= 2
    assert sum(one[3]["feasible_by_band"].values()) == one[3]["feasible_articles"] == 14
    assert one[3]["represented_geometry"]["full_rms_x"]["n"] == 16 * 16
    assert abs(one[3]["represented_geometry"]["target_rms_high"]["max"] - .75 * .5) < 2e-15
    result = reduce.reduce_seed_reports([three, two, one], **PINS)
    assert result["joint_feasible_articles"] == 13 and result["joint_feasible_by_band"] == {"2k-4k": 6, "4k-8k": 7}
    assert result["geometry_advance"] is True
    assert result["joint_feasible_at_within_state_doses_by_state"] is None
    assert invented_records()[0]["id"].encode() not in reduce.canonical(result)
    assert b"rows" not in reduce.canonical(result)

    four = report(reduce.SEEDS[1], {2: "zero"})
    failed = reduce.reduce_seed_reports([one, four, three], **PINS)
    assert failed["joint_feasible_articles"] == 12 and failed["joint_feasible_by_band"]["2k-4k"] == 5
    assert failed["geometry_advance"] is False
    local = report(reduce.SEEDS[0], {0: "zero"}, local=True)
    bad = local[1]["rows"][0]
    assert not any(bad["at_common_doses_by_state"].values())
    assert sum(bad["at_within_state_doses_by_state"].values()) == 3
    assert local[3]["within_state_minimum_diagnostic_ran"] is True
    expect_failure(lambda: reduce.reduce_seed_reports([local, two, three], **PINS), "cross-fit-diagnostic-policy")

    damaged_private = deepcopy(one[1])
    damaged_private["rows"][0]["width"] += 1
    invalid_hash = (one[0], damaged_private, one[2], one[3], one[4])
    expect_failure(lambda: reduce.reduce_seed_reports([invalid_hash, two, three], **PINS), "seed-report-digest")
    signature = reduce.verify_order(damaged_private["rows"])
    damaged_private["roster_sha256"] = reduce.fingerprint(signature)
    changed_private = reduce.fingerprint(damaged_private)
    damaged_safe = dict(one[3], roster_sha256=damaged_private["roster_sha256"], private_sha256=changed_private)
    changed = (one[0], damaged_private, changed_private, damaged_safe, reduce.fingerprint(damaged_safe))
    expect_failure(lambda: reduce.reduce_seed_reports([changed, two, three], **PINS), "cross-fit-order-and-width-signature")
    malformed = invented_records()
    malformed[0]["banks"]["top4-linear"][64]["W"]["removed"]["stock"] = torch.zeros(2, 4)
    expect_failure(lambda: summarize.summarize_seed(malformed, reduce.SEEDS[0], hidden=HIDDEN, **PINS), "geometry-bf16-shape")
    expect_failure(lambda: summarize.summarize_seed([], reduce.SEEDS[0], hidden=HIDDEN,
                                                    **dict(PINS, helper_sha256="0" * 64)), "dose-helper-bytes")
    with TemporaryDirectory() as folder:
        output = Path(folder).resolve() / "invented.safe.json"
        assert reduce.write_once(output, result) == reduce.fingerprint(result)
        assert output.stat().st_mode & 0o777 == 0o600
        expect_failure(lambda: reduce.write_once(output, result))
    print(reduce.canonical({"generated_only": True, "three_fit_pass": result["joint_feasible_articles"],
                            "width_stop_kept": not failed["geometry_advance"], "passed": True}).decode().strip())


if __name__ == "__main__":
    main()
