"""Invented exact cube statistics, authority and score-validation fixtures."""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from itertools import permutations, product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import cube_statistics as stats
import reduce_component_cube as grade


PIN = "a" * 64
REVIEW = "b" * 64
LINEAGE = dict.fromkeys(grade.setup.LINKAGE_FIELDS, PIN)


def reject(fn, expected):
    try:
        fn()
    except ValueError as error:
        assert expected in str(error), str(error)
    else:
        raise AssertionError("an invented invalid case was accepted")


def construct(h_gain=0., x_gain=0., u_gain=0., hx=0., xu=0., count=4):
    values = np.empty((count, 3, 2, 2, 2), dtype=np.float64)
    for h, x, u in product(range(2), repeat=3):
        values[:, :, h, x, u] = -4. + h_gain * h + x_gain * x + u_gain * u + hx * h * x + xu * x * u
    return values


def independent_paths(value):
    splits = np.zeros(3, dtype=np.float64)
    for order in permutations(range(3)):
        before = (0, 0, 0)
        for coordinate in order:
            after = list(before)
            after[coordinate] = 1
            after = tuple(after)
            splits[coordinate] += value[after] - value[before]
            before = after
    return splits / 6.


def pure_calculation():
    y = construct(h_gain=.25, x_gain=.25, u_gain=.125)
    observed = stats.raw_contrasts(y)
    np.testing.assert_allclose([observed["allocation"][f][0, 0] for f in stats.FACTORS], [.25, .25, .125])
    result = stats.analyze({"mean": y, "first": y * .5, "summed": y * 3})
    assert result["decision"]["both_material"] and result["decision"]["dominance"] == "X"
    assert result["measures"]["mean"]["whole_row_transport_by_host"]["removed"]["mean"] == .375
    assert result["measures"]["first"]["allocation"]["U"]["mean"] == .0625
    assert result["measures"]["summed"]["allocation"]["X"]["mean"] == .75
    assert result["primary"]["simultaneous_radius"] == 0.

    reversed_roles = stats.analyze(dict.fromkeys(("mean", "first", "summed"), y.swapaxes(-1, -2)))
    assert reversed_roles["decision"]["dominance"] == "U"
    synergy = stats.analyze(dict.fromkeys(("mean", "first", "summed"), construct(h_gain=.25, xu=.5)))
    assert synergy["decision"]["both_material"] and synergy["decision"]["dominance"] == "unresolved"
    assert synergy["measures"]["mean"]["host_interaction"]["sham"]["mean"] == .5

    neutral = stats.analyze(dict.fromkeys(("mean", "first", "summed"), construct(h_gain=.5, x_gain=.25, hx=-.5)))
    paths = neutral["measures"]["mean"]["endpoint_transport"]["X"]
    assert paths["acquisition"]["mean"] == .25 and paths["loss"]["mean"] == -.25
    assert paths["signed_transport"]["mean"] == 0. and paths["world_neutral_drift"]["mean"] == .25
    assert neutral["decision"]["branch_decisions"]["X"] == "practically_equivalent_to_zero"

    raw = -np.random.Generator(np.random.PCG64(77)).uniform(0., 5., (9, 3, 2, 2, 2))
    calculated = stats.raw_contrasts(raw)
    for i, j in product(range(9), range(3)):
        np.testing.assert_allclose([calculated["allocation"][f][i, j] for f in stats.FACTORS], independent_paths(raw[i, j]))
    draws = stats.article_draws(len(raw))
    simultaneous = stats.simultaneous_primary(calculated, draws)
    per_article = np.column_stack([calculated["allocation"][key].mean(axis=1) for key in simultaneous["family"]])
    comparison = np.quantile(np.max(np.abs(per_article[draws].mean(axis=1) - per_article.mean(axis=0)), axis=1), .95)
    assert simultaneous["simultaneous_radius"] == comparison and comparison > 0.
    reject(lambda: stats.raw_contrasts(raw[..., :1]), "article/fit/host/X/U")
    low_stock = stats.analyze(dict.fromkeys(("mean", "first", "summed"), construct(h_gain=-.25, x_gain=.25)))
    assert not low_stock["decision"]["stock_gate_passed"] and low_stock["decision"]["dominance"] == "unresolved"

    def record(mean, bounds, third=None):
        vals = [mean, mean, mean if third is None else third]
        return {"mean": mean, "simultaneous_ci95": bounds, "by_fit": dict(zip(map(str, stats.FITS), vals, strict=True))}
    stock = {"mean": .25, "pointwise_ci95": [.20, .30], "by_fit": dict.fromkeys(map(str, stats.FITS), .25)}
    primary = {"estimates": {"X": record(.20, [.15, .25]), "U": record(0., [-.05, .04]),
                             "X_minus_U": record(.20, [.05, .25])}}
    exact_boundary = stats.decision(stock, primary)
    assert exact_boundary["dominance"] == "unresolved" and exact_boundary["branch_decisions"]["U"] == "unresolved"
    primary["estimates"]["X_minus_U"] = record(.20, [.051, .25], third=-.01)
    assert stats.decision(stock, primary)["dominance"] == "unresolved"


def imagined_wire():
    result = []
    for index in range(grade.ARTICLES):
        width = 2050 if index < 26 else 4100
        # The owner grader derives lengths and verifies a plan receiver at this stage.
        # The original admit_wire performs native source capsule checks separately.
        result.append({"id": f"{index:064x}", "prompt_width": width, "receiver": 12, "target": [10, 11]})
    return result


def synthetic_authority():
    checkpoints = {arm: {str(age): "c" * 64 for age in grade.gate.AGES} for arm in grade.gate.ARMS}
    original = {}
    for i, seed in enumerate(grade.gate.SEEDS):
        original[str(seed)] = {"job_id": str(10 + i), "canary_job_id": str(20 + i), "execution_sha256": "d" * 64,
                               "canary_sha256": "e" * 64, "native_rows_sha256": "f" * 64,
                               "checkpoints_sha256": checkpoints}
    prior = {"fit_receipts": original, "source_articles": grade.ARTICLES,
             "physical": {"admitted_articles": 11, "passed": False}, "continuation_authorized": False}
    authority = {"fits": {str(seed): {arm: {"checkpoints": checkpoints[arm]} for arm in grade.gate.ARMS}
                          for seed in grade.gate.SEEDS}}
    return (*grade.fit_inventory(prior, authority), authority)


def measures(value, length):
    return {"mean": value, "first": value, "summed": value * length}


def fake_plan(rows, plan_meta, scores):
    width = grade.worker.HIDDEN
    x0 = torch.zeros(width, dtype=torch.bfloat16)
    x1 = x0.clone()
    u0, u1 = x0.clone(), x0.clone()
    x1[0], u1[1] = 1., 2.
    outgoing = dict(zip(grade.CORNERS, (x0 + u0, x0 + u1, x1 + u0, x1 + u1), strict=True))
    plan = []
    for index, row in enumerate(rows):
        length = len(row["target"])
        turns = row["prompt_width"] + length - 1
        layout = ([1, turns, width], [turns * width, width, 1], 0, "torch.bfloat16", "cuda:0")
        stock = {host: {**measures(float(scores[index, h, h, h]), length), "layout": layout,
                        "incoming": x, "up": u, "outgoing": outgoing[grade.HOST_CORNERS[host]]}
                 for h, (host, x, u) in enumerate(zip(grade.HOSTS, (x0, x1), (u0, u1), strict=True))}
        plan.append({"id": row["id"], "receiver": row["receiver"], "stock": stock, "outgoing": outgoing})
    return {**plan_meta, "rows": plan}


def score_tape(rows, values, head, preflight_sha, plan_sha):
    return {"study": grade.worker.TAPE, "seed": head["seed"], "arm": grade.setup.ARM, "age": grade.setup.AGE,
            "protocol_sha256": LINEAGE["protocol_sha256"], "wire_sha256": LINEAGE["wire_sha256"],
            "preflight_sha256": preflight_sha, "plan_sha256": plan_sha,
            "rows": [{"id": row["id"], "hosts": {
                host: {key: measures(float(value[h, x, u]), len(row["target"]))
                       for key, (x, u) in zip(grade.CORNERS, product(range(2), repeat=2), strict=True)}
                for h, host in enumerate(grade.HOSTS)}} for row, value in zip(rows, values, strict=True)]}


def seal_executions(root, rows, fits, values):
    headers, pins = {}, {}
    for i, seed in enumerate(grade.gate.SEEDS):
        headers[seed] = grade.plan_lineage(LINEAGE, seed, fits[str(seed)])
        path = root / f"cube-plan-{seed}.private.pt"
        torch.save(fake_plan(rows, headers[seed], values[:, i]), path)
        pins[str(seed)] = sha256(path.read_bytes()).hexdigest()
    preflight = {"study": grade.setup.STUDY, **LINEAGE, "arm": grade.setup.ARM, "age": grade.setup.AGE,
                 "articles": len(rows), "original_stock_receipts": fits, "physical_recombinations_finite": True,
                 "physical_eligibility_filter_used": False, "continuation_authorized": True, "edit_continuations_run": False,
                 "focal_stock": grade.setup.focal_stock_gate(values[:, :, 1, 1, 1] - values[:, :, 0, 0, 0]),
                 "all_archive_states": {"cells": len(rows) * 12}, "focal_states": {"cells": len(rows) * 3}, "plan_sha256": pins}
    source = root / "preflight.safe.json"
    grade.native.write_once(source, preflight)
    preflight_sha = sha256(source.read_bytes()).hexdigest()
    specs = []
    for i, seed in enumerate(grade.gate.SEEDS):
        shared = grade.header_for(headers[seed], preflight_sha, pins[str(seed)])
        jobs = str(30 + i), str(40 + i)
        # Exercise the actual worker serialization, including score host rotation-insensitive mappings.
        grade.worker.publish(root / f"cube-canary-{seed}",
                             {**shared, "phase": "canary", "job_id": jobs[0], "canary_sha256": None}, 2)
        canary_sha = sha256((root / f"cube-canary-{seed}" / "execution.safe.json").read_bytes()).hexdigest()
        tape = score_tape(rows, values[:, i], headers[seed], preflight_sha, pins[str(seed)])
        grade.worker.publish(root / f"cube-{seed}",
                             {**shared, "phase": "cube", "job_id": jobs[1], "canary_sha256": canary_sha}, len(rows), tape["rows"])
        cube_sha = sha256((root / f"cube-{seed}" / "execution.safe.json").read_bytes()).hexdigest()
        specs.append((str(seed), cube_sha, jobs[1], canary_sha, jobs[0]))
    return preflight, source, preflight_sha, specs


def sealed_fixture():
    rows = imagined_wire()
    assert grade.source_geometry(rows)["by_width_band"] == {"2k-4k": 26, "4k-8k": 26}
    fits, jobs, _ = synthetic_authority()
    values = construct(.25, .25, .125, count=len(rows))
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        preflight, source, pin, refs = seal_executions(root, rows, fits, values)
        grade.admit_preflight(preflight, LINEAGE, fits)
        archives, headers, raw_scores, _ = grade.load_archives(root, source, preflight, pin, LINEAGE, fits, jobs, refs)
        plans = {seed: torch.load(BytesIO(raw), weights_only=True, map_location="cpu") for seed, raw in archives.items()}
        decoded = {seed: grade.worker.decode_plan(plan, rows, headers[seed]) for seed, plan in plans.items()}
        tapes = {seed: json.loads(raw) for seed, raw in raw_scores.items()}
        built = grade.materialize_scores(tapes, decoded, rows, LINEAGE, preflight, pin)
        np.testing.assert_equal(values, built["mean"])
        released = stats.analyze(built)
        assert released["decision"]["dominance"] == "X" and not any(row["id"] in json.dumps(released) for row in rows)

        seed = grade.gate.SEEDS[0]
        bad = deepcopy(tapes)
        bad[seed]["rows"] = bad[seed]["rows"][1:] + bad[seed]["rows"][:1]
        reject(lambda: grade.materialize_scores(bad, decoded, rows, LINEAGE, preflight, pin), "exact source article")
        bad = deepcopy(tapes)
        diagonal = bad[seed]["rows"][0]["hosts"]["removed"]["RR"]
        diagonal.update(measures(float(diagonal["mean"] + .125), 2))
        reject(lambda: grade.materialize_scores(bad, decoded, rows, LINEAGE, preflight, pin), "diagonal stock")
        bad = deepcopy(tapes)
        bad[seed]["rows"][0]["hosts"]["removed"]["RS"]["summed"] += .25
        reject(lambda: grade.materialize_scores(bad, decoded, rows, LINEAGE, preflight, pin), "verified answer length")
        forged = {**plans[seed], "stock_execution_sha256": REVIEW}
        reject(lambda: grade.worker.decode_plan(forged, rows, headers[seed]), "plan lineage")
        changed = root / f"cube-{grade.gate.SEEDS[-1]}" / "cube-scores.private.json"
        changed.write_bytes(changed.read_bytes() + b"x")
        reject(lambda: grade.load_archives(root, source, preflight, pin, LINEAGE, fits, jobs, refs), "SHA-256 commitment")


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    pure_calculation()
    sealed_fixture()
    print("Invented exact Shapley, interactions, neutral drift, simultaneous intervals and complete sealed cube passed.")
