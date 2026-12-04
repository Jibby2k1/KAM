"""Invented fixtures for the centered-write geometry and score-free owner aggregation."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import feasibility as owner
import tangent_geometry as tangent
from up_exchange import RowWrite


def reject(fn, words):
    try:
        fn()
    except ValueError as problem:
        assert words in str(problem), str(problem)
    else:
        raise AssertionError("a fabricated invalid observation was accepted")


def stock(incoming, up):
    x, u = (torch.as_tensor(values, dtype=torch.bfloat16) for values in (incoming, up))
    return RowWrite(0, 1, (), x, u, u, x + u, 0.)


def donor(values):
    return torch.as_tensor(values, dtype=torch.bfloat16)


def physical_fixture():
    gaussian = torch.tensor([1., 1., 1., 0.], dtype=torch.float64)
    base = stock([0., 0., 0., 0.], [100., 0., 0., 0.])
    removed, sham = donor([100., 0., 0., 0.]), donor([100., 4., 0., 0.])
    direction, why = tangent.unit_tangents(base.outgoing, removed, sham, gaussian)
    assert why is None
    radial, evidence, control, cap = direction
    assert torch.equal(radial, torch.tensor([1., 0., 0., 0.], dtype=torch.float64))
    assert torch.equal(evidence, torch.tensor([0., 1., 0., 0.], dtype=torch.float64))
    assert torch.equal(control, torch.tensor([0., 0., 1., 0.], dtype=torch.float64)) and cap == 2.
    target, results = tangent.measure_article([(base, removed, sham)] * 12, gaussian)
    assert target == 1. and all(all(owner.cell_flags(row).values()) for row in results)
    assert all(row["metrics"]["max_midpoint_ratio"] == 0. for row in results)

    collinear = tangent.measure_cell(base, removed, donor([104., 0., 0., 0.]), gaussian, 1.)
    assert collinear == {"reason": "unresolved_evidence_tangent"}
    missing_z = tangent.measure_cell(base, removed, sham, torch.ones(4, dtype=torch.float64) * radial, 1.)
    assert missing_z == {"reason": "unresolved_control_tangent"}
    zero_base = stock([0., 0., 0., 0.], [0., 0., 0., 0.])
    zero, results = tangent.measure_article([(zero_base, removed, sham)] * 12, gaussian)
    assert zero is None and all(row == {"reason": "zero_native_write"} for row in results)
    assert tangent.measure_cell(zero_base, removed, sham, gaussian, 1.) == {"reason": "zero_outgoing_reference"}
    assert tangent.measure_cell(base, removed, sham, gaussian, 3.) == {"reason": "insufficient_tangent_cap"}

    asymmetric = stock([0., -128., 0., 0.], [1., 128., 0., 0.])
    cell = tangent.measure_cell(asymmetric, donor([0., 0., 0., 0.]), donor([0., 4., 0., 0.]), gaussian, 1.28)
    assert not cell["checks"]["norms"] and not cell["checks"]["midpoint"]
    assert cell["checks"]["direction"] and cell["checks"]["radial"] and cell["all_brackets_reached"]
    assert cell["metrics"]["max_midpoint_ratio"] > .10
    poorly_bracketed = tangent.measure_cell(asymmetric, donor([0., 0., 0., 0.]), donor([0., 1.25, 0., 0.]), gaussian, .60)
    assert poorly_bracketed["reason"] is None and not owner.cell_flags(poorly_bracketed)["all_brackets_reached"]

    pin = owner.PROTOCOL_SHA256
    expected = tangent.article_gaussian(pin, "0" * 64, 4096)
    assert expected.dtype == torch.float64 and torch.equal(expected, tangent.article_gaussian(pin, "0" * 64, 4096))
    assert not torch.equal(expected, tangent.article_gaussian(pin, "1" * 64, 4096))


class ForbiddenScore:
    def __eq__(self, value):
        raise AssertionError("score field was consulted")

    def __bool__(self):
        raise AssertionError("score field was consulted")

    def __float__(self):
        raise AssertionError("score field was consulted")


def generated_captures(rows):
    x = torch.zeros(owner.HIDDEN, dtype=torch.bfloat16)
    u = x.clone()
    u[0] = 100.
    records = []
    for arm, age, row in product(owner.gate.ARMS, owner.gate.AGES, rows):
        turns = row["prompt_width"]
        layout = ([1, turns, owner.HIDDEN], [turns * owner.HIDDEN, owner.HIDDEN, 1], 0, "torch.bfloat16", "cuda:0")
        block = dict.fromkeys(owner.old.METRICS, ForbiddenScore())
        block.update(incoming=x, up=u, outgoing=u, layout=layout)
        records.append({"id": row["id"], "arm": arm, "age": age, "worlds": dict.fromkeys(owner.gate.STOCK_WORLDS, block)})
    return records


def capture_and_count_fixture():
    rows = [{"id": f"{i:064x}", "prompt_width": 2050 if i < 26 else 4190,
             "receiver": 12, "target": [10]} for i in range(52)]
    records = generated_captures(rows)
    assert len(owner.cells_for_fit(records, rows)) == 4 * len(rows)
    reject(lambda: owner.cells_for_fit(records[1:] + records[:1], rows), "exact arm")
    block = records[0]["worlds"]["intact"]
    invalid = {**block, "outgoing": torch.zeros(owner.HIDDEN, dtype=torch.bfloat16)}
    reject(lambda: owner.read_capture(invalid, 12, rows[0]["prompt_width"]), "native addition")

    old = owner.measure_article
    counter = 0

    def scripted_geometry(_cells, _g):
        nonlocal counter
        i = counter
        counter += 1
        good = {"reason": None, "checks": dict.fromkeys(tangent.CHECKS, True), "metrics": {"max_midpoint_ratio": 0.},
                "all_brackets_reached": True}
        if i in tuple(range(12)) + tuple(range(26, 38)):
            return 1., [good] * 12
        if i == 12:
            chosen = {**good, "all_brackets_reached": False}
        else:
            chosen = {**good, "checks": {**good["checks"], "direction": False, "midpoint": False}}
        return 1., [good] * 11 + [chosen]

    try:
        owner.measure_article = scripted_geometry
        result = owner.assess(rows, dict.fromkeys(owner.gate.SEEDS, records), owner.PROTOCOL_SHA256)
    finally:
        owner.measure_article = old
    assert result["geometry"]["admitted_articles"] == 24 and result["geometry"]["passed"]
    assert result["geometry"]["admitted_by_band"] == {"2k-4k": 12, "4k-8k": 12}
    assert result["represented_cell_failures"]["cap_does_not_reach_target"] == 1
    assert result["represented_cell_failures"]["direction"] == result["represented_cell_failures"]["midpoint"] == 27
    assert sum(result["article_first_failures"].values()) == len(rows)
    assert not any(row["id"] in json.dumps(result, allow_nan=False) for row in rows)

    previous = {"study": owner.old.STUDY, "source_articles": len(rows), "development_only": True,
                "continuation_authorized": False, "edit_continuations_run": False, "native_stock_score": ForbiddenScore(),
                "physical": {"passed": False, "admitted_articles": 11, "admitted_by_band": {"2k-4k": 5, "4k-8k": 6}}}
    assert owner.admit_prior(previous, {}, rows)["physical_admitted_articles"] == 11
    reject(lambda: owner.admit_prior({**previous, "continuation_authorized": True}, {}, rows), "previously stopped")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "fabricated"
        payload = b"sealed fabricated capture"
        path.write_bytes(payload)
        path.chmod(0o600)
        pin = sha256(payload).hexdigest()
        assert owner.native.signed(path, pin, private=True) == payload
        path.write_bytes(payload + b"x")
        reject(lambda: owner.native.signed(path, pin, private=True), "SHA-256 commitment")


if __name__ == "__main__":
    torch.set_num_threads(1)
    physical_fixture()
    capture_and_count_fixture()
    print("Invented centered/nonzero, collinear, asymmetric BF16, unreached cap, exact stock linkage and 52-article counts passed.")
