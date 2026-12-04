"""Exercise technical-only calibrated replay using generated grouped-query model words."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from fixture_fixed_route_attention import CASE, SHAPE, DummyDispatch, model_fixture, model_forward, reject

ORACLE = Path(__file__).resolve().parent.parent
sys.path.extend(str(ORACLE / name) for name in ("wikisql_band_source_specificity", "wikisql_layer_band_development",
                "wikisql_edge_bundle", "wikisql_fallback", "wikisql_circuit_geometry", "wikisql_residual_patch"))
sys.path.append(str(ORACLE.parent / "wikisql_held_edge_source"))
import run_calibrated_donor_fidelity as worker
from native_intervene import raw_margins


def bf16(rows):
    return torch.tensor(rows, dtype=torch.bfloat16)


def check_rows():
    base = bf16([[[1., 0., 0., 0.], [1., 0., 0., 0.], [0., 0., 0., 0.], [1., 0., 0., 0.]]])
    donor = bf16([[[2., 1., 0., 0.], [2., 0., 0., 0.], [0., 1., 0., 0.], [1., 0., 0., 0.]]])
    edit, audit = worker.calibrated_control(base, donor, layer=8, receiver=6)
    assert audit["receiver_rows"] == 4 and audit["nonzero_rows"] == 3
    assert audit["parallel_rows"] == 1 and audit["zero_rows"] == 1 and audit["failed_rows"] == 0
    assert audit["rotatable_rows"] == audit["executed_rows"] == audit["direction_matched_rows"] == 2
    assert audit["both_norms_matched_rows"] == 3
    assert worker.fixed.same_words(edit[:, 1], donor[:, 1]) and worker.fixed.same_words(edit[:, 3], base[:, 3])

    # A two-coordinate nonparallel row has no plane perpendicular to both
    # directions. It stays at the exact base and remains in the denominator.
    failed, diagnosis = worker.calibrated_control(base[:, :1, :2], donor[:, :1, :2], layer=8, receiver=6)
    assert worker.fixed.same_words(failed, base[:, :1, :2]) and diagnosis["failed_rows"] == diagnosis["nonzero_rows"] == 1
    assert not diagnosis["both_norms_matched_rows"] and not diagnosis["direction_matched_rows"]
    aggregate = worker.FidelityCounts()
    for data in (audit, diagnosis):
        aggregate.add(data["method_strata"])
    totals = aggregate.summary()
    assert totals["counts"]["receiver_rows"] == 5 and totals["counts"]["nonzero_rows"] == 4
    assert totals["counts"]["failed_rows"] == 1 and totals["counts"]["both_norms_matched_rows"] == 3
    assert totals["rates_over_nonzero_rows"]["both_norms_matched_fraction"] == .75
    assert totals["method_strata"]["failed"]["measurements"]["sham_changed_coordinates"] == {
        "count": 1, "mean": 0., "minimum": 0., "maximum": 0.}
    issued, report = worker.calibration.calibrate_bf16_sham(base, donor, layer=8, receiver=6)
    corrupt = report | {"both_norms_matched": ~report["both_norms_matched"]}
    reject(lambda: worker.verify_report_words(base, donor, issued, corrupt), "independent represented recheck")
    corrupt = report | {"shared_changed_coordinates": report["shared_changed_coordinates"] + 1}
    reject(lambda: worker.verify_report_words(base, donor, issued, corrupt), "support audit disagrees")


def check_replay():
    model, before, changed = model_fixture()
    third = before.clone()
    third[:, [1, 3]] -= .5
    inputs = (before, changed, third)
    case = CASE | {"eligible": True, "worlds": [[[i, *([0] * 8)] for _ in range(2)] for i in range(3)]}
    satellite = case | {"id": "generated-ineligible", "eligible": False}
    hook = worker.fixed.attention_type(DummyDispatch, head_layout=SHAPE, directional_control=worker.calibrated_control)(model)
    projected, no_readout = [], []

    def infer(tokens, mask):
        assert mask.all() and hook._mode != "sham"
        projected.append(hook._mode)
        hidden, _ = model_forward(model, inputs[int(tokens[0, 0])], hook if hook.hooked else None)
        return hidden[:, -1, :2].float()

    def advance(tokens, mask):
        assert mask.all() and hook._mode == "sham"
        no_readout.append(True)
        model_forward(model, inputs[int(tokens[0, 0])], hook)

    _, archived = worker.original.stock.held.clean_reference((case, satellite), infer, raw_margins,
                                                            nullcontext, "cpu")
    histories = [[worker.original.stock.development.signed_margin_words(pair) for pair in record["worlds"]]
                 for record in archived]
    projected.clear()
    summary = worker.replay((case, satellite), histories, infer, advance, hook, raw_margins,
                            worker.fixed.same_words, nullcontext, "cpu")
    assert projected == [None] * 6 + ["capture"] * 3 + ["self"] * 3
    assert len(no_readout) == 6
    assert summary["stock_components"] == 2 and summary["eligible_components"] == 1
    assert summary["ordered_off_diagonal_cells"] == 6 and summary["counts"]["receiver_rows"] == 6 * 8 * 2 * 3

    receipt = worker.make_receipt(summary, phase="canary", seed=worker.SEEDS[0], index=0, job="100", pins={})
    raw = json.dumps(receipt, allow_nan=False)
    forbidden = ('"records"', '"id"', '"worlds"', '"margins"', '"roles"', '"role"', '"treatment"',
                 '"true"', '"decision"', '"effect"', "invented", "generated-ineligible")
    assert not any(key in raw for key in forbidden)
    reject(lambda: worker.replay((case, satellite), [histories[1][:2] + [(b"x", b"y")], histories[0]],
                                 infer, advance, hook, raw_margins, worker.fixed.same_words, nullcontext, "cpu"),
           "changed archived answer margin words")
    assert not hook.hooked

    dummy = [case | {"width": 70}, case | {"width": 200}, case | {"width": 100}, satellite | {"width": 1}]
    chosen, references = worker.select_canary(dummy, list(range(4)))
    assert [row["width"] for row in chosen] == [70, 200] and references == [0, 1]


def check_callback():
    # Allow an independently registered direction, but retain native BF16
    # behavior with no injection and reject a noncallable injection.
    injected = worker.fixed.attention_type(DummyDispatch, head_layout=SHAPE,
                                          directional_control=worker.calibrated_control)
    assert injected is not None
    reject(lambda: worker.fixed.attention_type(DummyDispatch, directional_control=None),
           "must be callable", TypeError)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        check_rows()
        check_replay()
        check_callback()
    print("Verified generated calibrated BF16 counts, all ordered donors, and a receipt without treatment readout.")
