"""Exercise signed mask admission, paired aggregation, and invented BF16 writes."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch


SCRIPTS = Path(__file__).resolve().parents[2]
if (SCRIPTS / "kam_live_token_factorial.py").is_file():
    sys.path[:0] = [str(SCRIPTS), str(SCRIPTS.parent),
                    str(SCRIPTS / "replay_inputs" / "live_token_even_intervention")]
from fixture_native_write_observation import observe
from kam_live_token_factorial import LiveTokenAdapter
from native_write_observation import ObserveNativeWrite
from qualify_evidence_token_masks import FROZEN, MASK_FILE, SAFE_FILE, STUDY as MASK_STUDY, encode, token_sha256
from run_weight_observation import (
    Aggregate, atomic_report, axis_canary, closed_scores, observe_pair, score_reference, source_masks, summarize_views,
)


def expect_error(action, label, error_type=ValueError):
    try:
        action()
    except error_type as error:
        assert label in str(error), str(error)
    else:
        raise AssertionError("an invalid generated input was admitted")


def bundled(directory, rows, *, bad_mask=False):
    directory.mkdir(mode=0o700)
    records = [{"ordinal": i, "token_count": len(row["ids"]), "token_sha256": token_sha256(row["ids"]),
                "earlier": [0], "gold": [1, 2]} for i, row in enumerate(rows)]
    if bad_mask:
        records[0]["gold"] = [0]
    mask = encode({"study": MASK_STUDY, "records": records}) + b"\n"
    mask_path = directory / MASK_FILE
    mask_path.write_bytes(mask)
    mask_path.chmod(0o600)
    safe = encode({"study": MASK_STUDY, "source_sha256": vars(FROZEN), "presentations": len(rows),
                   "questions": len(rows) // 2, "mask_sha256": sha256(mask).hexdigest(),
                   "exact_publisher_passages_and_both_token_orders": True}) + b"\n"
    (directory / SAFE_FILE).write_bytes(safe)
    return sha256(safe).hexdigest()


def fixture_inputs():
    return [{"id": "invented-publisher-" + cohort, "cohort": cohort, "expected": order,
             "ids": list(range(10 + c + order))} for c, cohort in enumerate(("linked", "unlinked"))
            for order in (0, 1)]


def check_inputs():
    rows = fixture_inputs()
    assert axis_canary(rows) == ((0, 3), (10, 12))
    with TemporaryDirectory(prefix="kam-weight-observation-fixture-") as temp:
        root = Path(temp)
        first, second = root / "a", root / "b"
        first_pin, second_pin = bundled(first, rows), bundled(second, rows)
        assert first_pin == second_pin
        masks, commitment = source_masks(first, first_pin, second, second_pin, rows)
        assert masks == [{"earlier": (0,), "gold": (1, 2)}] * 4
        assert commitment == sha256((first / MASK_FILE).read_bytes()).hexdigest()
        expect_error(lambda: source_masks(first, first_pin, first, first_pin, rows), "distinct")
        expect_error(lambda: source_masks(first, first_pin, second, second_pin, rows[::-1]), "exact input ordinal")
        expect_error(lambda: source_masks(first, "0" * 64, second, "0" * 64, rows), "SHA256")
        third, fourth = root / "c", root / "d"
        altered, altered_replay = bundled(third, rows, bad_mask=True), bundled(fourth, rows, bad_mask=True)
        expect_error(lambda: source_masks(third, altered, fourth, altered_replay, rows), "intersect")
        (second / MASK_FILE).chmod(0o644)
        expect_error(lambda: source_masks(first, first_pin, second, second_pin, rows), "owner-only")
        output = root / "aggregate.safe.json"
        aggregate = {"count": 4, "commitment": commitment}
        atomic_report(output, aggregate)
        assert json.loads(output.read_bytes()) == aggregate and output.stat().st_mode & 0o777 == 0o600
        expect_error(lambda: atomic_report(output, {}), "File exists", FileExistsError)
        assert json.loads(output.read_bytes()) == aggregate
        assert not list(root.glob(".weight-observation-*"))
    reference = [{key: row[key] for key in ("id", "cohort", "expected")}
                 | {"margin": .75, "correct": row["expected"] == 1} for row in rows]
    assert closed_scores(reference, rows) is reference
    expect_error(lambda: closed_scores(reference[::-1], rows), "fixed input roster")
    score_reference(torch.tensor([[.25, 1.]]), rows[0], reference[0])
    expect_error(lambda: score_reference(torch.tensor([[.25, 1.25]]), rows[0], reference[0]), "original signed score")
    return masks


def check_pair_metrics(masks):
    torch.manual_seed(13)
    adapter = LiveTokenAdapter(24, "top4-silu", 781031).eval().bfloat16()
    adapter.query_out.weight.copy_(torch.randn_like(adapter.query_out.weight) * .25)
    adapter.up.weight.copy_(torch.randn_like(adapter.up.weight) * .25)
    observer = ObserveNativeWrite(adapter)
    aggregate = Aggregate()
    rows = fixture_inputs()
    differing_heads = 0
    for row, mask in zip(rows, masks, strict=True):
        inputs = torch.randn(1, len(row["ids"]), 24).bfloat16()
        stock, _ = observe(adapter, observer, inputs, "stock", autocast=False)
        changed, _ = observe(adapter, observer, inputs, "odd", autocast=False)
        heads, composed = observe_pair(stock, changed, mask)
        assert len(heads) == 4 and all(head["earlier_source_available"] for head in heads)
        assert all(head["gold_source_available"] for head in heads)
        differing_heads += sum(not head["stable"] for head in heads)
        for head in heads:
            assert sum(value for name, value in head.items()
                       if name.startswith("gold_restoration_") and name.endswith((
                           "empty_support", "group_absent", "complement_absent", "degenerate_mass",
                           "target_outside_total", "zero_dose", "rounded_unchanged",
                           "unrepresentable_support", "applied",
                       ))) == 1
            if head["stable"]:
                assert head["membership_under_edited_read_delta_norm"] == 0
                assert head["membership_under_stock_read_delta_norm"] == 0
        assert composed["gold_restoration_residual_delta_norm"] >= 0
        same_heads, same_composed = observe_pair(stock, stock, mask)
        assert all(head["stable"] and head["read_delta_norm"] == 0 for head in same_heads)
        assert same_composed["total_residual_delta_norm"] == 0
        aggregate.observe(row, (heads, composed))
    assert differing_heads > 0
    outcome = aggregate.summary(2)
    assert outcome["all"]["heads"]["0"]["full"]["presentations"] == 4
    assert outcome["linked"]["issued_write_and_residual"]["full"]["questions"] == 1
    assert "invented-publisher" not in json.dumps(outcome)
    expect_error(lambda: aggregate.observe(rows[0], None), "twice")
    control = [[{"stable": 1., "value": 2.}, {"stable": 1., "value": 6.}],
               [{"stable": 0., "value": 9.}, {"stable": 1., "value": 16.}]]
    result = summarize_views(control, True)
    assert result["presentations"] == 3 and result["questions_with_both_orders"] == 1
    assert result["question_mean"]["value"] == 10


if __name__ == "__main__":
    torch.set_num_threads(1)
    tags = check_inputs()
    with torch.inference_mode():
        check_pair_metrics(tags)
    print("Generated HotpotQA signed inputs, native BF16 writes, paired aggregates and no-overwrite output passed.")
