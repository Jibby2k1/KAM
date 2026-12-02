"""Generated CPU and aggregate controls for E236 one-factor isolation."""

from argparse import ArgumentParser
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from common import require, write
from layout_e236 import Work, address, bit_rows, original_work, paired_wall, raw_comparison, rot, summary_for_factor, width_promotions
from reader import prepare_batch, synthetic
import serve_e236 as serving


def design_fixture():
    total = 11
    group = {64: [], 128: []}
    canonical_rows = []
    for i in range(total):
        for v in (0, 1):
            # One view changes ceiling, one view matches. Group only by source lengths.
            width = 128 if (i + v) % 6 == 0 else 64
            context = [50 + i] * (width - 4)
            row = {"id": i, "view": v, "context": context, "keep": list(range(2, width-4, 3)) + [width-5]}
            canonical_rows.append(row)
            group[width].append(row)
    work, widths = original_work(group, total, 8)
    promoted_count = 0
    many = one = tail = moved = 0
    for u in work:
        other, restore = rot(u, 3)
        recovered = [other.rows[j] for j in restore]
        moved += sum(j != k for j, k in enumerate(restore))
        require(recovered == list(u.rows) and other.width == u.width and len(other.rows) == len(u.rows),
                "row placement control changes request multiset or physical shape")
        for alt, positions in width_promotions(u, widths):
            require(alt.width > u.width and alt.rows is u.rows and min(positions) >= 0
                    and max(positions) < len(u.rows), "promotion changes native rows or consumes bad positions")
            promoted_count += len(positions)
        if len(u.rows) == 8:
            down = Work(u.width, u.rows[:1])
            up = Work(u.width, u.rows + u.rows)
            require(down.rows[0] is u.rows[0] and up.rows[:8] == u.rows and down.width == up.width == u.width,
                    "B1 crop or B16 append moves original position")
            many += len(u.rows)
            one += 1
        else:
            tail += len(u.rows)
    require(sum(map(len, group.values())) == 22 and tail > 0 and promoted_count > 0 and many == one * 8,
            "missing generated factor or short tail")
    return group, work, widths, promoted_count, one, many, tail, moved


def identity_fixture(result, lock):
    group, work, widths, eligible_width, one, many, _, moved = result
    base = {address(row): np.asarray([3 + row["id"] / 10, 1 + row["view"] / 10], dtype=np.float32)
            for group_rows in group.values() for row in group_rows}
    temporal = SimpleNamespace(torch=None)
    calls = Counter()

    def fake_readout(_decoder, task, _pad, _labels, _events, optimized=False):
        calls[task.width, len(task.rows), optimized] += 1
        rows = []
        for row in task.rows:
            pair = address(row)
            # Generated warm paths have different tags, and none uses external native rows.
            raw = base.get(pair, [2.0, 1.0])
            rows.append(raw)
        return np.asarray(rows, dtype=np.float32), (.12 if optimized else .20, .08)

    with patch.object(serving, "readout", fake_readout), patch.object(serving, "limits_check"), patch.object(serving, "guard"):
        rt, tp = serving.native_factors(temporal, work, widths, base, 0, [362, 426], lock, 0., None)
        ref, compare = serving.baseline_replay(temporal, work, base, 0, [362, 426], lock, 0., None)
    expect = dict(padding_width_only=eligible_width, batch_B8_to_B1=one, batch_B8_to_B16=many,
                  row_placement_only=moved, full_only_assembly=len(base))
    require(all(rt[k]["treated_views"]["exact_two_column_bitwise_matches"] == v
                and rt[k]["treated_views"]["compared"] == v for k, v in expect.items()), "generated scope or map counts differ")
    require("all_case_mirror_pool_using_original_fallback" not in rt["batch_B8_to_B1"]
            and all(r["all_case_mirror_pool_using_original_fallback"]["compared"] == 11
                    for k, r in rt.items() if k != "batch_B8_to_B1")
            and compare["exact_two_column_bitwise_matches"] == len(ref) == len(base)
            and tp["candidate_label_columns_held_exact"] and tp["material_safe_assembly_speedup"],
            "scope, original baseline or paired exact/speed disposition changed")
    return expect


def mask_and_nll_checks(lock):
    import torch
    torch.set_num_threads(1)
    for width, count in ((64, 1), (64, 8), (128, 16), (192, 6)):
        rows = synthetic(count, width, 9716 + width + count)
        require(serving.geometry_equal(torch, rows, width, 0, "cpu", [362, 426]), "explicit full mask changed")
        a = prepare_batch(torch, rows, width, 0, "cpu", [362, 426])
        b = serving.full_only_builder(torch, rows, width, 0, "cpu", [362, 426])
        require(not torch.equal(a.local_keys, b.local_keys), "generated auxiliary-mask difference absent")
    z = np.asarray([[0.0, 0.0], [2.0, 1.0], [5.0, 4.0]])
    alternative = (np.asarray([[-0.0, 0.0], [3.0, 2.0], [5.0, 4.01]]))
    raw = raw_comparison(z, alternative, lock)
    require(raw["exact_two_column_bitwise_matches"] == 0 and raw["exact_margin_matches"] == 2
            and raw["decision_sign_or_tie_changes"] == 0 and raw["practical_threshold_passed"]
            and not bool(bit_rows(z[:1], alternative[:1])[0]), "column invariance, logit shift and finite signed zero disagree")
    require(summary_for_factor({(0, 0): [1.0, 0], (0, 1): [0.0, 1.0]}, {}, lock)["treated_views"]["eligible"] is False,
            "empty width intersection was counted as evidence")
    slow = [[(.1, .09), (.2, .19)], [(.1, .09), (.2, .19)], [(.1, .09), (.2, .19)]]
    rs = paired_wall([slow, slow], lock)
    require(rs["host"]["paired_median_saving"] == -1 and not rs["host"]["p95_no_regression"],
            "host p95 regression adverse control changed")
    faster = [[(.20, .19), (.10, .09)] for _ in range(lock["full_assembly_repeats"])]
    for units, wanted in (([slow, slow], False), ([faster, faster], True)):
        timing = paired_wall(units, lock)
        host = timing["host"]
        material = host["p95_no_regression"] and host["paired_work_unit_conditional_95"][0] > lock["assembly_host_saving_lower_95_gate"]
        require(material is wanted and type(material) is bool, "aggregate gate returned a non-JSON Boolean")
        require(json.loads(json.dumps({"timing": timing, "material_pass": material}, allow_nan=False))["material_pass"] is wanted,
                "generated serialization boundary did not preserve its aggregate gate")


def main(out):
    _, _, _, lock, public = serving.design_e236()
    mask_and_nll_checks(lock)
    observations = design_fixture()
    transferred = identity_fixture(observations, lock)
    print("E236 generated one-factor fixture", write(out, {
        "generated_no_native_roles": True, "no_gpu_calls": True,
        "generated_candidate_shape_counts": transferred,
        "exact_model_consumed_geometry_and_auxiliary_change": True,
        "generated_replay_output_and_scopes": True, "signed_zero_test": True,
        "paired_p95_adverse_control": True, "strict_json_aggregate_types": True, "zero_promotion_marked_ineligible": True,
        "source_design_checks_passed": public["rows"] == 384,
    }, sync=True))


if __name__ == "__main__":
    q = ArgumentParser(description=__doc__)
    q.add_argument("--output", type=Path, required=True)
    main(q.parse_args().output)
