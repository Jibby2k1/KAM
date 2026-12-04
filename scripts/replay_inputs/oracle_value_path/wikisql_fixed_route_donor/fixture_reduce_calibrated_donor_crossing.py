"""Generated-only crossing geometry, published replay and private output checks."""

from argparse import Namespace
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import reduce_calibrated_donor_crossing as new


original = new.original


def make_values():
    rng = np.random.default_rng(7601)
    role = np.stack([rng.permutation(original.WORLDS) for _ in range(original.FAMILIES)])
    first_sign = rng.choice([-1, 1], size=original.FAMILIES)
    signs = np.column_stack([first_sign, -first_sign])
    eligible = np.ones(original.FAMILIES, dtype=bool)
    stock = np.empty((original.FAMILIES, len(original.SEEDS), original.WORLDS, original.MIRRORS))
    for family, (factual, changed, same) in enumerate(role):
        stock[family, :, factual] = np.array([-3., -4.]) * signs[family]
        stock[family, :, changed] = np.array([5., 6.]) * signs[family]
        stock[family, :, same] = np.array([-7., -8.]) * signs[family]
        if family >= 31:
            stock[family, 0, changed, 0] = -0.0
    true = np.repeat(stock[:, :, :, None, :], original.WORLDS, axis=3)
    sham = true.copy()
    for family, endpoint in enumerate([
        (-1, -2), (1, -2), (+0., -2), (-1, -4), (-1, -5), (-4, -4), (-4, -5), (-0., -0.), (1, 2),
    ]):
        factual, changed, _ = role[family]
        true[family, 0, factual, changed] = np.asarray(endpoint) * signs[family]
    factual, changed, _ = role[9]
    sham[9, 0, factual, changed] = np.array([1, -1]) * signs[9]
    factual, changed, _ = role[10]
    true[10, 2, changed, factual] = np.array([2, 1]) * -signs[10]
    factual, changed, _ = role[11]
    sham[11, 1, changed, factual] = np.array([1, -1]) * -signs[11]
    return true, sham, role, signs, eligible, stock


def fixture_grade(arrays):
    authentic = original.score(*arrays, technical_fidelity_pass=True)
    authentic.update(fidelity={"passed": True, "all_prespecified_dose_counts_exact_by_seed": True},
                     answer_orientation_opened_after_exact_three_fit_dose_replay=True, held_input_opened=False)
    return authentic


def test_geometry(arrays, authentic):
    report = new.summarize(*arrays, authenticated_grade=authentic)
    assert report["families"] == 31
    forward, reverse = (report["directions"][x] for x in original.DIRECTIONS)
    assert forward["stock_average_mirror_crossing_margin_logits"]["mean"] == 3.5
    assert forward["stock_both_mirror_crossing_margin_logits"]["mean"] == 4.
    assert reverse["stock_both_mirror_crossing_margin_logits"]["mean"] == 6.
    assert forward["true"]["movement_by_count_of_strictly_crossed_mirrors"] == {
        "both_toward": {"0": 3, "1": 1, "2": 1},
        "one_toward_one_flat": {"0": 1, "1": 0, "2": 0},
        "one_toward_one_away": {"0": 1, "1": 0, "2": 0},
        "both_flat": {"0": 84, "1": 0, "2": 0},
        "one_flat_one_away": {"0": 1, "1": 0, "2": 0},
        "both_away": {"0": 1, "1": 0, "2": 0},
    }
    assert forward["true"]["both_toward_and_both_below_target"]["count"] == 1
    assert forward["true"]["both_toward_zero_crossings_with_tie"]["count"] == 2
    assert forward["true"]["worst_mirror_exactly_tied"]["count"] == 1
    assert reverse["true"]["strict_switch"]["count_by_seed"][str(original.SEEDS[2])] == 1
    assert reverse["sham"]["movement_by_count_of_strictly_crossed_mirrors"]["both_toward"]["1"] == 1
    assert forward["paired_both_toward_and_both_below_target"]["true_only"]["count"] == 1
    assert forward["paired_both_toward_and_both_below_target"]["neither"]["count"] == 92
    assert np.isclose(forward["true"]["nonnegative_output_logit_deficit"]["mean"], 360 / 93)
    bad_grade = deepcopy(authentic)
    bad_grade["switch"][original.DIRECTIONS[0]]["true"]["count"] += 1
    try:
        new.summarize(*arrays, authenticated_grade=bad_grade)
    except ValueError as exc:
        assert "strict direction" in str(exc), exc
    else:
        raise AssertionError("a switch-count drift passed")


def reject(call, match):
    try:
        call()
    except ValueError as exc:
        assert match in str(exc), exc
    else:
        raise AssertionError(f"expected rejection {match}")


def test_output(root, arrays, authentic):
    paths = {key: root / key for key in ("stage", "geometry_stage", "overlay_stage", "layout_stage", "archived_band_stage", "output")}
    for path in paths.values():
        path.mkdir(mode=0o700)
    args = Namespace(**{key: value for key, value in paths.items() if key != "output"},
                     out=paths["output"] / new.OUTPUT, crossing_protocol=root / "invented-method.md",
                     published_effect_receipt=root / "invented-effect.safe.json")
    method = b"Generated method commitment\n"
    args.crossing_protocol.write_bytes(method)
    provenance = {"study": new.owner.STUDY, "owner_grader_sha256": "old fixture implementation",
                  "metric_implementation_sha256": "generated frozen metric identity", "jobs_by_seed": {"731201": "70001"},
                  "tape_manifest_sha256": "generated tape manifest", "tape_sha256_by_seed": {"731201": "generated tape"},
                  "canary": {"job_id": "70000"}}
    assert authentic["decision"]["status"] == "misses_registered_threshold"
    public = (json.dumps(authentic | provenance, sort_keys=True, allow_nan=False) + "\n").encode()
    args.published_effect_receipt.write_bytes(public)

    def fake_authenticated_replay(_, *, score):
        scoring = score(*arrays, technical_fidelity_pass=True)
        extras = {key: authentic[key] for key in authentic.keys() - set(new.CORE_SECTIONS)}
        return scoring | extras | (provenance | {"owner_grader_sha256": "new fixture implementation"})

    with patch.object(new, "PUBLISHED_EFFECT_PIN", sha256(public).hexdigest()), \
         patch.object(new, "CROSSING_PROTOCOL_PIN", sha256(method).hexdigest()), \
         patch.object(new.owner, "reduce", side_effect=fake_authenticated_replay) as replay:
        assert not args.out.exists()
        new.write(args)
        good = args.out.read_bytes()
        safe = json.loads(good)
        assert safe["diagnostic_only"] is True and safe["original_effect_replayed_exactly_except_owner_grader_sha256"] is True
        assert safe["original_effect_owner_grader_sha256"] != safe["replay_effect_owner_grader_sha256"]
        assert safe["families"] == 31 and set(safe["directions"]) == set(original.DIRECTIONS)
        assert stat.S_IMODE(args.out.stat().st_mode) == 0o600
        assert not {"counts", "stock", "margin", "switch", "same_answer", "decision", "records", "roles"}.intersection(safe)
        reject(lambda: new.write(args), "fresh output")
        assert replay.call_count == 1 and args.out.read_bytes() == good
        args.out.unlink()

        # Unpinned input stops before entering the original owner replay.
        args.published_effect_receipt.write_bytes(public + b" ")
        reject(lambda: new.write(args), "independent commitment")
        assert replay.call_count == 1 and not args.out.exists()
        args.published_effect_receipt.write_bytes(public)

        # Linked source directories and existing symlinks cannot receive output.
        fresh = args.out
        args.out = args.stage / new.OUTPUT
        reject(lambda: new.write(args), "outside every archived")
        assert not args.out.exists()
        args.out = fresh
        args.out.symlink_to(root / "does-not-exist")
        reject(lambda: new.write(args), "fresh output")
        args.out.unlink()

        # An original score mismatch stops before the new geometry runs.
        changed = deepcopy(authentic)
        changed["margin"]["joint"]["adjusted"]["mean"] += .01
        with patch.object(original, "score", return_value=changed), \
             patch.object(new, "summarize", side_effect=AssertionError("geometry ran before checking the frozen score")):
            reject(lambda: new.write(args), "exactly replay margin")
        assert not args.out.exists()

        def ancestry_drift(*call_args, **kwargs):
            report = fake_authenticated_replay(*call_args, **kwargs)
            return report | {"tape_manifest_sha256": "wrong tape manifest"}

        # Even when original metrics agree, a different archive cannot release.
        with patch.object(new.owner, "reduce", side_effect=ancestry_drift):
            reject(lambda: new.write(args), "exactly replay tape_manifest_sha256")
        assert not args.out.exists() and replay.call_count == 2


def main():
    arrays = make_values()
    authentic = fixture_grade(arrays)
    test_geometry(arrays, authentic)
    with TemporaryDirectory(prefix="invented-calibrated-crossing-") as directory:
        test_output(Path(directory), arrays, authentic)
    print("Generated crossing geometry, sealed score replay, drift, and private output tests passed")


if __name__ == "__main__":
    main()
