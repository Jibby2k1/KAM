"""Generated-only fixture using fabricated checkpoint weights and reduced axes."""

from argparse import ArgumentParser
import io
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import run_mirror_diagnostic as diagnostic


def check_margins():
    represented = torch.tensor([[3.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, 0.0], [-1.0, -1.0]])
    summary, strict, averaged, center, odd = diagnostic.mirror_summary(represented)
    assert strict.tolist() == [False, True, False, False, False]
    assert averaged.tolist() == [True, True, False, True, False]
    assert summary["signed_threshold"] == {"nonpositive_center": 2, "positive_center_at_or_below_abs_odd": 2,
                                           "center_above_abs_odd": 1, "positive_center_equal_abs_odd": 1}
    expected = {"first_correct": 3, "second_correct": 2, "strict_correct": 1, "mirror_average_correct": 3,
                "strict_fail_average_correct": 2, "first_ties": 0, "second_ties": 1, "average_ties": 1,
                "represented_strict_arithmetic_mismatches": 0, "represented_rescue_arithmetic_mismatches": 0}
    assert {key: summary[key] for key in expected} == expected
    audited = diagnostic.analytic_summary(center, odd, center, odd, strict, averaged)
    assert audited["distinct_strict_count"] == audited["distinct_average_count"] == 0
    assert audited["center_outside_tolerance"] == audited["odd_outside_tolerance"] == 0
    assert diagnostic.paired_counts(strict, averaged) == {
        "both_correct": 1, "left_only_correct": 0, "right_only_correct": 2, "both_fail": 2,
    }
    assert diagnostic.pool_numeric_leaves([audited, audited])["signed_threshold"]["nonpositive_center"] == 4
    assert not diagnostic.tensor_words_equal(torch.tensor([0.]), torch.tensor([-0.]))


def make_invented_archive(runner, root):
    directory = root / "checkpoints"
    directory.mkdir(parents=True)
    latent = runner.latent_directions()
    commits, fits = {}, {}
    for seed in runner.SEEDS:
        weights = runner.paired_projections(seed)
        scales = {}
        fits[str(seed)] = {"batch_order_sha256": runner.digest_tensors(runner.train_batches(seed)),
                          "start_projections_sha256": runner.digest_tensors(weights),
                          "frozen_scale_sha256": scales}
        for arm in runner.ARMS:
            model = runner.Branch(arm, weights)
            with torch.no_grad():
                model.output_weight.copy_(torch.tensor([.2, -.3, .1, .4]))
                model.scale.copy_(torch.tensor([1., 2., 3., 4.]))
            scales[arm] = runner.digest_tensors(model.scale)
            for age in runner.AGES:
                name = runner.checkpoint_name(seed, arm, age)
                buffer = io.BytesIO()
                torch.save(model.state_dict(), buffer)
                encoded = buffer.getvalue()
                (directory / name).write_bytes(encoded)
                commits[name] = diagnostic.digest(encoded)
    lock = {"study": runner.STUDY, "phase": "fit-only", "protocol_sha256": runner.PROTOCOL_PIN,
            "implementation_sha256": runner.implementation_sha(), "latent_sha256": runner.digest_tensors(latent),
            "fit_inputs": fits, "checkpoints_sha256": commits, "threads": torch.get_num_threads(),
            "torch_version": str(torch.__version__)}
    return runner.write_json(directory / "fit-lock.json", lock, 0o600)


def check_replay(runner):
    with TemporaryDirectory() as work:
        first, second = Path(work) / "fixture-one", Path(work) / "fixture-two"
        with patch.multiple(runner, SEEDS=(7141, 7142), AGES=(1,), TRAIN_FAMILIES=128, HELD_FAMILIES=8):
            lock = make_invented_archive(runner, first)
            copytree(first, second)
            roles = diagnostic.replay(runner, (first, second), lock)
            assert {record["role"] for record in roles.values()} == set(diagnostic.ROLES.values())
            for record in roles.values():
                assert record["families_per_fit"] == 8 and len(record["by_fit_and_age"]) == 2
                pooled = record["pooled_by_age"]["1"]
                for arm, row in pooled["arms"].items():
                    for condition in ("original", "partner_counterfactual"):
                        side = row[condition]
                        threshold = side["signed_threshold"]
                        assert sum(threshold[k] for k in ("nonpositive_center", "positive_center_at_or_below_abs_odd",
                                                           "center_above_abs_odd")) == 16
                        assert side["represented_strict_arithmetic_mismatches"] == 0
                        if arm == "context_silu":
                            audit = side["analytic_fp64"]
                            assert audit["center_outside_tolerance"] == audit["odd_outside_tolerance"] == 0
                        else:
                            assert side["unequal_mirror_scores"] == side["strict_fail_average_correct"] == 0

            with patch.object(runner, "generate", side_effect=AssertionError("fixture generated before admission")):
                path = second / "checkpoints" / runner.checkpoint_name(7142, "context_square", 1)
                original = path.read_bytes()
                path.write_bytes(original + b"changed checkpoint fixture")
                try:
                    diagnostic.replay(runner, (first, second), lock)
                except ValueError as error:
                    assert "Authenticated bytes do not match" in str(error)
                else:
                    raise AssertionError("the damaged second archive was admitted")
                path.write_bytes(original)

                path = second / "checkpoints" / "fit-lock.json"
                path.write_bytes(path.read_bytes() + b"\n")
                with patch.object(runner, "open_fit_lock", side_effect=AssertionError("load before both lock pins")):
                    try:
                        diagnostic.replay(runner, (first, second), lock)
                    except ValueError as error:
                        assert "source digest mismatch for fit-lock.json" in str(error)
                    else:
                        raise AssertionError("checkpoint loading started with a damaged lock")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    options = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runner = diagnostic.load_runner(options.runner, diagnostic.RUNNER_PIN)
    check_margins()
    check_replay(runner)
    print("Generated mirror counts, exact dual reruns, analytical SiLU, and fail-closed archives passed.")
