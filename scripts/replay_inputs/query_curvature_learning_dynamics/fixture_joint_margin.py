"""Generated checks of the joint-margin objective, admission gates and closed roles."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import run_joint_margin as experiment


def reject(call, phrase):
    try:
        call()
    except ValueError as error:
        assert phrase in str(error), str(error)
    else:
        raise AssertionError("changed objective or archive authority was admitted")


def check_loss():
    for same in (-10., -1.5, 0., 2.75, 80.):
        gold = torch.full((3, 4), same, dtype=torch.float64, requires_grad=True)
        pointwise, joint = (experiment.objective(gold, name) for name in experiment.OBJECTIVES)
        point_gradient = torch.autograd.grad(pointwise, gold)[0]
        joint_gradient = torch.autograd.grad(joint, gold)[0]
        assert torch.allclose(pointwise, joint, rtol=2e-15, atol=0.)
        assert torch.allclose(point_gradient, joint_gradient, rtol=2e-14, atol=0.)
        if not same:
            assert torch.equal(pointwise, joint) and torch.equal(point_gradient, joint_gradient)

    gold = torch.tensor([[-2., 0., 1., 3.], [1., -.3, .72, 4.]], dtype=torch.float64, requires_grad=True)
    pointwise, joint = (experiment.objective(gold, name) for name in experiment.OBJECTIVES)
    direct = torch.log1p(torch.exp(-gold).mean(dim=-1)).mean()
    assert torch.allclose(joint, direct, rtol=1e-15, atol=1e-15) and joint > pointwise
    point_gradient = torch.autograd.grad(pointwise, gold)[0]
    joint_gradient = torch.autograd.grad(joint, gold)[0]
    assert abs(joint_gradient[0, 0] / joint_gradient[0, -1]) > abs(point_gradient[0, 0] / point_gradient[0, -1])
    assert torch.allclose(joint, experiment.objective(gold[:, [2, 1, 3, 0]], "joint"), rtol=1e-15, atol=1e-15)
    extreme = torch.tensor([[1000., -1000., 0., 800.]], dtype=torch.float64, requires_grad=True)
    stable = experiment.objective(extreme, "joint")
    assert torch.isfinite(stable) and torch.isfinite(torch.autograd.grad(stable, extreme)[0]).all()
    reject(lambda: experiment.objective(gold[:, :3], "joint"), "four-view")


def check_gates():
    metric = {"mean": .025, "positive_seed_count": 9}
    assert all(experiment.gate(metric, -.019, .01).values())
    assert not experiment.gate(metric, -.02, .01)["ordinary_final_lower_above_minus_0p02"]
    assert not experiment.gate(metric, 0, .025)["simultaneous_lower_positive"]
    assert not experiment.gate(metric | {"mean": .019}, 0, .001)["area_gain_at_least_0p02"]
    assert not experiment.gate(metric | {"positive_seed_count": 8}, 0, .01)["positive_in_at_least_nine_seeds"]


def miniature_sealed_run():
    seen = []
    original_panel = experiment.prior.panel

    def panel(seed, basis, role, lane):
        seen.append(role)
        return original_panel(seed, basis, role, lane)

    with (TemporaryDirectory(prefix="kam-joint-margin-generated-") as directory,
          patch.object(experiment, "SEEDS", (923001, 923003)), patch.object(experiment, "DRAWS", 40),
          patch.object(experiment, "verify_protocol"), patch.object(experiment.prior, "AGES", (0, 1, 2, 8)),
          patch.object(experiment.prior, "panel", panel)):
        root = Path(directory) / "checkpoints"
        result = root.parent / "receipt.safe.json"
        pin = experiment.fit_stage(root, 1)
        assert set(seen) == {"fit", "development"}
        locked = experiment.open_lock(root, pin)
        assert locked["exact_equal_start_checks"] == 12
        reject(lambda: experiment.held_stage(root, "0" * 64, result, 1), "sealed fit/development digest")
        assert not result.exists() and set(seen) == {"fit", "development"}

        path = experiment.checkpoint_path(root, experiment.SEEDS[0], "colocated", "silu", "joint", 2)
        checkpoint = path.read_bytes()
        path.write_bytes(checkpoint + b"changed")
        reject(lambda: experiment.held_stage(root, pin, result, 1), "sealed fit/development measurements differ")
        assert not result.exists() and set(seen) == {"fit", "development"}
        path.write_bytes(checkpoint)
        experiment.held_stage(root, pin, result, 1)
        assert set(seen) == {"fit", "development", *experiment.HELD_ROLES}
        tape = json.loads(result.read_bytes())
        assert tape["stored_checkpoints"] == 96 and set(tape["primary"]) == set(experiment.PRIMARY_MODES)
        assert "held" not in experiment.open_lock(root, pin)["by_seed"]["923001"]["colocated"]["silu"]["joint"]["0"]
        assert "held" in tape["by_seed"]["923001"]["colocated"]["silu"]["joint"]["0"]

        altered = deepcopy(tape["by_seed"])
        for seed in experiment.SEEDS:
            for mode in experiment.PRIMARY_MODES:
                trace = altered[str(seed)]["colocated"][mode]
                for age in experiment.prior.AGES:
                    trace["joint"][str(age)]["held_double_nuisance"]["strict_quartet_accuracy"] = .85
                    trace["pointwise"][str(age)]["held_double_nuisance"]["strict_quartet_accuracy"] = .20
                    trace["joint"][str(age)]["held"]["strict_quartet_accuracy"] = .30
                    trace["pointwise"][str(age)]["held"]["strict_quartet_accuracy"] = .60
        _, _, primary, half_width = experiment.summarize(altered)
        assert half_width == 0.
        for props in primary.values():
            assert np.isclose(props["mean"], .65)
            assert props["checks"]["ordinary_final_lower_above_minus_0p02"] is False
            assert props["advances"] is False


if __name__ == "__main__":
    experiment.paired.init_worker()
    experiment.verify_protocol()
    check_loss()
    check_gates()
    miniature_sealed_run()
    print("Generated loss and gradient, exact zero start, role sealing, checkpoint tamper, and ordinary guard checks passed")
