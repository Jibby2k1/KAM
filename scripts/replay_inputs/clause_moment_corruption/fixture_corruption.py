"""Invented-only checks of the exact prospective fit and held machinery."""

from argparse import ArgumentParser, Namespace
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import run_moment_corruption as study


def blocked(call, *args):
    try:
        call(*args)
    except (ValueError, KeyError, FileExistsError):
        return
    raise AssertionError("unregistered generated input passed")


def singleton_direction():
    vector = np.zeros(study.DIM * study.DIM)
    vector[0] = 1.
    return vector


def design(labels, gaps, length, stock, stamp=""):
    vector = singleton_direction()
    m = np.outer(labels * gaps, vector)
    return {"targets": labels, "gaps": gaps, "fit": m, "layouts": np.stack((m, m), axis=1),
            "stock": stock, "length": np.asarray(length), "panel_sha256": study.digest(stamp.encode()),
            "parity": study.teacher_checks(m, m, -m, labels, gaps, vector)}


def flip_tests():
    gaps = np.asarray([1., 1., 3., 1., 1., 3.])
    for regime in study.REGIMES:
        priority = study.label_priorities(9, len(gaps))
        mask = study.declare_flips(gaps, priority, regime)
        assert mask.sum() == (0 if regime == "clean" else 2)
        assert np.array_equal(mask, study.declare_flips(gaps, priority, regime))
    assert np.flatnonzero(study.declare_flips(gaps, list(range(6)), "largest_gap")).tolist() == [2, 5]
    assert np.flatnonzero(study.declare_flips(np.ones(6), list(range(6)), "largest_gap")).tolist() == [0, 1]
    pool = study.label_priorities(9, 30)
    assert [i for i in pool if i < 6] == study.label_priorities(9, 6)
    blocked(study.declare_flips, gaps, [0] * 6, "uniform")
    assert study.sign_audit(-1 / 3, -1 / 3) == "negative"
    assert study.sign_audit(5e-8, -5e-8) == "unresolved"
    blocked(study.sign_audit, 0.1, 0.2)


def mirror_and_calibration():
    labels = np.asarray([-1., 1., -1., 1.])
    gaps = np.asarray([1.3, 0.4, 0.8, 1.1])
    stock = np.zeros_like(labels)
    u = singleton_direction()
    cal = design(labels, gaps, [3, 4, 6, 4], stock, "only-invented-cal")
    bad = cal["fit"].copy()
    bad[0, -1] += .001
    blocked(study.teacher_checks, cal["fit"], bad, -cal["fit"], labels, gaps, u)
    blocked(study.teacher_checks, cal["fit"], cal["fit"], cal["fit"], labels, gaps, u)
    score, cert = study.calibrate_direction(u, cal)
    assert score > 0 and cert["kkt_residual"] <= study.KKT_TOL
    reverse, held_cert = study.calibrate_direction(-u, cal)
    assert reverse == 0 and held_cert["gradient"] > 0 and held_cert["kkt_residual"] == 0
    stock_model = {"unit": None, "dose": 0.}
    strict, nll, ties = study.score_model(stock_model, cal)
    assert not strict.any() and ties.all() and np.all(nll == np.log(2))
    cal["layouts"][0, 1] = -cal["layouts"][0, 1]
    strict, _, ties = study.score_model({"unit": u.tolist(), "dose": score}, cal)
    assert strict.tolist() == [False, True, True, True] and not ties.any()


def native_invented_arrays(parameterization):
    import torch

    p = study.module(parameterization, study.DEPENDENCIES["parameterization"], "_fixture_parameterization")
    probe = p.DirectMatrix(study.DIM)
    # One explicit paired covariance family, plus its jointly reversed layout.
    raw = torch.zeros((1, 2, 2, 2 * study.DIM), dtype=torch.float32)
    raw[:, :, :, 0] = torch.tensor([1., -1.])
    raw[:, 0, :, study.DIM] = torch.tensor([1., -1.])
    raw[:, 1, :, study.DIM] = torch.tensor([-1., 1.])
    data = probe.difference(raw, torch.ones((1, 2), dtype=torch.bool)).detach().numpy().reshape(1, -1)
    remap = probe.difference(raw.flip(2), torch.ones((1, 2), dtype=torch.bool)).detach().numpy().reshape(1, -1)
    swapped = probe.difference(raw.flip(1), torch.ones((1, 2), dtype=torch.bool)).detach().numpy().reshape(1, -1)
    got = study.teacher_checks(data, remap, swapped, np.ones(1), np.asarray([4. / np.sqrt(2.)]), singleton_direction())
    assert got["joint_layout"] == got["candidate_swap"] == 0


def inherited_ridge_invented(ridge_runner):
    import torch

    torch.set_num_threads(1)
    ridge = study.module(ridge_runner, study.DEPENDENCIES["ridge_runner"], "_fixture_prior_ridge")
    x = torch.from_numpy(np.outer(np.array([.2, .4, -.1, .8]), singleton_direction()))
    stock = torch.tensor([-.13, .24, .07, -.16], dtype=torch.float64)
    m, cert = ridge.solve(x, stock, study.TRAIN_RIDGE)
    independent = ridge.independent_certificate(x, stock, m, study.TRAIN_RIDGE, cert)
    assert float(m[0]) > 0 and torch.count_nonzero(m[1:]) == 0
    assert cert["strong_convex_objective_gap_upper_bound"] <= study.RIDGE_OBJECTIVE_TOL
    assert independent["strong_convex_objective_gap_upper_bound"] <= study.RIDGE_OBJECTIVE_TOL


def invented_phases(directory):
    # Only toy D, gap and stock arrays occur in this fixture. The actual source
    # generator is never called. Preserve the 12 independent fit axes.
    requests = []

    def fake_design(_ref, _probe, _teacher, _latent, seed, role, lengths, rows, *, train):
        requests.append(role)
        count = rows if train else rows * len(lengths)
        ls = np.resize(np.asarray(lengths), count)
        labels = np.resize(np.asarray([1., -1.]), count)
        gaps = np.resize(np.asarray([1., 1., 3.]), count)
        return design(labels, gaps, ls, np.zeros(count), f"invented:{seed}:{role}")

    def fake_ridge(features, _stock):
        mean = features.mean(axis=0)
        return mean, {"internal": {"strong_convex_objective_gap_upper_bound": 0.},
                      "independent": {"strong_convex_objective_gap_upper_bound": 0.}}

    tool_pack = SimpleNamespace(tensor_digest=lambda _: "3" * 64)
    toolkit = (tool_pack, SimpleNamespace(__version__="generated"), None, singleton_direction(), None, fake_ridge)
    args = Namespace(protocol=Path(__file__).with_name("PROTOCOL.md"), out=directory / "fit.private.json")
    with patch.multiple(study, AGES=(3, 6), CAL_FAMILIES=6, HELD_PER_LENGTH=4), \
            patch.object(study, "source_tools", return_value=toolkit), patch.object(study, "make_design", side_effect=fake_design):
        study.fit_phase(args)
        assert requests.count("train") == requests.count("cal") == 12 and "held" not in requests
        args.fit_lock = args.out
        raw = args.fit_lock.read_bytes()
        args.fit_sha256 = study.digest(raw)
        admitted = study.open_lock(args.fit_lock, args.fit_sha256, study.identity(args.protocol))
        assert study.mechanism_decisions(admitted)["by_age"]["3"]["largest_gap"]["resolved_counts"]["negative"] == 12
        assert admitted["fits"][str(study.SEEDS[0])]["by_age"]["3"]["largest_gap"]["directions"]["signed_moment"]["dose"] == 0
        requests.clear()

        damaged = deepcopy(admitted)
        damaged["fits"][str(study.SEEDS[0])]["by_age"]["3"].pop("uniform")
        wrong_file = directory / "incomplete.private.json"
        wrong_sha = study.write_locked(wrong_file, damaged)
        with patch.object(study, "source_tools", side_effect=AssertionError("invalid lock attempted held assembly")):
            bad = Namespace(protocol=args.protocol, fit_lock=wrong_file, fit_sha256=wrong_sha, out=directory / "no.safe.json")
            blocked(study.held_phase, bad)
            bad.fit_lock = args.fit_lock
            blocked(study.held_phase, bad)
        assert not requests and not (directory / "no.safe.json").exists()

        args.out = directory / "held.safe.json"
        study.held_phase(args)
        assert requests == ["held"] * 12
        result = json.loads(args.out.read_bytes())
        assert not result["teacher_or_label_tape_exported"] and result["fit_lock_sha256"] == study.digest(raw)
        pooled = result["pooled_descriptive"]["3"]
        assert pooled["clean"]["signed_moment"]["families"] == 12 * 3 * 4
        assert pooled["clean"]["signed_moment"]["strict_accuracy"] == 1
        assert pooled["largest_gap"]["signed_moment"]["strict_accuracy"] == 0
        assert "unit" not in pooled["clean"]["signed_moment"]
        blocked(study.held_phase, args)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--parameterization", type=Path)
    cli.add_argument("--ridge-runner", type=Path)
    args = cli.parse_args()
    study.identity(Path(__file__).with_name("PROTOCOL.md"))
    flip_tests()
    mirror_and_calibration()
    if args.parameterization:
        native_invented_arrays(args.parameterization)
    if args.ridge_runner:
        inherited_ridge_invented(args.ridge_runner)
    with TemporaryDirectory(prefix=".invented-fixture-", dir=Path(__file__).resolve().parent) as name:
        invented_phases(Path(name))
    print("Generated-only flip, covariance, scalar-calibration and fit-lock/held separation fixtures passed.")


if __name__ == "__main__":
    main()
