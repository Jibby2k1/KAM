"""Frozen generated signed-moment experiment with separate fit and held phases."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import NamedTemporaryFile

import numpy as np


STUDY = "kam-clause-signed-moment-corruption-v1"
PROTOCOL_SHA256 = "5f158cc2d24257c61d4d052c0533b71c7620fa7b702a66647ce0c47bfb01a5e3"
FROZEN_AT_UTC = "2026-12-04T09:24:31Z"
DEPENDENCIES = {"generator": "3c0eb6c8a3f80568eb5420c6ab188d8516ea56bc81f462c71a927df258a65110",
                "parameterization": "b861196d5edaf10cbbcc255367e7f649dec07956815c67dd3347b23664ae799d",
                "ridge_runner": "c8f1a776801dd67429137cfda74920f63d9c408ac233afe24a327a178c658f4b",
                "ridge_choice": "7650a403ea5f2b5ba25842ad0fe7b13e7382293ea4ab5026bd3e34a1e6ba9e5c"}
SEEDS, AGES, DIM = tuple(range(731581, 731593)), (128, 512, 2048), 4
TRAIN_LENGTHS, HELD_LENGTHS = (3, 4, 6), (8, 12, 16)
CAL_FAMILIES, HELD_PER_LENGTH = 256, 1024
LAYOUTS = ("first", "second")
REGIMES = ("clean", "uniform", "largest_gap")
LEARNED = ("signed_moment", "stock_gradient", "direct_ridge")
REFERENCES = ("stock_only", "teacher")
TRAIN_RIDGE, CAL_RIDGE = .0001, .0001
RIDGE_OBJECTIVE_TOL, KKT_TOL = 1e-8, 1e-10
ATOL, RTOL = 8e-6, 4e-6
ROLE = {"train": STUDY + ":train-source", "cal": STUDY + ":clean-calibration", "held": STUDY + ":clean-held"}
HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def digest(content):
    return sha256(content).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def signed(path, expected, *, private=False):
    require(type(expected) is str and HEX.fullmatch(expected), "expected an independent SHA-256")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as inp:
        info = os.fstat(inp.fileno())
        require(stat.S_ISREG(info.st_mode), "only ordinary files may be used as input")
        if private:
            require(info.st_uid == os.geteuid() and not info.st_mode & 0o077, "the sealed input is not owner-only")
        raw = inp.read()
    require(digest(raw) == expected, "sealed input digest differs")
    return raw


def write_locked(path, content):
    info = path.parent.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "an owner-only ordinary output directory is required")
    raw = canonical(content)
    with NamedTemporaryFile(prefix=".clause-moment-", dir=path.parent) as temporary:
        temporary.write(raw)
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, path)
    return digest(raw)


def array_digest(array, dtype):
    packed = np.ascontiguousarray(array, dtype=dtype)
    return digest(canonical([packed.dtype.str, packed.shape]) + packed.tobytes())


def module(path, commitment, name):
    body = signed(path, commitment)
    definition = spec_from_file_location(name, path)
    require(definition is not None and definition.loader is not None and name not in sys.modules,
            "unable to resolve the pinned source helper")
    external = module_from_spec(definition)
    sys.modules[name] = external
    exec(compile(body, str(path), "exec"), external.__dict__)
    return external


def identity(protocol):
    signed(protocol, PROTOCOL_SHA256)
    return {"protocol_sha256": PROTOCOL_SHA256, "implementation_sha256": digest(Path(__file__).read_bytes()),
            "dependencies_sha256": DEPENDENCIES, "prospective_utc": FROZEN_AT_UTC}


def dependencies(args):
    reference = module(args.generator, DEPENDENCIES["generator"], "_clause_corruption_generator")
    parameterization = module(args.parameterization, DEPENDENCIES["parameterization"], "_clause_corruption_parameterization")
    ridge = module(args.ridge_runner, DEPENDENCIES["ridge_runner"], "_clause_corruption_ridge")
    chosen = json.loads(signed(args.ridge_choice, DEPENDENCIES["ridge_choice"]))
    require(chosen["selected_ridge"] == TRAIN_RIDGE and chosen["phase"] == "dev-select"
            and chosen["implementation_sha256"] == DEPENDENCIES["ridge_runner"]
            and reference.DIM == DIM and tuple(reference.TRAIN_LENGTHS) == TRAIN_LENGTHS
            and tuple(reference.SHIFTED_LENGTHS) == HELD_LENGTHS and ridge.CERTIFICATE_MAX == RIDGE_OBJECTIVE_TOL,
            "the exact source geometry or inherited certified ridge setting changed")
    return reference, parameterization, ridge


def label_priorities(seed, size):
    return sorted(range(size), key=lambda i: (digest(f"{STUDY}:uniform:{seed}:{i}".encode("utf-8")), i))


def declare_flips(gaps, order, regime):
    n = len(gaps)
    require(regime in REGIMES and sorted(order) == list(range(n)) and np.isfinite(gaps).all() and (gaps > 0).all(),
            "wrong prefix, gap labels or priorities")
    mask = np.zeros(n, dtype=bool)
    if regime != "clean":
        ranked = order if regime == "uniform" else np.lexsort((np.arange(n), -gaps))
        mask[np.asarray(ranked[:n // 3], dtype=np.int64)] = True
    return mask


def bounded_disagreement(actual, wanted):
    differ = np.abs(actual - wanted)
    require(differ.shape == wanted.shape and np.isfinite(differ).all() and np.isfinite(wanted).all()
            and bool((differ <= ATOL + RTOL * np.abs(wanted)).all()), "native projection, mirror or swap parity differs")
    return float(np.max(differ))


def teacher_checks(first, second, swapped, labels, gaps, teacher):
    require(first.shape == second.shape == swapped.shape == (len(labels), DIM * DIM)
            and labels.shape == gaps.shape and np.isin(labels, (-1, 1)).all()
            and np.isfinite(gaps).all() and (gaps > 0).all()
            and teacher.shape == (DIM * DIM,) and np.isclose(np.linalg.norm(teacher), 1, rtol=0, atol=1e-12),
            "the held-out feature geometry has changed")
    clean_projection = labels * gaps
    return {"first_projection": bounded_disagreement(first @ teacher, clean_projection),
            "second_projection": bounded_disagreement(second @ teacher, clean_projection),
            "joint_layout": bounded_disagreement(second, first),
            "candidate_swap": bounded_disagreement(swapped, -first)}


def panel_design(panel, probe, teacher):
    """Lift the exact existing native-compatible covariance feature into CPU FP64 arrays."""
    to_numpy = lambda x: x.detach().double().cpu().numpy()
    first = to_numpy(probe.difference(panel.values, panel.valid).flatten(1))
    second = to_numpy(probe.difference(panel.relabeled_values(), panel.valid).flatten(1))
    reverse = to_numpy(probe.difference(panel.values.flip(1), panel.valid).flatten(1))
    gold, gaps, stock = to_numpy(panel.target), to_numpy(panel.oracle_gap), to_numpy(panel.stock)
    evidence = teacher_checks(first, second, reverse, gold, gaps, teacher)
    choose_second = panel.train_use_second.detach().cpu().numpy()
    require(choose_second.shape == gold.shape and choose_second.dtype == bool and np.isfinite(stock).all(),
            "wrong native layout flag or stock alignment")
    design = np.where(choose_second[:, None], second, first)
    return {"fit": design, "layouts": np.stack((first, second), axis=1), "targets": gold, "gaps": gaps,
            "stock": stock, "length": panel.length.detach().cpu().numpy(), "parity": evidence,
            "panel_sha256": panel.digest()}


def normalized(vector):
    size = float(np.linalg.norm(vector))
    require(np.isfinite(size) and vector.shape == (DIM * DIM,), "invalid fitted interaction direction")
    return (None if size == 0 else vector / size), size


def unit_measure(direction, size, scale, calibration):
    values = None if direction is None else direction.tolist()
    return {"unit": values, "unscaled_norm": size, "dose": scale, "calibration": calibration}


def sigmoid_bad(margin):
    return np.exp(-np.logaddexp(0., margin))


def calibrate_direction(direction, calibration):
    X, t, s = (calibration[k] for k in ("fit", "targets", "stock"))
    require(X.shape == (len(s), DIM * DIM) and t.shape == s.shape and len(s) > 0
            and np.isin(t, (-1, 1)).all() and np.isfinite(s).all() and np.isfinite(X).all(),
            "invalid shared clean scalar calibration panel")
    x = np.zeros_like(s) if direction is None else t * (X @ direction)
    z = t * s

    def derivative(gamma):
        return float(-np.mean(x * sigmoid_bad(z + gamma * x)) + CAL_RIDGE * gamma)

    if derivative(0.) >= 0:
        gamma = 0.
    else:
        lo, hi = 0., float(np.max(np.abs(x))) / CAL_RIDGE + 1.
        require(derivative(hi) > 0, "positive ridge failed to bracket scalar calibration")
        for _ in range(100):
            mid = (lo + hi) / 2
            if derivative(mid) < 0:
                lo = mid
            else:
                hi = mid
        gamma = (lo + hi) / 2
    deriv = derivative(gamma)
    residual = abs(deriv) if gamma > 0 else max(0., -deriv)
    require(math.isfinite(gamma) and gamma >= 0 and residual <= KKT_TOL, "equal one-dimensional dose fails KKT check")
    nll = float(np.logaddexp(0., -(z + gamma * x)).mean())
    return gamma, {"gradient": deriv, "kkt_residual": residual, "mean_nll": nll,
                   "ridge": CAL_RIDGE, "families": len(s)}


def project_direction(vector, teacher, calibration):
    direction, scale_before = normalized(vector)
    gamma, cert = calibrate_direction(direction, calibration)
    fitted = unit_measure(direction, scale_before, gamma, cert)
    fitted["teacher_cosine"] = None if direction is None else float(direction @ teacher)
    return fitted


def sign_audit(native, expected):
    tol = ATOL + RTOL * abs(expected)
    require(math.isfinite(native) and math.isfinite(expected) and abs(native - expected) <= tol,
            "signed moment fails its exact realized teacher-gap prediction")
    return ("unresolved" if abs(expected) <= tol or abs(native) <= tol
            else "positive" if expected > 0 and native > 0
            else "negative" if expected < 0 and native < 0
            else "unresolved")


def fit_group(train, calibration, teacher, priorities, regime, ridge_solve):
    X, labels, stock, gaps = (train[k] for k in ("fit", "targets", "stock", "gaps"))
    flips = declare_flips(gaps, priorities, regime)
    observed = labels * np.where(flips, -1., 1.)
    signed = observed[:, None] * X
    comparison = observed * labels * gaps
    bounded_disagreement(signed @ teacher, comparison)
    fit_n = len(labels)
    moment = signed.mean(axis=0)
    expected = float(comparison.mean())
    raw_projection = float(moment @ teacher)
    predicted_sign = sign_audit(raw_projection, expected)
    stock_moment = (signed * sigmoid_bad(observed * stock)[:, None]).mean(axis=0)
    ridge, cert = ridge_solve(signed, observed * stock)
    models = {name: project_direction(vector, teacher, calibration)
              for name, vector in zip(LEARNED, (moment, stock_moment, ridge), strict=True)}
    return {"mechanism": {"families": fit_n, "flips": int(flips.sum()),
                          "gap_weighted_flip_fraction": float(gaps[flips].sum() / gaps.sum()),
                          "mean_unsigned_gap": float(gaps.mean()),
                          "predicted_realized_projection": expected, "observed_raw_projection": raw_projection,
                          "expected_projection_uniform_average": (1 - 2 * (fit_n // 3) / fit_n) * float(gaps.mean())
                           if regime == "uniform" else None,
                          "resolved_sign": predicted_sign,
                          "flip_tape_sha256": array_digest(flips, "u1"),
                          "observed_labels_sha256": array_digest(observed, "<f8")},
            "directions": models, "direct_ridge_certificate": cert}


def source_tools(args):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reference, parameterization, prior = dependencies(args)
    latent = reference.directions()
    values = latent.detach().double().cpu().numpy()
    teacher, _ = normalized(np.outer(values[0], values[1]).reshape(-1))
    require(teacher is not None and values.shape == (2, DIM), "pinned latent directions differ")
    probe = parameterization.DirectMatrix(DIM)

    def ridge_solve(x, offset):
        a, b = torch.from_numpy(x), torch.from_numpy(offset)
        learned, internal = prior.solve(a, b, TRAIN_RIDGE)
        verified = prior.independent_certificate(a, b, learned, TRAIN_RIDGE, internal)
        require(internal["strong_convex_objective_gap_upper_bound"] <= RIDGE_OBJECTIVE_TOL
                and verified["strong_convex_objective_gap_upper_bound"] <= RIDGE_OBJECTIVE_TOL,
                "two paths must certify the inherited direct ridge")
        return learned.detach().cpu().numpy(), {"internal": internal, "independent": verified}

    return reference, torch, latent, teacher, probe, ridge_solve


def make_design(reference, probe, teacher, latent, seed, role, lengths, rows, *, train):
    panel = reference.make_panel(seed, ROLE[role], lengths, rows, latent, train=train)
    design = panel_design(panel, probe, teacher)
    count = Counter(map(int, design["length"]))
    require(set(count) == set(lengths) and (sum(count.values()) == rows if train else all(count[n] == rows for n in lengths)),
            "source role family or length counts differ")
    return design


def preset():
    return {"study": STUDY, "seeds": list(SEEDS), "ages": list(AGES), "dimension": DIM, "regimes": list(REGIMES),
            "learned_arms": list(LEARNED), "reference_arms": list(REFERENCES), "train_lengths": list(TRAIN_LENGTHS),
            "held_lengths": list(HELD_LENGTHS), "calibration_families": CAL_FAMILIES, "held_families_per_length": HELD_PER_LENGTH,
            "train_ridge": TRAIN_RIDGE, "calibration_ridge": CAL_RIDGE, "governing_roles": ROLE,
            "projection_tolerance": {"absolute": ATOL, "relative": RTOL}}


def fit_lock(fits, bindings, torch_version, latent_hash):
    return preset() | {"phase": "fit-lock", "authority": bindings, "torch_version": torch_version,
                       "latent_sha256": latent_hash, "held_role_opened": False, "fits": fits}


def fit_phase(args):
    bindings = identity(args.protocol)
    spec_require_fresh(args.out)
    ref, torch, latent, teacher, probe, solve = source_tools(args)
    records = {}
    for seed in SEEDS:
        train = make_design(ref, probe, teacher, latent, seed, "train", TRAIN_LENGTHS, AGES[-1], train=True)
        cal = make_design(ref, probe, teacher, latent, seed, "cal", TRAIN_LENGTHS, CAL_FAMILIES, train=True)
        priorities = label_priorities(seed, AGES[-1])
        stock_scale, cert = calibrate_direction(None, cal)
        references = {"stock_only": unit_measure(None, 0., stock_scale, cert) | {"teacher_cosine": None},
                      "teacher": project_direction(teacher, teacher, cal)}
        by_age = {}
        for age in AGES:
            cropped = {name: train[name][:age] for name in ("fit", "targets", "stock", "gaps")}
            order = [i for i in priorities if i < age]
            by_age[str(age)] = {name: fit_group(cropped, cal, teacher, order, name, solve) for name in REGIMES}
        records[str(seed)] = {"training_source_sha256": train["panel_sha256"], "calibration_source_sha256": cal["panel_sha256"],
                              "training_parity": train["parity"], "calibration_parity": cal["parity"],
                              "references": references, "by_age": by_age}
    lock = fit_lock(records, bindings, str(torch.__version__), ref.tensor_digest(latent))
    validate_lock(lock, bindings)
    print(f"{write_locked(args.out, lock)}  {args.out.name}")


def valid_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def valid_hash(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def validate_arm(arm):
    keys = {"unit", "unscaled_norm", "dose", "calibration", "teacher_cosine"}
    require(set(arm) == keys and valid_number(arm["dose"]) and arm["dose"] >= 0
            and valid_number(arm["unscaled_norm"]) and arm["unscaled_norm"] >= 0, "invalid sealed direction or dose")
    cal = arm["calibration"]
    require(set(cal) == {"gradient", "kkt_residual", "mean_nll", "ridge", "families"}
            and cal["ridge"] == CAL_RIDGE and cal["families"] == CAL_FAMILIES
            and all(valid_number(cal[key]) for key in ("gradient", "kkt_residual", "mean_nll"))
            and 0 <= cal["kkt_residual"] <= KKT_TOL and cal["mean_nll"] >= 0
            and cal["kkt_residual"] == (abs(cal["gradient"]) if arm["dose"] > 0 else max(0., -cal["gradient"])),
            "invalid sealed shared calibration certificate")
    if arm["unit"] is None:
        require(arm["unscaled_norm"] == 0 and arm["dose"] == 0 and arm["teacher_cosine"] is None,
                "zero direction has a dose, norm or cosine")
        return
    vector = arm["unit"]
    require(type(vector) is list and len(vector) == DIM * DIM and all(valid_number(v) for v in vector)
            and math.isclose(math.sqrt(math.fsum(v * v for v in vector)), 1., rel_tol=0., abs_tol=1e-12)
            and arm["unscaled_norm"] > 0 and valid_number(arm["teacher_cosine"])
            and abs(arm["teacher_cosine"]) <= 1 + 1e-12, "sealed direction is not a finite unit matrix")


def validate_mechanism(record, age, regime):
    required = {"families", "flips", "gap_weighted_flip_fraction", "mean_unsigned_gap", "predicted_realized_projection",
                "observed_raw_projection", "expected_projection_uniform_average", "resolved_sign",
                "flip_tape_sha256", "observed_labels_sha256"}
    require(set(record) == required and record["families"] == age and type(record["flips"]) is int
            and record["flips"] == (0 if regime == "clean" else age // 3)
            and valid_hash(record["flip_tape_sha256"]) and valid_hash(record["observed_labels_sha256"])
            and valid_number(record["mean_unsigned_gap"]) and record["mean_unsigned_gap"] > 0
            and valid_number(record["gap_weighted_flip_fraction"]) and 0 <= record["gap_weighted_flip_fraction"] <= 1,
            "locked training mechanism fields differ")
    weight = record["gap_weighted_flip_fraction"]
    mean_gap = record["mean_unsigned_gap"]
    expected = record["predicted_realized_projection"]
    uniform = record["expected_projection_uniform_average"]
    require(valid_number(expected) and valid_number(record["observed_raw_projection"])
            and (regime != "clean" or weight == 0)
            and (regime != "largest_gap" or weight >= (age // 3) / age - 1e-12)
            and math.isclose(mean_gap * (1 - 2 * weight), expected, rel_tol=0., abs_tol=2e-12)
            and uniform == ((1 - 2 * (age // 3) / age) * mean_gap if regime == "uniform" else None)
            and record["resolved_sign"] == sign_audit(record["observed_raw_projection"], expected),
            "sealed observed-label prediction does not reproduce")


def validate_lock(lock, bindings):
    expected = preset() | {"phase": "fit-lock", "authority": bindings, "held_role_opened": False}
    require(set(lock) == set(expected) | {"torch_version", "latent_sha256", "fits"}
            and all(canonical(lock[k]) == canonical(v) for k, v in expected.items())
            and valid_hash(lock["latent_sha256"]) and bool(lock["torch_version"])
            and set(lock["fits"]) == set(map(str, SEEDS)), "wrong sealed whole-seed training scope")
    seen_sources = set()
    for seed in SEEDS:
        fit = lock["fits"][str(seed)]
        require(set(fit) == {"training_source_sha256", "calibration_source_sha256",
                            "training_parity", "calibration_parity", "references", "by_age"}
                and set(fit["by_age"]) == set(map(str, AGES)) and set(fit["references"]) == set(REFERENCES),
                "locked direction fit is incomplete")
        for role in ("training", "calibration"):
            source = fit[f"{role}_source_sha256"]
            audit = fit[f"{role}_parity"]
            require(valid_hash(source) and source not in seen_sources
                    and set(audit) == {"first_projection", "second_projection", "joint_layout", "candidate_swap"}
                    and all(valid_number(x) and x >= 0 for x in audit.values()), "source panel assignments or mirror audit differs")
            seen_sources.add(source)
        for reference in REFERENCES:
            validate_arm(fit["references"][reference])
        require(fit["references"]["stock_only"]["unit"] is None
                and fit["references"]["teacher"]["teacher_cosine"] is not None
                and math.isclose(fit["references"]["teacher"]["teacher_cosine"], 1., rel_tol=0., abs_tol=1e-12),
                "reference directions are inconsistent")
        for age in AGES:
            policies = fit["by_age"][str(age)]
            require(set(policies) == set(REGIMES), "a registered label regime is missing")
            for regime in REGIMES:
                state = policies[regime]
                require(set(state) == {"mechanism", "directions", "direct_ridge_certificate"}
                        and set(state["directions"]) == set(LEARNED), "a registered fitted direction is missing")
                validate_mechanism(state["mechanism"], age, regime)
                for direction in LEARNED:
                    validate_arm(state["directions"][direction])
                cert = state["direct_ridge_certificate"]
                require(set(cert) == {"internal", "independent"}, "a direct ridge certificate path is missing")
                for report in cert.values():
                    gap = report["strong_convex_objective_gap_upper_bound"]
                    require(valid_number(gap) and 0 <= gap <= RIDGE_OBJECTIVE_TOL,
                            "the held phase refuses a changed ridge objective or certificate")


def open_lock(path, pin, bindings):
    private = json.loads(signed(path, pin, private=True))
    validate_lock(private, bindings)
    return private


def authenticate_teacher(lock, teacher, latent_digest, torch_version):
    require(lock["latent_sha256"] == latent_digest and lock["torch_version"] == torch_version,
            "held assembly must use the identical latent and CPU runtime")
    for fit in lock["fits"].values():
        references = fit["references"]
        require(np.allclose(references["teacher"]["unit"], teacher, rtol=0., atol=1e-14),
                "authentic teacher reference changed")
        for states in fit["by_age"].values():
            for state in states.values():
                for arm in state["directions"].values():
                    if arm["unit"] is not None:
                        require(math.isclose(float(np.asarray(arm["unit"]) @ teacher), arm["teacher_cosine"],
                                             rel_tol=0., abs_tol=2e-12), "a fitted teacher cosine did not reproduce")
                prior = state["directions"]["signed_moment"]
                unsigned = 0. if prior["unit"] is None else prior["teacher_cosine"] * prior["unscaled_norm"]
                require(math.isclose(unsigned, state["mechanism"]["observed_raw_projection"], rel_tol=0., abs_tol=2e-12),
                        "the locked moment vector and projection disagree")


def score_model(arm, held):
    layouts, y, stock = (held[k] for k in ("layouts", "targets", "stock"))
    n = len(y)
    require(layouts.shape == (n, 2, DIM * DIM) and stock.shape == y.shape
            and np.isin(y, (-1, 1)).all() and np.isfinite(layouts).all() and np.isfinite(stock).all(),
            "incomplete held mirrored score inputs")
    margin = np.broadcast_to(stock[:, None], (n, 2))
    if arm["unit"] is not None:
        margin = margin + arm["dose"] * (layouts @ np.asarray(arm["unit"], dtype=np.float64))
    margin = y[:, None] * margin
    require(np.isfinite(margin).all(), "nonfinite generated held signed margin")
    strict = (margin > 0).all(axis=1)
    losses = np.logaddexp(0., -margin).mean(axis=1)
    return strict, losses, (margin == 0).any(axis=1)


def per_length(arm, held):
    strict, nll, ties = score_model(arm, held)
    lengths = held["length"]
    require(set(map(int, lengths)) == set(HELD_LENGTHS), "the held length roster differs")
    result = {}
    for length in HELD_LENGTHS:
        group = lengths == length
        require(group.sum() == HELD_PER_LENGTH, "a held length is missing registered families")
        result[str(length)] = {"families": int(group.sum()), "strict_correct": int(strict[group].sum()),
                               "mean_nll": float(nll[group].mean()), "families_with_ties": int(ties[group].sum())}
    return result


def mechanism_decisions(lock):
    states = {}
    for age in AGES:
        by_age = {}
        for regime in REGIMES:
            counts = Counter(lock["fits"][str(seed)]["by_age"][str(age)][regime]["mechanism"]["resolved_sign"] for seed in SEEDS)
            target_sign = "negative" if regime == "largest_gap" else "positive"
            threshold = len(SEEDS) if regime == "clean" else 10
            by_age[regime] = {"resolved_counts": {sign: counts[sign] for sign in ("negative", "positive", "unresolved")},
                              "predicted_group_direction": target_sign, "required_fit_count": threshold,
                              "passes": counts[target_sign] >= threshold}
        states[str(age)] = by_age
    return {"numeric_projection_all_fit_gates_passed": True, "by_age": states,
            "all_directional_gates_passed": all(v["passes"] for age in states.values() for v in age.values())}


def pool(rows):
    result = {}
    for age in AGES:
        result[str(age)] = {}
        for regime in REGIMES:
            models = {}
            for arm in (*LEARNED, *REFERENCES):
                selected = [row["by_age"][str(age)][regime][arm][str(length)]
                            for row in rows.values() for length in HELD_LENGTHS]
                denom = sum(x["families"] for x in selected)
                correct = sum(x["strict_correct"] for x in selected)
                models[arm] = {"families": denom, "strict_correct": correct, "strict_accuracy": correct / denom,
                               "mean_nll": math.fsum(x["mean_nll"] for x in selected) / len(selected),
                               "families_with_ties": sum(x["families_with_ties"] for x in selected)}
            result[str(age)][regime] = models
    return result


def spec_require_fresh(path):
    info = path.parent.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077
            and not os.path.lexists(path), "use a fresh output in a private owner-only directory")


def held_phase(args):
    bindings = identity(args.protocol)
    spec_require_fresh(args.out)
    lock = open_lock(args.fit_lock, args.fit_sha256, bindings)
    ref, torch, latent, teacher, probe, _ = source_tools(args)
    authenticate_teacher(lock, teacher, ref.tensor_digest(latent), str(torch.__version__))
    used = {fit[f"{role}_source_sha256"] for fit in lock["fits"].values() for role in ("training", "calibration")}
    scored = {}
    for seed in SEEDS:
        fit = lock["fits"][str(seed)]
        done = make_design(ref, probe, teacher, latent, seed, "held", HELD_LENGTHS, HELD_PER_LENGTH, train=False)
        require(done["panel_sha256"] not in used, "held role collided with another source role")
        used.add(done["panel_sha256"])
        fixed = {arm: per_length(fit["references"][arm], done) for arm in REFERENCES}
        ages = {age: {regime: fixed | {arm: per_length(policies[regime]["directions"][arm], done) for arm in LEARNED}
                      for regime in REGIMES} for age, policies in fit["by_age"].items()}
        scored[str(seed)] = {"held_source_sha256": done["panel_sha256"], "held_parity": done["parity"], "by_age": ages}
    result = preset() | {"phase": "held-safe", "fit_lock_sha256": args.fit_sha256, "authority": bindings,
                         "decision": mechanism_decisions(lock), "held_scopes": scored, "pooled_descriptive": pool(scored),
                         "fixed_fit_corruption": {
                             seed: {age: {regime: {**state["mechanism"],
                                                  "directions": {arm: {k: dir_info[k] for k in ("teacher_cosine", "dose")}
                                                                 for arm, dir_info in state["directions"].items()}}
                                          for regime, state in group.items()}
                                    for age, group in fit["by_age"].items()}
                             for seed, fit in lock["fits"].items()},
                         "teacher_or_label_tape_exported": False, "private_case_records_exported": False}
    print(f"{write_locked(args.out, result)}  {args.out.name}")


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest="phase", required=True)
    for phase in ("fit", "held"):
        sub = phases.add_parser(phase)
        for name in ("protocol", "generator", "parameterization", "ridge-runner", "ridge-choice", "out"):
            sub.add_argument("--" + name, type=Path, required=True)
        if phase == "held":
            sub.add_argument("--fit-lock", type=Path, required=True)
            sub.add_argument("--fit-sha256", required=True)
    args = cli.parse_args()
    if args.phase == "fit":
        fit_phase(args)
    else:
        held_phase(args)


if __name__ == "__main__":
    main()
