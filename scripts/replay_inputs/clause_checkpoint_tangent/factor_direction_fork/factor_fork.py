"""Run the frozen generated covariance factor-direction/norm fork."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import importlib.util
import io
from itertools import product
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch


STUDY = "kam-clause-factor-direction-norm-v1"
PROSPECT = "fd151956d1b19307c5608194113afe0e923ba7b4d4ac428cbd199e3a5aa5ed60"
NATIVE_REPLAY = "08ad3b95272abeb6f298742d3b60de497ef01c4c182298aba8d5dd18a13fb9f3"
NATIVE_RESULT = "ac04006e43ead4dd265e3b64604bf56d2afeb61813c5607745b69c4f421b1b72"
SEEDS = tuple(range(731531, 731543))
ARMS = ("hold_both", "norm_only", "direction_only", "full")
FACTORS = ("left", "right")
AGES = (128, 512, 2048)
DRAW_COUNT, DRAW_SEED = 20_000, 739571
PRECISION_TOL = 8 * torch.finfo(torch.float32).eps
ROLE = f"{STUDY}:fresh-unseen"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def signed(path, expected):
    result = path.read_bytes()
    require(digest(result) == expected, f"Frozen SHA differs for {path.name}")
    return result


def signed_module(path, pin, label):
    source = signed(path, pin)
    spec = importlib.util.spec_from_file_location(label, path)
    require(spec is not None, "a frozen module did not resolve")
    result = importlib.util.module_from_spec(spec)
    sys.modules[label] = result
    exec(compile(source, str(path), "exec"), result.__dict__)
    return result


def write_once(path, payload):
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with path.open("xb") as out:
        out.write(data)
    return digest(data)


def setup(args):
    signed(args.prospect, PROSPECT)
    exact = signed_module(args.native_runner, NATIVE_REPLAY, "clause_native_replay")
    approved = json.loads(signed(args.native_result, NATIVE_RESULT))
    require(approved["checkpoint_serialization_byte_exact"] == 144
            and approved["implementation_sha256"] == NATIVE_REPLAY and approved["held_roles_opened"] is False,
            "the registered native replay gate changed")
    parameterization = exact.load_module(args.parameterization)
    reference = parameterization.parent_runner(args.generator)
    rates = parameterization.open_selection(reference, args.selection, exact.SELECTION)
    require(rates == dict.fromkeys(exact.ARMS, exact.RATE) and reference.BATCH == 32
            and reference.DIM == 4 and reference.HELD_PER_LENGTH == 1024
            and tuple(reference.SHIFTED_LENGTHS) == (8, 12, 16)
            and len(reference.GAP_BINS) == 3 and reference.TRAIN_FAMILIES == 8192,
            "registered train/held generator or selected rate changed")
    latent = reference.directions()
    return exact, parameterization, reference, rates, latent


def tree_equal(first, second):
    if isinstance(first, torch.Tensor):
        return (isinstance(second, torch.Tensor) and first.dtype == second.dtype and first.device == second.device
                and first.shape == second.shape and first.stride() == second.stride()
                and torch.equal(first.reshape(-1).contiguous().view(torch.uint8),
                                second.reshape(-1).contiguous().view(torch.uint8)))
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return tuple(first) == tuple(second) and all(tree_equal(value, second[key]) for key, value in first.items())
    if isinstance(first, (list, tuple)):
        return len(first) == len(second) and all(tree_equal(x, y) for x, y in zip(first, second, strict=True))
    return first == second


def optimizer_for(model, rate, decay):
    return torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay)


def deep_fork(parent, optimizer, build, rate, decay):
    child = build()
    child.load_state_dict(parent.state_dict(), strict=True)
    new_optimizer = optimizer_for(child, rate, decay)
    new_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    require(tuple(dict(child.named_parameters())) == tuple(dict(parent.named_parameters()))
            and tree_equal(child.state_dict(), parent.state_dict())
            and tree_equal(new_optimizer.state_dict(), optimizer.state_dict()), "model or optimizer fork differs")
    return child, new_optimizer


def optimizer_named(model, optimizer, step):
    named = dict(model.named_parameters())
    require(len(optimizer.param_groups) == 1
            and tuple(map(id, optimizer.param_groups[0]["params"])) == tuple(map(id, named.values()))
            and set(optimizer.state) == set(named.values()), "native AdamW state is incomplete or reordered")
    model_state = {}
    for name, parameter in named.items():
        item = optimizer.state[parameter]
        require(set(item) == {"step", "exp_avg", "exp_avg_sq"}
                and item["step"].shape == torch.Size([]) and float(item["step"]) == step
                and all(value.dtype == torch.float32 and bool(torch.isfinite(value).all()) for value in item.values())
                and all(item[key].shape == parameter.shape and item[key].stride() == parameter.stride()
                        for key in ("exp_avg", "exp_avg_sq")), "a native moment or clock changed")
        model_state[name] = item
    return model_state


def require_disjoint(bundles):
    storage = set()
    for model, optimizer in bundles:
        values = [*model.parameters(), *(x for item in optimizer.state.values() for x in item.values())]
        for tensor in values:
            key = tensor.untyped_storage().data_ptr()
            require(key not in storage, "forked parameters or optimizer moments share mutable storage")
            storage.add(key)


def factor_words(value):
    require(isinstance(value, torch.Tensor) and value.ndim == 2 and value.dtype == torch.float32
            and value.device.type == "cpu" and bool(torch.isfinite(value).all()), "nonfinite/unexpected factor bank")
    direct = value.detach().double()
    radius = torch.linalg.vector_norm(direct, dim=1, keepdim=True)
    require(bool((radius > 0).all() and torch.isfinite(radius).all()), "zero or nonfinite factor direction")
    return direct, radius, direct / radius


def projection(candidate, anchor, arm):
    require(arm in ARMS and candidate.shape == anchor.shape and candidate.stride() == anchor.stride(),
            "unexpected factor projection geometry")
    _, native_radius, native_direction = factor_words(candidate)
    _, fork_radius, fork_direction = factor_words(anchor)
    if arm == "full":
        issued, radius, direction = candidate, native_radius, native_direction
    elif arm == "hold_both":
        issued, radius, direction = anchor, fork_radius, fork_direction
    elif arm == "norm_only":
        radius, direction = native_radius, fork_direction
        issued = (radius * direction).to(torch.float32)
    else:
        radius, direction = fork_radius, native_direction
        issued = (radius * direction).to(torch.float32)
    _, issued_radius, issued_direction = factor_words(issued)
    radial = float((issued_radius / radius - 1.).abs().max())
    angular = float(torch.linalg.vector_norm(issued_direction - direction, dim=1).max())
    require(radial <= PRECISION_TOL and angular <= PRECISION_TOL, "issued FP32 direction or norm failed the audit")
    return issued, radial, angular


def new_metrics():
    return {"candidate_frobenius_from_prior": 0., "issued_frobenius_from_prior": 0.,
            "candidate_frobenius_from_fork": 0., "issued_frobenius_from_fork": 0.,
            "decay_only_radial_frobenius": 0., "max_relative_radius_error": 0.,
            "max_unit_direction_error": 0., "verbatim_factor_bank_checks": 0}


@torch.no_grad()
def apply_projection(model, anchor, previous, arm, rate, decay, metrics):
    readout = model.out.detach().clone()
    for name in FACTORS:
        parameter = getattr(model, name)
        expected_layout = (parameter.shape, parameter.stride(), id(parameter), parameter.data_ptr())
        candidate = parameter.detach().clone(memory_format=torch.preserve_format)
        old = previous[name]
        fork = anchor[name]
        issued, radial, angular = projection(candidate, fork, arm)
        if arm != "full":
            parameter.copy_(issued)
        require((parameter.shape, parameter.stride(), id(parameter), parameter.data_ptr()) == expected_layout
                and tree_equal(parameter, issued), "factor projection changed storage or issued words")
        if arm in ("full", "hold_both"):
            metrics["verbatim_factor_bank_checks"] += 1
        metrics["candidate_frobenius_from_prior"] += float((candidate.double() - old.double()).norm())
        metrics["issued_frobenius_from_prior"] += float((issued.double() - old.double()).norm())
        metrics["candidate_frobenius_from_fork"] += float((candidate.double() - fork.double()).norm())
        metrics["issued_frobenius_from_fork"] += float((issued.double() - fork.double()).norm())
        native_decay_only = old.clone().mul_(1 - rate * decay)
        metrics["decay_only_radial_frobenius"] += float((native_decay_only.double() - old.double()).norm())
        metrics["max_relative_radius_error"] = max(metrics["max_relative_radius_error"], radial)
        metrics["max_unit_direction_error"] = max(metrics["max_unit_direction_error"], angular)
    require(tree_equal(model.out.detach(), readout), "the projection touched the native optimizer readout words")


def save_model(path, model):
    torch.save(model.state_dict(), path)
    path.chmod(0o600)
    return digest(path.read_bytes())


def model_name(seed, arm, exposure):
    return f"{seed}-{arm}-{exposure}.pt"


def fit_seed(args, tools, lock, root, seed, temp):
    exact, p, reference, _, latent = tools
    family = reference.make_panel(seed, f"{p.STUDY}:main-fit:train", reference.TRAIN_LENGTHS,
                                  reference.TRAIN_FAMILIES, latent, train=True)
    fit = lock["fits"][str(seed)]
    panel_hash = family.digest()
    require(panel_hash == fit["train_panel_sha256"], "the original entire training-panel words changed")

    def train_step(model, opt, start):
        p.train_one(reference, model, opt, family.take(slice(start, start + reference.BATCH)))

    def original_check(model, age):
        name = p.name(seed, "full", exact.RATE, age)
        checkpoint_pin = lock["checkpoints_sha256"][name]
        exact.checkpoint(model, args.archive, name, checkpoint_pin, temp)
        return checkpoint_pin

    def make_model():
        return p.new_model(reference, "full", seed)

    parent = make_model()
    optimizer = optimizer_for(parent, exact.RATE, exact.DECAY)
    require(reference.tensor_digest(*parent.parameters()) == fit["initial_states_sha256"]["full"]
            and p.model_counts(parent) == fit["parameter_counts"]["full"], "the original full initialization changed")
    for start in range(0, 128, reference.BATCH):
        train_step(parent, optimizer, start)
    parent_pin = original_check(parent, 128)
    parent_moments = optimizer_named(parent, optimizer, 4)
    moment_digest = reference.tensor_digest(*(value for entry in parent_moments.values() for value in entry.values()))
    anchor = {name: getattr(parent, name).detach().clone() for name in FACTORS}
    for bank in anchor.values():
        factor_words(bank)
    archive_checks = {str(128): parent_pin}
    weights = {model_name(seed, "common", 128): save_model(root / model_name(seed, "common", 128), parent)}
    per_arm = {}
    branches = {arm: deep_fork(parent, optimizer, make_model, exact.RATE, exact.DECAY) for arm in ARMS}
    require_disjoint([(parent, optimizer), *branches.values()])
    first_candidate = None
    for arm in ARMS:
        model, opt = branches[arm]
        stats = new_metrics()
        for start in range(128, 2048, reference.BATCH):
            previous = {name: getattr(model, name).detach().clone() for name in FACTORS} if start < 512 else None
            train_step(model, opt, start)
            if start == 128:
                candidate_model = model.state_dict()
                candidate_opt = opt.state_dict()
                if first_candidate is None:
                    first_candidate = deepcopy((candidate_model, candidate_opt))
                require(tree_equal(first_candidate, (candidate_model, candidate_opt)),
                        "forks do not share bitwise native first-step candidates")
            exposure = start + reference.BATCH
            if start < 512:
                apply_projection(model, anchor, previous, arm, exact.RATE, exact.DECAY, stats)
            if exposure in AGES[1:]:
                optimizer_named(model, opt, exposure // reference.BATCH)
                fname = model_name(seed, arm, exposure)
                weights[fname] = save_model(root / fname, model)
                if arm == "full":
                    archive_checks[str(exposure)] = original_check(model, exposure)
        per_arm[arm] = stats
    require(tuple(archive_checks) == tuple(map(str, AGES))
            and moment_digest == reference.tensor_digest(*(value for entry in optimizer_named(parent, optimizer, 4).values()
                                                             for value in entry.values()))
            and original_check(parent, 128) == parent_pin, "forks changed their source or lost exact native controls")
    return {"training_panel_sha256": panel_hash, "restored_optimizer_moments_sha256": moment_digest,
            "archive_serialization_word_layout_exact": archive_checks,
            "first_native_candidate_words_exact": True, "disjoint_native_optimizer_storage": True,
            "projected_updates_per_branch": 12, "unrestricted_recovery_updates_per_branch": 48,
            "geometry": per_arm, "checkpoint_sha256": weights}


def header():
    return {"study": STUDY, "prospect_sha256": PROSPECT, "prior_native_runner_sha256": NATIVE_REPLAY,
            "prior_native_replay_sha256": NATIVE_RESULT, "implementation_sha256": digest(Path(__file__).read_bytes()),
            "fixed_seeds": list(SEEDS), "arms": list(ARMS), "checkpoints_distinct_labels": list(AGES),
            "held_domain": ROLE, "torch": str(torch.__version__), "threads": torch.get_num_threads()}


def fit(args, tools):
    exact, p, reference, rates, latent = tools
    lock = exact.read_lock(args, p, reference, rates)
    require(reference.tensor_digest(latent) == lock["latent_sha256"], "the frozen teacher directions changed")
    args.fit_root.mkdir(mode=0o700)
    with TemporaryDirectory(prefix=".native-replay-", dir=args.fit_root) as scratch:
        fits = {str(seed): fit_seed(args, tools, lock, args.fit_root, seed, Path(scratch)) for seed in SEEDS}
    return write_once(args.fit_root / "fit-lock.json", {**header(), "prior_fit_lock_sha256": exact.FIT_LOCK,
                                                       "held_role_opened": False, "fits": fits})


def read_fit(root, pin, exact):
    lock = json.loads(signed(root / "fit-lock.json", pin))
    require({key: lock[key] for key in header()} == header() and lock["prior_fit_lock_sha256"] == exact.FIT_LOCK
            and lock["held_role_opened"] is False and set(lock["fits"]) == set(map(str, SEEDS)),
            "the matched-fit source lock differs")
    for seed in SEEDS:
        fit = lock["fits"][str(seed)]
        stored = fit["checkpoint_sha256"]
        names = {model_name(seed, arm, age) for arm, age in product(ARMS, AGES[1:])}
        require(set(stored) == names | {model_name(seed, "common", 128)}
                and set(fit["archive_serialization_word_layout_exact"]) == set(map(str, AGES))
                and fit["first_native_candidate_words_exact"] is True
                and fit["disjoint_native_optimizer_storage"] is True, "branch or original checkpoint proof is incomplete")
        for name, expected in stored.items():
            signed(root / name, expected)
    return lock


def seal(args, tools):
    exact = tools[0]
    require(args.fit_root.resolve() != args.replay_fit_root.resolve(), "two distinct branch replays required")
    first = read_fit(args.fit_root, args.fit_sha, exact)
    second = read_fit(args.replay_fit_root, args.fit_sha, exact)
    require(first == second, "the second fit archive differs")
    signed(Path(__file__).parent / "grade_fork.py", args.scorer_sha)
    return write_once(args.seal, {**header(), "fit_lock_sha256": args.fit_sha, "scorer_sha256": args.scorer_sha,
                                 "joint_independent_archives_exact": True, "raw_held_outcomes_opened": False,
                                 "all_branch_checkpoint_bytes_verified": len(SEEDS) * (1 + 2 * len(ARMS)),
                                 "original_control_archived_file_checks_per_fit": len(AGES)})


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit", "seal", "held"))
    for key in ("prospect", "native-runner", "native-result", "parameterization", "generator", "selection", "fit-root"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    for key in ("archive", "replay-fit-root", "seal", "out"):
        cli.add_argument(f"--{key}", type=Path)
    for key in ("fit-sha", "seal-sha", "scorer-sha"):
        cli.add_argument(f"--{key}")
    args = cli.parse_args()
    if args.phase == "fit":
        require(args.archive is not None and not any((args.replay_fit_root, args.seal, args.out, args.fit_sha,
                                                      args.seal_sha, args.scorer_sha)), "fit accepts only original archives")
        result = fit(args, setup(args))
    elif args.phase == "seal":
        require(all((args.replay_fit_root, args.seal, args.fit_sha, args.scorer_sha))
                and not any((args.archive, args.out, args.seal_sha)), "invalid seal arguments")
        result = seal(args, setup(args))
    else:
        require(all((args.seal, args.fit_sha, args.seal_sha, args.scorer_sha, args.out))
                and not any((args.replay_fit_root, args.archive)), "invalid held arguments")
        role_seal = json.loads(signed(args.seal, args.seal_sha))
        require(role_seal["scorer_sha256"] == args.scorer_sha, "held scorer differs from the pre-outcome seal")
        scorer = signed_module(Path(__file__).parent / "grade_fork.py", args.scorer_sha, "frozen_fork_scorer")
        result = scorer.held(args, setup(args), sys.modules[__name__])
    print(result)


if __name__ == "__main__":
    main()
