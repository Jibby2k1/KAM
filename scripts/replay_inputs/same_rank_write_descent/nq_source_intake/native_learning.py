"""Fit one registered same-rank adapter condition using only named training roles."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from basis_construction import BasisAccumulator, BasisFamily, ConstructionStop
from commission_training_roles import scoring_function
from native_objective import VIEWS, capture_write_derivative, coefficient_step, view_loss
import native_rank_commission as native_stage
from route_control import fixed_route_write


STUDY = "kam-nq-same-rank-native-learning-v1"
SEEDS = (731201, 731211, 731221)
ROUTES = ("top4-odd", "top4-silu")
BASES = ("parent", "paired", "marginal", "shuffled")
AGES = (0, 4, 8, 16, 32)
ROLE_COUNTS = {"basis": 8, "optimizer": 16}
BANDS = ("2k-4k", "4k-8k")
RATE, GRAD_CAP = 0.01, 1.0
HEX = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)
require = native_stage.require


def read_private(path, expected, *, max_bytes=16 * 1024**2):
    require(type(expected) is str and HEX.fullmatch(expected), "an independently recorded digest is required")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
                and stat.S_IMODE(info.st_mode) == 0o600 and 0 < info.st_size <= max_bytes,
                "training artifacts require one private ordinary file")
        value = stream.read(max_bytes + 1)
    require(len(value) == info.st_size and sha256(value).hexdigest() == expected,
            "training artifact does not match the registered bytes")
    return value


def unique_fields(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate key in a sealed training file")
    return result


def rows_for_role(value, role, bos, vocabulary):
    expected = ROLE_COUNTS[role]
    require(type(value) is dict and value.get("study") == "kam-nq-write-learning-token-wire-v1"
            and value.get("role") == role
            and type(value.get("rows")) is list and len(value["rows"]) == 2 * expected,
            "invalid role or incomplete training roster")
    seen, counts = set(), Counter()
    for row in value["rows"]:
        require(type(row) is dict and set(row) == {"id", "prompt_width", "width_band", "views", "target"}
                and type(row["id"]) is str and HEX.fullmatch(row["id"]) and row["id"] not in seen,
                "duplicate training case or unexpected metadata")
        width, band, views, target = row["prompt_width"], row["width_band"], row["views"], row["target"]
        require(type(width) is int and 2048 < width <= 8128
                and band == BANDS[int(width > 4096)] and type(views) is dict and set(views) == set(VIEWS)
                and type(target) is list and 0 < len(target) <= min(32, 8192 - width)
                and all(type(word) is int and 0 <= word < 128000 for word in target),
                "role left its fixed context band or target boundary")
        require(all(type(sequence) is list and len(sequence) == width and sequence[0] == bos
                    for sequence in views.values())
                and all(type(word) is int and 0 <= word < vocabulary for words in (*views.values(), target)
                        for word in words)
                and len({tuple(sequence) for sequence in views.values()}) == 3,
                "registered I, S, and R must remain distinct exact token arrays")
        seen.add(row["id"])
        counts[band] += 1
    require(dict(counts) == dict.fromkeys(BANDS, expected), "incomplete independent width bands")
    return value["rows"]


def admit_materialization(material, body, role, role_sha):
    lineage = ("source_seal_sha256", "source_roster_sha256", "source_registry_sha256",
               "intake_implementation_sha256", "registration_sha256")
    require(material["study"] == "kam-nq-write-learning-role-materialization-v1"
            and material["artifact_sha256"][f"{role}/tokens.private.json"] == role_sha
            and material["model_run"] is False and material["predecessor_source_or_membership_opened"] is False
            and material["development_targets_owner_only"] is True
            and material["fit_worker_can_read_development_labels_from_training_bundle"] is False
            and material["technical_violations"] == 0
            and material["materialized_by_role"][role]["cases"] == 2 * ROLE_COUNTS[role]
            and all(material[name] == body[name] for name in ("protocol_sha256", *lineage)),
            "training input must be the exact separately issued non-held role")


def load_parent(args, native):
    import live_operator_shape as archive
    from kam_live_token_factorial import LiveTokenAdapter

    fits = dict(archive.registered_fits(args.fit_work, args.fit_authority))
    require(tuple(fits) == SEEDS and archive.LAYERS[1] == native_stage.BLOCK - 1,
            "the original fit or exact layer roster changed")
    identity, row = fits[args.seed][native_stage.ARM]
    pin = row["checkpoints"][str(native_stage.AGE)]
    state = archive.load_state(args.fit_work / f"adapter-{args.seed}-{native_stage.ARM}-{native_stage.AGE}.pt",
                               pin, native_stage.AGE, identity)
    expected = (native.MODEL_ID, native.MODEL_REVISION, (args.model_root / "model-sha256.txt").read_text(),
                native.REFERENCE_PRECISION["gpu"], native.REFERENCE_PRECISION["torch"], native.REFERENCE_PRECISION["cuda"])
    fields = ("model", "revision", "model_fingerprints", "gpu", "torch", "cuda")
    require(tuple(identity[key] for key in fields) == expected, "archived donor does not use the admitted stock runtime")
    adapter = LiveTokenAdapter(4096, native_stage.ARM, args.seed + native_stage.BLOCK - 1).eval().requires_grad_(False)
    adapter.load_state_dict({key.removeprefix("1."): tensor for key, tensor in state.items() if key.startswith("1.")})
    return adapter, pin


def case_tensors(row):
    target = torch.tensor(row["target"], device="cuda", dtype=torch.long)
    prompt = {name: torch.tensor(row["views"][name], device="cuda", dtype=torch.long) for name in VIEWS}
    return prompt, target


def write_tensors(path, tensors):
    with NamedTemporaryFile(prefix=".sealed-tensors-", mode="w+b", dir=path.parent) as stream:
        torch.save(tensors, stream)
        stream.flush()
        os.fsync(stream.fileno())
        stream.seek(0)
        pin = sha256(stream.read()).hexdigest()
        os.link(stream.name, path)
    return pin


def build_bases(args, rows, archived, score, meta):
    from same_rank_core import _parent_basis

    stock_weight = archived.up.weight.bfloat16().double()
    parent, _ = _parent_basis(stock_weight)
    roster = tuple(BasisFamily(row["id"], BANDS.index(row["width_band"])) for row in rows)
    accumulator = BasisAccumulator(stock_weight, roster, role="basis", shuffle_seed=914019, stratum_width=64,
                                   min_relative_singular=1e-7, min_relative_eigengap=1e-6, moment_device="cuda")
    with fixed_route_write(archived, parent, args.route) as adapter:
        adapter.to(device="cuda").requires_grad_(False)
        for row in rows:
            prompts, targets = case_tensors(row)
            with torch.no_grad():
                teacher = score(prompts["R"], targets)
            for view in VIEWS:
                gradient = capture_write_derivative(
                    adapter.up, lambda: score(prompts[view], targets, adapter),
                    lambda logits: view_loss(view, logits, targets, teacher if view == "R" else None),
                )
                accumulator.add_prompt(row["id"], view, gradient.positions, gradient.features, gradient.covectors)
    try:
        basis = accumulator.finish()
    except ConstructionStop as exc:
        return {"study": STUDY, **meta, "basis_passed": False, "geometry": exc.summary}
    pinned = write_tensors(args.out / "bases.private.pt", {name: getattr(basis, name) for name in BASES})
    return {"study": STUDY, **meta, "basis_passed": True, "geometry": basis.summary, "basis_tape_sha256": pinned}


def admit_basis(args, meta):
    require(args.candidate in BASES and args.basis_receipt and args.basis_receipt_sha256,
            "a fit requires exactly one candidate from a complete basis receipt")
    source = json.loads(read_private(args.basis_receipt, args.basis_receipt_sha256), object_pairs_hook=unique_fields)
    shared = ("seed", "route", "checkpoint_sha256", "protocol_sha256", "materialization_sha256")
    require(source["study"] == STUDY and source["phase"] == "basis" and source["basis_passed"] is True
            and all(source[field] == meta[field] for field in shared)
            and source["role_sha256"] != meta["role_sha256"] and args.basis_receipt.parent != args.out,
            "fit needs a separately completed basis at exactly the same archive and route")
    raw = read_private(args.basis_receipt.with_name("bases.private.pt"), source["basis_tape_sha256"])
    bases = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    require(type(bases) is dict and set(bases) == set(BASES) and all(
        isinstance(item, torch.Tensor) and item.shape == (4096, 64) and item.dtype == torch.float64
        and bool(torch.isfinite(item).all()) for item in bases.values()),
        "the sealed basis words have a changed shape or precision")
    return bases[args.candidate]


def train(args, rows, archived, model, score, meta):
    from copy import deepcopy

    basis = admit_basis(args, meta)
    # A fixed optimizer stream shared by all eight conditions with the same donor seed.
    def priority(row):
        return sha256(f"kam:nq:write-fit:v1:{args.seed}:{row['id']}".encode()).digest()

    by_width = [sorted((row for row in rows if row["width_band"] == band), key=priority) for band in BANDS]
    ordered = [row for pair in zip(*by_width, strict=True) for row in pair]
    with fixed_route_write(archived, basis, args.route) as adapter:
        adapter.to(device="cuda")
        parameter = adapter.up.coefficient
        fixed = native_stage.module_version(adapter, skip=parameter)
        native_stage.check_frozen_parameters(model, adapter, parameter)
        snapshots = {0: parameter.detach().cpu().clone()}
        with torch.no_grad():
            stock_up = deepcopy(archived.up).to(device="cuda").requires_grad_(False)
            for row in ordered[:2]:
                prompts, targets = case_tensors(row)
                candidate = score(prompts["I"], targets, adapter)
                fitted_up, adapter.up = adapter.up, stock_up
                try:
                    stock = score(prompts["I"], targets, adapter)
                finally:
                    adapter.up = fitted_up
                require(native_stage.same_words(stock, candidate), "initial coefficient changed frozen logits")
        mean_steps = []
        for index, row in enumerate(ordered, start=1):
            prompts, targets = case_tensors(row)
            with torch.no_grad():
                teacher = score(prompts["R"], targets)
            record = coefficient_step(adapter.up, lambda view: score(prompts[view], targets, adapter),
                                      targets, teacher, rate=RATE, max_grad_norm=GRAD_CAP)
            require(native_stage.module_version(adapter, skip=parameter) == fixed,
                    "a frozen operand changed during the fit")
            native_stage.check_frozen_parameters(model, adapter, parameter)
            if index in AGES:
                snapshots[index] = parameter.detach().cpu().clone()
            mean_steps.append(record)
    checkpoint = write_tensors(args.out / "coefficients.private.pt", snapshots)
    life = native_stage.write_once(args.out / "training_trace.private.json", {"role_case_count": len(ordered),
                                      "summary_only": True, "optimization_steps": mean_steps})
    return {"study": STUDY, **meta, "candidate": args.candidate, "basis_receipt_sha256": args.basis_receipt_sha256,
            "checkpoints": list(AGES), "checkpoint_tape_sha256": checkpoint, "private_fit_trace_sha256": life,
            "exact_initial_stock_replayed_in_both_width_bands": True, "individual_examples_exported": False}


def run(args):
    native_stage.verify_imports()
    native = native_stage.native_helper(args.native_helper)
    role = "basis" if args.phase == "basis" else "optimizer"
    raw = read_private(args.role_file, args.role_sha256)
    body = json.loads(raw, object_pairs_hook=unique_fields)
    rows = rows_for_role(body, role, native.USER_HEADER[0], 128256)
    for pin in (args.protocol_sha256, args.materialization_sha256):
        require(HEX.fullmatch(pin), "exact protocol and materialization commitments are required")
    native_stage.pinned(args.protocol, args.protocol_sha256)
    material = json.loads(read_private(args.materialization, args.materialization_sha256), object_pairs_hook=unique_fields)
    admit_materialization(material, body, role, args.role_sha256)
    job = os.environ.get("SLURM_JOB_ID", "")
    parent_info = args.out.parent.lstat()
    require(JOB.fullmatch(job) and stat.S_ISDIR(parent_info.st_mode) and parent_info.st_uid == os.geteuid()
            and not (parent_info.st_mode & 0o077) and not os.path.lexists(args.out),
            "native execution requires one fresh protected job output")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "the registered native RTX runtime is required")
    model_dir = native.admit_model(args.model_root)
    model = native.load_reader(model_dir)
    archived, pin = load_parent(args, native)
    base = native_stage.module_version(model)
    score = scoring_function(model, model.model.layers[native_stage.BLOCK - 1],
                             lambda: torch.autocast("cuda", dtype=torch.bfloat16))
    meta = {"seed": args.seed, "route": args.route, "checkpoint_sha256": pin, "native_precision": native.REFERENCE_PRECISION,
            "protocol_sha256": args.protocol_sha256, "materialization_sha256": args.materialization_sha256,
            "phase": args.phase, "job_id": job, "role_sha256": args.role_sha256, "examples": len(rows),
            "development_scores_opened": False, "held_scores_opened": False}
    args.out.mkdir(mode=0o700)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result = build_bases(args, rows, archived, score, meta) if role == "basis" else train(args, rows, archived, model, score, meta)
    require(native_stage.module_version(model) == base, "native baseline parameter versions changed")
    pin = native_stage.write_once(args.out / "execution.safe.json", result | {"native_base_frozen": True})
    print(pin, "execution.safe.json")


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("native-helper", "model-root", "fit-work", "fit-authority", "role-file", "materialization", "protocol", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("protocol-sha256", "role-sha256", "materialization-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--route", choices=ROUTES, required=True)
    cli.add_argument("--phase", choices=("basis", "fit"), required=True)
    cli.add_argument("--candidate", choices=BASES)
    cli.add_argument("--basis-receipt", type=Path)
    cli.add_argument("--basis-receipt-sha256")
    args = cli.parse_args()
    basis_flags = tuple(value is not None for value in (args.candidate, args.basis_receipt, args.basis_receipt_sha256))
    require(all(basis_flags) if args.phase == "fit" else not any(basis_flags),
            "fit-only flags must describe one exact basis")
    run(args)


if __name__ == "__main__":
    main()
