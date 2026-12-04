"""Score one completely sealed donor-fit route on the independent development articles."""

from argparse import ArgumentParser
from io import BytesIO
import json
import os
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from development_seal import STUDY as SEAL_STUDY
from native_learning import AGES, BANDS, BASES, JOB, ROUTES, SEEDS, case_tensors, load_parent
from native_learning import read_private, require, unique_fields
import native_rank_commission as native_stage
from native_objective import VIEWS, mean_token_nll
from commission_training_roles import scoring_function
from route_control import fixed_route_write


STUDY = "kam-nq-native-learning-development-scores-v1"


def read_json(path, pin):
    return json.loads(read_private(path, pin), object_pairs_hook=unique_fields)


def assemble_role(wire, orientation, wire_pin, vocabulary, bos):
    require(wire["study"] == "kam-nq-write-learning-token-wire-v1"
            and orientation["study"] == "kam-nq-write-learning-development-orientation-v1"
            and wire["role"] == orientation["role"] == "development"
            and orientation["wire_sha256"] == wire_pin
            and len(wire["rows"]) == len(orientation["rows"]) == 16
            and all(wire[field] == orientation[field] for field in (
                "protocol_sha256", "registration_sha256", "source_seal_sha256", "source_roster_sha256",
                "source_registry_sha256", "intake_implementation_sha256", "membership_sha256")),
            "the development target orientation disagrees with the locked wire")
    examples = []
    counts = dict.fromkeys(BANDS, 0)
    handles = set()
    for prompt, labels in zip(wire["rows"], orientation["rows"], strict=True):
        for field in ("id", "prompt_width", "width_band"):
            require(prompt[field] == labels[field], "blind view and owner orientation lost their common order")
        require(set(prompt) == {"id", "prompt_width", "width_band", "views"}
                and prompt["id"] not in handles and prompt["width_band"] in BANDS
                and type(prompt["prompt_width"]) is int and 2048 < prompt["prompt_width"] <= 8128,
                "invalid opaque development example")
        width = prompt["prompt_width"]
        target, views, view_names = labels["target"], prompt["views"], labels["view_roles"]
        require(set(view_names) == set(VIEWS) and len(view_names) == len(views) == 3
                and all(type(words) is list and len(words) == width and words[0] == bos for words in views)
                and len({tuple(words) for words in views}) == 3
                and type(target) is list and 1 <= len(target) <= min(32, 8192 - width)
                and all(type(word) is int and 0 <= word < 128000 for word in target)
                and all(type(word) is int and 0 <= word < vocabulary for words in views for word in words),
                "development requires the complete exact context-length and target layout")
        band = BANDS[int(width > 4096)]
        require(band == prompt["width_band"], "development row changed length band")
        counts[band] += 1
        handles.add(prompt["id"])
        examples.append({"id": prompt["id"], "width_band": band,
                         "views": dict(zip(view_names, views, strict=True)), "target": target})
    require(counts == dict.fromkeys(BANDS, 8), "development roster lost the balanced source bands")
    return examples


def tensor_file(path, pin):
    return torch.load(BytesIO(read_private(path, pin)), map_location="cpu", weights_only=True)


def sealed_states(args, seal, seed, route):
    group = seal["groups"][f"{seed}-{route}"]
    prefix = f"{seed}-{route}"
    basis_path = args.fit_root / f"basis-{prefix}-{group['basis']['job_id']}" / "bases.private.pt"
    bases = tensor_file(basis_path, group["basis"]["basis_tape_sha256"])
    require(type(bases) is dict and set(bases) == set(BASES) and all(
        isinstance(tensor, torch.Tensor) and tensor.shape == (4096, 64) and tensor.dtype == torch.float64
        and bool(torch.isfinite(tensor).all()) for tensor in bases.values()),
        "development must reproduce the complete frozen basis roster")
    for name in BASES:
        fit = group["fits"][name]
        path = args.fit_root / f"fit-{prefix}-{name}-{fit['job_id']}" / "coefficients.private.pt"
        ages = tensor_file(path, fit["checkpoint_tape_sha256"])
        require(type(ages) is dict and tuple(ages) == AGES and all(
            isinstance(tensor, torch.Tensor) and tensor.shape == (64, 64) and tensor.dtype == torch.float32
            and bool(torch.isfinite(tensor).all()) for tensor in ages.values()) and int(torch.count_nonzero(ages[0])) == 0,
            "coefficient trajectory changed its ages, precision or zero initializer")
        yield name, bases[name], ages


@torch.no_grad()
def evaluate(args, examples, archived, states, score):
    samples = [case_tensors(row) for row in examples]
    output = [{"id": row["id"], "width_band": row["width_band"], "fitted": {}} for row in examples]
    stock_words = []
    for (prompts, target), record in zip(samples, output, strict=True):
        record["untouched"] = [float(mean_token_nll(score(prompts[view], target), target)) for view in VIEWS]

    for name, basis, ages in states:
        with fixed_route_write(archived, basis, args.route) as adapter:
            adapter.to(device="cuda").requires_grad_(False)
            for index, ((prompts, target), record) in enumerate(zip(samples, output, strict=True)):
                trajectory = []
                for age in AGES:
                    adapter.up.coefficient.copy_(ages[age])
                    values = [score(prompts[view], target, adapter) for view in VIEWS]
                    if age == 0:
                        commitments = tuple(native_stage.tensor_fingerprint(logits) for logits in values)
                        if name == BASES[0]:
                            stock_words.append(commitments)
                        else:
                            require(commitments == stock_words[index], "age-zero native answer score words differ")
                    trajectory.append([float(mean_token_nll(logits, target)) for logits in values])
                record["fitted"][name] = trajectory
    return output


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("training-seal", "development-protocol", "wire", "orientation", "fit-root",
                 "native-helper", "model-root", "fit-work", "fit-authority", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("training-seal-sha256", "development-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--route", choices=ROUTES, required=True)
    args = cli.parse_args()
    require(os.environ.get("SLURM_JOB_PARTITION") == "hpg-rtx6000"
            and os.environ.get("SLURM_JOB_ACCOUNT") in ("joel.harley", "uf-dsi")
            and JOB.fullmatch(os.environ.get("SLURM_JOB_ID", "")) and not os.path.lexists(args.out),
            "native development scores require a separately authorized worker")
    native_stage.pinned(args.development_protocol, args.development_sha256)
    seal = read_json(args.training_seal, args.training_seal_sha256)
    require(seal["study"] == SEAL_STUDY and seal["development_protocol_sha256"] == args.development_sha256
            and seal["development_articles"] == 16 and seal["development_orientation_opened"] is False
            and seal["independent_holdout_opened"] is False and seal["model_run"] is False,
            "development targets require a complete independent training seal")
    native_stage.verify_imports()
    native = native_stage.native_helper(args.native_helper)
    wire = read_json(args.wire, seal["development_wire_sha256"])
    orientation = read_json(args.orientation, seal["development_orientation_sha256"])
    examples = assemble_role(wire, orientation, seal["development_wire_sha256"], 128256, native.USER_HEADER[0])
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "the development worker needs the original native RTX runtime")
    model = native.load_reader(native.admit_model(args.model_root))
    archived, checkpoint = load_parent(args, native)
    require(checkpoint == seal["groups"][f"{args.seed}-{args.route}"]["archived_parent_sha256"],
            "development reader reconstructed a different archived parent")
    base = native_stage.module_version(model)
    score = scoring_function(model, model.model.layers[native_stage.BLOCK - 1],
                             lambda: torch.autocast("cuda", dtype=torch.bfloat16))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        records = evaluate(args, examples, archived, sealed_states(args, seal, args.seed, args.route), score)
    require(native_stage.module_version(model) == base, "native untouched base versions changed")
    args.out.mkdir(mode=0o700)
    metadata = {"study": STUDY, "job_id": os.environ["SLURM_JOB_ID"], "seed": args.seed, "route": args.route,
                "old_checkpoint_sha256": checkpoint, "training_seal_sha256": args.training_seal_sha256,
                "development_protocol_sha256": args.development_sha256, "articles": len(records),
                "ages": list(AGES), "bases": list(BASES), "native_precision": native.REFERENCE_PRECISION,
                "exact_stock_words_in_all_bases": True, "independent_holdout_opened": False,
                "individual_scores_exported": False}
    tape = native_stage.write_once(args.out / "scores.private.json", metadata | {"records": records})
    print(native_stage.write_once(args.out / "execution.safe.json", metadata | {"tape_sha256": tape}),
          "execution.safe.json")


if __name__ == "__main__":
    main()
