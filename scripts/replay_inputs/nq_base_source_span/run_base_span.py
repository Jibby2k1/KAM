"""Replay the sealed source-span intervention with every trained adapter absent."""
from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

import torch

import base_role_contract as contract
import run_fresh_span as fresh
import native_contract as native
import review_stock as old


RECEIPT, SCORE_TAPE = "execution.safe.json", "base-span-scores.private.json"
require = fresh.require
BASE_FORWARDS, EXTRA_EXTREME_FORWARDS = 16, 8


def receipt(meta, tape_sha, layer_output):
    engineering = meta["phase"] == "engineering"
    count = 2 * fresh.ROLE_COUNTS[meta["phase"]]
    require(fresh.exact_keys(layer_output, ("kind", "tuple_length", "tuple_tail_types")),
            "the native return object must be identified")
    kind, arity, tail = (layer_output[key] for key in ("kind", "tuple_length", "tuple_tail_types"))
    require(type(tail) is list and all(type(name) is str and "." in name for name in tail)
            and ((kind == "tensor" and arity is None and not tail)
                 or (kind == "tuple" and type(arity) is int and arity == len(tail) + 1)),
            "the native return structure differs from engineering")
    require((engineering and tape_sha is None) or (not engineering and old.pin(tape_sha)),
            "only confirmation may commit private answer scores")
    return {"study": contract.EXECUTION, **meta, "native_block_index": 15, "native_layer_output": layer_output,
            "articles": count, "articles_by_width": dict.fromkeys(fresh.BANDS, count // 2),
            "forwards": count * BASE_FORWARDS + (2 * EXTRA_EXTREME_FORWARDS if engineering else 0),
            "plain_passive_full_likelihood_checks": 2 * count,
            "embedding_union_full_likelihood_checks": 2 * count, "source_bank_native_word_checks": 12 * count,
            "unselected_rows_exact": True, "shortest_longest_self_future_cases": 2 if engineering else 0,
            "fitted_score_tape_read": False, "confirmation_wire_opened": not engineering,
            "score_tape_sha256": tape_sha, "individual_outputs_exported": False}


def destination(root, role):
    return root / f"base-{role}"


def read_engineering(args, context, material, model):
    folder = destination(args.output_root, "engineering")
    native.owner_dir(folder)
    actual = native.read_json(folder / RECEIPT, args.engineering_sha256, private=True)
    meta = contract.role_identity(context, material, "engineering", args.engineering_job_id, model)
    expected = receipt(meta, None, actual["native_layer_output"])
    fresh.check_execution(actual, expected)
    return actual["native_layer_output"]


def admit_phase(args, context, model, job):
    role = args.phase
    require(old.job_id(job) and job not in context.old_jobs, "a distinct native base job is required")
    engineering = context.material("engineering", args.engineering_dir)
    prior_abi = None
    if role == "engineering":
        require(all(getattr(args, name) is None for name in ("confirmation_dir", "engineering_sha256", "engineering_job_id")),
                "the confirmation role and commitments are unavailable in engineering")
        selected, directory = engineering, args.engineering_dir
    else:
        require(args.confirmation_dir is not None and old.pin(args.engineering_sha256) and old.job_id(args.engineering_job_id)
                and args.engineering_job_id != job, "confirmation requires a separately completed base engineering job")
        prior_abi = read_engineering(args, context, engineering, model)
        directory = args.confirmation_dir
        selected = context.material("confirmation", directory)
        require(all(selected[field] != engineering[field] for field in ("wire_sha256", "ranges_sha256", "membership_sha256")),
                "protected role separation is missing")
    meta = contract.role_identity(context, selected, role, job, model, args.engineering_sha256)
    return meta, context.eligible_role(role, directory, selected), prior_abi


def publish(root, meta, layer_output, records):
    out = destination(root, meta["phase"])
    require(not os.path.lexists(out), "the base phase has already been sealed")
    temp = Path(mkdtemp(prefix=".base-source-span-", dir=root))
    try:
        tape_sha = None
        if records is not None:
            require(meta["phase"] == "confirmation" and len(records) == 2 * fresh.ROLE_COUNTS["confirmation"],
                    "only a complete confirmation role can issue per-article scores")
            native.write_once(temp / SCORE_TAPE, {"study": contract.TAPE, **meta, "rows": records})
            with (temp / SCORE_TAPE).open("rb") as stream:
                tape_sha = file_digest(stream, "sha256").hexdigest()
        native.write_once(temp / RECEIPT, receipt(meta, tape_sha, layer_output))
        require(not os.path.lexists(out), "fixed phase destination appeared during publication")
        os.rename(temp, out)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    return out / RECEIPT


@torch.inference_mode()
def run(args):
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_pretrained_adapters import mixed_precision
    from run_base_span_case import native_case, untouched_stack
    from run_fit_probe import verify_registered_model
    from run_native_forward import approved_imports, native_precision, read_reference_fits

    context = contract.read_context(args)
    approved_imports(args.runtime_stage)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native_precision() == native.REFERENCE_PRECISION, "exact HPG native arithmetic is required")
    out = destination(args.output_root, args.phase)
    require(not os.path.lexists(out), "the pretrained control phase already exists")
    model_receipt = contract.model_binding(args.model_root)
    meta, cases, prior_abi = admit_phase(args, context, model_receipt, os.environ.get("SLURM_JOB_ID", ""))
    fit_metadata = [fit["identity"] for seed in fresh.SEEDS
                    for fit in read_reference_fits(args.training_root, context.authority, seed).fits.values()]
    verified = verify_registered_model(args.model_root, fit_metadata)
    require(verified == (native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"]),
            "the base must use exactly the archived training-model bytes")
    native.signed(args.model_root / "model/tokenizer_config.json", native.TOKENIZER_CONFIG_SHA256, bytes_out=False)
    model, _ = load_registered_model(args.model_root)
    require(tuple(layers_for(model)) == native.LAYERS and not model.training and native.LAYERS[1] == 15,
            "the frozen Llama cut or evaluation mode differs")
    engineering = args.phase == "engineering"
    extreme_indices = set(fresh.development.extremes(cases)) if engineering else set()
    result, observed = [], None
    with untouched_stack(model) as stack:
        for index, case in enumerate(cases):
            extreme = index in extreme_indices
            replay = native_case(model, stack, mixed_precision, case, index, canary=extreme)
            abi = replay.controls["native_block_output"]
            fresh.check_execution(replay.controls, {
                "native_forwards": BASE_FORWARDS + EXTRA_EXTREME_FORWARDS * extreme,
                "unhooked_passive_likelihood_word_checks": 2, "exact_issued_host_donor_and_outside_row_checks": 12,
                "embedding_union_opposite_full_embedding_and_likelihood_word_checks": 2,
                "self_union_likelihood_word_checks": 4 * extreme, "same_width_future_bank_checks": 2 * extreme,
                "native_block_output": abi,
            })
            require(observed is None or old.same_tree(observed, abi), "native output layout differed across cases")
            observed = abi
            if not engineering:
                result.append(replay.record)
    require(observed is not None and (prior_abi is None or old.same_tree(prior_abi, observed))
            and native_precision() == native.REFERENCE_PRECISION, "decoder output ABI or precision drifted")
    return publish(args.output_root, meta, observed, None if engineering else result)


def make_parser():
    parser = ArgumentParser(description=__doc__)
    for name in ("base-stage", "runtime-stage", "output-root", "prospect", "protocol", "source-protocol", "fresh-result",
                 "source-receipt", "fit-authority", "engineering-dir", "model-root", "training-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("base-source-sha256", "fresh-result-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--confirmation-dir", type=Path)
    parser.add_argument("--engineering-sha256")
    parser.add_argument("--engineering-job-id")
    parser.add_argument("--phase", choices=tuple(fresh.ROLE_COUNTS), required=True)
    return parser


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    result = run(make_parser().parse_args())
    with result.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), result.name, flush=True)
