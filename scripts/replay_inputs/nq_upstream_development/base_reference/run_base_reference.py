#!/usr/bin/env python3
"""Score the fixed Natural Questions development panel with untouched Llama."""
from argparse import ArgumentParser
from hashlib import file_digest
import math
import os
from pathlib import Path

import numpy as np


STUDY = "kam-nq-upstream-development-base-reference-v1"
DEVELOPMENT_SHA = "1c14bd319409b4bd03caea96955010d507a903543170bf848b4c7d66131808b4"
REFERENCE_SHA = "f8212dfae088a8565da8f05a33e0fa1423fd9f655b8f3b1c40ac329daf85579c"
WIRE_SHA = "76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d"
QUALIFICATION_SHA = "0427dd9c7fee25936515ffee0c8bdd2f4bb056d3766f9f99c46cb28820cd7d79"
ARTICLES = 52
WORLDS = ("intact", "removed", "sham")
MEASURES = ("mean", "first", "summed")
CONTRASTS = ("sham_minus_removed", "intact_minus_removed")
DRAW_COUNT, DRAW_SEED = 20_000, 901249
BOOTSTRAP = {"generator": "PCG64", "draws": DRAW_COUNT, "seed": DRAW_SEED, "interval": "two_sided_95_percentile"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def collect(rows, score):
    values = np.empty((len(rows), len(WORLDS), len(MEASURES)), dtype=np.float64)
    bands = {"2k-4k": 0, "4k-8k": 0}
    for ordinal, row in enumerate(rows):
        bands["2k-4k" if row["prompt_width"] <= 4096 else "4k-8k"] += 1
        shift = ordinal % len(WORLDS)
        for world in WORLDS[shift:] + WORLDS[:shift]:
            result = score(row["views"][world], row["target"])
            require(set(result) == set(MEASURES), "teacher-forced likelihood fields changed")
            mean, first, total = (result[k] for k in MEASURES)
            require(all(type(v) is float and math.isfinite(v) and v <= 0 for v in (mean, first, total)),
                    "teacher-forced stock scores must be finite log probabilities")
            require(total <= first and math.isclose(total, mean * len(row["target"]),
                                                    rel_tol=1e-14, abs_tol=1e-14),
                    "same-target score normalization changed")
            values[ordinal, WORLDS.index(world)] = mean, first, total
    return values, bands


def paired_summary(values):
    require(values.ndim == 3 and values.shape[0] > 0 and values.shape[1:] == (3, 3)
            and np.isfinite(values).all(), "whole-article stock rows no longer align")
    count = len(values)
    indices = np.random.Generator(np.random.PCG64(DRAW_SEED)).integers(
        0, count, size=(DRAW_COUNT, count), dtype=np.int64
    )
    multiplicities = np.zeros(indices.shape, dtype=np.int16)
    np.add.at(multiplicities, (np.arange(DRAW_COUNT)[:, None], indices), 1)
    weights = multiplicities.astype(np.float64)
    summaries = {}
    for name, world in zip(CONTRASTS, ("sham", "intact"), strict=True):
        contrasts = values[:, WORLDS.index(world)] - values[:, WORLDS.index("removed")]
        estimates = contrasts.mean(axis=0)
        intervals = np.quantile((weights @ contrasts) / count, [.025, .975], axis=0, method="linear").T
        summaries[name] = {}
        for k, measure in enumerate(MEASURES):
            differences = contrasts[:, k]
            summaries[name][measure] = {
                "mean": float(estimates[k]), "ci95": intervals[k].tolist(),
                "positive_articles": int((differences > 0).sum()),
                "negative_articles": int((differences < 0).sum()),
                "ties": int((differences == 0).sum()),
            }
    world_means = {name: dict(zip(MEASURES, means.tolist(), strict=True))
                   for name, means in zip(WORLDS, values.mean(axis=0), strict=True)}
    return summaries, world_means


def run(args):
    import torch

    import native_contract as native
    from run_native_forward import approved_imports, native_precision, read_reference_fits
    from run_upstream_stock import WORLDS as REGISTERED_WORLDS, admit_wire, answer_likelihood

    native.owner_dir(args.stage)
    native.owner_dir(args.out.parent)
    require(not args.out.exists() and not args.out.is_symlink(), "the reference output already exists")
    require((args.protocol_sha256, args.reference_prospect_sha256, args.wire_sha256)
            == (DEVELOPMENT_SHA, REFERENCE_SHA, WIRE_SHA), "a frozen reference input commitment differs")
    native.signed(args.protocol, DEVELOPMENT_SHA, bytes_out=False)
    native.signed(args.reference_prospect, REFERENCE_SHA, bytes_out=False)
    native.signed(args.stage / "source-qualification.safe.json", QUALIFICATION_SHA, bytes_out=False)
    native.signed(args.stage / "SOURCE.sha256", args.source_manifest_sha256, bytes_out=False)
    approved_imports(args.stage)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native_precision() == native.REFERENCE_PRECISION, "the exact registered RTX precision is required")

    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_live_token_factorial import LiveTokenStack
    from kam_pretrained_adapters import mixed_precision
    from run_fit_probe import verify_registered_model

    job = os.environ.get("SLURM_JOB_ID", "")
    require(native.JOB.fullmatch(job), "a registered scheduler job is required")
    rows = admit_wire(native.read_json(args.wire, WIRE_SHA, private=True), DEVELOPMENT_SHA)
    require(len(rows) == ARTICLES and WORLDS == REGISTERED_WORLDS, "the exact 52-article roster or worlds changed")
    authority = native.fit_authority(args.fit_authority)
    identities = [fit["identity"] for seed in native.SEEDS
                  for fit in read_reference_fits(args.work, authority, seed).fits.values()]
    identity = verify_registered_model(args.root, identities)
    require(identity == (native.MODEL, native.REVISION, native.REFERENCE_PRECISION["gpu"]),
            "the original base model identity differs")
    native.signed(args.root / "model" / "tokenizer_config.json", native.TOKENIZER_CONFIG_SHA256, bytes_out=False)
    with (args.root / "model-sha256.txt").open("rb") as file:
        model_receipt = file_digest(file, "sha256").hexdigest()

    model, _ = load_registered_model(args.root)
    require(tuple(layers_for(model)) == native.LAYERS and not model.training,
            "the registered model layout or evaluation mode differs")
    # The archived pretrained stack registers no adapter hooks or tensors.
    stack = LiveTokenStack(model, native.SEEDS[0], "pretrained")
    stack.active = False

    def score(prompt, target):
        return answer_likelihood(model, stack, prompt, target, mixed_precision).summaries()

    try:
        require(not stack.handles and not stack.modules and not stack.active, "the pretrained stack has active adapters")
        values, bands = collect(rows, score)
        require(not stack.handles and not stack.modules and not stack.active, "an adapter entered the reference forward")
    finally:
        stack.close()
    require(native_precision() == native.REFERENCE_PRECISION, "native precision changed during the reference")
    summaries, world_means = paired_summary(values)
    result = {
        "study": STUDY, "job_id": job, "protocol_sha256": DEVELOPMENT_SHA,
        "reference_prospect_sha256": REFERENCE_SHA, "wire_sha256": WIRE_SHA,
        "source_qualification_sha256": QUALIFICATION_SHA, "source_manifest_sha256": args.source_manifest_sha256,
        "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256, "fit_authority_sha256": native.FIT_AUTHORITY_SHA256,
        "model": {"id": native.MODEL, "revision": native.REVISION, "receipt_sha256": model_receipt},
        "native_precision": native.REFERENCE_PRECISION, "articles": ARTICLES, "articles_by_width": bands,
        "scored_presentations": ARTICLES * len(WORLDS), "worlds": list(WORLDS),
        "units": {"mean": "nats_per_answer_token", "first": "nats_first_answer_token", "summed": "nats_answer"},
        "world_means": world_means, "paired": summaries, "bootstrap": BOOTSTRAP.copy(),
        "adapter_modules_installed": 0, "adapter_weight_checkpoints_loaded": 0, "donor_continuations": 0,
        "development_reference_only": True, "per_article_scores_exported": False,
    }
    native.write_once(args.out, result)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("stage", "root", "work", "protocol", "wire", "fit-authority", "reference-prospect", "out"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    for key in ("protocol-sha256", "wire-sha256", "source-manifest-sha256", "reference-prospect-sha256"):
        cli.add_argument(f"--{key}", required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
