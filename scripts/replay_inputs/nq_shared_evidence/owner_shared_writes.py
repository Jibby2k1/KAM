"""Extract an owner-only writes and up-weight capsule from the frozen NQ replay."""
from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path

import numpy as np
import torch

import development_gate as gate
import native_contract as native
import review_stock as stock
from feasibility import FROZEN_ARTICLES, PRIOR_REVIEW_SHA256, admit_prior, cells_for_fit, same_tree
from run_native_forward import approved_imports, read_reference_fits
from run_upstream_stock import HIDDEN, SITE_INDEX, admit_wire


PROTOCOL_SHA256 = "99e2216048145f7ffb2c631f22f1132d9c1aa8052baa2e4aed58cc2cdf56a64d"
STUDY = "kam-nq-shared-evidence-write-extraction-v1"
WIDTH = 64


def checkpoint_matrices(state):
    name = f"{SITE_INDEX}.up.weight"
    matrix = state.get(name)
    native.require(isinstance(matrix, torch.Tensor) and matrix.device.type == "cpu"
                   and matrix.shape == (HIDDEN, WIDTH) and matrix.dtype == torch.float32
                   and f"{SITE_INDEX}.up.bias" not in state and bool(torch.isfinite(matrix).all()),
                   "the frozen FP32 adapter up map has unsupported geometry")
    # The registered native forward executes this bias-free nn.Linear with
    # CUDA BF16 autocast. Derive its effective weight words from checkpoint
    # weights; the original tape observed the resulting BF16 write only.
    effective = matrix.to(torch.bfloat16).float()
    native.require(bool(torch.isfinite(effective).all()), "autocast weight is nonfinite")
    return effective.numpy(), matrix.numpy()


def build_capsule(rows, tapes, banks):
    ordered = (tuple(gate.SEEDS), tuple(gate.ARMS), tuple(gate.AGES))
    states = tuple(map(len, ordered))
    matrices = np.empty((*states, HIDDEN, WIDTH), np.float32)
    effective = np.empty_like(matrices)
    writes = np.empty((*states, len(rows), len(gate.STOCK_WORLDS), HIDDEN), np.float32)
    for fit_position, seed in enumerate(ordered[0]):
        indexed = cells_for_fit(tapes[seed], rows)
        for arm_position, arm in enumerate(ordered[1]):
            for age_position, age in enumerate(ordered[2]):
                destination = (fit_position, arm_position, age_position)
                effective[destination], matrices[destination] = checkpoint_matrices(banks[seed][arm, age][0])
                for article in range(len(rows)):
                    intact, removed, sham = indexed[arm, age, article]
                    writes[(*destination, article)] = np.stack(
                        [row.float().numpy() for row in (intact.stock_up, removed, sham)])
    return {"up_writes": writes, "up_effective": effective, "up_checkpoint": matrices,
            "ids": np.array([row["id"] for row in rows]), "widths": np.array([row["prompt_width"] for row in rows]),
            "fits": np.array(ordered[0]), "arms": np.array(ordered[1]), "ages": np.array(ordered[2]),
            "worlds": np.array(gate.STOCK_WORLDS)}


@torch.inference_mode()
def run(args):
    from run_fit_probe import admit_weights

    native.require(args.protocol_sha256 == PROTOCOL_SHA256 and args.prior_review_sha256 == PRIOR_REVIEW_SHA256
                   and not os.path.lexists(args.capsule) and not os.path.lexists(args.receipt),
                   "expected the frozen protocol, exact prior review and new output paths")
    for path in (args.stage, args.wire.parent, args.prior_review.parent, args.capsule.parent, args.receipt.parent):
        native.owner_dir(path)
    native.signed(args.protocol, args.protocol_sha256, bytes_out=False)
    native.signed(args.stage / "SOURCE.sha256", args.source_manifest_sha256, bytes_out=False)
    approved_imports(args.stage)
    rows = admit_wire(native.read_json(args.wire, args.wire_sha256, private=True), stock.PROTOCOL_SHA256)
    native.require(len(rows) == FROZEN_ARTICLES, "the preregistered article roster differs")
    lineage = {"protocol_sha256": stock.PROTOCOL_SHA256, "source_manifest_sha256": args.source_manifest_sha256,
               "wire_sha256": args.wire_sha256, "runtime_sha256": native.ARCHIVED_RUNTIME_SHA256,
               "fit_authority_sha256": native.FIT_AUTHORITY_SHA256}
    original = native.read_json(args.prior_review, args.prior_review_sha256, private=True)
    admit_prior(original, lineage, rows)
    authority = native.fit_authority(args.fit_authority)
    torch.set_num_threads(1)
    tapes, receipts = stock.load_attested(args.stage, args.fit, lineage, authority, len(rows))
    native.require(same_tree(original["fit_receipts"], {str(seed): receipts[seed] for seed in gate.SEEDS}),
                   "stock workers differ from the reviewed fit and canary seals")
    banks = {}
    for seed in gate.SEEDS:
        fits = read_reference_fits(args.work, authority, seed)
        banks[seed], pins = admit_weights(args.work, fits, seed)
        used = {arm: {str(age): pins[arm][str(age)] for age in gate.AGES} for arm in gate.ARMS}
        native.require(same_tree(used, receipts[seed]["checkpoints_sha256"]), "the up weights and native writes differ in lineage")

    capsule = build_capsule(rows, tapes, banks)
    with args.capsule.open("xb") as stream:
        np.savez_compressed(stream, **capsule)
    with args.capsule.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    native.write_once(args.receipt, {"study": STUDY, "capsule_sha256": digest,
                        "protocol_sha256": args.protocol_sha256, "archived_lineage": lineage,
                        "fit_receipts": {str(seed): receipts[seed] for seed in gate.SEEDS},
                        "articles": len(rows), "worlds": len(gate.STOCK_WORLDS),
                        "fits": len(gate.SEEDS), "states": len(gate.SEEDS) * len(gate.ARMS) * len(gate.AGES),
                        "effective_matrix": "derived_bf16_weight_words",
                        "saved_scores_accessed": False, "model_forward_run": False,
                        "capsule_export_allowed": False})
    with args.receipt.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), args.receipt.name)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("stage", "protocol", "wire", "fit-authority", "prior-review", "work", "capsule", "receipt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("protocol-sha256", "source-manifest-sha256", "wire-sha256", "prior-review-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--fit", nargs=3, action="append", required=True, metavar=("SEED", "STOCK_EXECUTION_SHA", "STOCK_JOB"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
