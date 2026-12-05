"""Admit sealed terminal crosses and reduce the two-by-two native effects."""

from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path
from subprocess import run

import numpy as np

import native_contract as spec
from owner_admission import ACCOUNT_FIELDS, Fit, HANDOFF_SHA256, NATIVE_SOURCE_SHA256, accepted_accounting
from reduce_native_forward import admit_handoffs, open_tape, owner_masks, verify_report

STUDY = "kam-2wiki-native-terminal-cross-v1"
OLD_EXECUTION = "d80ee33e6a0a42edec43393f809130f274a442b4f28b044b91016e332a62228d"
AGES = (64, 256)
DRAWS = 20_000
SEED = 835147
METRICS = ("gold_margin", "order_half_gap", "strict_both_orders", "real_numerator")
EFFECTS = ("stock", "write", "recipient", "interaction", "write_in_linear", "write_in_silu")


def private_digest(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        spec.file_kind(os.fstat(handle.fileno()), private=True)
        return file_digest(handle, "sha256").hexdigest()


def arrays(path, stamp, n):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        spec.file_kind(os.fstat(handle.fileno()), private=True)
        spec.require(file_digest(handle, "sha256").hexdigest() == stamp, "native terminal tape changed")
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as capture:
            spec.require(set(capture.files) == {"logits", "numerator"} and len(capture.files) == 2, "unexpected tape keys")
            logits, numerator = capture["logits"], capture["numerator"]
    spec.require(logits.shape == (n, 2, 2, 2) and logits.dtype == np.float32
                 and numerator.shape == (n, 2, 2) and numerator.dtype == np.float64
                 and np.isfinite(logits).all() and np.isfinite(numerator).all(), "unexpected or nonfinite terminal tape")
    return logits, numerator


def admit(args, handoff, wire, widths, authority):
    old = spec.read_json(args.scored_execution, OLD_EXECUTION, private=True)
    evidence, worker = {}, {}
    for f, (seed, (selector, account)) in enumerate(zip(spec.SEEDS, args.worker, strict=True)):
        spec.require(selector.endswith(f"_{f}") and account in ("uf-dsi", "joel.harley"), "unexpected fit account or selector")
        fit = Fit(seed, selector, account)
        cmd = ["sacct", "-X", "-n", "-P", "-j", selector, "-o", ACCOUNT_FIELDS]
        execution = run(cmd, capture_output=True, check=True).stdout
        fields = [line.split("|") for line in execution.decode().splitlines() if line.strip()]
        spec.require(all(len(row) == 7 for row in fields), "invalid Slurm accounting")
        jobs = [row[0] for row in fields if row[1] == selector]
        spec.require(len(jobs) == 1 and spec.JOB.fullmatch(jobs[0]), "missing completed registered worker")
        accepted_accounting(execution, fit, jobs[0])
        folder = args.cross / f"terminal-{seed}"
        spec.owner_dir(folder)
        terminal_path = folder / "receipt.safe.json"
        digest = private_digest(terminal_path)
        receipt = spec.read_json(terminal_path, digest, private=True)
        prior = private_digest(args.prior / f"writes-{seed}" / "receipt.safe.json")
        spec.require(receipt["study"] == STUDY and receipt["job"] == jobs[0] and receipt["array"] == fit.array
                     and receipt["seed"] == seed and receipt["wire"] == handoff["wire_sha256"]
                     and receipt["source"] == args.cross_sha and receipt["prior_write_receipt"] == prior
                     and receipt["views_per_age"] == len(widths) and receipt["calibration_only"] is True
                     and receipt["private_outputs_exported"] is False and receipt["physical_checks_per_recipient_age"] == 8
                     and set(receipt["states"]) == set(map(str, AGES)), "incomplete or mismatched terminal worker receipt")
        worker[str(seed)] = {"selector": selector, "account": account, "job": jobs[0], "receipt_sha256": digest}
        old_fit = old["fits"][str(seed)]
        original = args.scored / f"twowiki-native-{seed}"
        prior_report = spec.read_json(original / "receipt.safe.json", old_fit["terminal_sha256"], private=True)
        old_scores = verify_report(prior_report, seed, old_fit["job_id_raw"], handoff, wire, widths, authority,
                                   spec.NATIVE_PROTOCOL_SHA256, NATIVE_SOURCE_SHA256)
        for age in AGES:
            entry = receipt["states"][str(age)]
            expected = [authority["fits"][str(seed)][arm]["checkpoints"][str(age)] for arm in spec.ARMS]
            spec.require(entry["checkpoints"] == expected, "terminal checkpoint lineage mismatch")
            logits, numerator = arrays(folder / f"{age}.private.npz", entry["sha256"], len(widths))
            for a, arm in enumerate(spec.ARMS):
                before = open_tape(original / f"{arm}-{age}.private.npz", old_scores[arm, age])["logits"]
                spec.require(np.array_equal(logits[:, a, a, :].copy().view(np.uint32), before.view(np.uint32)),
                             "isolated stock diagonal does not reproduce original option words")
            evidence[seed, age] = logits, numerator
    return evidence, worker


def family_cells(logits, numerator, orientation):
    sign = (2 * orientation - 1).reshape(-1, 1, 1)
    raw = logits[..., 1].astype(np.float64) - logits[..., 0]
    signed = (raw * sign).reshape(-1, 2, 2, 2)
    scalar = (numerator * sign).reshape(-1, 2, 2, 2)
    return np.stack((signed.mean(1), np.abs(signed[:, 1] - signed[:, 0]) / 2,
                     (signed > 0).all(1), scalar.mean(1)), axis=1)


def effects(cells):
    ll, ls, sl, ss = (cells[..., r, w] for r, w in ((0, 0), (0, 1), (1, 0), (1, 1)))
    write_l, write_s = ls - ll, ss - sl
    write = (write_l + write_s) / 2
    host = ((sl - ll) + (ss - ls)) / 2
    np.testing.assert_allclose(write + host, ss - ll, rtol=0, atol=1e-12)
    return np.stack((ss - ll, write, host, write_s - write_l, write_l, write_s), axis=-1)


def summarize(values, draw):
    pooled = values.mean(axis=0)
    sampled = np.concatenate([pooled[block].mean(axis=1) for block in np.array_split(draw, 40)])
    return {"mean": pooled.mean(axis=0).tolist(),
            "pointwise_95": np.moveaxis(np.quantile(sampled, [.025, .975], axis=0), 0, -1).tolist(),
            "by_fixed_fit": values.mean(axis=1).tolist()}


def analyze(evidence, cohorts, orientation):
    out = {}
    rng = np.random.Generator(np.random.PCG64(SEED))
    for cohort in ("unlinked", "linked"):
        keep = cohorts == cohort
        spec.require(int(keep.sum()) == spec.FROZEN_COUNTS[cohort], "terminal cohort changed")
        cells = np.asarray([[family_cells(*evidence[seed, age], orientation)[keep] for age in AGES] for seed in spec.SEEDS])
        effects_by_age = [effects(cells[:, a]) for a in range(len(AGES))]
        draw = rng.integers(int(keep.sum()), size=(DRAWS, int(keep.sum())))
        real_sign = []
        for age in AGES:
            equality = np.stack([
                (evidence[seed, age][0][..., 1] > evidence[seed, age][0][..., 0]) ==
                (evidence[seed, age][1] > 0) for seed in spec.SEEDS
            ])[:, np.repeat(keep, 2)]
            real_sign.append({"same_A_vs_B_threshold": int(equality.sum()), "cells": equality.size})
        out[cohort] = {"families": int(keep.sum()),
                       "ages": {str(age): {"cells": summarize(cells[:, i], draw),
                                           "effects": summarize(effects_by_age[i], draw)} for i, age in enumerate(AGES)},
                       "late_minus_early": summarize(effects_by_age[1] - effects_by_age[0], draw),
                       "numerator_sign_agreement": dict(zip(map(str, AGES), real_sign, strict=True))}
    return out


def main():
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for arg in ("out", "cross", "scored", "scored-execution", "panels", "prior"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--cross-sha", required=True)
    p.add_argument("--worker", nargs=2, action="append", required=True)
    args = p.parse_args()
    for path in (args.out.parent, args.cross, args.scored, args.panels, args.prior):
        spec.owner_dir(path)
    spec.signed(args.cross / "SOURCE.sha256", args.cross_sha, bytes_out=False)
    spec.signed(args.scored / "SOURCE.sha256", NATIVE_SOURCE_SHA256, bytes_out=False)
    authority = spec.fit_authority(args.scored / "fit-authority.json")
    first, replica = args.panels / "run-1", args.panels / "run-2"
    handoff, wire, widths = admit_handoffs(first, replica, HANDOFF_SHA256)
    evidence, workers = admit(args, handoff, wire, widths, authority)
    cohorts, orientation, _ = owner_masks(first, replica, handoff, wire)
    spec.write_once(args.out, {"study": STUDY + "-owner", "workers": workers, "source": args.cross_sha,
                    "calibration_only": True, "private_outputs_exported": False, "ages": AGES, "seeds": spec.SEEDS,
                    "metrics": METRICS, "effects": EFFECTS, "arms": spec.ARMS, "draws": DRAWS, "bootstrap_seed": SEED,
                    "verified_stock_views": len(widths) * len(evidence) * 2, "physical_swap_or_restore_checks": 8 * len(evidence) * 2,
                    "results": analyze(evidence, cohorts, orientation)})
    print(private_digest(args.out), flush=True)


if __name__ == "__main__":
    main()
