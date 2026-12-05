"""Seal mean/write geometry from completed owner-only 2Wiki activation tapes."""

from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path
from subprocess import run

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist

import native_contract as spec
from owner_admission import HANDOFF_SHA256, NATIVE_SOURCE_SHA256, accepted_accounting, Fit
from reduce_native_forward import admit_handoffs, owner_masks, verify_report

STUDY = "kam-2wiki-native-adapter-write-v1"
ORIGINAL_EXECUTION = "d80ee33e6a0a42edec43393f809130f274a442b4f28b044b91016e332a62228d"
DRAW_SEED = 753124
DRAWS = 10_000
BINS = np.linspace(-1.6, 1.6, 17)
OVERVIEW_BINS = np.linspace(-16, 16, 33)


def read_words(path, pin, n):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as inp:
        spec.file_kind(os.fstat(inp.fileno()), private=True)
        spec.require(file_digest(inp, "sha256").hexdigest() == pin, "captured native tape changed")
        inp.seek(0)
        with np.load(inp, allow_pickle=False) as tape:
            shapes = {"write_bf16_words": (n, 4, 4096), "context_bf16_words": (n, 4, 64)}
            spec.require(set(tape.files) == shapes.keys() and len(tape.files) == len(shapes), "unexpected capture keys")
            arrays = []
            for name, shape in shapes.items():
                words = tape[name]
                spec.require(words.dtype == np.uint16 and words.shape == shape, "unexpected native word shape")
                values = (words.astype(np.uint32) << 16).view(np.float32)
                spec.require(np.isfinite(values).all(), "nonfinite represented values")
                arrays.append(values.astype(np.float64))
    return arrays


def seal_receipts(args, wire, handoff, widths, authority):
    original = spec.read_json(args.capture / "original-execution.safe.json", ORIGINAL_EXECUTION)
    found, receipts = {}, {}
    for fit_index, (seed, (selector, account)) in enumerate(zip(spec.SEEDS, args.worker, strict=True)):
        spec.require(selector.endswith(f"_{fit_index}") and account != "bala1s", "unexpected worker selector or account")
        fit = Fit(seed, selector, account)
        fields = "JobIDRaw,JobID,State,ExitCode,AllocTRES,Account,Partition"
        output = run(["sacct", "-X", "-n", "-P", "-j", selector, "-o", fields], capture_output=True, check=True).stdout
        listing = [line.split("|") for line in output.decode().splitlines() if line.strip()]
        raw = [line[0] for line in listing if line[1] == selector]
        spec.require(len(raw) == 1 and spec.JOB.fullmatch(raw[0]), "missing unique completed fit job")
        accepted_accounting(output, fit, raw[0])
        folder = args.capture / f"writes-{seed}"
        spec.owner_dir(folder)
        receipt_file = folder / "receipt.safe.json"
        with receipt_file.open("rb") as handle:
            pin = file_digest(handle, "sha256").hexdigest()
        receipt = spec.read_json(receipt_file, pin, private=True)
        spec.require(receipt["study"] == STUDY and receipt["seed"] == seed and receipt["job"] == raw[0]
                     and receipt["array"] == fit.array and receipt["wire"] == handoff["wire_sha256"]
                     and tuple(receipt["layers"]) == spec.LAYERS and receipt["views_per_state"] == len(widths)
                     and receipt["outputs_exported"] is False and receipt["new_source_sha"] == args.capture_sha
                     and receipt["reference_execution"] == ORIGINAL_EXECUTION, "worker lineage mismatch")
        prior = original["fits"][str(seed)]
        native = args.scored / f"twowiki-native-{seed}" / "receipt.safe.json"
        old = spec.read_json(native, prior["terminal_sha256"], private=True)
        pinned = verify_report(old, seed, prior["job_id_raw"], handoff, wire, widths, authority,
                               spec.NATIVE_PROTOCOL_SHA256, NATIVE_SOURCE_SHA256)
        expected = {f"{arm}-{age}" for arm in spec.ARMS for age in spec.AGES}
        spec.require(set(receipt["states"]) == expected, "missing fit/age capture")
        for arm in spec.ARMS:
            for age in spec.AGES:
                name = f"{arm}-{age}"
                entry = receipt["states"][name]
                spec.require(entry["checkpoint_sha256"] == authority["fits"][str(seed)][arm]["checkpoints"][str(age)]
                             and entry["score_tape_sha256"] == pinned[arm, age]
                             and spec.HEX.fullmatch(entry["sha256"]), "capture mismatched checkpoint or original tape")
                found[seed, arm, age] = read_words(folder / f"{name}.private.npz", entry["sha256"], len(widths))
        receipts[str(seed)] = {"job": raw[0], "account": account, "selector": selector, "receipt_sha256": pin}
    return found, receipts


def pair(values, orientation):
    data = values.reshape(-1, 2, *values.shape[1:])
    sign = (2 * orientation[1::2] - 1).reshape((-1,) + (1,) * (values.ndim - 1))
    return (data[:, 0] + data[:, 1]) / 2, sign * (data[:, 1] - data[:, 0]) / 2


def sq_rms(row):
    distances = pdist(row)
    return float(np.sqrt(np.mean(distances ** 2)))


def gram(row):
    shifted = row - row.mean(axis=0)
    return shifted @ shifted.T


def cka(left, right):
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.vdot(left, right) / denom) if denom > 0 else None


def density(points, edges):
    grid = np.histogram2d(*points.T, bins=edges)[0]
    return [[int(x) if x >= 5 else None for x in col] for col in grid]


def display_basis(found, orientation):
    values, _ = pair(found[spec.SEEDS[0], spec.ARMS[0], spec.AGES[0]][0], orientation)
    index = spec.LAYERS.index(23)
    pooled = values[:, index]
    origin = pooled.mean(axis=0)
    centered = pooled - origin
    powers, uv = np.linalg.eigh(centered @ centered.T)
    axes = centered.T @ uv[:, -2:][:, ::-1] / np.sqrt(powers[-2:][::-1])
    pivots = np.argmax(abs(axes), axis=0)
    axes *= np.sign(axes[pivots, np.arange(2)])
    return index, origin, axes, sq_rms(pooled), float(powers[-2:].sum() / powers.sum())


def metrics(found, orientation, cohort):
    focus, origin, axes, unit, fraction = display_basis(found, orientation)
    output = {}
    rng = np.random.Generator(np.random.PCG64(DRAW_SEED))
    for name in spec.COHORTS:
        keep = cohort == name
        n = int(keep.sum())
        paths = {}
        endpoint_delta = []
        for seed in spec.SEEDS:
            early_writes, _ = pair(found[seed, spec.ARMS[0], spec.AGES[0]][0], orientation)
            early_contexts, _ = pair(found[seed, spec.ARMS[0], spec.AGES[0]][1], orientation)
            early_contexts = early_contexts.reshape(len(keep), 4, 4, 16)
            write_unit = np.array([sq_rms(early_writes[keep, j]) for j in range(4)])
            ctx_unit = np.array([[sq_rms(early_contexts[keep, j, h]) for h in range(4)] for j in range(4)])
            spec.require((write_unit > 0).all() and (ctx_unit > 0).all(), "degenerate early geometry")
            by_arm, points, grams = {}, {}, {}
            for arm in spec.ARMS:
                base, _ = pair(found[seed, arm, spec.AGES[0]][0], orientation)
                base_ctx, _ = pair(found[seed, arm, spec.AGES[0]][1], orientation)
                by_age = {}
                for age in spec.AGES:
                    values, ordered = pair(found[seed, arm, age][0], orientation)
                    ctx, ctx_ordered = pair(found[seed, arm, age][1], orientation)
                    movement = np.linalg.norm((values - base)[keep], axis=-1) / write_unit
                    order = np.linalg.norm(ordered[keep], axis=-1) / write_unit
                    context_shift = np.linalg.norm((ctx - base_ctx)[keep].reshape(n, 4, 4, 16), axis=-1) / ctx_unit
                    context_order = np.linalg.norm(ctx_ordered[keep].reshape(n, 4, 4, 16), axis=-1) / ctx_unit
                    medians = [float(np.median(linkage(pdist(values[keep, j]) / write_unit[j],
                                                        method="single")[:, 2])) for j in range(4)]
                    grams[arm, age] = [gram(values[keep, j]) for j in range(4)]
                    points[arm, age] = np.stack((movement, order), axis=-1)
                    by_age[str(age)] = {"write_displacement": movement.mean(0).tolist(),
                                        "write_order_half_gap": order.mean(0).tolist(),
                                        "context_displacement": context_shift.mean(0).tolist(),
                                        "context_order_half_gap": context_order.mean(0).tolist(),
                                        "median_merge": medians}
                    if seed == spec.SEEDS[0]:
                        projected = (values[keep, focus] - origin) @ axes / unit
                        by_age[str(age)]["density_layer_23_min_five"] = density(projected, BINS)
                        by_age[str(age)]["overview_density_min_five"] = density(projected, OVERVIEW_BINS)
                        by_age[str(age)]["projected_centroid"] = projected.mean(axis=0).tolist()
                by_arm[arm] = by_age
            before, after = spec.AGES[0], spec.AGES[-1]
            linear, silu = spec.ARMS
            endpoint_delta.append((points[silu, after] - points[silu, before])
                                  - (points[linear, after] - points[linear, before]))
            alignment = {str(age): [cka(a, b) for a, b in zip(grams[linear, age], grams[silu, age], strict=True)]
                         for age in spec.AGES}
            paths[str(seed)] = {"arms": by_arm, "matched_arm_linear_cka": alignment,
                                "linear_early_write_units": write_unit.tolist()}
        by_fit = np.stack(endpoint_delta)
        pooled = by_fit.mean(0)
        draws = rng.integers(n, size=(DRAWS, n))
        sample = np.concatenate([pooled[part].mean(axis=1) for part in np.array_split(draws, 40)])
        output[name] = {"families": n, "fits": paths,
                        "paired_silu_minus_linear_64_to_256": {"mean": pooled.mean(0).tolist(),
                          "pointwise_95": np.moveaxis(np.quantile(sample, [.025, .975], axis=0), 0, -1).tolist(),
                          "by_fixed_fit": by_fit.mean(1).tolist()}}
    return {"cohorts": output, "display": {"layer": spec.LAYERS[focus], "seed": spec.SEEDS[0],
                                           "edges": BINS.tolist(), "overview_edges": OVERVIEW_BINS.tolist(),
                                           "retained_input_variance": fraction}}


def main():
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for key in ("out", "capture", "scored", "panels"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--capture-sha", required=True)
    p.add_argument("--worker", nargs=2, action="append", required=True)
    args = p.parse_args()
    for path in (args.out.parent, args.capture, args.scored, args.panels):
        spec.owner_dir(path)
    spec.signed(args.capture / "SOURCE.sha256", args.capture_sha, bytes_out=False)
    spec.signed(args.scored / "SOURCE.sha256", NATIVE_SOURCE_SHA256, bytes_out=False)
    authority = spec.fit_authority(args.scored / "fit-authority.json")
    first, replica = args.panels / "run-1", args.panels / "run-2"
    handoff, wire, widths = admit_handoffs(first, replica, HANDOFF_SHA256)
    found, receipts = seal_receipts(args, wire, handoff, widths, authority)
    cohorts, orientation, _ = owner_masks(first, replica, handoff, wire)
    result = {"study": STUDY + "-owner-geometry", "raw_activations_exported": False,
              "capture_source": args.capture_sha, "verified_views": len(widths) * len(found),
              "workers": receipts, "ages": spec.AGES, "arms": spec.ARMS, "layers": spec.LAYERS,
              "bootstrap_draws": DRAWS, "bootstrap_seed": DRAW_SEED, "paired_metrics": ["write_displacement", "write_order_half_gap"]}
    result.update(metrics(found, orientation, cohorts))
    spec.write_once(args.out, result)
    with args.out.open("rb") as handle:
        print(file_digest(handle, "sha256").hexdigest())


if __name__ == "__main__":
    main()
