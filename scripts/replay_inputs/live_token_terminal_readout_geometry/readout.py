"""Quantify the readout-aligned part of the archived native write geometry."""

from argparse import ArgumentParser, Namespace
from hashlib import file_digest
from importlib.machinery import SourceFileLoader
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist
import torch

import native_contract as spec
from owner_admission import HANDOFF_SHA256, NATIVE_SOURCE_SHA256
from reduce_native_forward import admit_handoffs, owner_masks

MANIFEST = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
INDEX = "146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b"
SHARD = "67e9ad31c8c32abf3a55ee7fc7217b3ecb35fd3c74d98a5bd233e0e4d6964f46"
WRITE_SOURCE = "0cc645e5e98c3d2ee34135e3139ce9508c9b105b0cf449dab4ba3524fdcec405"
CROSS_SOURCE = "d80b0d657da19b9aac1a656886fd71c935c07f14e4cc499f51529b016e88e469"
WRITE_REDUCER = "087ac036776aab2fcd42796a59029e10a9879d20640e7eeec611d894a40d1fc5"
CROSS_REDUCER = "8d18d7e938488118ce2cf929be0f629e2a15f49955e3fd44bcedbf1acbfa8a9d"
WRITE_WORKERS = (("54299493_0", "uf-dsi"), ("54299493_1", "uf-dsi"), ("54299494_2", "joel.harley"))
CROSS_WORKERS = (("54300442_0", "uf-dsi"), ("54300442_1", "uf-dsi"), ("54300443_2", "joel.harley"))
DRAWS = 20_000
SEED = 537169
NORM_TOL = 2e-12


def answer_axis(model):
    index_path = model / "model/model.safetensors.index.json"
    manifest = spec.signed(model / "model-sha256.txt", MANIFEST).decode()
    entries = {filename: pin for pin, filename in (row.split() for row in manifest.splitlines())}
    index = spec.read_json(index_path, INDEX)["weight_map"]
    spec.require(entries[index_path.name] == INDEX and index["model.norm.weight"] == index["lm_head.weight"],
                 "terminal parameter lineage differs")
    shard = model / "model" / index["model.norm.weight"]
    spec.require(shard.name == "model-00004-of-00004.safetensors" and entries[shard.name] == SHARD,
                 "unexpected terminal checkpoint shard")
    spec.signed(shard, SHARD, bytes_out=False)
    with safe_open(shard, framework="pt", device="cpu") as reader:
        gamma = reader.get_tensor("model.norm.weight").to(torch.bfloat16).double().numpy()
        head = reader.get_slice("lm_head.weight")[32:34].to(torch.bfloat16).double().numpy()
    spec.require(gamma.shape == (4096,) and head.shape == (2, 4096), "unexpected final layer geometry")
    result = gamma * (head[1] - head[0])
    spec.require(np.isfinite(result).all() and np.linalg.norm(result) > 0, "degenerate answer axis")
    return result


def energy(delta, axis):
    projected = delta @ axis
    full = np.einsum("ij,ij->i", delta, delta)
    along = projected ** 2
    residual = delta - projected[:, None] * axis
    np.testing.assert_allclose(full, along + np.einsum("ij,ij->i", residual, residual), rtol=1e-13, atol=1e-13)
    return full, along


def ceiling(delta, energy_sum):
    # The largest attainable in-sample fraction among all unit axes.
    if energy_sum <= 0:
        return None
    return float(np.linalg.eigvalsh(delta @ delta.T)[-1] / energy_sum)


def ratio(x):
    return np.divide(x[..., 1], x[..., 0], out=np.zeros_like(x[..., 0]), where=x[..., 0] > 0)


def stats(records, ceilings, draw):
    powers = np.asarray(records)  # fit, family, full/along
    pooled = powers.mean(axis=0)
    samples = np.concatenate([ratio(pooled[group].sum(axis=1)) for group in np.array_split(draw, 40)])
    nonzero = powers[..., 0] > 0
    return {"pooled_fraction": float(ratio(pooled.sum(axis=0))),
            "pointwise_95": np.quantile(samples, [.025, .975]).tolist(),
            "by_fit": ratio(powers.sum(axis=1)).tolist(),
            "median_individual_fraction": float(np.median(ratio(powers)[nonzero])),
            "nonzero_family_fit_records": int(nonzero.sum()), "in_sample_leading_axis_by_fit": ceilings}


def paired(writes, label):
    rows = writes.reshape(-1, 2, writes.shape[-1])
    return rows.mean(axis=1), (rows[:, 1] - rows[:, 0]) * label[:, None] / 2


def orthogonal(points, axis):
    return points - (points @ axis)[:, None] * axis


def gram(points):
    centered = points - points.mean(axis=0)
    return centered @ centered.T


def cka(left, right):
    return float(np.vdot(left, right) / np.linalg.norm(left) / np.linalg.norm(right))


def merges(values, scale):
    return float(np.median(linkage(pdist(values) / scale, method="single")[:, 2]))


def analyze(found, cohorts, orientation, axis):
    output = {}
    rng = np.random.Generator(np.random.PCG64(SEED))
    label = 2 * orientation[1::2] - 1
    for name in ("unlinked", "linked"):
        keep = cohorts == name
        n = int(keep.sum())
        draw = rng.integers(n, size=(DRAWS, n))
        results, recurrence = {}, {}
        units = {}
        for seed in spec.SEEDS:
            center, _ = paired(found[seed, spec.ARMS[0], 64], label)
            units[seed] = float(np.sqrt(np.mean(pdist(center[keep]) ** 2)))
        for age in spec.AGES:
            retained = {key: [] for key in ("mean", "order_half_gap")}
            bounds = {key: [] for key in retained}
            ckas = []
            for seed in spec.SEEDS:
                w_l, w_s = (found[seed, arm, age] for arm in spec.ARMS)
                for kind, vectors in zip(retained, paired(w_s - w_l, label), strict=True):
                    delta = vectors[keep]
                    powers = np.stack(energy(delta, axis), axis=-1)
                    retained[kind].append(powers)
                    bounds[kind].append(ceiling(delta, powers[:, 0].sum()))
                centers = [paired(data, label)[0][keep] for data in (w_l, w_s)]
                outside = [orthogonal(a, axis) for a in centers]
                ckas.append({"full": cka(*(gram(a) for a in centers)),
                             "without_answer_axis": cka(*(gram(a) for a in outside)),
                             "merge_scale": units[seed],
                             "full_merge": [merges(a, units[seed]) for a in centers],
                             "without_axis_merge": [merges(a, units[seed]) for a in outside]})
            results[str(age)] = {kind: stats(retained[kind], bounds[kind], draw) for kind in retained}
            recurrence[str(age)] = dict(zip(map(str, spec.SEEDS), ckas, strict=True))
        motion = {}
        for arm in spec.ARMS:
            by_kind = {key: [] for key in ("mean", "order_half_gap")}
            maxima = {key: [] for key in by_kind}
            for seed in spec.SEEDS:
                start, end = (found[seed, arm, age] for age in (64, 256))
                for kind, vectors in zip(by_kind, paired(end - start, label), strict=True):
                    delta = vectors[keep]
                    powers = np.stack(energy(delta, axis), axis=-1)
                    by_kind[kind].append(powers)
                    maxima[kind].append(ceiling(delta, powers[:, 0].sum()))
            motion[arm] = {kind: stats(by_kind[kind], maxima[kind], draw) for kind in by_kind}
        output[name] = {"families": n, "between_arms": results, "within_arm_64_to_256": motion,
                        "write_geometry_without_answer_axis": recurrence}
    return output


def reproduce(found, terminal, direction):
    largest = 0.
    cells = 0
    for seed in spec.SEEDS:
        for age in (64, 256):
            arithmetic = (found[seed, spec.ARMS[1], age] - found[seed, spec.ARMS[0], age]) @ direction
            numerator = terminal[seed, age][1]
            residue = arithmetic[:, None] - (numerator[..., 1] - numerator[..., 0])
            largest = max(largest, float(np.max(np.abs(residue))))
            cells += residue.size
    spec.require(largest <= NORM_TOL, "terminal numerator crossing did not reproduce from the frozen write geometry")
    return {"max_error": largest, "verified_crossed_numerator_differences": cells}


def imported_reader(name, path, pin):
    spec.signed(path, pin, bytes_out=False)
    from importlib.util import module_from_spec, spec_from_loader
    loader = SourceFileLoader(name, str(path))
    module = module_from_spec(spec_from_loader(name, loader))
    loader.exec_module(module)
    return module


def main():
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for name in ("out", "model", "capture", "cross", "scored", "scored-execution", "panels", "write-reducer", "cross-reducer"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    for directory in (args.out.parent, args.capture, args.cross, args.scored, args.panels):
        spec.owner_dir(directory)
    spec.signed(args.capture / "SOURCE.sha256", WRITE_SOURCE, bytes_out=False)
    spec.signed(args.cross / "SOURCE.sha256", CROSS_SOURCE, bytes_out=False)
    spec.signed(args.scored / "SOURCE.sha256", NATIVE_SOURCE_SHA256, bytes_out=False)
    writes = imported_reader("archive_write_geometries", args.write_reducer, WRITE_REDUCER)
    cross = imported_reader("archive_terminal_crosses", args.cross_reducer, CROSS_REDUCER)
    authority = spec.fit_authority(args.scored / "fit-authority.json")
    first, replica = args.panels / "run-1", args.panels / "run-2"
    handoff, wire, widths = admit_handoffs(first, replica, HANDOFF_SHA256)
    write_archives, write_receipts = writes.seal_receipts(Namespace(capture=args.capture, scored=args.scored,
        capture_sha=WRITE_SOURCE, worker=WRITE_WORKERS), wire, handoff, widths, authority)
    found = {key: value[0][:, -1, :].copy() for key, value in write_archives.items()}
    del write_archives
    terminal, cross_receipts = cross.admit(Namespace(cross=args.cross, scored=args.scored,
        scored_execution=args.scored_execution, prior=args.capture, cross_sha=CROSS_SOURCE, worker=CROSS_WORKERS),
        handoff, wire, widths, authority)
    direction = answer_axis(args.model)
    integrity = reproduce(found, terminal, direction)
    cohorts, orientation, _ = owner_masks(first, replica, handoff, wire)
    result = {"study": "kam-2wiki-native-terminal-readout-geometry-v1", "private_outputs_exported": False,
              "ages": spec.AGES, "fits": spec.SEEDS, "arms": spec.ARMS, "layer": 31, "archive_integrity": integrity,
              "spherical_reference_fraction": 1 / len(direction), "draws": DRAWS, "readout_norm": float(np.linalg.norm(direction)),
              "results": analyze(found, cohorts, orientation, direction / np.linalg.norm(direction)),
              "write_archives": write_receipts, "cross_archives": cross_receipts}
    spec.write_once(args.out, result)
    with args.out.open("rb") as handle:
        print(file_digest(handle, "sha256").hexdigest(), flush=True)


if __name__ == "__main__":
    main()
