"""Two-phase invented shared rank-two learning comparison with paired rotated reads."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import os
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import same_rank_core as core

STUDY = "kam-generated-rank-two-value-bases-v1"
PROTOCOL = "40d040fc9c531a14157af6a25b8197e1ba726726fbfb083f82f3e6dda446b9f3"
SEEDS = tuple(range(731601, 731613))
ARMS = ("in_span", "marginal", "paired_moment", "random_complement")
VIEWS = ("same_pairing", "rotated_reads")
AGES = (0, 1, 2, 4, 8, 16)
D, R = 12, 2
BASIS_FAMILIES, FIT_FAMILIES, HELD_FAMILIES, BATCH = 64, 256, 128, 16
RATE, CLIP = .60, 1.
BOOTSTRAP_SEED, BOOTSTRAPS = 913951, 10_000
DTYPE = torch.float64
ROTATE = torch.tensor([[0., -1.], [1., 0.]], dtype=DTYPE)


def check(condition, reason):
    if not bool(condition):
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def filesha(path):
    return digest(Path(path).read_bytes())


def code_authority():
    return {"protocol_sha256": PROTOCOL, "runner_sha256": filesha(__file__), "operator_sha256": filesha(core.__file__),
            "torch_version": torch.__version__, "numpy_version": np.__version__}


def canonical(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def new_output(path):
    path.mkdir(mode=0o700, parents=False, exist_ok=False)


def write(path, raw):
    with path.open("xb") as result:
        result.write(raw)
    return digest(raw)


def save_arrays(path, **values):
    payload = io.BytesIO()
    np.savez(payload, **values)
    return write(path, payload.getvalue())


def rng(seed, namespace):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, namespace])))


def axes(seed):
    frame, _ = torch.linalg.qr(torch.from_numpy(rng(seed, 0).standard_normal((D, D))))
    parent = frame[:, :2]
    stock = parent * torch.tensor([.75, 1.25], dtype=DTYPE)
    return stock, parent, frame[:, 2:4], frame[:, 4:6]


def families(seed, namespace, n, marginal, signal):
    source = rng(seed, namespace)
    amplitude = torch.from_numpy(source.uniform(.6, 1.4, (n, R)))
    magnitude = torch.from_numpy(source.uniform(2., 3., (n, R)))
    signs = torch.tensor([1., -1., 1., -1., 1., -1.], dtype=DTYPE)
    read_axes = torch.eye(R, dtype=DTYPE)
    read = amplitude[:, :, None, None] * signs[None, None, :, None] * read_axes[None, :, None, :]
    noise_pattern = torch.tensor([1., 1., -1., -1., 0., 0.], dtype=DTYPE)
    signal_pattern = torch.tensor([0., 0., 0., 0., 1., -1.], dtype=DTYPE)
    beta = torch.tensor([1., .85], dtype=DTYPE)
    residual = (magnitude[:, :, None, None] * noise_pattern[None, None, :, None] * marginal.T[None, :, None, :]
                + (amplitude * beta)[:, :, None, None] * signal_pattern[None, None, :, None] * signal.T[None, :, None, :])
    return read.reshape(n, -1, R).contiguous(), residual.reshape(n, -1, D).contiguous()


def geometry(seed, stock, parent, marginal, signal):
    read, residual = families(seed, 1, BASIS_FAMILIES, marginal, signal)
    gradient = -residual.flatten(0, 1)
    flat = read.flatten(0, 1)
    centered = gradient - gradient.mean(axis=0)
    covariance = centered.T @ centered / len(flat)
    paired = gradient.T @ flat / len(flat)
    outside = torch.eye(D, dtype=DTYPE) - parent @ parent.T
    cov_values, cov_vectors = torch.linalg.eigh(outside @ covariance @ outside)
    paired_vectors, paired_values, _ = torch.linalg.svd(outside @ paired, full_matrices=False)
    random, _ = torch.linalg.qr(outside @ torch.from_numpy(rng(seed, 4).standard_normal((D, R))), mode="reduced")
    bases = torch.stack((parent, cov_vectors[:, -R:], paired_vectors[:, :R], random))
    ideal = torch.eye(R, dtype=DTYPE)
    check(torch.allclose(bases.transpose(-1, -2) @ bases, ideal.expand(len(ARMS), R, R), atol=1e-12, rtol=0.),
          "rank and orthogonality did not agree")
    check(float((parent.T @ bases[1:]).abs().max()) <= 1e-12, "new basis left the parent complement")
    check(float(cov_values[-R] / cov_values[-R - 1]) >= 2. and float(paired_values[-1]) > .025,
          "basis separation or cross-moment rank failed")
    check(float(gradient.mean(dim=0).abs().max()) < 1e-12 and float(flat.mean(dim=0).abs().max()) < 1e-12,
          "centered generated families changed")
    check(torch.allclose(bases[1] @ bases[1].T, marginal @ marginal.T, atol=1e-12, rtol=0.)
          and torch.allclose(bases[2] @ bases[2].T, signal @ signal.T, atol=1e-12, rtol=0.),
          "generated marginal or paired support did not reproduce its exact target")
    energy = (bases.transpose(-1, -2) @ paired).square().sum(dim=(1, 2)) / paired.square().sum()
    check(float(energy[1]) < 1e-24 and abs(float(energy[2]) - 1.) < 1e-12,
          "the cancellation canary disagrees with the paired-gradient theorem")
    return bases, {"zero_start_paired_gradient_energy_share": dict(zip(ARMS, energy.tolist(), strict=True)),
                   "marginal_largest_eigenvalue": float(cov_values[-1]),
                   "marginal_second_eigenvalue": float(cov_values[-2]),
                   "marginal_first_omitted": float(cov_values[-3]),
                   "paired_singular_values": paired_values.tolist(),
                   "stock_rank": int(torch.linalg.matrix_rank(stock))}


def fit_one(seed, destination):
    stock, parent, marginal, signal = axes(seed)
    basis, summary = geometry(seed, stock, parent, marginal, signal)
    fit_reads, fit_residuals = families(seed, 2, FIT_FAMILIES, marginal, signal)
    coeff, effective = [], []
    clips = {}
    error = 0.
    for arm, columns in zip(ARMS, basis, strict=True):
        up = core.SameRankUp(stock, columns, coefficient_dtype=DTYPE)
        check(torch.equal(up.effective_weight(), stock), "zero-access calibration changed stock map")
        a = [up.coefficient.detach().clone()]
        w = [up.effective_weight().detach().clone()]
        clips[arm] = 0
        for update, (r, residual) in enumerate(zip(fit_reads.split(BATCH), fit_residuals.split(BATCH), strict=True), 1):
            read, y = r.flatten(0, 1), residual.flatten(0, 1)
            target = read @ stock.T + y
            residual = up(read) - target
            loss = residual.square().sum() / (2 * len(read))
            loss.backward()
            predicted = core.analytic_coefficient_gradient(columns, read, residual.detach() / len(read))
            error = max(error, float((up.coefficient.grad - predicted).abs().max()))
            check(torch.allclose(up.coefficient.grad, predicted, atol=1e-12, rtol=1e-12),
                  "shared coefficient gradient failed numerical replay")
            step = core.scalar_sgd_step(up, rate=RATE, max_grad_norm=CLIP)
            clips[arm] += step["clip_multiplier"] < 1.
            if update in AGES:
                a.append(up.coefficient.detach().clone())
                w.append(up.effective_weight().detach().clone())
        coeff.append(torch.stack(a).numpy())
        effective.append(torch.stack(w).numpy())
    arrays = {"coefficients": np.stack(coeff), "effective": np.stack(effective),
              "stock": stock.numpy(), "basis": basis.numpy()}
    archive = f"fit-{seed}.npz"
    return {"archive": archive, "archive_sha256": save_arrays(destination / archive, **arrays),
            "fit_input_sha256": digest(fit_reads.numpy().tobytes() + fit_residuals.numpy().tobytes()),
            "clip_counts": clips, "maximum_gradient_error": error, "geometry": summary}


def fit(destination):
    new_output(destination)
    fits = {str(seed): fit_one(seed, destination) for seed in SEEDS}
    payload = {"study": STUDY, "phase": "sealed_fit_before_held", "authority": code_authority(), "seeds": list(SEEDS),
               "arms": list(ARMS), "ages": list(AGES), "basis_families_per_fit": BASIS_FAMILIES,
               "optimizer_families_per_fit": FIT_FAMILIES, "fit_records": fits, "held_constructed": False}
    return write(destination / "fit-seal.json", canonical(payload))


def load_fit(source, authority):
    raw = (source / "fit-seal.json").read_bytes()
    check(digest(raw) == authority, "independently pinned fit seal does not match")
    receipt = json.loads(raw)
    check(canonical(receipt) == raw and receipt["study"] == STUDY and receipt["phase"] == "sealed_fit_before_held"
          and receipt["authority"] == code_authority() and receipt["seeds"] == list(SEEDS)
          and receipt["arms"] == list(ARMS) and receipt["ages"] == list(AGES) and receipt["held_constructed"] is False
          and set(receipt["fit_records"]) == set(map(str, SEEDS)), "fit role, configuration or code differs")
    by_seed = {}
    for seed in SEEDS:
        entry = receipt["fit_records"][str(seed)]
        expected = f"fit-{seed}.npz"
        check(entry["archive"] == expected, "fit checkpoint name mismatch")
        blob = (source / expected).read_bytes()
        check(digest(blob) == entry["archive_sha256"], "sealed checkpoint file differs")
        with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
            shapes = {"stock": (D, R), "basis": (len(ARMS), D, R),
                      "coefficients": (len(ARMS), len(AGES), R, R), "effective": (len(ARMS), len(AGES), D, R)}
            check(set(archive.files) == set(shapes), "checkpoint members differ")
            values = {key: archive[key] for key in shapes}
        check(all(value.shape == shapes[key] and value.dtype == np.float64 and np.isfinite(value).all()
                  for key, value in values.items()), "checkpoint tensor shape or dtype differs")
        stock, basis = values["stock"], values["basis"]
        estimated = stock + np.einsum("adr,atrj->atdj", basis, values["coefficients"])
        check(np.array_equal(values["effective"][:, 0], np.broadcast_to(stock, (len(ARMS), D, R)))
              and np.allclose(estimated, values["effective"], atol=1e-12, rtol=1e-12),
              "sealed coefficients do not produce the claimed map")
        by_seed[seed] = values
    return receipt, by_seed


def grade_one(seed, values):
    stock, _, marginal, signal = axes(seed)
    check(torch.equal(stock, torch.from_numpy(values["stock"])), "exact untouched synthetic parent changed")
    read, residual = families(seed, 3, HELD_FAMILIES, marginal, signal)
    shifted = read @ ROTATE.T
    check(torch.equal(shifted[..., 0], -read[..., 1]) and torch.equal(shifted[..., 1], read[..., 0]),
          "shift changed more than the declared coordinate meaning")
    targets = torch.stack((read, shifted)) @ stock.T + residual
    update = torch.from_numpy(values["effective"])
    outcomes = []
    for coordinates, target in zip((read, shifted), targets, strict=True):
        prediction = torch.einsum("npr,atdr->natpd", coordinates, update)
        loss = (prediction - target[:, None, None]).square().sum(dim=-1).mean(dim=-1) / 2.
        check(torch.allclose(loss[:, :, 0], loss[:, :1, 0].expand(-1, len(ARMS)), atol=1e-12, rtol=0.),
              "held age-zero views differ by arm")
        outcomes.append(loss.numpy())
    return np.stack(outcomes, axis=1), digest(read.numpy().tobytes() + residual.numpy().tobytes())


def bootstrap(benefits):
    generator = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    sampled = np.empty((BOOTSTRAPS, len(VIEWS), len(ARMS), len(AGES)))
    fit_indices = np.arange(len(SEEDS))[None, :, None]
    for low in range(0, BOOTSTRAPS, 48):
        high = min(low + 48, BOOTSTRAPS)
        take = generator.integers(0, HELD_FAMILIES, size=(high - low, len(SEEDS), HELD_FAMILIES))
        sampled[low:high] = benefits[fit_indices, take].mean(axis=(1, 2))
    return sampled


def arithmetic_contrasts(tensor):
    same = tensor[..., 0, 2, -1] - tensor[..., 0, 1, -1]
    rotated = tensor[..., 1, 2, -1] - tensor[..., 1, 1, -1]
    return np.stack((same, tensor[..., 0, 2, -1] - tensor[..., 0, 3, -1], rotated, same - rotated), axis=-1)


def intervals(samples):
    return np.quantile(samples, [.025, .975], axis=0, method="linear").tolist()


def summarize(losses):
    benefits = losses[..., :1] - losses
    by_fit = benefits.mean(axis=1)
    point = by_fit.mean(axis=0)
    replicates = bootstrap(benefits)
    fit_contrasts = arithmetic_contrasts(by_fit)
    main = arithmetic_contrasts(point)
    draws = arithmetic_contrasts(replicates)
    scales = draws.std(axis=0)
    standardized = np.divide(np.abs(draws - main), scales, out=np.zeros_like(draws), where=scales > 0)
    norm = float(np.quantile(standardized.max(axis=1), .95, method="linear"))
    edges = np.stack((main - norm * scales, main + norm * scales)).T
    names = ("same_paired_minus_marginal", "same_paired_minus_random", "rotated_paired_minus_marginal", "same_minus_rotated")
    return {"units": "reduction in mean half squared residual error per row",
            "age_held": {view: {arm: [{"age": age, "mean_benefit": float(point[v, a, k]),
                                       "mean_loss": float(losses[:, :, v, a, k].mean()),
                                       "paired_pointwise_ci95": intervals(replicates[:, v, a, k])}
                                      for k, age in enumerate(AGES)] for a, arm in enumerate(ARMS)}
                         for v, view in enumerate(VIEWS)},
            "terminal_primary": {name: {"mean": float(main[j]), "paired_simultaneous_ci95": edges[j].tolist(),
                                         "by_fit": dict(zip(map(str, SEEDS), fit_contrasts[:, j].tolist(), strict=True)),
                                         "positive_fits": int((fit_contrasts[:, j] > 0).sum()),
                                         "negative_fits": int((fit_contrasts[:, j] < 0).sum())}
                                 for j, name in enumerate(names)},
            "commissioning_signature_passed": bool(main[0] >= .02 and edges[0, 0] > 0. and edges[1, 0] > 0.
                                                     and main[2] <= -.02 and edges[2, 1] < 0. and edges[3, 0] > 0.),
            "bootstrap": {"generator": "PCG64", "seed": BOOTSTRAP_SEED, "draws": BOOTSTRAPS,
                          "unit": "whole held family within each fixed fit", "simultaneous_critical": norm}}


def grade(source, fit_pin, destination):
    fit_receipt, frozen = load_fit(source, fit_pin)
    new_output(destination)
    held = [grade_one(seed, frozen[seed]) for seed in SEEDS]
    payload = {"study": STUDY, "phase": "complete_generated_held", "authority": code_authority(),
               "fit_seal_sha256": fit_pin, "fixed_fit_seeds": list(SEEDS), "held_families_per_fit": HELD_FAMILIES,
               "held_role_sha256": dict(zip(map(str, SEEDS), (result[1] for result in held), strict=True)),
               "two_views_share_each_held_family": True, "held_gradients_used_for_fit": False,
               "fit_controls": fit_receipt["fit_records"], "analysis": summarize(np.stack([result[0] for result in held]))}
    return write(destination / "generated-training.safe.json", canonical(payload))


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit", "grade"))
    cli.add_argument("--protocol", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fit-dir", type=Path)
    cli.add_argument("--fit-sha256")
    args = cli.parse_args()
    check(filesha(args.protocol) == PROTOCOL, "registration must precede source construction")
    if args.phase == "fit":
        check(args.fit_dir is None and args.fit_sha256 is None, "fit has no held options")
        print(fit(args.output))
    else:
        check(args.fit_dir is not None and args.fit_sha256 is not None, "grade needs an independently pinned fit seal")
        print(grade(args.fit_dir, args.fit_sha256, args.output))
