"""Aggregate geometry of frozen linear live-token adapters and issued residual patches."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re

import torch

SCHEMA = "kam-wikisql-residual-parameter-geometry-v1"
LAYERS = (7, 15, 23, 31)
SEEDS = (731201, 731211, 731221)
HEADS = 4
RANK_CUTOFF = 1e-10
DIM_LIMIT = 8192
SAMPLE_LIMIT = 256
FACTORS = ("down", "up", "qkv", "out", "query_in", "query_out")
SHA = re.compile(r"[a-f0-9]{64}\Z")


def digest(path):
    with path.open("rb") as handle:
        result = sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def _provenance(value):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError("Expected frozen checkpoint SHA256")
    return value


def _matrix(value, device=None):
    if (not torch.is_tensor(value) or value.ndim != 2 or not value.is_floating_point()
            or min(value.shape) < 1 or max(value.shape) > DIM_LIMIT):
        raise ValueError("Expected a bounded finite parameter matrix")
    result = value.detach().to(device=device or value.device, dtype=torch.float64)
    if not torch.isfinite(result).all().item():
        raise ValueError("Nonfinite parameter matrix")
    return result


def spectral(singular, shape):
    """Summarize represented singular values without exposing basis vectors."""
    values = singular.detach().double().cpu().tolist()
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Invalid singular values")
    largest = max(values, default=0.0)
    frobenius = math.sqrt(sum(value * value for value in values))
    if largest == 0:
        return dict(shape=list(shape), frobenius=0.0, spectral_norm=0.0, numerical_rank=0,
                    effective_rank_entropy=0.0, stable_rank=0.0, rank_90_energy=0,
                    relative_singular_values=[0.0] * len(values), squared_singular_energy=[0.0] * len(values))
    relative = [value / largest for value in values]
    squared = [value * value for value in relative]
    energy = sum(squared)
    weights = [value / energy for value in squared]
    entropy = -sum(weight * math.log(weight) for weight in weights if weight > 0)
    fraction, rank_90 = 0.0, 0
    for weight in weights:
        fraction += weight
        rank_90 += 1
        if fraction >= .90:
            break
    return dict(shape=list(shape), frobenius=frobenius, spectral_norm=largest,
                numerical_rank=sum(value > RANK_CUTOFF for value in relative), effective_rank_entropy=math.exp(entropy),
                stable_rank=energy, rank_90_energy=rank_90, relative_singular_values=relative,
                squared_singular_energy=weights)


def _core(left, right):
    """Use economy QR so the largest SVD is in the internal factor space."""
    if left.shape[1] != right.shape[0]:
        raise ValueError("Incompatible factored operator")
    left_q, left_r = torch.linalg.qr(left, mode="reduced")
    right_q, right_r = torch.linalg.qr(right.T, mode="reduced")
    return left_q, left_r @ right_r.T, right_q


def _operator(pair):
    left, right = pair
    left_q, small, right_q = _core(left, right)
    u, singular, vh = torch.linalg.svd(small, full_matrices=False)
    stats = spectral(singular, (left.shape[0], right.shape[1]))
    rank = stats["numerical_rank"]
    return stats, left_q @ u[:, :rank], right_q @ vh[:rank].T


def _angles(before, after):
    if not before.shape[1] or not after.shape[1]:
        return {"compared_dimensions": 0, "cosine_principal_angles": [], "mean_squared_overlap": None}
    cosine = torch.linalg.svdvals(before.T @ after).clamp(0, 1).cpu().tolist()
    return {"compared_dimensions": len(cosine), "cosine_principal_angles": cosine,
            "mean_squared_overlap": sum(value * value for value in cosine) / len(cosine)}


def _change(before, after, before_summary, after_summary):
    bstats, bu, bv = before_summary
    astats, au, av = after_summary
    left = torch.cat((after[0], -before[0]), dim=1)
    right = torch.cat((after[1], before[1]), dim=0)
    _, small, _ = _core(left, right)
    # The signed factors avoid cancellation from subtracting squared operator norms.
    displacement = float(torch.linalg.vector_norm(small))
    bnorm, anorm = bstats["frobenius"], astats["frobenius"]
    inner = (bnorm * bnorm + anorm * anorm - displacement * displacement) / 2
    cosine = max(-1.0, min(1.0, inner / (bnorm * anorm))) if bnorm and anorm else None
    return {"frobenius_displacement": displacement, "relative_to_prior_frobenius": displacement / bnorm if bnorm else None,
            "frobenius_cosine": cosine, "output_or_left_span": _angles(bu, au), "input_or_right_span": _angles(bv, av)}


def _layer_map(state, slot, device):
    values = {name: _matrix(state[f"{slot}.{name}.weight"], device) for name in FACTORS}
    down, up, qkv, out, qin, qout = (values[name] for name in FACTORS)
    width, hidden = down.shape
    if (width != 64 or up.shape != (hidden, width) or qkv.shape != (width * 3, width)
            or out.shape != (width, width) or qin.shape != (16, width) or qout.shape != (width, 16)):
        raise ValueError("Checkpoint does not match the frozen live-token adapter architecture")
    query, key, value = qkv.chunk(3, dim=0)
    query = (query + qout @ qin) @ down
    key, value = key @ down, value @ down
    output = up @ out
    heads = []
    for q, k, v, o in zip(query.chunk(HEADS), key.chunk(HEADS), value.chunk(HEADS),
                          output.chunk(HEADS, dim=1), strict=True):
        heads.append((q, k, v, (q.T / math.sqrt(width // HEADS), k), (o, v)))
    return values, heads, (output, value)


def _state(stack, layer_indices):
    if len(stack.modules) != len(layer_indices) or len(set(layer_indices)) != len(layer_indices):
        raise ValueError("The recorded adapter slots and frozen layers disagree")
    if any(bool(module.silu.item()) or not bool(module.sparse.item()) for module in stack.modules):
        raise ValueError("The registered comparison requires linear top-four live-token adapters")
    state = stack.modules.state_dict()
    expected = {f"{i}.{name}.weight" for i in range(len(layer_indices)) for name in FACTORS}
    if set(state) != expected:
        raise ValueError("The loaded stack contains an unexpected parameter set")
    return state, expected


@torch.no_grad()
def load_prior_adapter(source, seed, endpoint_identity):
    """Load the exact original adapter referenced by the frozen endpoint continuation."""
    if seed not in SEEDS or endpoint_identity.get("seed") != seed or endpoint_identity.get("objective") != "endpoint":
        raise ValueError("The parent comparison requires the same registered endpoint seed")
    expected = _provenance(endpoint_identity["source_checkpoint_sha256"])
    name = f"{seed}-top4-linear"
    path = source / f"adapter-{name}-256.pt"
    receipt = json.loads((source / f"train-{name}.json").read_text())
    if digest(path) != expected or receipt["history"][-1]["adapter_sha256"] != expected:
        raise ValueError("Original training receipt does not bind the endpoint parent checkpoint")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["step"] != 256 or checkpoint["identity"]["seed"] != seed
            or checkpoint["identity"]["arm"] != "top4-linear"):
        raise ValueError("Original checkpoint identity changed")
    return checkpoint["adapter"], expected


def _head_result(current, prior):
    q, k, v, qk, ov = current
    qk_summary, ov_summary = _operator(qk), _operator(ov)
    result = {"query_input": spectral(torch.linalg.svdvals(q), q.shape), "key_input": spectral(torch.linalg.svdvals(k), k.shape),
              "value_input": spectral(torch.linalg.svdvals(v), v.shape), "qk_score": qk_summary[0],
              "ov_value_to_residual": ov_summary[0]}
    if prior is not None:
        pqk, pov = prior[-2:]
        before_qk, before_ov = _operator(pqk), _operator(pov)
        result["prior_qk_score"] = before_qk[0]
        result["prior_ov_value_to_residual"] = before_ov[0]
        result["qk_continuation_change"] = _change(pqk, qk, before_qk, qk_summary)
        result["ov_continuation_change"] = _change(pov, ov, before_ov, ov_summary)
    return result


@torch.no_grad()
def summarize_stack(stack, *, seed, adapter_sha256, layer_indices=LAYERS, prior_state=None, prior_adapter_sha256=None):
    """Export gauge-aware per-head and whole-adapter spectra from the loaded stack."""
    adapter_sha256 = _provenance(adapter_sha256)
    if seed not in SEEDS or (prior_state is None) != (prior_adapter_sha256 is None):
        raise ValueError("Expected a registered seed and a complete optional parent commitment")
    before_pin = _provenance(prior_adapter_sha256) if prior_state is not None else None
    state, expected = _state(stack, layer_indices)
    if prior_state is not None and set(prior_state) != expected:
        raise ValueError("The original checkpoint and endpoint have different adapter parameter sets")
    result = []
    for slot, layer in enumerate(layer_indices):
        device = state[f"{slot}.down.weight"].device
        factors, heads, single = _layer_map(state, slot, device)
        if prior_state is not None:
            _, prior_heads, prior_single = _layer_map(prior_state, slot, device)
        else:
            prior_heads, prior_single = [None] * HEADS, None
        summary = _operator(single)
        row = {"layer": layer, "factor_spectra": {name: spectral(torch.linalg.svdvals(mat), mat.shape)
                                                  for name, mat in factors.items()},
               "heads": [{"head": h, **_head_result(pair, old)}
                         for h, (pair, old) in enumerate(zip(heads, prior_heads, strict=True))],
               "single_token_ov": summary[0]}
        if prior_single is not None:
            before = _operator(prior_single)
            row["prior_single_token_ov"] = before[0]
            row["single_token_ov_continuation_change"] = _change(prior_single, single, before, summary)
        result.append(row)
    return {"schema": SCHEMA, "seed": seed, "adapter_sha256": adapter_sha256,
            "prior_adapter_sha256": before_pin, "adapter_parameter_count": sum(mat.numel() for mat in state.values()),
            "adapter_width": 64, "heads_per_layer": HEADS, "head_width": 64 // HEADS, "query_residual_width": 16,
            "operator_coordinates": "same frozen outer residual features after RMS normalization",
            "weight_arithmetic": "FP64 of the exactly loaded represented checkpoint parameters",
            "factor_spectra_scope": "raw factors and Q/K/V input spectra depend on the internal parameter gauge",
            "composite_scope": "per-head score Q^T K / sqrt(16) and value-to-residual OV; whole OV is the all-head single-token operation",
            "continuation_scope": "same frozen backbone and inherited head slot within one seed; no across-seed coordinate or head matching",
            "relative_rank_cutoff": RANK_CUTOFF, "layers": result}


@torch.no_grad()
def residual_output_basis(stack, layer_index, layer_indices=LAYERS):
    """Return a private orthonormal basis of the same-seed single-token OV output span."""
    state, _ = _state(stack, layer_indices)
    slot = tuple(layer_indices).index(layer_index)
    _, _, operator = _layer_map(state, slot, state[f"{slot}.down.weight"].device)
    return _operator(operator)[1]


class PatchGeometry:
    """Bounded reservoir and streaming scalars of represented residual differences."""

    def __init__(self, width, *, sample_limit=SAMPLE_LIMIT, output_span=None, span_layer=None):
        if type(width) is not int or not 0 < width <= DIM_LIMIT or type(sample_limit) is not int or not 2 <= sample_limit <= SAMPLE_LIMIT:
            raise ValueError("Unsupported patch width or geometry sample bound")
        self.width, self.limit = width, sample_limit
        self.sample = None
        self.count, self.nonzero = 0, 0
        self.sum_norm = self.sum_energy = self.span_energy = self.fraction_sum = 0.0
        self.max_norm, self.min_norm = 0.0, None
        self.output_span, self.span_layer = None, span_layer
        if output_span is not None:
            if not torch.is_tensor(output_span) or output_span.ndim != 2 or output_span.shape[0] != width or output_span.shape[1] > 64:
                raise ValueError("Patch comparison needs a basis in the same outer residual width")
            self.output_span = output_span.detach().to(dtype=torch.float64)
            identity = torch.eye(output_span.shape[1], device=output_span.device, dtype=torch.float64)
            if not torch.allclose(self.output_span.T @ self.output_span, identity, atol=1e-7, rtol=1e-7):
                raise ValueError("Patch comparison span is not orthonormal")
        elif span_layer is not None:
            raise ValueError("A span layer requires a comparison basis")
        self.random = random.Random(820193)

    @torch.no_grad()
    def observe(self, before, after, *, axis=-1):
        if (not torch.is_tensor(before) or not torch.is_tensor(after) or before.shape != after.shape
                or before.device != after.device or not before.ndim or before.size(axis) != self.width
                or not before.is_floating_point() or not after.is_floating_point()):
            raise ValueError("Represented patch operands are not aligned")
        original = before.detach().movedim(axis, -1).reshape(-1, self.width)
        modified = after.detach().movedim(axis, -1).reshape(-1, self.width)
        # Subtract after lifting both represented operands, avoiding an extra BF16 round.
        for old, new in zip(original.split(32), modified.split(32), strict=True):
            self.update(new.double() - old.double())

    @torch.no_grad()
    def update(self, delta, *, axis=-1):
        if not torch.is_tensor(delta) or not delta.ndim or not delta.is_floating_point() or delta.size(axis) != self.width:
            raise ValueError("Expected represented residual differences on the declared coordinate axis")
        rows = delta.detach().movedim(axis, -1).reshape(-1, self.width)
        if self.sample is None:
            self.sample = torch.empty((self.limit, self.width), device=rows.device, dtype=torch.float64)
        if self.sample.device != rows.device or (self.output_span is not None and self.output_span.device != rows.device):
            raise ValueError("Patch reservoir and any comparison span must use the observation device")
        for chunk in rows.split(32):
            if not len(chunk):
                continue
            patch = chunk.double()
            energies = patch.square().sum(dim=-1)
            if not torch.isfinite(energies).all().item():
                raise ValueError("Nonfinite residual patch observation")
            norms = energies.sqrt()
            count_positive, norm_sum, energy_sum, low, high = torch.stack((
                (energies > 0).sum().double(), norms.sum(), energies.sum(), norms.min(), norms.max())).cpu().tolist()
            self.nonzero += int(count_positive)
            self.sum_norm += norm_sum
            self.sum_energy += energy_sum
            self.min_norm = low if self.min_norm is None else min(self.min_norm, low)
            self.max_norm = max(self.max_norm, high)
            if self.output_span is not None:
                projection = (patch @ self.output_span).square().sum(dim=-1)
                self.span_energy += float(projection.sum())
                self.fraction_sum += float((projection[energies > 0] / energies[energies > 0]).sum())
            for index in range(len(patch)):
                self.count += 1
                slot = self.count - 1 if self.count <= self.limit else self.random.randrange(self.count)
                if slot < self.limit:
                    self.sample[slot].copy_(patch[index])

    @torch.no_grad()
    def summary(self):
        aggregate = {"width": self.width, "observed_rows": self.count, "nonzero_rows": self.nonzero,
                     "minimum_row_norm": self.min_norm, "maximum_row_norm": self.max_norm if self.count else None,
                     "mean_row_norm": self.sum_norm / self.count if self.count else None,
                     "rms_row_norm": math.sqrt(self.sum_energy / self.count) if self.count else None,
                     "sampled_rows": min(self.count, self.limit), "sample_limit": self.limit,
                     "covariance_scope": "bounded row-space Gram, deterministic reservoir over caller order; uncentered and mean-centered"}
        if self.output_span is not None:
            aggregate["same_seed_ov_output_span"] = {
                "layer": self.span_layer, "dimensions": self.output_span.shape[1],
                "pooled_squared_norm_fraction": min(1.0, self.span_energy / self.sum_energy) if self.sum_energy else None,
                "mean_nonzero_row_squared_norm_fraction": min(1.0, self.fraction_sum / self.nonzero) if self.nonzero else None,
                "scope": "coordinate overlap in the declared frozen residual basis; no causal propagation claim",
            }
        if self.count:
            rows = self.sample[:min(self.count, self.limit)]
            gram_floor = 8 * len(rows) * torch.finfo(rows.dtype).eps
            aggregate["gram_eigenvalue_relative_floor"] = gram_floor
            for tag, samples in (("uncentered", rows), ("mean_centered", rows - rows.mean(dim=0))):
                gram = samples @ samples.T
                values = torch.linalg.eigvalsh(gram).clamp_min(0).flip(0)
                # Squaring through a Gram matrix sets the attainable relative singular-value floor.
                cleaned = torch.where(values > (values[0] * gram_floor), values, 0)
                aggregate[tag + "_displacement_spectrum"] = spectral(cleaned[:min(samples.shape)].sqrt(), samples.shape)
        return aggregate


@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    from kam_adapter_preservation import layers_for
    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention

    _, identity, endpoint_pin, model, stack, _, _ = load_updated(
        args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")), WindowAttention,
        position_train=True,
    )
    prior, parent_pin = load_prior_adapter(args.source, args.seed, identity)
    summary = summarize_stack(stack, seed=args.seed, adapter_sha256=endpoint_pin, layer_indices=layers_for(model),
                              prior_state=prior, prior_adapter_sha256=parent_pin)
    with args.out.open("x") as handle:
        json.dump(summary, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
