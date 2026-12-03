"""Label-free FP32 geometry and write audit for the eight original radial heads."""

from contextlib import ExitStack
from dataclasses import dataclass, fields
import math

import numpy as np
import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

from attention_e697 import _last_block, _positions, _read, same_bits


BATCH = 16
LENGTH = 257
INPUT_WIDTH = 237
TASK_LOGITS = 192
BLOCKS = 2
HEADS = 4
WIDTH = 16
HIDDEN = HEADS * WIDTH
ANCHORED_SCORE_TOL = 2e-5
LIFT_HALF_L1_TOL = 5e-6
NATIVE_MASS_TOL = 3e-7
NATIVE_WRITE_REL_TOL = 2e-5
SOLVER_MOMENT_TOL = 8e-12
WEIGHTED_RANK_EPS_MULTIPLIER = 64.0
VALUE_BOUND_TOL = 2e-11


class AuditStop(ValueError):
    """Failed physical/source invariant, with an allowlisted reason."""


class RowUnresolved(ValueError):
    """Finite numerical row that failed an algorithmic certification."""


def require(condition, reason):
    if not condition:
        raise AuditStop("e701-" + reason)


def certified(condition, reason):
    if not condition:
        raise RowUnresolved(reason)


@dataclass(frozen=True, repr=False, eq=False)
class BlockSlice:
    raw_keys: Tensor
    prepared_keys: Tensor
    prepared_queries: Tensor
    scores: Tensor
    probabilities: Tensor
    values: Tensor
    native_write: Tensor
    native_total_output: Tensor
    output_weight: Tensor
    metric: Tensor
    bandwidth: Tensor


@dataclass(frozen=True, repr=False, eq=False)
class AllHeadCapture:
    blocks: tuple[BlockSlice, ...]
    allowed: Tensor
    query_positions: Tensor
    stock_capture_exact: bool
    pristine_removal_exact: bool
    contraction_exact: bool


class NativeContractions(TorchDispatchMode):
    """Record the two actual attention contractions without replacing operands."""

    def __init__(self, positions):
        super().__init__()
        self.positions = positions
        self.rows = torch.arange(BATCH, device=positions.device)
        self.shapes = {
            ((BATCH, HEADS, LENGTH, LENGTH), (BATCH, HEADS, LENGTH, WIDTH)),
            ((BATCH * HEADS, LENGTH, LENGTH), (BATCH * HEADS, LENGTH, WIDTH)),
        }
        self.records = []

    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        output = operation(*args, **(kwargs or {}))
        if (operation in (torch.ops.aten.matmul.default, torch.ops.aten.bmm.default)
                and (tuple(args[0].shape), tuple(args[1].shape)) in self.shapes):
            weights = args[0].reshape(BATCH, HEADS, LENGTH, LENGTH)
            values = args[1].reshape(BATCH, HEADS, LENGTH, WIDTH)
            writes = output.reshape(BATCH, HEADS, LENGTH, WIDTH)
            self.records.append((weights[self.rows, :, self.positions].clone(),
                                 values.clone(), writes[self.rows, :, self.positions].clone()))
        return output


def _record_hooks(stack, layer, positions, captured):
    attn = layer.context
    rows = torch.arange(BATCH, device=positions.device)

    def put(name, tensor):
        require(name not in captured, "one-native-capture-per-block-and-field")
        captured[name] = tensor.detach().clone()

    def qkv_hook(_module, _args, output):
        qkv = output.view(BATCH, LENGTH, 3, HEADS, WIDTH).permute(2, 0, 3, 1, 4)
        put("raw_keys", qkv[1])
        put("values", qkv[2])

    def score_hook(module, args, output):
        # The stock RBF forward calls _prepare, then expanded_radial_scores calls it again.
        require(same_bits(args[1], captured["raw_keys"]), "score-receives-original-qkv-keys")
        q, k = module._prepare(*args)
        q, k = module._prepare(q, k)
        put("prepared_queries", q[rows, :, positions])
        put("prepared_keys", k)
        put("scores", output[rows, :, positions])
        put("metric", module.metric())
        put("bandwidth", module.bandwidth())

    def probability_hook(_module, _args, weights):
        put("probabilities", weights[rows, :, positions])

    def output_hook(module, args, output):
        native = args[0][rows, positions].reshape(BATCH, HEADS, WIDTH)
        put("native_write", native)
        put("native_total_output", output[rows, positions])
        put("output_weight", module.weight)

    stack.callback(attn.qkv.register_forward_hook(qkv_hook).remove)
    stack.callback(attn.score.register_forward_hook(score_hook).remove)
    stack.callback(attn.dropout.register_forward_hook(probability_hook).remove)
    stack.callback(attn.output.register_forward_hook(output_hook).remove)


@torch.inference_mode()
def capture_all(model, tokens: Tensor, query: Tensor) -> AllHeadCapture:
    """Capture an originally prepared physical B16×257 call in guarded FP32."""
    _last_block(model)
    require(isinstance(tokens, Tensor) and tokens.shape == (BATCH, LENGTH, INPUT_WIDTH)
            and tokens.is_contiguous() and tokens.dtype == torch.float32
            and tokens.device.type in ("cpu", "cuda"), "exact-native-b16-width257-fp32")
    require(isinstance(query, Tensor) and bool(torch.isfinite(tokens).all()), "explicit-query-and-finite-inputs")
    if tokens.device.type == "cuda":
        require(torch.get_float32_matmul_precision() == "highest"
                and not torch.backends.cuda.matmul.allow_tf32, "tf32-disabled")
    for layer in model.blocks:
        attn = layer.context
        require(attn.score.score_type == "rbf" and attn.score.normalize_qk
                and attn.score.radial_metric == "diagonal" and attn.output.bias is None,
                "two-stock-normalized-diagonal-radial-blocks")
        require(getattr(attn.score.forward, "__func__", None) is type(attn.score).forward,
                "stock-score-method")
    positions = _positions(tokens, query)
    causal = torch.arange(LENGTH, device=tokens.device)[None, :] <= positions[:, None]
    for layer in model.blocks:
        given = layer.context._allowed_mask(LENGTH, tokens.device).index_select(0, positions)
        require(same_bits(causal, given), "exact-original-boolean-causal-support")

    stock, initial_readout = _read(model, tokens, positions, False)
    require(stock.shape == (BATCH, TASK_LOGITS) and initial_readout.shape == (BATCH, HIDDEN)
            and stock.dtype == initial_readout.dtype == torch.float32
            and bool(torch.isfinite(initial_readout).all()), "stock-fp32-readout-shape")
    captured = [{} for _ in range(BLOCKS)]
    tracer = NativeContractions(positions)
    with ExitStack() as stack:
        for layer, part in zip(model.blocks, captured, strict=True):
            _record_hooks(stack, layer, positions, part)
        with tracer:
            instrumented, instrumented_readout = _read(model, tokens, positions, False)
    repeat, repeat_readout = _read(model, tokens, positions, False)
    require(same_bits(stock, instrumented) and same_bits(initial_readout, instrumented_readout)
            and bool(torch.isfinite(stock).all()), "instrumented-stock-bit-parity")
    require(same_bits(stock, repeat) and same_bits(initial_readout, repeat_readout),
            "unpatched-pristine-repeat-bit-parity")
    require(len(tracer.records) == BLOCKS, "two-native-contractions-observed")
    results = []
    fp32_shapes = {
        "raw_keys": (BATCH, HEADS, LENGTH, WIDTH), "prepared_keys": (BATCH, HEADS, LENGTH, WIDTH),
        "prepared_queries": (BATCH, HEADS, WIDTH), "scores": (BATCH, HEADS, LENGTH),
        "probabilities": (BATCH, HEADS, LENGTH), "values": (BATCH, HEADS, LENGTH, WIDTH),
        "native_write": (BATCH, HEADS, WIDTH), "native_total_output": (BATCH, HIDDEN),
        "output_weight": (HIDDEN, HIDDEN), "metric": (HEADS, WIDTH), "bandwidth": (HEADS,),
    }
    for data, (weights, values, writes) in zip(captured, tracer.records, strict=True):
        require(data.keys() == fp32_shapes.keys() and all(
            tuple(data[name].shape) == shape and data[name].dtype == torch.float32
            and bool(torch.isfinite(data[name]).all()) for name, shape in fp32_shapes.items()),
            "complete-finite-fp32-block-capture")
        require(same_bits(weights, data["probabilities"]) and same_bits(values, data["values"])
                and same_bits(writes, data["native_write"]), "exact-real-contraction-operand-and-write-bits")
        probabilities = data["probabilities"]
        require(bool((probabilities.masked_select(~causal[:, None, :]) == 0).all())
                and bool((probabilities.masked_select(causal[:, None, :]) > 0).all()),
                "exact-masked-zero-and-positive-visible-mass")
        require(bool((data["metric"] > 0).all()) and bool((data["bandwidth"] > 0).all()),
                "finite-positive-diagonal-metric-and-bandwidth")
        results.append(BlockSlice(**data))
    return AllHeadCapture(tuple(results), causal, positions, True, True, True)


def _rms(vector):
    return float(np.sqrt(np.mean(np.square(vector))))


def _weighted_center(rows, p):
    relative = rows - rows[0]
    return relative - p @ relative


def _softmax(logits):
    weight = np.exp(logits - logits.max())
    return weight / math.fsum(weight)


def _weighted_basis(keys, p, desired_rank):
    center = _weighted_center(keys, p)
    scale = np.max(np.abs(center), axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    try:
        basis, singular, _ = np.linalg.svd(np.sqrt(p)[:, None] * (center / scale), full_matrices=False)
    except np.linalg.LinAlgError as error:
        raise RowUnresolved("weighted-key-svd") from error
    cutoff = WEIGHTED_RANK_EPS_MULTIPLIER * np.finfo(np.float64).eps * max(keys.shape) * singular[0]
    rank = int(np.count_nonzero(singular > cutoff))
    certified(rank == desired_rank, "weighted-key-rank-unresolved")
    active = basis[:, :rank]
    certified(float(np.max(np.abs(active.T @ active - np.eye(rank)), initial=0.0)) <= VALUE_BOUND_TOL,
              "weighted-key-basis-orthogonality")
    smallest_ratio = float(singular[rank-1] / singular[0]) if rank else None
    return active, smallest_ratio


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0.0 else None


def _project(block):
    # Convert represented words exactly. No fitted or native tensors are persisted.
    return {item.name: getattr(block, item.name).detach().to(device="cpu", dtype=torch.float64).numpy()
            for item in fields(block)}


def audit_row(keys, raw_keys, query, scores, probabilities, values, metric, bandwidth,
              native_write, out_weight, solver):
    """Certify one visible bank. All inputs are represented words promoted to FP64."""
    mass = math.fsum(probabilities)
    require(math.isfinite(mass) and abs(mass - 1.0) <= NATIVE_MASS_TOL, "native-weight-mass")
    p = probabilities / mass
    inverse_variance = 1.0 / (bandwidth * bandwidth)
    effective_metric = inverse_variance * metric
    h = -0.5 * (keys * keys) @ effective_metric
    analytic = keys @ (query * effective_metric) + h
    difference = scores - analytic
    analytic_score_error = float(np.max(np.abs(difference - difference[-1])))
    probability_error = float(np.sum(np.abs(p - _softmax(analytic))) / 2)
    require(analytic_score_error <= ANCHORED_SCORE_TOL and probability_error <= LIFT_HALF_L1_TOL,
            "original-prepared-radial-score-and-probability-parity")
    selected_scale = max(1.0, float(np.max(np.abs(values))))
    native_write_error = float(np.max(np.abs(probabilities @ values - native_write))) / selected_scale
    require(native_write_error <= NATIVE_WRITE_REL_TOL, "native-head-write-fp64-read-check")

    try:
        fit = solver(keys, p, values)
    except ValueError as error:
        if hasattr(error, "reason"):
            raise RowUnresolved("fixed-key-solver-certificate") from error
        raise
    r = np.asarray(fit.r)
    certified(r.dtype == np.float64 and r.shape == p.shape and bool(np.isfinite(r).all())
              and bool((r > 0).all()) and abs(math.fsum(r) - 1.0) <= 4e-13
              and math.isfinite(fit.native_kl) and fit.native_kl >= 0.0, "fixed-key-fit-output")
    delta = p - r
    moment_error = float(np.max(np.abs(delta @ _weighted_center(keys, p))))
    certified(moment_error <= SOLVER_MOMENT_TOL * max(1.0, float(np.max(np.abs(keys)))),
              "normalized-prepared-moment-parity")
    rank = fit.diagnostics["rank"]
    certified(type(rank) is int and 0 <= rank <= min(len(p) - 1, keys.shape[-1]), "fixed-key-fit-rank")
    basis, singular_ratio = _weighted_basis(keys, p, rank)

    root_p = np.sqrt(p)
    h_centered = root_p * _weighted_center(h, p)
    w_weighted = h_centered - basis @ (basis.T @ h_centered)
    h_orthogonality = float(np.max(np.abs(basis.T @ w_weighted), initial=0.0))
    certified(h_orthogonality <= VALUE_BOUND_TOL * max(1.0, float(np.linalg.norm(h_centered))),
              "weighted-energy-residual-orthogonality")
    h_rms = float(np.linalg.norm(h_centered))
    w_rms = float(np.linalg.norm(w_weighted))
    centered_values = _weighted_center(values, p)
    weighted_values = root_p[:, None] * centered_values
    value_variations = weighted_values - basis @ (basis.T @ weighted_values)
    value_width = float(np.linalg.norm(weighted_values) / math.sqrt(values.shape[-1]))
    value_orthogonal_width = float(np.linalg.norm(value_variations) / math.sqrt(values.shape[-1]))
    covariance = w_weighted @ weighted_values
    tangent_rms = _rms(covariance)
    certified(tangent_rms <= w_rms * value_orthogonal_width + VALUE_BOUND_TOL * max(1.0, w_rms * value_width),
              "value-orthogonal-cauchy-bound")
    coupling = _ratio(tangent_rms, w_rms * value_width)
    certified(coupling is None or 0.0 <= coupling <= 1.0 + VALUE_BOUND_TOL, "value-cauchy-bound")

    finite_normalized = delta @ centered_values
    expected = np.asarray(fit.value_difference)
    certified(expected.dtype == np.float64 and expected.shape == finite_normalized.shape
              and bool(np.isfinite(expected).all()), "fitted-finite-write-shape")
    finite_check = float(np.max(np.abs(expected - finite_normalized))) / selected_scale
    certified(finite_check <= SOLVER_MOMENT_TOL, "independent-finite-write-parity")
    finite = mass * finite_normalized
    native_post = native_write @ out_weight.T
    finite_post = finite @ out_weight.T
    tangent_post = covariance @ out_weight.T
    diagnostics = {
        "status": "complete", "visible_keys": len(p), "key_rank": rank,
        "weighted_key_smallest_retained_singular_ratio": singular_ratio,
        "bandwidth": float(bandwidth), "metric_max_min_ratio": float(metric.max() / metric.min()),
        "metric_effective_spread": float(np.std(effective_metric)),
        "metric_effective_mean": float(np.mean(effective_metric)),
        "prepared_key_max_unit_norm_error": float(np.max(np.abs(np.linalg.norm(keys, axis=1) - 1.0))),
        "raw_key_norm_rms": _rms(np.linalg.norm(raw_keys, axis=1)),
        "h_weighted_rms": h_rms, "h_residual_weighted_rms": w_rms,
        "h_residual_raw_share": _ratio(w_rms, h_rms),
        "fixed_key_forward_kl": float(fit.native_kl),
        "local_kl_quadratic": 0.5 * w_rms * w_rms,
        "value_centered_rms": value_width, "value_orthogonal_rms": value_orthogonal_width,
        "tangent_pre_ov_rms": tangent_rms, "tangent_post_ov_rms": _rms(tangent_post),
        "tangent_normalized_coupling": coupling,
        "finite_probability_half_l1": float(np.sum(np.abs(delta)) / 2),
        "finite_pre_ov_rms": _rms(finite), "finite_post_ov_rms": _rms(finite_post),
        "native_pre_ov_rms": _rms(native_write), "native_post_ov_rms": _rms(native_post),
        "finite_pre_over_native_rms": _ratio(_rms(finite), _rms(native_write)),
        "finite_post_over_native_rms": _ratio(_rms(finite_post), _rms(native_post)),
        "native_mass_error": abs(mass - 1.0), "anchored_score_error": analytic_score_error,
        "analytic_probability_half_l1_error": probability_error,
        "native_write_relative_error": native_write_error, "fitted_key_moment_error": moment_error,
        "finite_write_recheck_relative_error": finite_check,
    }
    certified(all(type(value) in (str, int) or value is None or math.isfinite(value)
                  for value in diagnostics.values()), "finite-public-metric-domain")
    return diagnostics


def audit_rows(capture: AllHeadCapture, solver):
    """Return in-process scalar rows as [block-major head][original row]."""
    require(isinstance(capture, AllHeadCapture) and capture.stock_capture_exact
            and capture.pristine_removal_exact and capture.contraction_exact
            and len(capture.blocks) == BLOCKS and callable(solver), "certified-capture-and-locked-solver")
    allowed = capture.allowed.detach().cpu().numpy()
    positions = capture.query_positions.detach().cpu().numpy()
    require(allowed.dtype == np.bool_ and allowed.shape == (BATCH, LENGTH)
            and positions.dtype == np.int64 and positions.shape == (BATCH,)
            and np.array_equal(allowed, np.arange(LENGTH)[None, :] <= positions[:, None]),
            "explicit-per-row-causal-support")
    all_heads = []
    for block in capture.blocks:
        data = _project(block)
        ov = data["output_weight"]
        native_all = data["native_write"].reshape(BATCH, HIDDEN)
        native_projection_error = float(np.max(np.abs(native_all @ ov.T - data["native_total_output"])))
        require(native_projection_error <= NATIVE_WRITE_REL_TOL * max(
            1.0, float(np.max(np.abs(data["native_total_output"])))),
            "actual-native-output-projection-fp64-check")
        for head in range(HEADS):
            head_weight = ov[:, head*WIDTH:(head+1)*WIDTH]
            results = []
            for row, mask in enumerate(allowed):
                def visible(name):
                    return data[name][row, head, mask]
                try:
                    diagnostics = audit_row(
                        visible("prepared_keys"), visible("raw_keys"), data["prepared_queries"][row, head],
                        visible("scores"), visible("probabilities"), visible("values"), data["metric"][head],
                        data["bandwidth"][head], data["native_write"][row, head], head_weight, solver,
                    )
                except RowUnresolved as error:
                    diagnostics = {"status": "unresolved", "reason": str(error), "visible_keys": int(mask.sum())}
                results.append(diagnostics)
            all_heads.append(tuple(results))
    return tuple(all_heads)
