"""Outcome-free native BF16 edit planning and scalar oracle bookkeeping."""

from dataclasses import dataclass, field
import math
import struct

import torch

from age_dose_planner import (
    BANKS, DENOMINATOR, HIGH_MIN, HOSTS, LATE_COVERAGE, MAX_NUMERATOR,
    MIN_COSINE, NORM_TOLERANCE, UP_DTYPES, _check_tensor, _cosine, _nearest, _rms,
)
from reader_metric_statistics import DIRECTIONS, DOSES, SIGNS, exact_keys, require, score_edges


MIDPOINT_TOLERANCE = 0.10
PREDICTOR_DTYPES = (torch.float32, torch.float64)


@dataclass(frozen=True, repr=False)
class DosePlan:
    passed: bool
    endpoints: dict = field(repr=False)
    geometry: dict
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, repr=False)
class PhysicalPlan:
    targets: dict
    doses: dict[str, DosePlan]
    base_high_target_inputs: dict
    full_control: dict = field(repr=False)

    def admission(self):
        return {dose: self.doses[dose].passed for dose in DOSES}


def _positive_shape(tensor):
    require(isinstance(tensor, torch.Tensor) and tensor.ndim == 2 and min(tensor.shape) > 0,
            "expected nonempty [source rows, channels]")
    return tensor.shape


def _validate_bank(bank, shape, dtypes):
    require(exact_keys(bank, HOSTS), "incorrect physical host roster")
    for tensor in bank.values():
        _check_tensor(tensor, shape, dtypes)
    require(bank[HOSTS[0]].dtype == bank[HOSTS[1]].dtype, "opposite native donor bank types disagree")


def _difference(bank):
    return bank[HOSTS[1]].double() - bank[HOSTS[0]].double()


def _same_words(a, b):
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def represented_components(stock, plus, minus):
    """FP64 odd displacement and represented midpoint, for owner-local inner products."""
    shape = _positive_shape(stock)
    for tensor in (stock, plus, minus):
        _check_tensor(tensor, shape, (torch.bfloat16,))
    stock64 = stock.double()
    forward, backward = plus.double() - stock64, minus.double() - stock64
    return (forward - backward) / 2., (forward + backward) / 2.


def audit_pair(stock, plus, minus, ray, target, *, high):
    """Evaluate one actual native sign pair. The ray denotes S−R at either host."""
    require(type(target) in (int, float) and math.isfinite(target) and target > 0., "invalid physical target")
    _check_tensor(ray, _positive_shape(stock), (torch.float64,))
    odd, midpoint = represented_components(stock, plus, minus)
    stock64 = stock.double()
    maximum_sign_error = 0.
    sign_rows, failures = {}, []
    for sign, endpoint, oriented in (("plus", plus, ray), ("minus", minus, -ray)):
        delta = endpoint.double() - stock64
        reached, cosine = _rms(delta), _cosine(delta, oriented)
        maximum_sign_error = max(maximum_sign_error, abs(reached - target))
        sign_rows[sign] = {
            "achieved_rms": reached, "angle_cosine": cosine, "radial_cosine": _cosine(stock64, delta),
            "stock_rms_change": _rms(endpoint.double()) - _rms(stock64),
        }
        if cosine is None or cosine < MIN_COSINE:
            failures.append("sign_angle_mismatch")
        if high and reached < HIGH_MIN:
            failures.append("below_achieved_high_floor")
    if maximum_sign_error > NORM_TOLERANCE * target:
        failures.append("dose_error")
    if any(_same_words(a, b) for a, b in ((stock, plus), (stock, minus), (plus, minus))):
        failures.append("repeated_native_sign_words")
    midpoint_rms = _rms(midpoint)
    if midpoint_rms > MIDPOINT_TOLERANCE * target:
        failures.append("midpoint_drift")
    return {
        "signs": sign_rows, "issued_odd_rms": _rms(odd), "midpoint_rms": midpoint_rms,
        "midpoint_fraction": midpoint_rms / target, "reason_codes": tuple(sorted(set(failures))),
    }


def _plan_dose(base, directions, target, *, high):
    values, details = {}, {}
    reached, failures = [], set()
    for name in DIRECTIONS:
        values[name], details[name] = {}, {}
        for bank in BANKS:
            values[name][bank], details[name][bank] = {}, {}
            ray = directions[name][bank]
            for host in HOSTS:
                stock = base[bank][host]
                endpoints, search = {}, {}
                for sign, sense in (("plus", 1), ("minus", -1)):
                    word, audit = _nearest(stock, sense * ray, target, high=high)
                    endpoints[sign], search[sign] = word, audit
                    reached.append(audit["achieved_rms"])
                    failures.update(audit["reason_codes"])
                pair = None
                if all(endpoints[sign] is not None for sign in SIGNS):
                    pair = audit_pair(stock, endpoints["plus"], endpoints["minus"], ray, target, high=high)
                    failures.update(pair["reason_codes"])
                values[name][bank][host] = endpoints
                details[name][bank][host] = {"search": search, "pair": pair}
    spread = (max(reached) - min(reached)) / target if all(r is not None for r in reached) else None
    if spread is None or spread > NORM_TOLERANCE:
        failures.add("common_dose_mismatch")
    geometry = {"all_signed_rms_span_fraction": spread, "grid_denominator": DENOMINATOR,
                "grid_max_numerator": MAX_NUMERATOR, "by_direction": details}
    return DosePlan(not failures, values if not failures else {}, geometry, tuple(sorted(failures)))


@torch.inference_mode()
def plan_article_fit(base, fitted_x, fitted_u, linear_u, *, expected_high=None):
    """Plan exact CPU BF16 signed endpoint words. Failed dose arms contain no payloads."""
    require(all(exact_keys(value, BANKS) for value in (base, fitted_x, fitted_u))
            and (exact_keys(linear_u, BANKS) or exact_keys(linear_u, ("W",))), "incorrect physical source bank roster")
    for bank in BANKS:
        require(exact_keys(base[bank], HOSTS), "incorrect native stock host roster")
        shape = _positive_shape(base[bank][HOSTS[0]])
        _validate_bank(base[bank], shape, (torch.bfloat16,))
        _validate_bank(fitted_x[bank], shape, (torch.bfloat16,))
        _validate_bank(fitted_u[bank], shape, UP_DTYPES)
        if bank in linear_u:
            _validate_bank(linear_u[bank], shape, UP_DTYPES)
    require(base["W"][HOSTS[0]].shape == base["C"][HOSTS[0]].shape, "the original witness and editorial bank shapes differ")
    directions = {name: {bank: _difference(source[bank]) for bank in BANKS}
                  for name, source in (("X", fitted_x), ("U", fitted_u), ("B", base))}
    linear = _rms(_difference(linear_u["W"]))
    silu = _rms(directions["U"]["W"])
    high = math.sqrt(linear * silu)
    require(math.isfinite(high), "new high target is nonfinite")
    if expected_high is not None:
        require(type(expected_high) is float and math.isfinite(expected_high)
                and struct.pack("!d", expected_high) == struct.pack("!d", high), "the independently sealed old high target changed words")
    targets = {"high": high, "low": high / 2.}
    minima = tuple(reason for reason, condition in (
        ("nominal_high_below_floor", high < HIGH_MIN),
        ("nominal_high_below_late_coverage", high < LATE_COVERAGE * max(linear, silu)),
    ) if condition)
    if minima:
        plans = {dose: DosePlan(False, {}, {}, minima) for dose in DOSES}
    else:
        plans = {dose: _plan_dose(base, directions, targets[dose], high=dose == "high") for dose in DOSES}
    full = {bank: dict(zip(HOSTS, (base[bank][host].clone() for host in reversed(HOSTS)), strict=True)) for bank in BANKS}
    return PhysicalPlan(targets, plans, {"linear_witness_rms": linear, "silu_witness_rms": silu}, full)


def _dot(first, second):
    return float(torch.dot(first.reshape(-1), second.reshape(-1)))


def _symmetric_components(odd, even):
    return {"odd": odd, "even": even}


def decompose_cell(stock, plus, minus, gradient, native, shadow):
    """Compare both suffix executions with their FP32 oracle at the actual BF16 endpoints."""
    shape = _positive_shape(stock)
    _check_tensor(gradient, shape, PREDICTOR_DTYPES)
    odd, midpoint = represented_components(stock, plus, minus)
    require(not any(_same_words(a, b) for a, b in ((stock, plus), (stock, minus), (plus, minus))),
            "a score cell has non-distinct represented endpoints")
    gradient64 = gradient.double()
    prediction = _symmetric_components(_dot(gradient64, odd), _dot(gradient64, midpoint))
    values = {"native": score_edges(native), "shadow": score_edges(shadow), "predicted": prediction}
    for name, first, second in (("shadow_minus_predicted", "shadow", "predicted"),
                                ("native_minus_shadow", "native", "shadow"),
                                ("native_minus_predicted", "native", "predicted")):
        values[name] = {part: values[first][part] - values[second][part] for part in ("odd", "even")}
    values.update(gradient_rms_dual=math.sqrt(shape[0]) * float(torch.linalg.vector_norm(gradient64)),
                  signed_gradient_cosine=_cosine(gradient64, odd), issued_odd_rms=_rms(odd),
                  issued_midpoint_rms=_rms(midpoint))
    return values


def bank_coordinate_split(g_w, g_c, odd_w, odd_c):
    """Equal-shape, ordinal row correspondence. All outputs are scalar owner diagnostics."""
    shape = _positive_shape(g_w)
    for tensor in (g_w, g_c, odd_w, odd_c):
        _check_tensor(tensor, shape, PREDICTOR_DTYPES)
    gw, gc, ow, oc = (tensor.double() for tensor in (g_w, g_c, odd_w, odd_c))
    left, right = _dot(gw, ow), _dot(gc, oc)
    covector, direction = _dot(gw - gc, ow + oc) / 2., _dot(gw + gc, ow - oc) / 2.
    scale = abs(left) + abs(right) + abs(covector) + abs(direction)
    require(abs(left - right - (covector + direction)) <= 1e-10 * max(1., scale),
            "the coordinate comparison failed its additive identity")
    return {"specificity": left - right, "covector": covector, "direction": direction}
