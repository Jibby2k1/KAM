"""Outcome-free finite dose planner for an untouched Natural Questions recipient."""

from dataclasses import dataclass
import math

import torch


ARMS = ("top4-linear", "top4-silu")
AGES = (64, 256)
DOSES = ("low", "high")
BANKS = ("W", "C")
HOSTS = ("removed", "sham")
DENOMINATOR = 1 << 18
MAX_NUMERATOR = 3 * DENOMINATOR
HIGH_MIN = 0.25
LATE_COVERAGE = 0.75
RADIUS_RATIO = 1.25
NORM_TOLERANCE = 0.05
MIN_COSINE = 0.98
MAX_AGE_ANGLE_ERROR = 0.03
UP_DTYPES = (torch.bfloat16, torch.float32, torch.float16)


@dataclass(frozen=True)
class AgeDosePlan:
    passed: bool
    reason_codes: tuple[str, ...]
    targets: dict
    issued: dict
    geometry: dict
    base_full: dict
    base_high: dict
    base_high_passed: bool


@dataclass(frozen=True)
class _Sample:
    numerator: int
    rms: float
    words: torch.Tensor


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _keys(value, expected):
    return type(value) is dict and set(value) == set(expected)


def _check_tensor(tensor, shape, dtypes):
    _require(isinstance(tensor, torch.Tensor) and tensor.layout == torch.strided
             and tensor.device.type == "cpu" and tensor.dtype in dtypes and tensor.shape == shape
             and not tensor.requires_grad and bool(torch.isfinite(tensor).all()), "invalid native CPU source bank")


def _round_binary64_to_bf16(value):
    """Round a finite double tensor directly to BF16, nearest and ties to even."""
    fp32 = value.float().contiguous()
    bits = fp32.view(torch.int32)
    half = (bits & 0xffff) == 0x8000
    result = fp32.to(torch.bfloat16)
    # Rounding first to FP32 can change the BF16 answer only when FP32
    # lands on a BF16 midpoint. Choose the side from the original double.
    if bool(half.any()):
        lower = bits[half] >> 16
        magnitude = value[half].abs()
        midpoint = fp32[half].double().abs()
        use_upper = (magnitude > midpoint) | ((magnitude == midpoint) & ((lower & 1) == 1))
        result.view(torch.int16)[half] = (lower + use_upper.to(torch.int32)).to(torch.int16)
    return result


def _rms(value):
    return float(torch.linalg.vector_norm(value)) / math.sqrt(value.shape[0])


def _cosine(left, right):
    a, b = float(torch.linalg.vector_norm(left)), float(torch.linalg.vector_norm(right))
    if a == 0 or b == 0:
        return None
    cosine = float(torch.dot((left / a).reshape(-1), (right / b).reshape(-1)))
    _require(math.isfinite(cosine) and abs(cosine) <= 1 + 1e-12, "invalid binary64 cosine")
    return min(1.0, max(-1.0, cosine))


def _nearest(stock, delta, target, *, high=False):
    stock64 = stock.double()
    norm = _rms(delta)
    _require(math.isfinite(norm) and math.isfinite(target) and target > 0, "nonfinite dose request or native raw ray")
    audit = {"native_raw_rms": norm, "target_rms": target, "achieved_rms": None,
             "max_achieved_rms": None, "scale_numerator": None, "angle_cosine": None,
             "bracket_rms": None, "reason_codes": ()}

    def failed(reason):
        return None, {**audit, "reason_codes": (reason,)}

    if norm == 0:
        return failed("zero_native_ray")

    def probe(index):
        words = _round_binary64_to_bf16(stock64 + delta * (index / DENOMINATOR))
        if not bool(torch.isfinite(words).all()):
            return None
        return _Sample(index, _rms(words.double() - stock64), words)

    zero = _Sample(0, 0.0, stock)
    cap = probe(MAX_NUMERATOR)
    if cap is None:
        return failed("nonfinite_three_times_cap")
    audit["max_achieved_rms"] = cap.rms
    if cap.rms < target:
        return failed("unattained_three_times_cap")

    def first_at_least(level, right):
        left = zero
        while right.numerator - left.numerator > 1:
            candidate = probe((left.numerator + right.numerator) // 2)
            _require(candidate is not None and left.rms <= candidate.rms <= right.rms,
                     "finite represented ray failed monotone bracketing")
            if candidate.rms < level:
                left = candidate
            else:
                right = candidate
        return left, right

    lower, upper = first_at_least(target, cap)
    if target - lower.rms <= upper.rms - target:
        selected = first_at_least(lower.rms, lower)[1] if lower.rms > 0 else zero
    else:
        selected = upper
    cosine = _cosine(selected.words.double() - stock64, delta)
    failures = tuple(reason for reason, failed_now in (
        ("zero_represented_dose", selected.rms == 0),
        ("dose_error", abs(selected.rms - target) > NORM_TOLERANCE * target),
        ("below_achieved_high_floor", high and selected.rms < HIGH_MIN),
        ("deviated_from_raw_direction", cosine is None or cosine < MIN_COSINE),
    ) if failed_now)
    audit.update(achieved_rms=selected.rms, scale_numerator=selected.numerator, angle_cosine=cosine,
                 bracket_rms=(lower.rms, upper.rms), reason_codes=failures)
    return selected.words.clone() if not failures else None, audit


def _validate_inputs(base, writes):
    _require(_keys(base, BANKS) and _keys(writes, ARMS) and all(_keys(base[g], HOSTS) for g in BANKS),
             "wrong native donor or recipient grid")
    first = base["W"]["removed"]
    _require(isinstance(first, torch.Tensor) and first.ndim == 2 and min(first.shape) > 0,
             "expected nonempty [source rows, channels]")
    shape = first.shape
    for group in BANKS:
        for host in HOSTS:
            _check_tensor(base[group][host], shape, (torch.bfloat16,))
    for by_age in writes.values():
        _require(_keys(by_age, AGES), "wrong frozen checkpoint ages")
        for by_group in by_age.values():
            _require(_keys(by_group, BANKS), "wrong donor banks")
            for by_host in by_group.values():
                _require(_keys(by_host, HOSTS), "wrong donor hosts")
                for bank in by_host.values():
                    _check_tensor(bank, shape, UP_DTYPES)
                _require(by_host[HOSTS[0]].dtype == by_host[HOSTS[1]].dtype, "native opposite up types disagree")


def _common_match(achieved):
    if not achieved or any(value is None or not math.isfinite(value) or value <= 0 for value in achieved):
        return None
    first, last = min(achieved), max(achieved)
    return 2 * (last - first) / (last + first)


@torch.inference_mode()
def plan_age_transport(base, writes):
    """Plan one article–fit on shared fixed radii. Only complete valid arms are issueable."""
    _validate_inputs(base, writes)
    removed, sham = HOSTS
    full_control = {group: {removed: base[group][sham].clone(), sham: base[group][removed].clone()} for group in BANKS}
    rays = {(arm, age, group): writes[arm][age][group][sham].double() - writes[arm][age][group][removed].double()
            for arm in ARMS for age in AGES for group in BANKS}
    native = {arm: {age: _rms(rays[arm, age, "W"]) for age in AGES} for arm in ARMS}
    targets = {dose: math.sqrt(native[ARMS[0]][age] * native[ARMS[1]][age]) for dose, age in zip(DOSES, AGES, strict=True)}
    low, high = (targets[dose] for dose in DOSES)
    geometry = {"native_witness_rms": native, "dose_ratio": high / low if low > 0 else None}
    reasons = {reason for reason, invalid in (
        ("nonpositive_native_low_radius", low <= 0),
        ("nominal_high_below_floor", high < HIGH_MIN),
        ("nominal_high_below_late_coverage", any(high < LATE_COVERAGE * native[arm][256] for arm in ARMS)),
        ("insufficient_nominal_radius_separation", high < RADIUS_RATIO * low),
    ) if invalid}
    if reasons:
        return AgeDosePlan(False, tuple(sorted(reasons)), targets, {}, geometry, full_control, {}, False)

    issued, audit, all_rms = {}, {}, {dose: [] for dose in DOSES}
    for arm in ARMS:
        issued[arm], audit[arm] = {}, {}
        for age in AGES:
            issued[arm][age], audit[arm][age] = {}, {}
            for dose, target in targets.items():
                out, checks = {}, {}
                for bank in BANKS:
                    out[bank], checks[bank] = {}, {}
                    for host, sign in ((removed, 1), (sham, -1)):
                        words, record = _nearest(base[bank][host], sign * rays[arm, age, bank], target, high=dose == "high")
                        out[bank][host], checks[bank][host] = words, record
                        all_rms[dose].append(record["achieved_rms"])
                        reasons.update(record["reason_codes"])
                issued[arm][age][dose], audit[arm][age][dose] = out, checks
    spread = {dose: _common_match(values) for dose, values in all_rms.items()}
    if any(value is None or value > NORM_TOLERANCE for value in spread.values()):
        reasons.add("common_dose_mismatch")

    closure = {}
    for arm in ARMS:
        closure[arm] = {}
        for bank in BANKS:
            closure[arm][bank] = {}
            raw_angle = _cosine(rays[arm, AGES[0], bank], rays[arm, AGES[1], bank])
            for host in HOSTS:
                closure[arm][bank][host] = {}
                stock = base[bank][host].double()
                for dose in DOSES:
                    first, second = (issued[arm][age][dose][bank][host] for age in AGES)
                    realized = _cosine(first.double() - stock, second.double() - stock) if first is not None and second is not None else None
                    error = abs(realized - raw_angle) if realized is not None and raw_angle is not None else None
                    if error is None or error > MAX_AGE_ANGLE_ERROR:
                        reasons.add("early_late_angle_closure")
                    closure[arm][bank][host][dose] = {"raw_cosine": raw_angle, "realized_cosine": realized, "cosine_error": error}
    geometry.update(rays=audit, symmetric_spread_by_dose=spread, early_late_angle=closure)

    base_high, base_audit = {}, {}
    for bank in BANKS:
        base_high[bank], base_audit[bank] = {}, {}
        for host in HOSTS:
            stock = base[bank][host]
            base_delta = full_control[bank][host].double() - stock.double()
            base_high[bank][host], base_audit[bank][host] = _nearest(stock, base_delta, high, high=True)
    base_spread = _common_match(all_rms["high"] + [base_audit[bank][host]["achieved_rms"] for bank in BANKS for host in HOSTS])
    base_pass = (base_spread is not None and base_spread <= NORM_TOLERANCE
                 and all(not base_audit[bank][host]["reason_codes"] for bank in BANKS for host in HOSTS))
    geometry.update(base_high=base_audit, combined_base_and_write_high_symmetric_spread=base_spread)
    return AgeDosePlan(not reasons, tuple(sorted(reasons)), targets, issued if not reasons else {}, geometry,
                       full_control, base_high if base_pass else {}, base_pass)
