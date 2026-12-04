"""Target-blind BF16 row-bank displacement calibration on two fixed donor rays."""

from dataclasses import dataclass
import math

import torch


DENOMINATOR = 1 << 18


@dataclass(frozen=True)
class Sample:
    numerator: int
    frobenius: float


@dataclass(frozen=True)
class RayMatch:
    words: torch.Tensor | None
    selected: Sample | None
    lower: Sample | None
    upper: Sample | None
    full_frobenius: float | None
    rms_row_l2: float | None
    cosine_to_full_ray: float | None
    relative_error: float | None
    status: str
    within_range: bool | None
    dose_pass: bool | None
    angle_pass: bool | None
    same_as_host: bool | None
    same_as_endpoint: bool | None
    fp32_endpoint_words_exact: bool | None


@dataclass(frozen=True)
class DoseMatch:
    target: float
    x: RayMatch
    u: RayMatch
    host_matches_x_endpoint: bool
    host_matches_u_endpoint: bool
    input_endpoints_identical: bool
    candidate_words_identical: bool | None

    @property
    def words(self):
        return self.x.words, self.u.words


def _require(test, message):
    if not test:
        raise ValueError(message)


def same_words(first, second):
    """Test exact BF16 words, including a signed zero at the same coordinate."""
    return (first.shape == second.shape and first.dtype == second.dtype and first.device == second.device
            and torch.equal(first.contiguous().view(torch.int16), second.contiguous().view(torch.int16)))


def _check_banks(host, *ends):
    _require(all(isinstance(bank, torch.Tensor) and bank.layout == torch.strided and bank.ndim == 2
                 and bank.dtype == torch.bfloat16 and bank.numel() > 0 for bank in (host, *ends)),
             "expected nonempty BF16 [source rows, channels] tensors")
    _require(all(end.shape == host.shape and end.device == host.device for end in ends),
             "each captured endpoint must match the common host shape and device")
    _require(host.device.type in ("cpu", "cuda"), "calibration needs CPU or CUDA FP64 diagnostics")


def _check_gates(min_cosine, atol, rtol):
    _require(min_cosine is None or (type(min_cosine) in (float, int) and math.isfinite(min_cosine)
                                   and -1 <= min_cosine <= 1), "invalid requested cosine threshold")
    _require(all(limit is None or (type(limit) in (float, int) and math.isfinite(limit) and limit >= 0)
                 for limit in (atol, rtol)), "invalid requested Frobenius tolerance")


def _round(base, delta, numerator):
    # Keep these as separate eager FP32 operations before the BF16 cast.
    return base.add(delta.mul(numerator / DENOMINATOR)).to(torch.bfloat16)


def _norm(delta):
    return float(torch.linalg.vector_norm(delta))


def _empty(status, *, full=None, endpoint_exact=None):
    return RayMatch(words=None, selected=None, lower=None, upper=None,
                    full_frobenius=full, rms_row_l2=None, cosine_to_full_ray=None,
                    relative_error=None, status=status, within_range=None,
                    dose_pass=None, angle_pass=None, same_as_host=None, same_as_endpoint=None,
                    fp32_endpoint_words_exact=endpoint_exact)


class _RayIssue(ValueError):
    pass


def _candidate(num, stock, endpoint, base32, step32, h64, min_word, max_word):
    if not num:
        words = stock
    elif num == DENOMINATOR:
        words = endpoint
    else:
        words = _round(base32, step32, num)
        if not bool(torch.isfinite(words).all()):
            raise _RayIssue("nonfinite_candidate")
        if not bool(((min_word <= words) & (words <= max_word)).all()):
            raise _RayIssue("candidate_out_of_endpoint_range")
    return Sample(num, _norm(words.double() - h64)), words


def _finish(target, selection, lower, upper, why, in_range, host, endpoint, h64, step64,
            full, endpoint_exact, min_cosine, atol, rtol):
    sample, candidate = selection
    delta = candidate.double() - h64
    norm = sample.frobenius
    cosine = None
    if norm > 0 and full > 0:
        cosine = min(1., max(-1., float(torch.sum(delta * step64)) / (norm * full)))
    relative_error = abs(norm - target) / target if target > 0 else None
    dose_pass = None
    if atol is not None or rtol is not None:
        dose_pass = (in_range and (norm > 0 or target == 0)
                     and abs(norm - target) <= (atol or 0.) + (rtol or 0.) * target)
    angle_pass = None if min_cosine is None else cosine is not None and cosine >= min_cosine
    words = candidate.clone(memory_format=torch.preserve_format)
    return RayMatch(words=words, selected=sample, lower=lower, upper=upper,
                    full_frobenius=full, rms_row_l2=norm / math.sqrt(host.shape[0]),
                    cosine_to_full_ray=cosine, relative_error=relative_error,
                    status=why, within_range=in_range, dose_pass=dose_pass, angle_pass=angle_pass,
                    same_as_host=same_words(words, host), same_as_endpoint=same_words(words, endpoint),
                    fp32_endpoint_words_exact=endpoint_exact)


def _one(host, endpoint, target, *, min_cosine, atol, rtol):
    if not bool(torch.isfinite(endpoint).all()):
        return _empty("nonfinite_endpoint")
    h64, e64 = host.double(), endpoint.double()
    step64 = e64 - h64
    full = _norm(step64)
    low, high = Sample(0, 0.), Sample(DENOMINATOR, full)
    base32, step32 = host.float(), endpoint.float() - host.float()
    if not bool(torch.isfinite(step32).all()):
        return _empty("nonfinite_fp32_endpoint_delta", full=full)
    reconstructed = _round(base32, step32, DENOMINATOR)
    endpoint_exact = same_words(reconstructed, endpoint)
    if not torch.equal(reconstructed, endpoint):
        return _empty("fp32_endpoint_reconstruction_mismatch", full=full, endpoint_exact=endpoint_exact)

    def finish(selection, left, right, reason, in_range):
        return _finish(target, selection, left, right, reason, in_range, host, endpoint, h64, step64,
                       full, endpoint_exact, min_cosine, atol, rtol)

    if target == 0:
        return finish((low, host), low, low, "zero_target", True)
    if full == 0:
        return finish((low, host), low, high, "zero_endpoint_dose", False)
    min_word, max_word = torch.minimum(host, endpoint), torch.maximum(host, endpoint)
    left, right = (low, host), (high, endpoint)

    def probe(num):
        return _candidate(num, host, endpoint, base32, step32, h64, min_word, max_word)

    def first_attainment(selection):
        """Find the earliest grid index sharing the chosen represented norm."""
        chosen_norm = selection[0].frobenius
        if chosen_norm == 0:
            return low, host
        left_index = 0
        while selection[0].numerator - left_index > 1:
            candidate = probe((left_index + selection[0].numerator) // 2)
            if candidate[0].frobenius < chosen_norm:
                left_index = candidate[0].numerator
            elif candidate[0].frobenius == chosen_norm:
                selection = candidate
            else:
                raise _RayIssue("represented_norm_not_monotone")
        return selection

    try:
        if target > full:
            return finish(first_attainment(right), high, None, "target_above_endpoint", False)
        while right[0].numerator - left[0].numerator > 1:
            midpoint = (left[0].numerator + right[0].numerator) // 2
            candidate = probe(midpoint)
            if not left[0].frobenius <= candidate[0].frobenius <= right[0].frobenius:
                raise _RayIssue("represented_norm_not_monotone")
            if candidate[0].frobenius < target:
                left = candidate
            else:
                right = candidate
        choose_lower = abs(left[0].frobenius - target) <= abs(right[0].frobenius - target)
        selected = first_attainment(left) if choose_lower else right
    except _RayIssue as exc:
        return _empty(str(exc), full=full, endpoint_exact=endpoint_exact)
    reason = "zero_candidate_dose" if selected[0].frobenius == 0 else "bracketed"
    return finish(selected, left[0], right[0], reason, True)


@torch.no_grad()
def match_dose(host, endpoint_x, endpoint_u, target, *, min_cosine=None, atol=None, rtol=None):
    """Match one fixed target to two captured BF16 output rays.

    A requested dose tolerance uses the closed bound atol + rtol * target and
    applies only inside the original represented endpoint range. An angle
    threshold tests the cosine to that ray's own full displacement after
    selecting the closest represented dose. The routine does not search for a
    farther angularly favorable candidate. Geometry checks without a supplied
    threshold remain descriptive.
    """
    _check_banks(host, endpoint_x, endpoint_u)
    _check_gates(min_cosine, atol, rtol)
    _require(type(target) in (float, int), "target must be a numeric Frobenius distance")
    target = float(target)
    input_comparisons = (same_words(host, endpoint_x), same_words(host, endpoint_u),
                         same_words(endpoint_x, endpoint_u))
    if not math.isfinite(target) or target < 0:
        why = "nonfinite_target" if not math.isfinite(target) else "negative_target"
        return DoseMatch(target, _empty(why), _empty(why), *input_comparisons, None)
    if not bool(torch.isfinite(host).all()):
        return DoseMatch(target, _empty("nonfinite_host"), _empty("nonfinite_host"), *input_comparisons, None)
    x, u = (_one(host, end, target, min_cosine=min_cosine, atol=atol, rtol=rtol) for end in (endpoint_x, endpoint_u))
    same = same_words(x.words, u.words) if x.words is not None and u.words is not None else None
    return DoseMatch(target, x, u, *input_comparisons, same)
