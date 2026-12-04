#!/usr/bin/env python3
"""Outcome-free article-fit calibration at the represented NQ BF16 output boundary."""

from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path

import torch

import matched_source_dose as helper
from reduce_feasibility import (
    AGES, ARMS, BANKS, BANDS, COUNTERS, DIRECTIONS, DOSES, HOSTS, PRIVATE, SAFE, SEEDS, STATES,
    bindings, fingerprint, passed_by_band, require, state_results, verify_order,
)


FRACTIONS = {"low": 0.375, "high": 0.75}
MIN_COSINE = 0.95
RELATIVE_LIMIT = 0.075
STATE_VALUES = tuple((arm, age, f"{arm}-{age}") for arm in ARMS for age in AGES)


def one_summary(values):
    if not values:
        return {"n": 0, "min": None, "p05": None, "median": None, "p95": None, "max": None}
    data = sorted(values)

    def quantile(q):
        position = q * (len(data) - 1)
        left = math.floor(position)
        right = math.ceil(position)
        return data[left] + (position - left) * (data[right] - data[left])

    return {"n": len(data), "min": data[0], "p05": quantile(.05), "median": quantile(.5),
            "p95": quantile(.95), "max": data[-1]}


class Diagnostics:
    def __init__(self):
        self.values = defaultdict(list)
        self.first = Counter()
        self.reasons = Counter()
        self.by_axis = {key: defaultdict(Counter) for key in ("width_band", "state", "bank", "host", "direction", "dose")}

    def val(self, name, value):
        if value is not None and math.isfinite(value):
            self.values[name].append(value)

    def failures(self, band_name, events):
        if events:
            self.first[events[0]["reason"]] += 1
        self.reasons.update({event["reason"] for event in events})
        for event in events:
            for key, axis in self.by_axis.items():
                position = band_name if key == "width_band" else event[key]
                axis[position][event["reason"]] += 1

    def report(self):
        return {
            "first_failure_articles": dict(self.first),
            "overlapping_failure_articles": dict(self.reasons),
            "overlapping_failed_ray_checks_by_axis": {axis: {key: dict(counts) for key, counts in values.items()}
                                                       for axis, values in self.by_axis.items()},
            "represented_geometry": {key: one_summary(values) for key, values in sorted(self.values.items())},
        }


def bank_cells(row, hidden):
    require(set(row) == {"id", "width", "banks"} and set(row["banks"]) == set(ARMS), "geometry-input-row")
    cells = {}
    shape = None
    device = None
    for arm, age, state in STATE_VALUES:
        require(set(row["banks"][arm]) == set(AGES), "geometry-input-age-grid")
        groups = row["banks"][arm][age]
        require(set(groups) == set(BANKS), "geometry-input-bank-grid")
        for group in BANKS:
            require(set(groups[group]) == set(HOSTS), "geometry-input-host-grid")
            for host in HOSTS:
                raw = groups[group][host]
                require(set(raw) == {"stock", *DIRECTIONS}, "geometry-input-component-grid")
                for tensor in raw.values():
                    require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.bfloat16
                            and tensor.layout == torch.strided and tensor.device.type in {"cpu", "cuda"}
                            and (tensor.ndim == 2 or (tensor.ndim == 3 and tensor.shape[0] == 1))
                            and 0 < tensor.shape[-2] <= row["width"] and tensor.shape[-1] == hidden,
                            "geometry-bf16-shape")
                    if shape is None:
                        shape, device = tensor.shape, tensor.device
                    require(tensor.shape == shape and tensor.device == device, "geometry-matched-shape-or-device")
                cells[state, group, host] = {name: tensor.squeeze(0) if tensor.ndim == 3 else tensor
                                              for name, tensor in raw.items()}
    return cells


def full_rays(cells, stats):
    lengths, problems = {}, []
    for (state, group, host), bank in cells.items():
        stock = bank["stock"].double()
        deltas = {way: bank[way].double() - stock for way in DIRECTIONS}
        norms = {way: float(torch.linalg.vector_norm(delta)) for way, delta in deltas.items()}
        rows = stock.shape[0]
        for way, norm in norms.items():
            rms = norm / math.sqrt(rows)
            lengths[state, group, host, way] = rms
            if stats is not None:
                stats.val(f"full_rms_{way}", rms)
                stats.val(f"full_radial_cosine_{way}", cosine(stock, deltas[way]))
            if not math.isfinite(rms) or rms <= 0:
                reason = "nonfinite_full_endpoint" if not math.isfinite(rms) else "zero_full_endpoint"
                problems.append(failure(state, group, host, way, "full", reason))
        if stats is not None:
            stats.val("full_x_u_direction_cosine", cosine(deltas["x"], deltas["u"]))
    return lengths, problems


def cosine(left, right):
    denominator = float(torch.linalg.vector_norm(left)) * float(torch.linalg.vector_norm(right))
    if denominator <= 0 or not math.isfinite(denominator):
        return None
    value = float(torch.sum(left * right)) / denominator
    return min(1., max(-1., value)) if math.isfinite(value) else None


def failure(state, bank, host, direction, dose, reason):
    return dict(state=state, bank=bank, host=host, direction=direction, dose=dose, reason=reason)


def ray_failures(ray, target_rms):
    if ray.words is None:
        return [ray.status]
    require(ray.words.dtype == torch.bfloat16, "helper-output-dtype")
    if not bool(torch.isfinite(ray.words).all()):
        return ["nonfinite_issued_words"]
    if ray.rms_row_l2 is None or not math.isfinite(ray.rms_row_l2) or ray.rms_row_l2 <= 0 or ray.same_as_host is not False:
        return ["zero_issued_displacement"]
    return [reason for reason, failed in (
        ("dose_outside_endpoint_range", ray.within_range is not True),
        ("dose_outside_tolerance", abs(ray.rms_row_l2 - target_rms) > RELATIVE_LIMIT * target_rms),
        ("cosine_below_threshold", ray.angle_pass is not True
         or ray.cosine_to_full_ray is None or ray.cosine_to_full_ray < MIN_COSINE),
    ) if failed]


def evaluate(cells, lengths, invalid, *, states, stats=None):
    """Evaluate one fixed min-over-states scope, using the same fixed two fractions."""
    relevant = [event for event in invalid if event["state"] in states]
    counts = dict.fromkeys(COUNTERS, 0)
    passed = dict.fromkeys(states, False if relevant else True)
    if relevant:
        return passed, relevant, counts
    minimum = min(value for key, value in lengths.items() if key[0] in states)
    targets = {label: FRACTIONS[label] * minimum for label in DOSES}
    if stats is not None:
        for label, value in targets.items():
            stats.val(f"target_rms_{label}", value)
    events = []
    for (state, bank, host), words in cells.items():
        if state not in states:
            continue
        stock = words["stock"]
        rows_sqrt = math.sqrt(stock.shape[0])
        matches = {label: helper.match_dose(stock, words["x"], words["u"], target * rows_sqrt,
                                           min_cosine=MIN_COSINE, atol=0., rtol=RELATIVE_LIMIT)
                   for label, target in targets.items()}
        for label, result in matches.items():
            counts["x_u_candidate_words_identical"] += result.candidate_words_identical is True
            if stats is not None and all(ray.words is not None for ray in (result.x, result.u)):
                baseline = stock.double()
                stats.val(f"issued_x_u_direction_cosine_{label}", cosine(result.x.words.double() - baseline,
                                                                          result.u.words.double() - baseline))
            for way in DIRECTIONS:
                ray = getattr(result, way)
                if ray.full_frobenius is not None:
                    require(ray.full_frobenius / rows_sqrt == lengths[state, bank, host, way], "helper-full-dose-parity")
                if ray.words is not None:
                    require(ray.words.device == stock.device and ray.words.shape == stock.shape,
                            "helper-bank-layout")
                issues = ray_failures(ray, targets[label])
                counts["screened_target_selections"] += 1
                counts["accepted_nonzero_selections"] += not issues
                events.extend(failure(state, bank, host, way, label, why) for why in issues)
                if stats is not None:
                    stats.val(f"issued_rms_{way}_{label}", ray.rms_row_l2)
                    stats.val(f"relative_dose_error_{way}_{label}", ray.relative_error)
                    stats.val(f"issued_cosine_to_full_{way}_{label}", ray.cosine_to_full_ray)
                    for end in ("lower", "upper"):
                        bracket = getattr(ray, end)
                        if bracket is not None:
                            stats.val(f"bracket_{end}_rms_{way}_{label}", bracket.frobenius / rows_sqrt)
                    if ray.lower is not None and ray.upper is not None:
                        stats.val(f"bracket_gap_rms_{way}_{label}", (ray.upper.frobenius - ray.lower.frobenius) / rows_sqrt)
                    if ray.selected is not None:
                        stats.val(f"chosen_grid_numerator_{way}_{label}", ray.selected.numerator)
                        if ray.lower is not None and ray.selected.frobenius == ray.lower.frobenius:
                            stats.val(f"selected_lower_plateau_index_span_{way}_{label}",
                                      ray.lower.numerator - ray.selected.numerator)
                    if ray.words is not None:
                        baseline = stock.double()
                        stats.val(f"issued_radial_cosine_{way}_{label}", cosine(baseline, ray.words.double() - baseline))
        for way in DIRECTIONS:
            low, high = (getattr(matches[label], way) for label in DOSES)
            counts["endpoint_word_reconstruction_differences"] += any(ray.fp32_endpoint_words_exact is False
                                                                       for ray in (low, high))
            counts["empty_rays"] += any(ray.words is None for ray in (low, high))
            if low.words is not None and high.words is not None and helper.same_words(low.words, high.words):
                counts["low_high_word_collisions"] += 1
                events.append(failure(state, bank, host, way, "both", "same_low_high_words"))
    for event in events:
        passed[event["state"]] = False
    return passed, events, counts


@torch.no_grad()
def summarize_seed(records, seed, *, protocol_sha256, role_sha256, helper_sha256,
                   hidden=4096, within_state_minimum_diagnostic=False):
    """Accept only bank geometry. Return `(private_report, safe_report)` with no tensors."""
    pins = bindings(protocol_sha256, role_sha256, helper_sha256)
    require(sha256(Path(helper.__file__).read_bytes()).hexdigest() == helper_sha256, "dose-helper-bytes")
    require(seed in SEEDS and type(hidden) is int and hidden > 0 and type(within_state_minimum_diagnostic) is bool,
            "seed-options")
    signature = verify_order(records)
    rows, diagnostics = [], Diagnostics()
    for i, record in enumerate(records):
        cells = bank_cells(record, hidden)
        lengths, full_stop = full_rays(cells, diagnostics)
        common, failures, counts = evaluate(cells, lengths, full_stop, states=STATES, stats=diagnostics)
        local = ({state: evaluate(cells, lengths, full_stop, states=(state,))[0][state] for state in STATES}
                 if within_state_minimum_diagnostic else None)
        diagnostics.failures(BANDS[i // 8], failures)
        rows.append({"id": record["id"], "width": record["width"], "accepted": all(common.values()),
                     "first_failure": failures[0] if failures else None, "at_common_doses_by_state": common,
                     "at_within_state_doses_by_state": local, "technical_counts": counts})
    flags = [row["accepted"] for row in rows]
    meta = {"seed": seed, "pins": pins, "roster_sha256": fingerprint(signature), "articles": 16,
            "articles_by_band": dict.fromkeys(BANDS, 8), "model_scored": False, "confirmation_role_opened": False,
            "issued_into_model": False, "within_state_minimum_diagnostic_ran": within_state_minimum_diagnostic}
    private = {"study": PRIVATE, **meta, "rows": rows}
    safe = {"study": SAFE, **meta, "private_sha256": fingerprint(private), "feasible_articles": sum(flags),
            "feasible_by_band": passed_by_band(rows, flags),
            "articles_feasible_at_common_doses_by_state": state_results(rows, "at_common_doses_by_state"),
            "articles_feasible_at_within_state_doses_by_state": (
                state_results(rows, "at_within_state_doses_by_state") if within_state_minimum_diagnostic else None),
            "technical_counts": {key: sum(row["technical_counts"][key] for row in rows) for key in sorted(COUNTERS)},
            **diagnostics.report()}
    return private, safe
