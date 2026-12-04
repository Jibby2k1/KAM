"""Summarize paired geometry at the represented post-block-16 boundary."""

from dataclasses import dataclass
import math
import re
from statistics import fmean

import torch


SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 256)
BANKS = ("W", "C")
HOSTS = ("removed", "sham")
COMPONENTS = ("x", "u")
BANDS = ("2k-4k", "4k-8k")
COSINE_REFERENCE = 0.95
_ID = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _fields(value, fields):
    return type(value) is dict and set(value) == set(fields)


def _summary(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return {"defined": 0, **dict.fromkeys(("mean", "p05", "median", "p95"))}

    def percentile(fraction):
        index = fraction * (len(values) - 1)
        lower, upper = math.floor(index), math.ceil(index)
        return values[lower] + (index - lower) * (values[upper] - values[lower])

    return {"defined": len(values), "mean": fmean(values), "p05": percentile(0.05),
            "median": percentile(0.50), "p95": percentile(0.95)}


@dataclass(frozen=True)
class _Direction:
    unit: torch.Tensor | None
    rms: float


def _row_geometry(row, hidden):
    banks = row["banks"]
    require(_fields(banks, ARMS), "wrong fixed architecture grid")
    directions, stock_strengths = {}, []
    common_shape = None
    for arm in ARMS:
        require(_fields(banks[arm], AGES), "wrong fixed checkpoint ages")
        for age in AGES:
            groups = banks[arm][age]
            require(_fields(groups, BANKS), "wrong fixed source-bank grid")
            for bank in BANKS:
                require(_fields(groups[bank], HOSTS), "wrong opposed native hosts")
                for host in HOSTS:
                    raw = groups[bank][host]
                    require(_fields(raw, ("stock", *COMPONENTS)), "wrong represented endpoint fields")
                    for words in raw.values():
                        require(isinstance(words, torch.Tensor) and words.device.type == "cpu"
                                and words.dtype == torch.bfloat16 and words.layout == torch.strided
                                and words.ndim == 2 and words.shape[1] == hidden
                                and 0 < words.shape[0] < row["width"] and not words.requires_grad,
                                "expected an exact CPU BF16 source bank")
                        if common_shape is None:
                            common_shape = words.shape
                        require(words.shape == common_shape, "source-row pairing shape changed")
                        require(bool(torch.isfinite(words).all()), "nonfinite represented source bank")
                    stock = raw["stock"].to(torch.float64).reshape(-1)
                    root_rows = math.sqrt(common_shape[0])
                    stock_strengths.append(float(torch.linalg.vector_norm(stock)) / root_rows)
                    for component in COMPONENTS:
                        difference = raw[component].to(torch.float64).reshape(-1) - stock
                        length = float(torch.linalg.vector_norm(difference))
                        require(math.isfinite(length), "nonfinite represented endpoint difference")
                        directions[arm, age, bank, host, component] = _Direction(
                            difference / length if length else None, length / root_rows)
    reference = max(stock_strengths)
    require(math.isfinite(reference) and reference > 0, "undefined common stock normalization")
    return directions, reference


def _pair(left, right, *, reference, sign=1):
    result = {"cosine": None, "right_over_left_norm": None, "log_right_over_left_norm": None,
              "left_rms_over_stock": left.rms / reference, "right_rms_over_stock": right.rms / reference}
    if left.unit is not None and right.unit is not None:
        cosine = sign * float(torch.dot(left.unit, right.unit))
        require(math.isfinite(cosine) and abs(cosine) <= 1 + 1e-12, "invalid FP64 cosine")
        result.update(cosine=max(-1.0, min(1.0, cosine)), right_over_left_norm=right.rms / left.rms,
                      log_right_over_left_norm=math.log(right.rms) - math.log(left.rms))
    return result


def _comparisons(directions, reference):
    report = dict(architecture={}, age_drift={}, opposite_host={}, component={}, witness_control={})

    def paired(left, right):
        return {host: _pair(directions[left(host)], directions[right(host)], reference=reference)
                for host in HOSTS}

    linear, silu = ARMS
    for age in AGES:
        for bank in BANKS:
            for path in COMPONENTS:
                report["architecture"][f"{age}:{bank}:{path}"] = paired(
                    lambda host: (linear, age, bank, host, path),
                    lambda host: (silu, age, bank, host, path))
    for arm in ARMS:
        for bank in BANKS:
            for path in COMPONENTS:
                report["age_drift"][f"{arm}:{bank}:{path}"] = paired(
                    lambda host: (arm, 64, bank, host, path),
                    lambda host: (arm, 256, bank, host, path))
        for age in AGES:
            for bank in BANKS:
                report["component"][f"{arm}:{age}:{bank}"] = paired(
                    lambda host: (arm, age, bank, host, "x"),
                    lambda host: (arm, age, bank, host, "u"))
                for path in COMPONENTS:
                    report["opposite_host"][f"{arm}:{age}:{bank}:{path}"] = {"oriented_pair": _pair(
                        directions[arm, age, bank, "removed", path], directions[arm, age, bank, "sham", path],
                        reference=reference, sign=-1)}
            for path in COMPONENTS:
                report["witness_control"][f"{arm}:{age}:{path}"] = paired(
                    lambda host: (arm, age, "C", host, path),
                    lambda host: (arm, age, "W", host, path))
    return report


def _aggregate_comparison(articles):
    hosts = tuple(articles[0])
    fields = tuple(articles[0][hosts[0]])

    def article_mean(article, field):
        values = tuple(article[host][field] for host in hosts)
        return None if None in values else fmean(values)

    return {
        "articles": len(articles),
        "all_registered_cosines_defined": sum(all(article[host]["cosine"] is not None for host in hosts)
                                               for article in articles),
        "all_registered_cosines_at_least_reference": sum(
            all(article[host]["cosine"] is not None and article[host]["cosine"] >= COSINE_REFERENCE for host in hosts)
            for article in articles),
        "article_host_mean": {field: _summary(article_mean(article, field) for article in articles)
                              for field in fields},
        "by_host": {host: {"left_zero": sum(article[host]["left_rms_over_stock"] == 0 for article in articles),
                           "right_zero": sum(article[host]["right_rms_over_stock"] == 0 for article in articles),
                           **{field: _summary(article[host][field] for article in articles) for field in fields}}
                    for host in hosts},
    }


@torch.inference_mode()
def summarize_seed(records, seed, *, hidden=4096):
    """Consume one fit's complete admitted captured_records output, then discard row geometry."""
    require(type(seed) is int and seed in SEEDS and type(hidden) is int and hidden > 0, "wrong fixed fit or width")
    require(type(records) is list and len(records) == 16, "expected all 16 engineering articles")
    used, article_reports = set(), []
    for ordinal, row in enumerate(records):
        require(_fields(row, ("id", "width", "banks")) and type(row["id"]) is str and _ID.fullmatch(row["id"])
                and row["id"] not in used, "invalid or repeated engineering article")
        width = row["width"]
        require(type(width) is int and (2048 < width <= 4096 if ordinal < 8 else 4096 < width <= 8128),
                "fixed 8+8 engineering width order changed")
        used.add(row["id"])
        directions, reference = _row_geometry(row, hidden)
        article_reports.append((reference, _comparisons(directions, reference)))

    by_width = {}
    for label, subset in zip(BANDS, (article_reports[:8], article_reports[8:]), strict=True):
        _, first = subset[0]
        by_width[label] = {
            "articles": len(subset),
            "common_stock_rms_l2": _summary(reference for reference, _ in subset),
            **{family: {comparison: _aggregate_comparison([article[family][comparison] for _, article in subset])
                        for comparison in comparisons} for family, comparisons in first.items()},
        }
    return {"study": "kam-nq-cross-checkpoint-represented-directions-v1", "seed": seed,
            "articles": len(records), "article_count_by_width": dict.fromkeys(BANDS, 8),
            "article_is_aggregate_unit": True, "diagnostic_cosine_reference": COSINE_REFERENCE,
            "normalization": "article_fit_max_stock_rms_l2", "opposite_host_sign_corrected": True,
            "witness_control_row_pairing": "within_bank_ordinal_different_physical_positions",
            "by_width": by_width}
