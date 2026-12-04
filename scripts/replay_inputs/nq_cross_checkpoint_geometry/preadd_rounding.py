"""Separate pre-add operand casting from rounding of the BF16 source write."""

import math
from statistics import fmean

import torch

from cross_checkpoint_directions import (
    AGES, ARMS, BANDS, BANKS, COMPONENTS, COSINE_REFERENCE, HOSTS, SEEDS, _ID, _fields, _summary, require,
)


STAGES = ("raw", "cast", "outgoing")
TRANSITIONS = (("raw", "cast"), ("cast", "outgoing"), ("raw", "outgoing"))
UP_DTYPES = (torch.bfloat16, torch.float32, torch.float16)


def _same_bf16_words(left, right):
    return torch.equal(left.contiguous().view(torch.int16), right.contiguous().view(torch.int16))


def _expect_tensor(value, dtypes, shape):
    require(isinstance(value, torch.Tensor) and value.layout == torch.strided
            and value.device.type == "cpu" and value.dtype in dtypes and value.shape == shape
            and not value.requires_grad and bool(torch.isfinite(value).all()), "invalid pre-add or outgoing source tensor")


def _comparison(source, target, n_source, n_target, root_rows):
    cosine = None
    if n_source > 0 and n_target > 0:
        cosine = float(torch.dot(source / n_source, target / n_target))
        require(math.isfinite(cosine) and abs(cosine) <= 1 + 1e-12, "invalid FP64 direction cosine")
        cosine = min(1.0, max(-1.0, cosine))
    distance = float(torch.linalg.vector_norm(target - source))
    return {"cosine": cosine, "target_over_source_norm": n_target / n_source if n_source > 0 else None,
            "absolute_error_rms_l2": distance / root_rows,
            "relative_vector_error": distance / n_source if n_source > 0 else None}


def _geometry(raw, cast, outgoing, *, root_rows):
    terms = dict(zip(STAGES, (raw, cast, outgoing), strict=True))
    norms = {kind: float(torch.linalg.vector_norm(delta)) for kind, delta in terms.items()}
    require(all(math.isfinite(norm) for norm in norms.values()), "nonfinite FP64 direction norm")
    out = {"rms_l2": {kind: norm / root_rows for kind, norm in norms.items()},
           "zero": {kind: norm == 0 for kind, norm in norms.items()}}
    out.update({f"{source}_to_{target}": _comparison(terms[source], terms[target], norms[source], norms[target], root_rows)
                for source, target in TRANSITIONS})
    return out


def _grid(preadd, banks, *, hidden, width):
    require(_fields(preadd, ARMS) and _fields(banks, ARMS), "fixed architectures changed")
    common_shape = None
    out, dtype_counts = {}, {}
    for arm in ARMS:
        require(_fields(preadd[arm], AGES) and _fields(banks[arm], AGES), "fixed age set changed")
        for age in AGES:
            raw_groups, outgoing_groups = preadd[arm][age], banks[arm][age]
            require(_fields(raw_groups, BANKS) and _fields(outgoing_groups, BANKS), "fixed source-bank set changed")
            for bank in BANKS:
                own, represented = raw_groups[bank], outgoing_groups[bank]
                require(_fields(own, HOSTS) and _fields(represented, HOSTS), "opposing host set changed")
                for host in HOSTS:
                    require(_fields(own[host], COMPONENTS) and _fields(represented[host], ("stock", *COMPONENTS)),
                            "pre-add and outgoing roles differ")
                    if common_shape is None:
                        word = own[host]["x"]
                        require(isinstance(word, torch.Tensor) and word.ndim == 2
                                and 0 < word.shape[0] < width and word.shape[1] == hidden, "invalid source row geometry")
                        common_shape = word.shape
                    _expect_tensor(own[host]["x"], (torch.bfloat16,), common_shape)
                    _expect_tensor(own[host]["u"], UP_DTYPES, common_shape)
                    for tensor in represented[host].values():
                        _expect_tensor(tensor, (torch.bfloat16,), common_shape)
                require(own[HOSTS[0]]["u"].dtype == own[HOSTS[1]]["u"].dtype, "native host up types disagree")
                dtype_counts[f"{arm}:{age}:{bank}"] = str(own[HOSTS[0]]["u"].dtype)
                rms_rows = math.sqrt(common_shape[0])
                cast = {host: {name: own[host][name].to(torch.bfloat16) for name in COMPONENTS} for host in HOSTS}
                for host, opposite in (HOSTS, HOSTS[::-1]):
                    x, u = cast[host]["x"], cast[host]["u"]
                    expected = {"stock": x + u, "x": cast[opposite]["x"] + u, "u": x + cast[opposite]["u"]}
                    require(all(_same_bf16_words(words, represented[host][name]) for name, words in expected.items()),
                            "pre-add CPU replay differs from exact native BF16 outgoing words")
                    stock = represented[host]["stock"].to(torch.float64).reshape(-1)
                    for name in COMPONENTS:
                        raw_delta = own[opposite][name].to(torch.float64).reshape(-1) - own[host][name].to(torch.float64).reshape(-1)
                        cast_delta = cast[opposite][name].to(torch.float64).reshape(-1) - cast[host][name].to(torch.float64).reshape(-1)
                        realized = represented[host][name].to(torch.float64).reshape(-1) - stock
                        out.setdefault(f"{arm}:{age}:{bank}:{name}", {})[host] = _geometry(
                            raw_delta, cast_delta, realized, root_rows=rms_rows)
    return out, dtype_counts


def _pair_fields(rows, group, field):
    def one(article):
        items = tuple(article[host][group][field] for host in HOSTS)
        return None if None in items else fmean(items)

    return {"article_host_mean": _summary(one(article) for article in rows),
            "by_host": {host: _summary(article[host][group][field] for article in rows) for host in HOSTS}}


def _aggregate(rows):
    out = {"articles": len(rows), "rms_l2": {kind: _pair_fields(rows, "rms_l2", kind) for kind in STAGES},
           "zero_directions": {kind: {"articles_with_either_host_zero": sum(
               any(row[host]["zero"][kind] for host in HOSTS) for row in rows),
               "by_host": {host: sum(row[host]["zero"][kind] for row in rows) for host in HOSTS}}
               for kind in STAGES}}
    for left, right in TRANSITIONS:
        name = f"{left}_to_{right}"
        out[name] = {field: _pair_fields(rows, name, field) for field in rows[0][HOSTS[0]][name]}
        out[name]["articles_both_cosines_at_least_reference"] = sum(
            all(row[host][name]["cosine"] is not None and row[host][name]["cosine"] >= COSINE_REFERENCE
                for host in HOSTS) for row in rows)
    return out


@torch.inference_mode()
def summarize_rounding(records, seed, *, hidden=4096):
    """Analyze one fit of authenticated captures. Return width and fit aggregates only."""
    require(type(records) is list and len(records) == 16 and type(seed) is int and seed in SEEDS
            and type(hidden) is int and hidden > 0, "full fixed engineering fit required")
    seen, values = set(), []
    for ordinal, row in enumerate(records):
        require(_fields(row, ("id", "width", "banks", "preadd")) and type(row["id"]) is str
                and _ID.fullmatch(row["id"]) and row["id"] not in seen, "engineering article identity drift")
        width = row["width"]
        require(type(width) is int and (2048 < width <= 4096 if ordinal < 8 else 4096 < width <= 8128),
                "fixed 8+8 engineering width order changed")
        seen.add(row["id"])
        values.append(_grid(row["preadd"], row["banks"], hidden=hidden, width=width))
    by_width = {}
    for band, subset in zip(BANDS, (values[:8], values[8:]), strict=True):
        first, dtype_fields = subset[0]
        by_width[band] = {"articles": len(subset), "directions": {
            key: _aggregate([article[key] for article, _ in subset]) for key in first},
            "up_dtype_article_counts": {key: {str(dtype): sum(dtypes[key] == str(dtype) for _, dtypes in subset)
                                             for dtype in UP_DTYPES} for key in dtype_fields}}
    return {"study": "kam-nq-native-preadd-bf16-rounding-v1", "seed": seed, "articles": len(records),
            "article_count_by_width": dict.fromkeys(BANDS, 8), "article_is_aggregate_unit": True,
            "stock_and_crossed_outgoing_words_replayed_exactly": True,
            "diagnostic_cosine_reference": COSINE_REFERENCE, "by_width": by_width}
