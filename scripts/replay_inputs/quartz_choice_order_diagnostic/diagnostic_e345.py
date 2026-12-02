"""Owner-local E345 answer-order arithmetic on the already sealed E334 development role."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import importlib
import json
from math import fsum, isclose, isfinite, sqrt
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = "kam-e345-quartz-layout-center-v1"
ANCESTOR = {
    "PROSPECTIVE_E334.md": "0157bc4bfb9c1082ff923a19e378fffd827be627ae1d639e6ec1e001647f65c4",
    "grade_e334.py": "72c62692f2d5215e09668459ddbb3026f7b35e47aa786cac7ed9572658de1197",
    "grade_metrics_e334.py": "28013d011ce8407d44199d24556f8120e60777507fef511373a206fa8504e51a",
    "verify_source_order_e334.py": "87ea70055cd926a5676c5a61ed4c2e9683dcc7331e777ac0229a7162f2bf87c8",
    "common_e334.py": "1a05b402f7494185a8f64a1ac0150d09207a823f6e16cbeb6bd75f90ef946b68",
}
BASE_AGGREGATE = "33411c79a7a08ca72720734050f11b99ddf80ecea65af6cea0952bb9ffc7ce8e"
SEEDS, PAIRS = (731201, 731211, 731221), ((1, 2), (3, 4), (5, 6))
FLAGS = ("native", "mirror", "pooled", "both", "center_loss", "strict_center_loss",
         "boundary_center_loss", "native_rescue", "native_spoil", "mirror_rescue", "mirror_spoil",
         "native_pooled_flip", "mirror_pooled_flip", "native_tie", "mirror_tie", "pooled_tie",
         "native_displayed_first", "mirror_displayed_first", "layout_disagreement")
CONTINUOUS = ("center_mean", "abs_center_mean", "signed_halfgap_mean", "abs_halfgap_mean",
              "center_sd", "signed_halfgap_sd")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def raw_sha(content):
    return sha256(content).hexdigest()


def canonical_json(value):
    # JSON object keys are strings. Round-trip once before sorting so integer
    # width keys from sealed_readers canonicalize like the archived JSON keys.
    def unique(pairs):
        result = {}
        for key, val in pairs:
            need(key not in result, "duplicate_normalized_JSON_key")
            result[key] = val
        return result

    normalized = json.loads(json.dumps(value, allow_nan=False), object_pairs_hook=unique)
    return json.dumps(normalized, allow_nan=False, sort_keys=True, separators=(",", ":"))


def identical_json(left, right):
    return canonical_json(left) == canonical_json(right)


@dataclass(frozen=True)
class Evidence:
    center: float
    halfgap: float
    flags: dict


def classify(d0, d1, gold):
    """Use the exact dyadic values of the E334-style widened displayed gaps."""
    need(type(gold) is int and gold in (0, 1)
         and all(isfinite(v) for v in (d0, d1)), "invalid_displayed_gap_or_class")
    a, b = Fraction(d0), Fraction(d1)
    sign = 1 - 2 * gold
    c, h = (a+b)/2, sign*(a-b)/2
    direct_prediction = (int(a < 0), int(b >= 0), int(a < b))
    n, m, p = tuple(choice == gold for choice in direct_prediction)
    both = n and m
    boundary_advances = h == abs(c) and h > 0 and c < 0
    need(n == (h+sign*c > 0 or (h+sign*c == 0 and gold == 0)) and
         m == (h-sign*c > 0 or (h-sign*c == 0 and gold == 1)) and
         p == (h > 0 or (h == 0 and gold == 0)) and
         both == (h > abs(c) or boundary_advances) and (p or not both), "exact_center_tie_identity")
    fp = {
        "native": n, "mirror": m, "pooled": p, "both": both, "center_loss": p and not both,
        "strict_center_loss": p and not both and h < abs(c),
        "boundary_center_loss": p and not both and h == abs(c),
        "native_rescue": n and not p, "native_spoil": p and not n,
        "mirror_rescue": m and not p, "mirror_spoil": p and not m,
        "native_pooled_flip": n != p, "mirror_pooled_flip": m != p,
        "native_tie": a == 0, "mirror_tie": b == 0, "pooled_tie": h == 0,
        "native_displayed_first": a >= 0, "mirror_displayed_first": b >= 0,
        "layout_disagreement": direct_prediction[0] != direct_prediction[1],
    }
    need(int(both) == int(p) - int(fp["center_loss"]) and
         fp["center_loss"] == bool(int(fp["strict_center_loss"]) + int(fp["boundary_center_loss"])) and
         int(n) == int(p) + int(fp["native_rescue"]) - int(fp["native_spoil"]) and
         int(m) == int(p) + int(fp["mirror_rescue"]) - int(fp["mirror_spoil"]), "row_decomp_identity")
    return Evidence(float(c), float(h), fp)


def rows_from_logits(arrays, labels):
    gold = tuple(int(v) for v in labels)
    need(len(arrays) == 7 and len(gold) > 0 and all(type(v) is int and v in (0, 1) for v in labels),
         "invalid_official_class_or_model_scope")
    fit = []
    for model in arrays:
        need(len(model) == len(gold), "parent_row_scope_changed")
        rows = []
        for item, label in zip(model, gold):
            need(len(item) == 4 and all(len(layouts) == 2 for layouts in item),
                 "missing_E334_condition_scope")
            full = item[0]
            left, right = full
            need(len(left) == len(right) == 2, "missing_displayed_logits")
            vals = [float(v) for v in (*left, *right)]
            need(all(isfinite(v) for v in vals), "nonfinite_parent_candidate")
            rows.append(classify(vals[0]-vals[1], vals[2]-vals[3], label))
        fit.append(rows)
    return fit


def summarize(rows):
    if not rows:
        return {"rows": 0, "counts": {name: 0 for name in FLAGS}, "dispersion": None}
    c, h = [row.center for row in rows], [row.halfgap for row in rows]
    size = len(rows)
    c_mean, h_mean = fsum(c)/size, fsum(h)/size
    return {"rows": size, "counts": {name: sum(row.flags[name] for row in rows) for name in FLAGS},
            "dispersion": {
                "center_mean": c_mean, "abs_center_mean": fsum(abs(v) for v in c)/size,
                "signed_halfgap_mean": h_mean, "abs_halfgap_mean": fsum(abs(v) for v in h)/size,
                "center_sd": sqrt(fsum((v-c_mean)**2 for v in c)/size),
                "signed_halfgap_sd": sqrt(fsum((v-h_mean)**2 for v in h)/size),
            }}


def class_subsets(labels):
    return {"all": list(range(len(labels))), "A": [i for i, g in enumerate(labels) if g == 0],
            "B": [i for i, g in enumerate(labels) if g == 1]}


def grouped_slots(groups):
    partitions = defaultdict(list)
    for i, group in enumerate(groups):
        partitions[group].append(i)
    return sorted(partitions.values(), key=lambda entries: entries[0])


def compare_parent(parent, summaries, operations, gold, groups):
    need(parent["rows"] == len(gold) == 384 and identical_json(parent["operations"], operations)
         and len(parent["per_reader"]) == len(summaries) == 7
         and parent["official_class_counts"] == {"A": gold.count(0), "B": gold.count(1)},
         "E334_frozen_roster_class_or_operations_changed")
    sizes = [len(group) for group in grouped_slots(groups)]
    need(len(sizes) == parent["native_full_parent_uncertainty"]["groups"] == 41
         and max(sizes) == parent["native_full_parent_uncertainty"]["maximum_group_rows"] == 10,
         "E334_parent_groups_changed")
    for expected, current in zip(parent["per_reader"], summaries):
        full, total = expected["full"], current["all"]["counts"]
        mapping = {"native": "native", "mirror": "mirror", "pooled": "mirror_pooled"}
        for tag, original in mapping.items():
            need(full[original]["correct"] == total[tag] and full[original]["exact_ties"] == total[tag+"_tie"],
                 "E334_original_accuracy_or_tie_did_not_replay")
            if tag != "pooled":
                need(full[original]["displayed_first_picks"] == total[tag+"_displayed_first"],
                     "E334_displayed_first_did_not_replay")
            for label in ("A", "B"):
                expected_class = full[original]["official_class"][label]
                need(expected_class["correct"] == current[label]["counts"][tag]
                     and expected_class["rows"] == current[label]["rows"], "E334_class_identity_failed")
        need(full["both_layouts_correct"] == total["both"] and
             full["aligned_layout_disagreement"] == total["layout_disagreement"], "E334_layout_agreement_did_not_replay")


def paired_transitions(rows, subset):
    out = {}
    for seed, (kam, dot) in zip(SEEDS, PAIRS):
        values = {}
        for lane in ("native", "mirror", "pooled", "both"):
            decisions = [(rows[kam][i].flags[lane], rows[dot][i].flags[lane]) for i in subset]
            values[lane] = {
                "KAM_only_correct": sum(k and not d for k, d in decisions),
                "dot_only_correct": sum(d and not k for k, d in decisions),
                "both_correct": sum(k and d for k, d in decisions),
                "both_wrong": sum(not k and not d for k, d in decisions),
            }
        out[str(seed)] = values
    return out


def grouped_report(rows, labels, groups, summaries, *, draws=8192, selections=None):
    import numpy as np
    n = len(labels)
    need(len(groups) == n and type(draws) is int and draws > 0 and
         all(type(group) is int and 0 <= group < n for group in groups), "invalid_group_scope")
    components = grouped_slots(groups)
    total_groups = len(components)
    if selections is None:
        picked = np.random.Generator(np.random.PCG64(324137)).integers(total_groups, size=(draws, total_groups))
        seed_draws = np.random.Generator(np.random.PCG64(324139)).integers(3, size=(draws, 3))
    else:
        picked, seed_draws = (np.asarray(a, dtype=np.int64) for a in selections)
    need(picked.shape == (draws, total_groups) and seed_draws.shape == (draws, 3)
         and np.all((0 <= picked) & (picked < total_groups)) and np.all((0 <= seed_draws) & (seed_draws < 3)),
         "bootstrap_roster_or_draw_shape")
    masks = class_subsets(labels)
    samples = {}
    latent = [[(r.center, r.halfgap) for r in model] for model in rows]
    arrays = {name: np.asarray([[r.flags[name] for r in model] for model in rows], dtype=np.int64) for name in FLAGS}
    features = np.asarray(latent, dtype=np.float64)
    for label, eligible in masks.items():
        # Filter within each resampled complete parent group. Zero-size group draws
        # are omitted only when the entire selected class denominator is zero.
        included = set(eligible)
        roster = [[i for i in idx if i in included] for idx in components]
        counts = np.array(list(map(len, roster)), dtype=np.int64)
        totals = counts[picked].sum(axis=1)
        good = totals > 0
        item = {"rows": len(eligible), "draws_with_nonempty_class": int(good.sum()),
                "omitted_empty_class_draws": int((~good).sum()), "contrasts": {}}
        samples[label] = item
        if not eligible:
            continue
        need(good.any(), "no_nonempty_draw_for_present_class")
        indices = picked[good]
        denom = totals[good]
        # Multiplicities reduce repeated row scans and preserve exact complete-group resampling.
        group_weights = np.stack([np.bincount(draw, minlength=total_groups) for draw in indices])

        def collect_group(data):
            return np.stack([data[:, orders].sum(axis=1) for orders in roster], axis=0)

        def write_metric(metric, points, draws_by_model, factor):
            p = np.asarray(points)
            by_seed = np.array([p[k]-p[d] for k, d in PAIRS])
            paired = np.stack([draws_by_model[:, k]-draws_by_model[:, d] for k, d in PAIRS], axis=1)
            def interval(v):
                return np.quantile(factor * v, [.025, .975], method="linear").tolist()
            item["contrasts"][metric] = {
                "unit": "pp" if factor == 100 else "logits",
                "KAM_minus_dot_mean": float(factor * by_seed.mean()),
                "KAM_minus_dot_each_seed": {str(seed): float(factor * point) for seed, point in zip(SEEDS, by_seed)},
                "fixed_seed_group_interval_95": interval(paired.mean(axis=1)),
                "crossed_group_seed_interval_95_descriptive": interval(
                    np.take_along_axis(paired, seed_draws[good], axis=1).mean(axis=1)),
            }
            return paired

        differences = {}
        for name in FLAGS:
            all_rates = (group_weights @ collect_group(arrays[name])) / denom[:, None]
            points = [x[label]["counts"][name]/len(eligible) for x in summaries]
            differences[name] = write_metric(name, points, all_rates, 100)
        for name, parent, raised, reduced in (
            ("both", "pooled", None, "center_loss"),
            ("native", "pooled", "native_rescue", "native_spoil"),
            ("mirror", "pooled", "mirror_rescue", "mirror_spoil"),
        ):
            residuals = differences[name] - differences[parent] + differences[reduced]
            if raised is not None:
                residuals -= differences[raised]
            need(np.max(np.abs(residuals)) <= 2e-15, "bootstrap_decomposition_did_not_replay")

        for j, (sign_name, abs_name, sd_name) in enumerate((
            ("center_mean", "abs_center_mean", "center_sd"),
            ("signed_halfgap_mean", "abs_halfgap_mean", "signed_halfgap_sd"),
        )):
            direct = features[:, :, j]
            means = (group_weights @ collect_group(direct)) / denom[:, None]
            absolute = (group_weights @ collect_group(np.abs(direct))) / denom[:, None]
            # Recenter at each model's fixed-sample class mean for stable exact-class variance.
            fixed = np.asarray([x[label]["dispersion"][sign_name] for x in summaries])
            shifted = direct - fixed[:, None]
            sub_mean = (group_weights @ collect_group(shifted)) / denom[:, None]
            squared = (group_weights @ collect_group(shifted**2)) / denom[:, None]
            dispersion = np.sqrt(np.maximum(0., squared-sub_mean**2))
            for name, vals in ((sign_name, means), (abs_name, absolute), (sd_name, dispersion)):
                write_metric(name, [x[label]["dispersion"][name] for x in summaries], vals, 1)
        item["KAM_dot_paired_class_transitions_by_seed"] = paired_transitions(rows, eligible)
    return {"groups": total_groups, "maximum_group_rows": max(map(len, components)), "draws": draws,
            "group_seed": 324137, "crossed_seed": 324139, "by_official_class": samples}


def projection_report(arrays, labels, groups):
    latent = rows_from_logits(arrays, labels)
    summaries = [{key: summarize([model[row] for row in included])
                  for key, included in class_subsets(labels).items()} for model in latent]
    return summaries, grouped_report(latent, labels, groups, summaries)


def run(args):
    safe_bytes = args.e334_aggregate.read_bytes()
    need(raw_sha(safe_bytes) == BASE_AGGREGATE, "E334_public_result_pin_changed")
    parent = json.loads(safe_bytes)
    source = args.e334_sources.resolve()
    for name, digest in ANCESTOR.items():
        need(raw_sha((source / name).read_bytes()) == digest, "E334_protocol_or_scorer_pin_changed")
    sys.path.insert(0, str(source))
    loader = importlib.import_module("grade_e334")
    need(Path(loader.__file__).resolve().parent == source, "E334_scorer_import_changed")
    core = loader.contract
    core.authenticate_protocol()
    engine = core.verify_parent(args.e314)
    weights = core.decode((engine / "engine" / "checkpoints.json").read_bytes())["models"]
    receipt_pin = parent["reader_receipt_sha256"]
    arrays, custody = loader.sealed_readers(args.results, args.receipt, receipt_pin, weights)
    need(identical_json(custody, parent["operations"]), "E334_seven_reader_receipts_changed_before_gold")
    gold, _, groups = loader.open_owner_gold(args.views, args.order_review, args.validation_parquet)
    summaries, estimates = projection_report(arrays, gold, groups)
    compare_parent(parent, summaries, custody, gold, groups)
    old_bounds = parent["native_full_parent_uncertainty"]["primary_group_conditional_interval_pp"]
    new_bounds = estimates["by_official_class"]["all"]["contrasts"]["native"]["fixed_seed_group_interval_95"]
    need(all(isclose(old, new, rel_tol=1e-12, abs_tol=1e-12) for old, new in zip(old_bounds, new_bounds)),
         "E334_primary_group_interval_changed")
    return {
        "study": STUDY, "scope": "post_hoc_E334_ordinary_development_full_field_exploratory",
        "E334_aggregate_sha256": BASE_AGGREGATE, "E334_inherited_source_sha256": ANCESTOR,
        "rows": len(gold), "official_class_counts": parent["official_class_counts"],
        "all_original_full_reader_accuracy_class_ties_and_native_ci_exactly_replayed": True,
        "raw_rows_logits_or_identities_exported": False, "native_test_objects_opened": 0,
        "reader_receipt_sha256": receipt_pin,
        "per_reader": {key: model for key, model in zip(loader.CHECKPOINT_KEYS, summaries)},
        "paired": estimates,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("e334-aggregate", "e334-sources", "e314", "results", "receipt", "views", "order-review",
                 "validation-parquet", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--owner-ordinary-development-diagnostic-authorized", required=True, action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        raise SystemExit("E345 output path already exists")
    try:
        payload = run(args)
        raw = (json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()
        with args.output.open("xb") as f:
            f.write(raw)
        print(raw_sha(raw))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, AttributeError, IndexError):
        raise SystemExit("E345 diagnostic integrity or source scope stop") from None


if __name__ == "__main__":
    main()
