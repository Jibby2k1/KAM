"""Typed, paired outcome arithmetic and complete component bootstrap."""
from hashlib import sha256

import numpy as np

from intervention_e364 import DIM, GEOMETRY_FIELDS, MODES
from source_e364 import BATCH, require


DRAWS, BOOT_SEED, CROSS_SEED = 8192, 364271, 364273
FAMILIES = ("wide-affine", "wide-qk-silu", "bank-affine", "bank-qk-silu")
SEEDS = (322031, 322047, 322059, 322063, 322087)
ROSTER = tuple((seed, family) for seed in SEEDS for family in FAMILIES)
GROUPS, COMPONENTS = 384, 12

PROBABILITY_FIELDS = ("strict_all", "strict_equal_all", "strict_unequal_all",
                      "strict_row", "canonical_row", "canonical_all", "tied_row")
MODE_METRICS = (*PROBABILITY_FIELDS, "margin", "NLL")
RANK_FIELDS = ("rank_all_48", "strict_top_all_48", "strict_top_all_6_bits",
               "ties_at_target_all_48", "ties_at_target_all_6_bits", "target_probability_all_48")
CONTENT = ("signed_own_bit_response", "abs_sham_response", "signed_own_bit_response_in_eligible_subset",
           "directional_specificity_earlier_minus_abs_sham", "strict_counterfactual_row",
           "strict_honest_and_counterfactual_pair_row", "strict_honest_and_counterfactual_all")
PROBE = ("paired_separation_norm", "native_value_norm", "paired_calibrated_strict",
         "paired_calibrated_tie", "paired_balanced_permutation_strict")
PROCESSING = ("terminal_margin_late_minus_early_target_sham", "strict_late_minus_early_target_sham")
METRICS = set(f"{mode}/{m}" for mode in MODES for m in MODE_METRICS) | set(f"stock/{m}" for m in RANK_FIELDS)
METRICS |= {f"geometry/{m}" for m in GEOMETRY_FIELDS}
METRICS |= set(f"content/{m}" for m in CONTENT) | set(f"probe/{m}" for m in PROBE) | {
    f"processing/{m}" for m in PROCESSING}

CONTRASTS = {
    "early_target_minus_sham_strict_all": ("early_target/strict_all", "early_sham/strict_all"),
    "early_target_minus_stock_strict_all": ("early_target/strict_all", "stock/strict_all"),
    "early_target_minus_stock_equal_control": ("early_target/strict_equal_all", "stock/strict_equal_all"),
    "late_target_minus_sham_strict_all": ("late_target/strict_all", "late_sham/strict_all"),
    "late_target_minus_sham_margin": ("late_target/margin", "late_sham/margin"),
    "early_target_minus_sham_margin": ("early_target/margin", "early_sham/margin"),
    "late_minus_early_strict_difference_in_differences": ("processing/strict_late_minus_early_target_sham",),
    "late_minus_early_margin_difference_in_differences": ("processing/terminal_margin_late_minus_early_target_sham",),
    "causal_target_bit_direction": ("content/signed_own_bit_response",),
    "causal_target_bit_specificity_over_earlier_sham_magnitude": ("content/directional_specificity_earlier_minus_abs_sham",),
    "paired_linear_probe_over_balanced_permutation": ("probe/paired_calibrated_strict", "probe/paired_balanced_permutation_strict"),
}
EARLIER = {"content/" + x for x in ("abs_sham_response", "signed_own_bit_response_in_eligible_subset",
                                   "directional_specificity_earlier_minus_abs_sham")}


def typed(x, groups, suffix=()):
    require(type(x) is np.ndarray and x.shape == (2, groups, 4, *suffix)
            and (np.isfinite(x).all() if x.dtype != np.bool_ else True), "E364_row_scope_or_finiteness")
    return x


def cal_direction(difference, truth):
    require(truth.shape == difference.shape[:-1] and tuple(np.unique(truth)) == (0,1) and difference.shape[-1]==DIM,
            "E364_calibration_doublet_directions_invalid")
    sigma = 2*truth.astype(np.float64)-1
    mu = np.asarray((sigma[..., None]*difference).mean(axis=(0,1,2)), dtype="<f8")
    require(mu.shape == (DIM,) and np.isfinite(mu).all(), "E364_nonfinite_calibrated_value_axis")
    details = {"fit_rows": int(truth.size), "axis_sha256": sha256(mu.tobytes()).hexdigest(),
               "axis_norm": float(np.linalg.norm(mu)), "nonzero": bool(np.any(mu)),
               "calibration_prediction_conditioned": False}
    return mu, details


def stack_observed(directions, groups, key, inner=None, tail=()):
    found = np.stack([np.concatenate([
        block[key] if inner is None else block[key][inner] for block in direction
    ]).reshape(groups,4,*tail) for direction in directions])
    return typed(found, groups, tail)


def row_readout(directions, panel, scorer, axis):
    g = panel.groups
    truth, equal = typed(scorer.answer, g), typed(scorer.equal, g)
    require(np.all((truth == 0) | (truth == 1)) and equal.dtype == np.bool_
            and (equal.sum(2)==2).all(), "E364_typed_factorial_gold_changed")
    row = np.stack([np.concatenate(
        [a["logits"][mode] for a in direction]).reshape(g,4,2)
        for mode in MODES for direction in directions]).reshape(len(MODES), 2, g, 4, 2)
    require(np.isfinite(row).all() and len(directions)==2, "E364_model_grid_incomplete")
    margins, score = {}, {}
    outcome = {}
    signed = 2*truth.astype(np.float64)-1
    one = np.ones((g,), dtype=np.float64)

    def context(name, values, den=one):
        values = np.asarray(values, dtype=np.float64)
        require(name not in outcome and values.shape == den.shape == (g,) and np.isfinite(values).all(),
                "E364_component_input_value")
        outcome[name] = (values, den)

    def each_row(name, values):
        context(name, values.sum(axis=(0,2)), 8*one)

    for j, arm in enumerate(MODES):
        z = margins[arm] = row[j,...,1]-row[j,...,0]
        correct = score[arm] = signed*z > 0
        canonical = correct | ((z == 0) & (truth == 0))
        context(f"{arm}/strict_all", correct.all(axis=(0,2)))
        context(f"{arm}/strict_equal_all", (correct | ~equal).all(axis=(0,2)))
        context(f"{arm}/strict_unequal_all", (correct | equal).all(axis=(0,2)))
        context(f"{arm}/canonical_all", canonical.all(axis=(0,2)))
        for name, values in (("strict_row",correct),("canonical_row",canonical),("tied_row",z==0),
                             ("margin",signed*z),("NLL",np.logaddexp(0.,-signed*z))):
            each_row(f"{arm}/{name}", values)
    for name in RANK_FIELDS:
        each_row(f"stock/{name}", stack_observed(directions,g,"rank",name))
    for name in GEOMETRY_FIELDS:
        each_row(f"geometry/{name}", stack_observed(directions,g,"geometry",name))
    only = panel.sham_value < panel.target
    denom = only.sum(axis=(0,2)).astype(np.float64)
    h, o, q = (margins[arm] for arm in ("early_target","opposite_target_bit","quiet_nonrequested_bit"))
    directional = signed*(h-o)
    sham = np.abs(h-q)
    each_row("content/signed_own_bit_response", directional)
    for name, values in (("abs_sham_response",sham),("signed_own_bit_response_in_eligible_subset",directional),
                         ("directional_specificity_earlier_minus_abs_sham",directional-sham)):
        context(f"content/{name}", np.where(only,values,0.).sum(axis=(0,2)), denom)
    counterfactual = signed * o < 0
    both = counterfactual & score["early_target"]
    each_row("content/strict_counterfactual_row", counterfactual)
    each_row("content/strict_honest_and_counterfactual_pair_row", both)
    context("content/strict_honest_and_counterfactual_all", both.all(axis=(0,2)))

    diff = stack_observed(directions,g,"paired_v_displacement",tail=(DIM,))
    keep = truth == 1  # One canonical pair presentation each, preserves both physical worlds.
    require((keep.sum((0,2)) == 4).all() and axis.shape == (DIM,), "E364_value_probe_pair_denominator")
    paired = (diff*axis).sum(axis=-1)
    perm = np.where(panel.balanced_swaps[None,:,None], -paired, paired)
    for name, values in (("paired_separation_norm",np.linalg.norm(diff,axis=-1)),
                         ("paired_calibrated_strict",paired>0),("paired_calibrated_tie",paired==0),
                         ("paired_balanced_permutation_strict",perm>0)):
        context(f"probe/{name}", np.where(keep, values, 0.).sum(axis=(0,2)),4*one)
    each_row("probe/native_value_norm", stack_observed(directions,g,"v_norm"))

    early = ("early_target","early_sham")
    late = ("late_target","late_sham")
    diff_m = (margins[late[0]]-margins[late[1]])-(margins[early[0]]-margins[early[1]])
    each_row("processing/terminal_margin_late_minus_early_target_sham", signed*diff_m)
    a,b,c,d = (score[m].all(axis=(0,2)).astype(np.float64) for m in (*late,*early))
    context("processing/strict_late_minus_early_target_sham", (a-b)-(c-d))
    require(outcome.keys()==METRICS, "E364_registered_outcome_schema_mismatch")
    return {
        metric: {"sum": np.bincount(panel.components, weights=num, minlength=COMPONENTS).tolist(),
                 "count": np.bincount(panel.components, weights=den, minlength=COMPONENTS).astype(int).tolist()}
        for metric,(num,den) in outcome.items()}


def valid_metric(row):
    return (type(row) is dict and set(row)=={"sum","count"} and len(row["sum"])==len(row["count"])==COMPONENTS
            and all(type(x) in (int, float) and np.isfinite(x) for x in row["sum"])
            and all(type(x) is int and x>0 for x in row["count"]))


def audit_cell(metrics, earlier_counts):
    require(set(metrics)==METRICS and len(earlier_counts) == COMPONENTS
            and all(type(c) is int and 0 < c <= 256 for c in earlier_counts), "E364_cell_metric_scope")
    for key, row in metrics.items():
        require(valid_metric(row), "E364_invalid_component_summary")
        mode, name = key.split("/")
        expected = earlier_counts if key in EARLIER else (
            [128]*COMPONENTS if mode=="probe" and name!="native_value_norm" else
            [32]*COMPONENTS if name in ("strict_all","strict_equal_all","strict_unequal_all","canonical_all",
                                         "strict_honest_and_counterfactual_all","strict_late_minus_early_target_sham")
            else [256]*COMPONENTS)
        require(row["count"]==expected, "E364_invalid_component_effective_denominator")
        prob = (name in PROBABILITY_FIELDS or name in ("strict_top_all_48","strict_top_all_6_bits",
                "ties_at_target_all_48","ties_at_target_all_6_bits","target_probability_all_48",
                "paired_calibrated_strict","paired_calibrated_tie","paired_balanced_permutation_strict",
                "strict_counterfactual_row","strict_honest_and_counterfactual_pair_row",
                "strict_honest_and_counterfactual_all"))
        require(not prob or all(0. <= x <= c for x,c in zip(row["sum"],row["count"],strict=True)),
                "E364_probability_summary_outside_range")


def loop_indices():
    groups = np.random.Generator(np.random.PCG64(BOOT_SEED)).integers(0,COMPONENTS,(DRAWS,COMPONENTS))
    resampled_seeds = np.random.Generator(np.random.PCG64(CROSS_SEED)).integers(0,len(SEEDS),(DRAWS,len(SEEDS)))
    return groups, resampled_seeds


def stats(numerators, counts, group_draw, seed_draw):
    """Independent group pairing with weighted eligible denominators."""
    require(numerators.shape == (len(SEEDS), len(FAMILIES), COMPONENTS)
            and counts.shape == (COMPONENTS,) and (counts>0).all(), "E364_exact_bootstrap_shape")
    seed_group = numerators.mean(axis=1)
    seed_mean = seed_group.sum(-1)/counts.sum()
    draw = seed_group[:,group_draw].sum(axis=2)/counts[group_draw].sum(axis=1)
    crossed = draw[seed_draw.T,np.arange(len(group_draw))[None,:]].mean(axis=0)
    return {
        "point": float(seed_mean.mean()),
        "fixed_seed_paired_component_interval_95": np.quantile(draw.mean(axis=0),(.025,.975)).tolist(),
        "component_and_seed_resampled_sensitivity_interval_95": np.quantile(crossed,(.025,.975)).tolist(),
        "per_seed": {str(seed):float(v) for seed,v in zip(SEEDS,seed_mean,strict=True)},
        "per_family_conditional_seed_mean": dict(zip(FAMILIES,(numerators.mean(axis=0).sum(-1)/counts.sum()).tolist(),strict=True)),
        "leave_one_seed_out": {str(seed):float(np.delete(seed_mean,j).mean()) for j,seed in enumerate(SEEDS)},
        "strict_positive_seed_count": int((seed_mean>0).sum()), "eligible_count_per_checkpoint": int(counts.sum()),
    }


def reduce(cells, earlier_counts):
    require(set(cells)==set(ROSTER),"E364_missing_or_duplicate_matched_cell")
    for cell in cells.values():
        audit_cell(cell,earlier_counts)
    groups, resampled_seeds = loop_indices()
    arrays = {name: (np.array([[cells[s,f][name]["sum"] for f in FAMILIES] for s in SEEDS],dtype=np.float64),
                     np.asarray(cells[ROSTER[0]][name]["count"],dtype=np.int64))
              for name in METRICS}
    absolute = {name:stats(*arrays[name],groups,resampled_seeds) for name in sorted(arrays)}
    contrasts = {}
    for label, names in CONTRASTS.items():
        num,den = arrays[names[0]]
        if len(names) == 2:
            right,right_den = arrays[names[1]]
            require(np.array_equal(den,right_den),"E364_comparison_not_same_eligibility")
            num = num-right
        contrasts[label] = stats(num,den,groups,resampled_seeds)

    def gate(label,threshold=0.,inclusive=True):
        r = contrasts[label]
        floor = r["point"] >= threshold if inclusive else r["point"] > threshold
        return bool(floor and r["fixed_seed_paired_component_interval_95"][0]>0
                    and r["strict_positive_seed_count"]>=4)

    equal = contrasts["early_target_minus_stock_equal_control"]["fixed_seed_paired_component_interval_95"][0]>-.05
    rescue = (gate("early_target_minus_sham_strict_all",.05)
              and gate("early_target_minus_stock_strict_all",.05) and equal)
    late = (gate("late_target_minus_sham_strict_all",.05)
            and gate("late_minus_early_strict_difference_in_differences",.05))
    specific = gate("causal_target_bit_specificity_over_earlier_sham_magnitude",inclusive=False)
    return {"absolute_metrics":absolute,"paired_contrasts":contrasts,"decisions":{
        "early_oracle_address_rescue": bool(rescue),
        "equal_bit_noninferiority_vs_stock": bool(equal),
        "directional_target_content_specificity_earlier_sham": specific,
        "practical_late_residual_bypass": bool(late),
    }}
