"""Outcome-blind source variants and exact differential-dot telemetry."""

from collections import Counter
from hashlib import sha256
from typing import NamedTuple

import numpy as np

from fixture_e332 import (ALIAS, FIRST, MASK, ROLE_BY_HEAD, SCALE, TAU, answer, mask,
                          record_addresses, variant_rows)


MODES = ("original", "true_swap", "sham_swap", "queried_mask", "sham_mask_original", "sham_mask_swapped")
PAIRINGS = {"true_swap": ("original", "true_swap"), "sham_swap": ("original", "sham_swap"),
            "queried_mask": ("queried_mask", "queried_mask"),
            "sham_mask": ("sham_mask_original", "sham_mask_swapped")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


class InputViews(NamedTuple):
    wires: dict
    swapped_y: np.ndarray
    bits: np.ndarray
    active: np.ndarray
    null_flip: np.ndarray
    paired_index: np.ndarray
    directed_index: np.ndarray
    directed_reverse: np.ndarray


def build_views(x, y, *, ordinary):
    groups, n_views, width = x.shape
    require(n_views == 8 and y.shape == (groups, 8) and (groups == 384 if ordinary else groups % 8 == 0),
            "registered_panel_shape_changed")
    material = {name: [] for name in MODES}
    slot_order, active, labels = [], [], []
    for row, label in zip(x.reshape(-1, width), y.reshape(-1), strict=True):
        # Geometry, roles and perturbations derive exclusively from the input.
        raw = tuple(map(int, row))
        swap, marked, quiet, active0 = variant_rows(raw)
        addressed, _, _ = record_addresses(raw)
        order = tuple((addressed[role], addressed[1-role]) for role in ROLE_BY_HEAD)
        quiet0 = list(raw)
        quiet0[quiet[0]], quiet0[quiet[1]] = raw[quiet[1]], raw[quiet[0]]
        render = (raw, swap, tuple(quiet0), mask(raw, marked), mask(raw, quiet), mask(swap, quiet))
        for name, view in zip(MODES, render, strict=True):
            material[name].append(view)
        require(render[3] == mask(swap, marked) and
                sum(a != b for a, b in zip(raw, render[3], strict=True)) ==
                sum(a != b for a, b in zip(raw, render[4], strict=True)) == 2,
                "unequal_mask_geometry")
        require(raw[-4] in (47, FIRST) and active0 == (True, raw[-4] != FIRST, False, False),
                "activity_depends_on_non_task_marker")
        slot_order.append(order)
        active.append(active0)
        before, after = answer(raw), answer(swap)
        require(before == int(label) and
                (before != after) == (raw[-4] == FIRST and raw[addressed[0]] != raw[addressed[1]]),
                "wrong_native_or_swapped_truth")
        labels.append(after)

    names = x[:, 0, -3:-1].astype(np.int64) - ALIAS
    require(np.all(x[:, :, -3:-1].astype(np.int64) == (names + ALIAS)[:, None, :]),
            "context_direction_changed_by_view")
    dirs = [tuple(map(int, p)) for p in names]
    directed = sorted(set(dirs))
    edges = sorted({tuple(sorted(d)) for d in dirs})
    require(all(a != b and (b, a) in directed for a, b in dirs) if ordinary else all(a != b for a, b in dirs),
            "missing_reverse_directed_pair")
    index = {edge: i for i, edge in enumerate(edges)}
    directed_lookup = {d: i for i, d in enumerate(directed)}
    null = np.zeros(groups, dtype=bool)
    if ordinary:
        require(len(edges) == 12 and len(directed) == 24 and Counter(dirs) == {item: 16 for item in directed},
                "unordered_or_directed_pair_quota_changed")
    for first, second in directed:
        slots = [i for i, match in enumerate(dirs) if match == (first, second)]
        require(not ordinary or len(slots) == 16, "shuffle_control_quota_changed")
        ranked = sorted(slots, key=lambda i: (
            sha256(f"kam-e332-null-v1/{width}/{first}/{second}/{i}".encode("ascii")).digest(), i))
        null[ranked[:len(slots)//2]] = True
    require(not ordinary or int(null.sum()) == groups//2, "wrong_balanced_shuffle_count")
    expected = np.tile(np.asarray([[True, True, False, False]]*4 +
                                  [[True, False, False, False]]*4, dtype=bool), (groups, 1))
    require(np.array_equal(np.asarray(active), expected), "eight_view_activity_changed")
    return InputViews({n: np.asarray(rows, dtype=np.uint8) for n, rows in material.items()}, np.asarray(labels),
                      np.asarray(slot_order, dtype=np.int64), np.asarray(active), null,
                      np.asarray([index[tuple(sorted(d))] for d in dirs]),
                      np.asarray([directed_lookup[d] for d in dirs]), names[:, 0] > names[:, 1])


def close(left, right, label, multiplier=1e-10):
    tol = multiplier * np.maximum(1., np.abs(left) + np.abs(right))
    require(np.isfinite(left).all() and np.isfinite(right).all() and np.all(np.abs(left-right) <= tol), label)


def terms(q, d):
    diff_q, diff_d = q[0]-q[1], d[0]-d[1]
    mid_q, mid_d = (q[0]+q[1])/2, (d[0]+d[1])/2
    vec = lambda v: np.sqrt(np.square(v).sum(-1))
    dot = lambda a, b: SCALE*(a*b).sum(-1)
    cq, ck = dot(diff_q, mid_d), dot(mid_q, diff_d)
    nq, nd, mq, md = vec(diff_q), vec(diff_d), vec(mid_q), vec(mid_d)
    q0, q1, d0, d1 = map(vec, (q[0], q[1], d[0], d[1]))
    budget0 = SCALE*(nq*d0+q1*nd)
    budget1 = SCALE*(nq*d1+q0*nd)
    budget2 = SCALE*(nq*md+mq*nd)
    return cq, ck, (budget0, budget1, budget2), (nq, nd, mq, md, q0, q1, d0, d1)


def four(q, d):
    return SCALE * np.einsum("ilbhd,jlbhd->lbhij", q, d, optimize=False)


def scalar_four(q, d):
    results = np.zeros(q.shape[1:-1]+(2, 2), dtype=np.float64)
    for i in range(2):
        for j in range(2):
            value = np.zeros(q.shape[1:-1], dtype=np.float64)
            for h in range(q.shape[-1]):
                value += q[i, ..., h]*d[j, ..., h]
            results[..., i, j] = SCALE*value
    return results


def readout(original, variant, *, check_fp32=True):
    # Individually compacted post-SDPA tensors, with a common physical slot order.
    q, a, b = (np.asarray([x, y], dtype=np.float64) for x,y in zip(
        original[:3], variant[:3], strict=True))
    d = a-b
    m = four(q, d)
    close(m, scalar_four(q, d), "independent_binary64_dot_mismatch")
    all_a, all_b = four(q,a), four(q,b)
    close(m, all_a-all_b, "separate_key_dot_subtraction_mismatch")
    if check_fp32:
        # Match the original fused-free rank reference on heads 0 and 1.
        for i, capture in enumerate((original, variant)):
            left, right = capture[3], capture[4]
            for actual, wanted in ((all_a[..., :2, i, i], left),
                                   (all_b[..., :2, i, i], right),
                                   (m[..., :2, i, i], left-right)):
                tol = 4e-6*np.maximum(1., np.maximum(np.abs(actual), np.abs(wanted)))
                require(np.isfinite(wanted).all() and np.all(np.abs(actual-wanted) <= tol),
                        "archived_FP32_projection_arithmetic_mismatch")
    cq, ck, budgets, norms = terms(q, d)
    a00, a01, a10, a11 = (m[..., i,j] for i,j in ((0,0),(0,1),(1,0),(1,1)))
    delta = a00-a11
    close(delta, cq+ck, "signed_midpoint_decomposition_failed")
    q0,q1,k0,k1 = a00-a10, a01-a11, a00-a01, a10-a11
    close(delta,q0+k1,"endpoint_query_then_key_failed")
    close(delta,k0+q1,"endpoint_key_then_query_failed")
    close(cq,(q0+q1)/2,"endpoint_query_midpoint_failed")
    close(ck,(k0+k1)/2,"endpoint_key_midpoint_failed")
    floor = np.minimum.reduce(budgets)
    require(np.all(np.abs(delta) <= floor + 1e-10*np.maximum(1., floor)),
            "analytic_norm_budget_failed")
    strict = (a00 > TAU) & (a11 < -TAU)
    reversed_m = four(q[::-1], -d[::-1])
    rcq,rck, rb,_ = terms(q[::-1], -d[::-1])
    close(reversed_m, -m[..., ::-1, ::-1], "joint_orientation_matrix_identity_failed")
    close(rcq, cq, "joint_orientation_query_term_failed")
    close(rck, ck, "joint_orientation_key_term_failed")
    for x,y in zip(rb, (budgets[1],budgets[0],budgets[2]), strict=True):
        close(x,y,"joint_orientation_budget_identity_failed")
    require(np.array_equal(strict, (reversed_m[...,0,0] > TAU) & (reversed_m[...,1,1] < -TAU)),
            "joint_orientation_changed_reversal")
    norm_a = np.sqrt(np.square(a[0]-a[1]).sum(-1))
    norm_b = np.sqrt(np.square(b[0]-b[1]).sum(-1))
    query = strict & (a10 < -TAU) & (a01 > TAU)
    key = strict & (a10 > TAU) & (a01 < -TAU)
    return {
        "m00":a00,"m01":a01,"m10":a10,"m11":a11,"correct_original_margin":a00,
        "correct_swapped_margin":-a11,"query_first_anchor_change":q0,"query_second_anchor_change":q1,
        "key_first_anchor_change":k0,"key_second_anchor_change":k1,"query_midpoint":cq,"key_midpoint":ck,
        "delta_q_norm":norms[0],"delta_d_norm":norms[1],"q_midpoint_norm":norms[2],"d_midpoint_norm":norms[3],
        "q0_norm":norms[4],"q1_norm":norms[5],"d0_norm":norms[6],"d1_norm":norms[7],
        "budget_q_first":budgets[0],"budget_k_first":budgets[1],"budget_midpoint":budgets[2],"budget_min":floor,
        "key_a_motion":norm_a,"key_b_motion":norm_b,
        "strict":strict,"opposite_sign_strict":(a00 < -TAU)&(a11 > TAU),
        "unchanged_original_correct":a00 > TAU,"unchanged_variant_correct":a11 > TAU,
        "unchanged_both_correct":(a00 > TAU)&(a11 > TAU),
        "original_exact_tie":a00 == 0,"variant_exact_tie":a11 == 0,
        "original_near_zero":np.abs(a00) <= TAU,"variant_near_zero":np.abs(a11) <= TAU,
        "query_only_robust":query,"key_only_robust":key,"neither_robust":strict&~query&~key,
        "query_anchor_original":strict&(a10 < -TAU),"query_anchor_swapped":strict&(a01 > TAU),
        "key_anchor_original":strict&(a01 < -TAU),"key_anchor_swapped":strict&(a10 > TAU),
    }


def describe(values, selection):
    out = {}
    for name, value in values.items():
        chosen = value[selection]
        if value.dtype == np.bool_:
            out[name] = int(chosen.sum())
        elif len(chosen):
            q = np.quantile(chosen, [0.05, 0.25, 0.50, 0.75, 0.95]).tolist()
            out[name] = {"mean": float(chosen.mean()), "q05_q25_q50_q75_q95":q}
        else:
            out[name] = {"mean":None,"q05_q25_q50_q75_q95":None}
    return out


def strand_summary(vals, subset):
    strict = vals["strict"] & subset
    fields = {k:vals[k] for k in ("correct_original_margin","correct_swapped_margin","query_midpoint",
                                  "key_midpoint","delta_q_norm","delta_d_norm","key_a_motion","key_b_motion")}
    return {"terms":int(subset.sum()),"strict_pairs":int(strict.sum()),
            "margins_and_motion":describe(fields,subset),"conditional_on_strict":describe(fields,strict)}


def summarize_panel(terms_by_mode, views):
    groups = len(views.paired_index)
    result, paired = {}, {}
    for mode, parts in terms_by_mode.items():
        # No model output or operand survives a batch. Bounded scalar summaries
        # remain until fit-level quantiles have been computed.
        joined = {name: np.concatenate([p[name] for p in parts],axis=1).reshape(2,groups,8,4)
                  for name in parts[0]}
        if mode == "true_swap":
            joined["shuffled_target_strict"] = np.where(
                views.null_flip[None,:,None,None],joined["opposite_sign_strict"],joined["strict"])
        detailed = {}
        for layer in (0,1):
            for task, indices, heads in (("equality",range(4),(0,1,2,3)),("first_alias",range(4,8),(0,2,3))):
                indices = list(indices)
                for h in heads:
                    vals = {name:q[layer,:,indices,h].T for name,q in joined.items()}
                    strict = vals["strict"]
                    # The indexing order is groups by view.
                    require(strict.shape==(groups,4),"telemetry_task_group_geometry_changed")
                    selected = np.ones_like(strict)
                    dir0 = ~views.directed_reverse[:,None] & selected
                    pos0 = (views.bits[:,h,0] < views.bits[:,h,1]).reshape(groups,8)[:,indices]
                    information = {"head_role":"active" if h < 2 else "descriptive_first_role",
                                   "terms":groups*4,"unconditional":describe(vals,selected),
                                   "strict_pair_count":int(strict.sum()),"conditional_on_strict":describe(vals,strict),
                                   "strict_contexts":int(strict.any(1).sum()),
                                   "strict_components":len(np.unique(views.paired_index[strict.any(1)])),
                                   "orientation":{}, "physical_slot_order":{}}
                    for key, strata in (("orientation",{"canonical":dir0,"reverse":~dir0}),
                                        ("physical_slot_order",{"A_before_B":pos0,"A_after_B":~pos0})):
                        for name, subset in strata.items():
                            information[key][name] = strand_summary(vals,subset)
                    directed = []
                    for j in range(int(views.directed_index.max())+1):
                        mask_idx = views.directed_index==j
                        directed.append({"terms":int(4*mask_idx.sum()),"strict_pairs":int(strict[mask_idx].sum())})
                    information["each_directed_orientation_index"] = directed
                    detailed[f"{layer}/{task}/head-{h}"] = information
        result[mode] = detailed
        strict = joined["strict"][1,:,:4,:2]
        condition_cols = strict.sum((1,2))
        q = joined["query_only_robust"][1,:,:4,:2].sum((1,2))
        k = joined["key_only_robust"][1,:,:4,:2].sum((1,2))
        signed = ((joined["query_midpoint"][1,:,:4,:2] - joined["key_midpoint"][1,:,:4,:2])*strict).sum((1,2))
        primary = {"strict_terms":condition_cols,"complete_contexts":strict.all((1,2)),
                   "first_alias_strict_terms":joined["strict"][1,:,4:,0].sum(1),
                   "query_robust":q,"key_robust":k,"signed_query_minus_key_sum":signed,
                   "contexts_with_any_reversal":strict.any((1,2))}
        if mode=="true_swap":
            primary["shuffled_strict_terms"] = joined["shuffled_target_strict"][1,:,:4,:2].sum((1,2))
        num = int(views.paired_index.max())+1
        paired[mode] = [{"contexts":int((views.paired_index==i).sum()),
                         **{key:np.asarray(values)[views.paired_index==i].sum().item()
                            for key,values in primary.items()}} for i in range(num)]
    return {"aggregate_telemetry":result,"paired_component_reductions":paired}
