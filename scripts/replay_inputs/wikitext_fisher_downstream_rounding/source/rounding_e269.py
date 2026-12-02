"""Matched attention-return and LM-head rounding on the E262 FP32 math scaffold."""
from contextlib import contextmanager
from math import isfinite

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from fisher_core import forward as original_forward, need
from precision_core import (angular_coordinates, baseline_controls, drift, endpoints, finite_metrics, math_scores,
                            mean, native, score_panel)
from run_e249 import raw_equal

FACTORIAL = ("none", "attention_out", "final_logits", "both")
NATIVE = "native_bf16_flash"
ROUNDED = "rounded_endpoints_fp32_math"
CLEAN = "unrounded_endpoints_fp32_math"
CENTRAL = "predictive_fisher"
EVEN = "even_centered_fisher_over_theta2"
CURVE = "curvature_2kl_over_theta2"
REMAINDER = "symmetric_kl_higher_than_quadratic_remainder"


def round_bf16(value):
    need(value.dtype == torch.float32, "rounding hook requires the FP32 scaffold")
    return value.to(torch.bfloat16).float()


@contextmanager
def round_real_outputs(net, mode, record=False):
    need(mode in FACTORIAL, "unregistered rounding cell")
    wanted = {"attention_out": mode in ("attention_out", "both"),
              "final_logits": mode in ("final_logits", "both")}
    seen = {}
    handles = []
    attention = net.blocks[0].attn

    def capture(site, original):
        need(site not in seen and original.dtype == torch.float32, "rounding site executed twice or changed dtype")
        out = round_bf16(original) if wanted[site] else original
        seen[site] = (original, out) if record else True
        return out

    def attn_hook(_module, _args, out):
        need(isinstance(out, tuple) and len(out) == 2 and out[1] is None
             and out[0].ndim == 3, "wrong layer-zero attention return")
        return capture("attention_out", out[0]), out[1]

    def lm_hook(_module, _args, out):
        need(isinstance(out, torch.Tensor) and out.ndim == 3, "wrong final-logit return")
        return capture("final_logits", out)

    try:
        if wanted["attention_out"] or record:
            handles.append(attention.register_forward_hook(attn_hook))
        if wanted["final_logits"] or record:
            handles.append(net.lm_head.register_forward_hook(lm_hook))
        yield seen
        need(set(seen) == {name for name, enabled in wanted.items() if enabled or record},
             "registered rounding site was bypassed")
    finally:
        for handle in reversed(handles):
            handle.remove()


def intervention(net, x, pos, base, keys, mode, record=False):
    with round_real_outputs(net, mode, record) as seen:
        values = math_scores(net, x, pos, base, keys)
    return values, seen


def site_controls(net, x, pos, base, keys):
    attention, head = net.blocks[0].attn, net.lm_head
    hooks_before = (tuple(attention._forward_hooks), tuple(head._forward_hooks))
    summary = {}
    with torch.no_grad():
        direct = math_scores(net, x, pos, base, keys)
        q, _, v = base
        with sdpa_kernel(SDPBackend.MATH), torch.autocast(x.device.type, enabled=False):
            expected_h = F.scaled_dot_product_attention(q, keys, v, dropout_p=0., is_causal=True)
            expected_attention = attention.original.out_proj(expected_h.transpose(1, 2).reshape(*x.shape, -1))
        values = {}
        found = {}
        for mode in FACTORIAL:
            z, sites = intervention(net, x, pos, base, keys, mode, record=True)
            need(raw_equal(sites["attention_out"][0], expected_attention)
                 and raw_equal(z, sites["final_logits"][1][:, pos, :]),
                 "the hook did not capture the actual post-projection attention or final model logits")
            changes = {}
            for name, (before, after) in sites.items():
                active = mode in (name, "both")
                target = before.to(torch.bfloat16).to(torch.float32) if active else before
                need(raw_equal(after, target), "returned rounding value is not exact on its actual tensor")
                changes[name] = int(torch.count_nonzero(
                    before.contiguous().view(torch.int32) != after.contiguous().view(torch.int32)))
                need((changes[name] > 0) == active, "generated rounding path lacks its bit-changing control")
            values[mode], found[mode] = z, sites
            summary[mode] = {"bit_changing_coordinates_by_active_site": changes}
        need(raw_equal(values["none"], direct) and raw_equal(values["final_logits"], round_bf16(direct))
             and raw_equal(values["both"], round_bf16(values["attention_out"]))
             and raw_equal(found["none"]["final_logits"][0], found["final_logits"]["final_logits"][0])
             and raw_equal(found["attention_out"]["final_logits"][0], found["both"]["final_logits"][0])
             and not raw_equal(values["attention_out"], direct)
             and not raw_equal(values["both"], values["final_logits"]),
             "no-op, standalone, or composed actual tensor path failed the independent readback")
        earlier = pos[pos < x.shape[-1] // 2]
        future = keys.clone()
        future[:, :, x.shape[-1] // 2:] *= -1
        past = keys.clone()
        past[:, :, 0] *= -1
        need(len(earlier) and not raw_equal(future, keys) and not raw_equal(past, keys),
             "empty fresh generated causal perturbation")
        for mode in FACTORIAL:
            a, b, c = [intervention(net, x, earlier, base, at, mode)[0] for at in (keys, future, past)]
            need(raw_equal(a, b) and not raw_equal(a, c), "future native key changed an earlier score or past control vanished")
        need(raw_equal(direct, math_scores(net, x, pos, base, keys)), "FP32 model changed after hook cleanup")
    need(hooks_before == (tuple(attention._forward_hooks), tuple(head._forward_hooks))
         and "conditioned" not in attention.__dict__, "a temporary intervention was left installed")
    return {"actual_projection_and_lm_head_sites_verified": True, "exact_factorial_readback": True,
            "all_four_causal_future_and_past_controls": True, "temporary_hooks_removed": True, "by_mode": summary}


def common_covariance(reference, z0, plus, minus, theta):
    p = F.log_softmax(reference.double(), dim=-1).exp()

    def fisher(s):
        s = s - (p * s).sum(-1, keepdim=True)
        return mean((p * s.square()).sum(-1))

    wide = z0.double()
    a, b = ((x.double() - wide) / theta for x in (plus, minus))
    return {CENTRAL: fisher((a - b) / 2), EVEN: fisher((a + b) / 2)}


def share(part, whole):
    return part / whole if abs(whole) > 1e-14 else None


def sgn(x):
    return int(x > 0) - int(x < 0)


def factorial_effects(values, j):
    a, b, c, d = (values[k] for k in FACTORIAL)
    return {
        "attention_only_from_none_over_jvp": (b - a) / j,
        "final_logits_only_from_none_over_jvp": (c - a) / j,
        "joint_from_none_over_jvp": (d - a) / j,
        "attention_average_main_effect_over_jvp": ((b - a) + (d - c)) / (2 * j),
        "final_logits_average_main_effect_over_jvp": ((c - a) + (d - b)) / (2 * j),
        "interaction_over_jvp": (d - b - c + a) / j,
    }


def attribution(lanes, common, j, lock):
    eps = lock["atol_for_decompositions"]
    eligible_j = isfinite(j) and j >= lock["min_reference_fisher"]
    reference = j if eligible_j else 1e-30
    f0, native_f, clean_f = (lanes[k][CENTRAL] for k in ("none", NATIVE, CLEAN))
    d = native_f - f0
    full = native_f - j
    qualified_gap = (eligible_j and abs(d) / reference >= lock["minimum_abs_normalized_gap"])
    parts = {"finite_angle_fp32": clean_f - j, "key_endpoint_rounding": f0 - clean_f,
             "downstream_both": lanes["both"][CENTRAL] - f0, "remaining_native_residual": native_f - lanes["both"][CENTRAL]}
    need(abs(sum(parts.values()) - full) <= eps * max(1., abs(full)), "full central excess budget did not close")
    even_excess = lanes[NATIVE][EVEN] - lanes["none"][EVEN]
    total_kl_excess = lanes[NATIVE][CURVE] - lanes["none"][CURVE]
    other_excess = lanes[NATIVE][REMAINDER] - lanes["none"][REMAINDER]
    need(abs(total_kl_excess - d - even_excess - other_excess) <= eps * max(1., abs(total_kl_excess)),
         "native versus scaffold symmetric curvature budget did not close")
    dc = common[NATIVE][CENTRAL] - common["none"][CENTRAL]
    effects = {}
    for mode in FACTORIAL[1:]:
        shift = lanes[mode][CENTRAL] - f0
        residual = native_f - lanes[mode][CENTRAL]
        recovered = None if not qualified_gap else 1 - abs(residual) / abs(d)
        even_delta = lanes[mode][EVEN] - lanes["none"][EVEN]
        mode_curv = lanes[mode][CURVE] - lanes["none"][CURVE]
        common_shift = common[mode][CENTRAL] - common["none"][CENTRAL]
        same_sign = sgn(shift) != 0 and sgn(shift) == sgn(d)
        effects[mode] = {
            "signed_normalized_central_shift": shift / j if eligible_j else None,
            "signed_central_gap_fraction": share(shift, d),
            "absolute_central_gap_recovered_fraction": recovered,
            "signed_central_residual_fraction": share(residual, d),
            "share_of_full_native_minus_direct_jvp_central_excess": share(shift, full),
            "signed_midpoint_excess_recovered_fraction": share(even_delta, even_excess),
            "signed_midpoint_residual_fraction": share(even_excess - even_delta, even_excess),
            "signed_symmetric_kl_residual_fraction": share(total_kl_excess - mode_curv, total_kl_excess),
            "common_fp32_covariance_signed_central_gap_fraction": share(common_shift, dc),
            "common_fp32_covariance_absolute_gap_recovered_fraction":
                None if abs(dc) <= 1e-14 else 1 - abs(dc - common_shift) / abs(dc),
            "shift_sign": sgn(shift), "native_gap_sign": sgn(d),
            "explains_registered_central_gap": qualified_gap and same_sign and recovered >= lock["minimum_absolute_gap_reduction_fraction"],
        }
    return {"eligible_normalized_central_gap": qualified_gap,
            "native_minus_rounded_fp32_central_over_jvp": d / j if eligible_j else None,
            "native_minus_jvp_central_over_jvp": full / j if eligible_j else None,
            "native_minus_rounded_fp32_central_common_covariance_over_jvp": dc / j if eligible_j else None,
            "native_central_excess_budget_fraction_of_native_minus_jvp": {k: share(v, full) for k, v in parts.items()},
            "fraction_of_native_symmetric_kl_excess": {"central": share(d, total_kl_excess),
                "finite_midpoint": share(even_excess, total_kl_excess), "higher_order": share(other_excess, total_kl_excess)},
            "normalized_native_midpoint_excess": even_excess / j if eligible_j else None,
            "normalized_native_symmetric_kl_excess": total_kl_excess / j if eligible_j else None,
            "factorial_central_effects": factorial_effects({k: lanes[k][CENTRAL] for k in FACTORIAL}, j) if eligible_j else None,
            "factorial_finite_midpoint_effects": factorial_effects({k: lanes[k][EVEN] for k in FACTORIAL}, j) if eligible_j else None,
            "mode_recovery": effects}


def factorial_panel(net, x, y, pos, noise, original, inherited, lock, expected=None):
    benchmark = score_panel(net, x, y, pos, noise, original, inherited)
    if expected is not None:
        need(benchmark == expected, "fresh E262 BF16, FP32, JVP and baseline aggregate did not exactly replay")
    n0, raw, anchor, base, fp0, _ = baseline_controls(net, x, pos)
    coordinates = angular_coordinates(raw, anchor, noise)
    k = coordinates[0]
    gold = y[:, pos]
    if x.is_cuda:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            archived_noop, _ = original_forward(net, x, pos, "no-op")
        need(raw_equal(n0, archived_noop), "actual native baseline differs from the original E257 executable")
    with torch.no_grad():
        baselines = {mode: intervention(net, x, pos, base, k, mode)[0] for mode in FACTORIAL}
    need(raw_equal(baselines["none"], fp0) and raw_equal(baselines["final_logits"], round_bf16(fp0))
         and raw_equal(baselines["both"], round_bf16(baselines["attention_out"])),
         "factorial no-op or final-logit baseline boundary failed")
    output = {"same_e262_benchmark_exact": expected is not None, "directions": {},
              "baseline_drift_vs_widened_fp32": {m: drift(fp0, z, gold) for m, z in baselines.items()},
              "native_and_unpatched_baseline_drift": benchmark["baseline_drift"],
              "native_and_unpatched_baseline_nll": benchmark["baseline_nll"]}
    for name in lock["directions"]:
        ref = benchmark["directions"][name]
        output["directions"][name] = {k0: ref[k0] for k0 in ("exact_fp32_jvp_fisher", "exact_fp32_jvp_nll_derivative")}
        output["directions"][name]["radii"] = []
    for i, theta in enumerate(lock["radii"]):
        pairs, geometry = endpoints(raw, anchor, noise, coordinates, theta, original, inherited)
        need(geometry == benchmark["coordinate_checks"][str(theta)], "exact original coordinate controls changed")
        for name, (old, cast, clean_pair, key_error) in pairs.items():
            known = benchmark["directions"][name]["radii"][i]
            need(known["theta"] == theta and known["rounding_key_displacement_relative_rms"] == key_error,
                 "exact older endpoint denominator changed")
            plus_native, minus_native = [native(net, x, pos, lambda qkv: (qkv[0], at, qkv[2]))[0] for at in old]
            if x.is_cuda:
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    peer = [original_forward(net, x, pos, at)[0] for at in old]
                need(all(raw_equal(a, b) for a, b in zip((plus_native, minus_native), peer, strict=True)),
                     "actual native signed scores differ from the original E257 executable")
            lanes = {NATIVE: (n0, plus_native, minus_native)}
            with torch.no_grad():
                for mode in FACTORIAL:
                    plus, minus = [intervention(net, x, pos, base, at, mode)[0] for at in cast]
                    lanes[mode] = (baselines[mode], plus, minus)
                clean_plus, clean_minus = [math_scores(net, x, pos, base, at) for at in clean_pair]
            lanes[CLEAN] = (fp0, clean_plus, clean_minus)
            need(all(raw_equal(e, round_bf16(a)) for e, a in zip(lanes["final_logits"], lanes["none"], strict=True))
                 and all(raw_equal(e, round_bf16(a)) for e, a in zip(lanes["both"], lanes["attention_out"], strict=True)),
                 "actual final output intervention did not reproduce independent cast at both endpoints")
            metrics = {mode: finite_metrics(*values, gold, theta) for mode, values in lanes.items()}
            need(all(metrics[new] == known["lanes"][old] for new, old in ((NATIVE, NATIVE), ("none", ROUNDED), (CLEAN, CLEAN))),
                 "unhooked benchmark lanes did not exactly reproduce original rounded, unrounded and Flash controls")
            cov = {mode: common_covariance(fp0, *values, theta) for mode, values in lanes.items()}
            need(max(abs(cov["none"][m] - metrics["none"][m]) for m in (CENTRAL, EVEN)) <= lock["atol_for_decompositions"],
                 "common-covariance reference differed on the no-round lane")
            jvp = output["directions"][name]["exact_fp32_jvp_fisher"]
            components = attribution(metrics, cov, jvp, lock)
            output["directions"][name]["radii"].append({"theta": theta, "rounded_original_endpoint_bits_exact": True,
                    "rounded_key_displacement_relative_rms": key_error, "lane_matched_covariance_metrics": metrics,
                    "fixed_fp32_covariance_central_and_midpoint": cov, "attribution": components})
    after, _ = native(net, x, pos)
    need(raw_equal(n0, after), "the exact native Flash path changed after hook exposure")
    output["native_flash_E257_noop_and_all_endpoint_logits_exact"] = True if x.is_cuda else None
    return output
