"""Registered E232 score math on already aligned in-memory word arrays."""
from struct import pack

import numpy as np

from causal_e225 import ACTIVE, CENTERS, MODES
from common import require
from grade_e225 import aggregate as paired_interval
from normalizer_e232 import ARMS


def historical_rows_exact(canonical_noop, e225_late_arms, new, words):
    """Must pass on the blunt blinded rows before a later caller obtains semantic roles."""
    no_op = new["no_op"]
    references = [(canonical_noop, no_op, MODES)]
    references.extend((e225_late_arms[d], new["pre_recomputed_" + d], ACTIVE)
                      for d in ("projected", "rotated"))
    counts = []
    misses = []
    keys = {"id", "word_nll", "greedy_word", "greedy_tokens", "target_tokens", "context_tokens"}
    for old, fresh, modes in references:
        require(set(old) == set(fresh) == set(modes), "Incomplete historical parity modes")
        count = miss = 0
        for mode in modes:
            require(len(old[mode]) == len(fresh[mode]) == words, "Incomplete original score word roster")
            for i, (x, y) in enumerate(zip(old[mode], fresh[mode], strict=True)):
                require(set(x) == set(y) == keys and x["id"] == y["id"] == i, "Historical word order or fields changed")
                equal = (pack(">d", x["word_nll"]) == pack(">d", y["word_nll"]) and
                         all(x[k] == y[k] for k in keys - {"word_nll"}))
                count += 1
                miss += int(not equal)
        counts.append(count)
        misses.append(miss)
    return {"no_op_rows": counts[0], "e225_late_projected_rows": counts[1], "e225_late_rotated_rows": counts[2],
            "mismatch_counts": misses, "passed": not any(misses)}


def score_numpy(oriented, lock, word_count=256):
    """Each center/arm array has four already role-oriented cells x00,x10,x01,x11."""
    require(set(oriented) == {"true_center", "sham_center"}, "Missing invariant center controls")
    out = {}
    for center, arms in oriented.items():
        require(set(arms) == set(ARMS), "Missing post/pre/frozen/no-op arm")
        metrics = {}
        for name, a in arms.items():
            v = np.asarray(a, dtype=np.float64)
            require(v.shape == (word_count, 4, 2) and np.isfinite(v).all() and
                    np.min(v) >= 0 and np.isin(v[:, :, 1], [0, 1]).all(), "Invalid oriented score components")
            x, g = v[:, :, 0], v[:, :, 1]
            metrics[name] = {"joint_word_nll": x[:, 3], "word_nll_interaction": x[:, 1] + x[:, 2] - x[:, 0] - x[:, 3],
                             "joint_greedy_exact": g[:, 3]}
        diagnostics = {}
        for prefix in ("post", "pre_recomputed", "pre_frozen_gain"):
            p, r = metrics[prefix + "_projected"], metrics[prefix + "_rotated"]
            diagnostics[prefix] = {"projected_minus_rotated_joint_nll": p["joint_word_nll"] - r["joint_word_nll"],
                                   "rotated_minus_projected_interaction": r["word_nll_interaction"] - p["word_nll_interaction"],
                                   "rotated_minus_projected_greedy": r["joint_greedy_exact"] - p["joint_greedy_exact"],
                                   "projected_minus_noop_joint_nll": p["joint_word_nll"] - metrics["no_op"]["joint_word_nll"]}
        gain = {d + "_recomputed_minus_frozen_joint_nll": metrics["pre_recomputed_" + d]["joint_word_nll"] -
                metrics["pre_frozen_gain_" + d]["joint_word_nll"] for d in ("projected", "rotated")}
        gain["recomputed_minus_frozen_pair_contrast_joint_nll"] = (
            diagnostics["pre_recomputed"]["projected_minus_rotated_joint_nll"] -
            diagnostics["pre_frozen_gain"]["projected_minus_rotated_joint_nll"])
        out[center] = {"absolute": metrics, "contrasts": diagnostics, "gain_diagnostics": gain}
    post_name = "projected_minus_rotated_joint_nll"
    true_post = out["true_center"]["contrasts"]["post"][post_name]
    sham_post = out["sham_center"]["contrasts"]["post"][post_name]
    out["true_minus_sham_joint_post_contrast"] = true_post - sham_post
    summary = paired_interval(out, {"native_words": word_count, "paired_source_draws": lock["paired_draws"]})
    metric = summary["true_center"]["contrasts"]["post"][post_name]
    outcome = (metric["point"] >= lock["primary_nats_per_word"] and metric["conditional_paired_95"][0] > 0)
    return {"primary_passed": outcome, "primary": metric, "all": summary}
