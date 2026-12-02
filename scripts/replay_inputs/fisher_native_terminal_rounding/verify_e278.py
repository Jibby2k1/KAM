"""Rebuild the E278 signed midpoint attribution from aggregate lane measurements."""
import json
from hashlib import sha256
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
PINS = {
    "aggregate.json": "1431ac86eb60b663a0a79a4500c9526845ff12f669b9347a938a7053c655ba47",
    "generated-admission.json": "425b47a6cf19061a24d3949544c0de801705d8f0892fb9d3f55455f5f0b32663",
}
CORE = "even_centered_fisher_over_theta2"
REFS = ("scaffold","raw_source_fp32","captured_operand_fp32",
        "captured_operand_fp32_bf16_cast","native_bf16_flash")
KEYS = ("upstream_native_stream_at_uncast_master_projection","terminal_both_operand_rounding",
        "explicit_output_cast","unmatched_native_gemm_after_recast")


def read(name, pin):
    data = (HERE/name).read_bytes()
    assert sha256(data).hexdigest() == pin
    return json.loads(data)


def main():
    a,generated = (read(f,p) for f,p in PINS.items())
    assert generated["admitted"] and not generated["development_opened"]
    assert generated["exact_rerun_all_generated_Native_E257_positions"]
    assert not a["held_or_training_payload_opened"] and not a["raw_text_logits_activations_checkpoints_or_token_arrays_written"]
    primary = a["primary"]
    counts = {}
    recasts,removed,residuals = [],[],[]
    for corpus, rows in a["fits_by_corpus"].items():
        checks = []
        for row in rows:
            assert row["prior_E277_recomputed_exactly"] and row["exact_prior_full_development_baseline"] and row["parameters_restored"]
            diagnostic = row["diagnostic"]
            for data in diagnostic["directions"].values():
                for view in data["radii"]:
                    for metric in (CORE,"predictive_fisher"):
                        vals = [view["common_fp32_covariance"][lane][metric] for lane in REFS]
                        parts = [b-a for a,b in zip(vals,vals[1:])]
                        recorded = view["exact_signed_budgets"][metric]["signed_budget"]
                        assert all(isclose(x,recorded[key],abs_tol=1e-13) for x,key in zip(parts,KEYS))
                        assert isclose(vals[-1]-vals[0],sum(parts),abs_tol=1e-13)
            direction = diagnostic["directions"][primary["direction"]]
            view = next(item for item in direction["radii"] if item["theta"] == primary["radius"])
            values = [view["common_fp32_covariance"][lane][CORE] for lane in REFS]
            gap = values[-1] - values[0]
            unrecovered = abs(values[2]-values[0])/abs(gap)
            residual_fraction = abs(values[-1]-values[-2])/abs(gap)
            n = direction["inherited_exact_fp32_jvp_fisher"]
            reports = [diagnostic["baseline_capture_replay"],*view["head_projection_readback"].values()]
            reads = [m["native_vs_cast_of_captured_operands"]["registered_queries"] for m in reports]
            worst = max(m["bit_mismatches"]/m["logits"] for m in reads)
            expected = (n>=primary["minimum_JVP"] and gap/n>=primary["minimum_positive_even_gap_over_JVP"]
                        and 1-unrecovered>=primary["minimum_fraction_even_gap_reduced"] and values[3]>values[2])
            exact = expected and worst == 0
            approximate = (expected and worst>0 and worst<=primary["maximum_bounded_replay_mismatch_rate_each_scored_view"]
                           and residual_fraction<=primary["maximum_bounded_replay_metric_residual_fraction"])
            decision = view["registered_localization"]
            assert exact == decision["exact_localization"] and approximate == decision["bounded_approximate_localization"]
            checks.append((exact,approximate))
            recasts.append(worst)
            removed.append(1-unrecovered)
            residuals.append(residual_fraction)
        counts[corpus] = [sum(r[i] for r in checks) for i in (0,1)]
        published = a["decisions_by_corpus"][corpus]
        assert counts[corpus] == [published["exact_seed_passes"],published["bounded_only_seed_passes"]]
    assert a["cross_corpus_approximate_or_exact_localization"] and not a["cross_corpus_exact_localization"]
    print(json.dumps({"verified_seeds_exact_and_bounded_by_corpus":counts,"removed_gap_range":[min(removed),max(removed)],
                      "max_original_cast_bit_mismatch_fraction":max(recasts),"max_unmatched_midpoint_gap_fraction":max(residuals)},
                     indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
