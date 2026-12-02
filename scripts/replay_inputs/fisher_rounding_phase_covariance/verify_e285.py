"""Re-evaluate phase-model gates from signed E285 and E278 aggregate endpoints."""
import json
from hashlib import sha256
from math import isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path,pin):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==pin
    return json.loads(raw)


def main():
    result=read(HERE/"aggregate.json","8caebfc7e47e9a2b46aa05bde485ba6efb0649727eae097ceaf44d7c7745e262")
    ready=read(HERE/"generated-admission.json","6b935242fd312f0631363c13e8c3f10d4f9ca0a5da268db25bca69e67c48abce")
    source=result["e278_parent_aggregate_sha256"]
    parent=read(HERE.parent/"fisher_native_terminal_rounding"/"aggregate.json",source)
    assert ready["admitted"] and not ready["development_opened"] and result["held_role_opened"] is False
    assert result["raw_payload_exported"] is False and result["runtime"]==parent["runtime"]
    counts={}
    for corpus, cases in result["metrics_by_corpus"].items():
        ref={x["seed"]:x["diagnostic"] for x in parent["fits_by_corpus"][corpus]}
        assert set(ref)=={x["seed"] for x in cases}
        counts[corpus]={}
        for variant, long in (("central","predictive_fisher"),("even","even_centered_fisher_over_theta2")):
            outcomes={}
            for model in ("uniform_independent_phases","uniform_shared_row_phase"):
                favorable=0
                for case in cases:
                    assert case["original_E278_exact"]
                    prior=ref[case["seed"]]["directions"]
                    for direction, rows in case["directions"].items():
                        local=[]
                        original=prior[direction]
                        jvp=original["inherited_exact_fp32_jvp_fisher"]
                        for i,row in enumerate(rows):
                            obs=row["metrics"][variant]
                            assert row["theta"]==original["radii"][i]["theta"]
                            cov=original["radii"][i]["common_fp32_covariance"]
                            assert isclose(obs["uncast"],cov["captured_operand_fp32"][long],abs_tol=1e-12)
                            assert isclose(obs["full_cast"],cov["captured_operand_fp32_bf16_cast"][long],abs_tol=1e-12)
                            increase=obs["restricted_cast"]-obs["uncast"]
                            prediction=obs[model]-obs["uncast"]
                            passes=jvp>=1e-10 and increase>=.2*jvp and prediction>0 and abs(prediction-increase)<=.25*abs(increase)
                            assert passes==row["decisions"][variant][model]["passes"]
                            local.append(passes)
                        if direction=="shape":
                            favorable+=all(local)
                outcomes[model]=favorable
            counts[corpus][variant]=outcomes
    assert counts==result["passing_shape_seeds_by_corpus"]
    combined={v:{m:all(c[v][m]>=2 for c in counts.values()) for m in outcomes}
              for v,outcomes in next(iter(counts.values())).items()}
    assert combined==result["same_seed_both_radii_in_both_corpora"]
    print(json.dumps({"both_radii_seed_counts":counts,"cross_corpus_decisions":combined},indent=2,sort_keys=True))


if __name__=="__main__":
    main()
