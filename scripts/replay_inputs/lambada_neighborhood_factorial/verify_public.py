"""Check E180 custody, native-factor arithmetic and frozen gate evaluation."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


ROOT=Path(__file__).resolve().parent


def digest(rel):
    return sha256((ROOT/rel).read_bytes()).hexdigest()


def read(rel):
    return json.loads((ROOT/rel).read_bytes())


def close(value, expected):
    assert isclose(value,expected,rel_tol=0,abs_tol=1e-11), (value,expected)


def verify():
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        pin, rel=line.split("  ",1)
        assert digest(rel)==pin, rel
    score=read("receipts/aggregate.json")
    seal=read("receipts/score-seal.json")
    terminal=read("receipts/terminal.json")
    source=read("source/source-receipt.json")
    admission=read("receipts/timing-admission.json")
    assert terminal["status"]=="sealed-complete" and terminal["held_wire_opened"]
    assert digest("receipts/score-seal.json")==score["score_seal_sha256"]==terminal["score_seal_sha256"]
    assert digest("source/source-receipt.json")==digest("gpu/source-receipt.json")==score["source_receipt_sha256"]
    assert digest("receipts/timing-admission.json")==seal["timing_admission_sha256"] and admission["go"]
    assert digest("gpu/plan.json")==seal["plan_sha256"] and digest("gpu/grade.py")==score["grader_sha256"]
    assert score["rows"]==score["groups"]==source["rows"]==256 and score["target_tokens"]==source["target_tokens"]==283
    assert len(score["scores_per_checkpoint_arm"])==len(seal["raw_score_sha256"])==7
    assert score["aggregate_only"] and score["six_arms_share_original_positions_tokens_targets"]
    assert score["four_active_paths_have_equal_old_key_counts"]
    control={k:v["all"] for k,v in score["scores_per_checkpoint_arm"]["0-untouched-pretrained"].items()}
    branches={"untouched":(control,score["untouched_within_source_factorial_effects"]),
              **{k:(v,score["adapter_within_policy_factorial_effects"][k]) for k,v in score["paired_seed_means"].items()}}
    for data, effects in branches.values():
        for contrast, coefs in score["contrast_signed_cell_coefficients"].items():
            for metric, gold in (("word_nll","word_nll"),("token_nll","token_nll"),("word_accuracy","greedy_word_accuracy")):
                pairs=zip(coefs[::2],coefs[1::2])
                close(effects[f"{contrast}_{metric}"]["effect"],sum(k*data[c][gold] for k,c in pairs))
    for contrast, row in score["kam_minus_dot_factorial_effect_differences"].items():
        close(row["effect"],branches["kam"][1][contrast]["effect"]-branches["dot"][1][contrast]["effect"])
    effects=branches["untouched"][1]
    primary=score["prespecified_decisions"]
    assert bool(control["full"]["greedy_word_accuracy"]>=.45)==primary["untouched_competence"]
    gap=effects["local_minus_full_word_nll"]
    neighbors=effects["neighbor_gain_with_true_center_word_nll"]
    assert primary["long_context_gap"]==(gap["effect"]>=.5 and gap["conditional_95"][0]>0)
    assert primary["real_center_neighbor_gain"]==(neighbors["effect"]>=.3 and neighbors["conditional_95"][0]>0)
    assert primary["conditional_neighborhood_nll_primary_passes"]==all(
        primary[k] for k in ("untouched_competence","long_context_gap","real_center_neighbor_gain"))
    print("Verified 256 passages, seven sealed checkpoints, factorial aggregate arithmetic and all frozen gates.")


if __name__=="__main__":
    verify()
