"""Verify published aggregate timing, isolated job, and pinned input receipts."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT/"receipts"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def verify():
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        value, filename = line.split()
        assert digest(ROOT/filename)==value
    for line in (RECEIPTS/"SHA256SUMS").read_text().splitlines():
        value, filename = line.split()
        assert digest(RECEIPTS/filename)==value
    case=load(RECEIPTS/"aggregate.json")
    generated=load(RECEIPTS/"generated-fixture.json")
    cpu=load(RECEIPTS/"cpu-fixture.json")
    assert not case["natural_gold_or_prior_scores_opened"]
    for key,p in {"protocol":ROOT/"protocol.json","natural_selection":ROOT/"natural-selection-seal.json",
                  "generated_fixture":RECEIPTS/"generated-fixture.json",
                  "cpu_fixture":RECEIPTS/"cpu-fixture.json"}.items():
        assert case[key+"_sha256"]==digest(p)
    assert cpu["passes"] and cpu["raw_kv_elements_equal"]==358656 and cpu["valid_query_key_cells_checked"]==230880
    assert generated["gate_passes"] and generated["full_inherited_reader_bits_exact"]
    assert generated["raw_kv_elements_equal"]==sum(x["raw_kv_elements_equal"] for x in generated["shapes"])==244842496
    n=case["natural"]
    assert n["quartets"]==36 and all(v["observations"]==108 for v in n["routes"].values())
    assert set(case["strict_exact_full_replacement_on_all_tested_inputs"].values())=={False}
    assert case["strict_exact_expand_vs_stock_on_all_tested_inputs"]
    expand = n["timed_fidelity"]["expand_vs_full"]
    assert (expand["bf16_bit_matches"],expand["bf16_logit_values"])==(336,864)
    assert (expand["view_decision_or_tie_changes"],expand["pooled_decision_or_tie_changed"])==(18,0)
    stock = n["timed_fidelity"]["expand_vs_repeat"]
    assert stock["bf16_bit_matches"]==stock["bf16_logit_values"]==864
    assert stock["pooled_decision_or_tie_changed"] == stock["view_decision_or_tie_changes"] == 0
    ratio=n["paired_ratios"]["expand_vs_full"]
    assert ratio["elapsed_ns"]["conditional_95pct"][1]<1<ratio["peak_incremental_bytes"]["conditional_95pct"][0]
    ratio=n["paired_ratios"]["expand_vs_repeat"]
    assert ratio["peak_incremental_bytes"]["median"] == 1 and 0.99 < ratio["elapsed_ns"]["median"] < 1
    lines=(RECEIPTS/"scheduler.txt").read_text().splitlines()
    assert lines[0].startswith("JobID|State|Account|Elapsed|ExitCode|")
    assert len(lines)==2 and lines[1].startswith("53701523|COMPLETED|joel.harley|00:01:10|0:0|hpg-rtx6000|")
    assert "gres/gpu=1" in lines[1] and "RTX PRO 6000" in case["runtime"]["gpu"]
    print("Validated the one-GPU job, cache-fidelity counters, and paired time and memory directions.")


if __name__=="__main__":
    verify()
