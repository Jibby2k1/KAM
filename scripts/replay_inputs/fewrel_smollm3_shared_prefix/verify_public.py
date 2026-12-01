"""Verify cache fidelity, two timing baselines, and the registered decision rules."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
R=HERE/"receipts"

def d(path): return sha256(path.read_bytes()).hexdigest()
def j(path): return json.loads(path.read_bytes())

def main():
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        sha,name=line.split("  ",1)
        assert d(HERE/name)==sha
    seal=R/"input-seal.json"
    inputs=j(seal)
    assert inputs["study_sha256"]["share.py"]==d(HERE/"share.py")
    assert inputs["study_sha256"]["protocol.json"]==d(HERE/"protocol.json")
    assert inputs["pairs"]==18 and not inputs["gold_opened"]
    probe=R/"generated-result.json"
    generated=j(probe)
    assert generated["input_seal_sha256"]==d(seal) and generated["natural_admitted"]
    assert sum(item["elements"] for item in generated["raw_cache"])==2344960
    assert all(item["different_elements"]==0 for item in generated["raw_cache"])
    assert sum(x["comparison"]["append_vs_full"]["answer_logit_bits_equal"] for x in generated["generated_output"])==51
    assert sum(x["comparison"]["append_vs_full"]["choice_or_tie_changes"] for x in generated["generated_output"])==0
    results=j(R/"timing-aggregate.json")
    assert results["fixture_sha256"]==d(probe) and results["input_seal_sha256"]==d(seal)
    assert results["natural_timed_quartets"]==36 and not results["gold_opened"]
    records=results["per_quartet_summary"]
    assert len(records)==36 and all(len(x["blocks"])==3 for x in records)
    for baseline,name in (("repeat-prefix","append_vs_repeat"),("full-batch","append_vs_full")):
        readback=results["comparisons"][baseline]
        elapse=median(median(block["wall_seconds"]["one-shot-prefix"]/block["wall_seconds"][baseline]
                          for block in row["blocks"]) for row in records)
        peak=median(median(block["incremental_bytes"]["one-shot-prefix"]/block["incremental_bytes"][baseline]
                          for block in row["blocks"]) for row in records)
        assert isclose(elapse,readback["paired_median_elapsed_ratio"])
        assert isclose(peak,readback["paired_median_peak_ratio"])
        assert readback["registered_pass"]
        assert all(row["warmup_fidelity"][name]["answer_logit_bits_equal"]==8 for row in records)
        values=[b["fidelity"][name] for row in records for b in row["blocks"]]
        assert 864==sum(v["answer_logit_bits_equal"] for v in values)==readback["answer_logit_bits_equal"]==readback["answer_logit_bits_total"]
        assert sum(v["choice_or_tie_changes"] for v in values)==0==readback["decision_or_tie_changes"]
    print("Verified generated cache elements, raw prefix/full differences, and 864 exact natural logits per comparator.")

if __name__=="__main__":
    main()
