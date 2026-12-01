"""Verify aggregate correctness and warm-pair timing from the frozen native archive."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def read(p):
    return json.loads(p.read_text())


def main():
    root = Path(__file__).resolve().parent
    repo = root.parents[2]
    for path, expected in read(root / "manifest.json").items():
        assert sha256((repo / path).read_bytes()).hexdigest() == expected
    metrics = read(repo / "results/general_benchmarks_evidence_loss/ld13-fewrel-native-prefix.json")
    bias = read(root / "position-bias.json")
    assert bias["blind_scores_sha256"] == read(root / "score-seal.json")["blind_scores_sha256"]
    assert metrics["combined_prefix_gate_pass"] and metrics["changed_natural_decisions"] == 0
    assert metrics["score_seal_sha256"] == sha256((root / "score-seal.json").read_bytes()).hexdigest()
    assert len(metrics["scores"]) == len(bias["panels"]) == 8
    bits = choices = 0
    for name,panel in metrics["scores"].items():
        assert panel["pairs"] == 24 and panel["raw_complete_pair_em"] == panel["pooled_complete_pair_em"] == 0
        assert panel["pooled_per_source_accuracy"] == .5
        assert bias["panels"][name]["pooled_head_orientation"] == {"earlier":48}
        parity = panel["runtime_fidelity"]
        assert parity["bit_exact_logits"] == parity["logit_elements"] == 384 and not parity["changed_decisions"]
        bits += parity["bit_exact_logits"]
        choices += bias["panels"][name]["raw_physical"].get("B",0)
    assert bits == 3072 and choices == 1470
    for cell in metrics["fixture"]["checks"].values():
        timing = cell["timing_blocks"]
        assert len(timing) == 8
        speed = [1-item["prefix-batch"]["seconds"]/item["full-batch"]["seconds"] for item in timing]
        assert median(speed) == cell["median_paired_prefix_savings"]
        assert sum(x>=.15 for x in speed) == cell["timing_blocks_at_least_15pct"] == 8
    print("Verified natural pair, slot-bias, bitwise parity and prefill timing aggregates.")


if __name__ == "__main__":
    main()
