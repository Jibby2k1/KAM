"""Verify E164 source and terminal pins, common denominators and headline arithmetic."""
from hashlib import sha256
import json
from math import exp, isclose
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
STAGE = ROOT / "gpu-design"
RECEIPT = ROOT / "receipts"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def hashes(path):
    return dict(line.split()[::-1] for line in path.read_text().splitlines())


def tight(x, y):
    return isclose(x, y, rel_tol=1e-13, abs_tol=1e-13)


def main():
    files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
    manifest = hashes(ROOT / "SHA256SUMS")
    assert set(manifest) == files - {"SHA256SUMS"}
    assert all(digest(ROOT / name) == expected for name, expected in manifest.items())
    assert all(digest(STAGE / name) == expected for name, expected in hashes(STAGE / "SOURCES.sha256").items())
    assert all(digest(RECEIPT / name) == expected for name, expected in hashes(RECEIPT / "remote-sha256.txt").items())
    source = read(STAGE / "source-receipt.json")
    stage = read(STAGE / "plan.json")
    score = read(RECEIPT / "aggregate.json")
    seal = read(RECEIPT / "score-seal.json")
    terminal = read(RECEIPT / "terminal.json")
    timing = read(RECEIPT / "timing-admission.json")
    overlap = read(RECEIPT / "overlap-counts.json")
    assert source["protocol_sha256"] == digest(ROOT / "PROTOCOL.md") == digest(STAGE / "PROTOCOL.md")
    assert digest(STAGE / "source-receipt.json") == stage["source_receipt_sha256"] == score["source_receipt_sha256"]
    assert digest(STAGE / "plan.json") == seal["plan_sha256"]
    assert digest(RECEIPT / "score-seal.json") == score["score_seal_sha256"] == terminal["score_seal_sha256"]
    assert digest(RECEIPT / "timing-admission.json") == seal["timing_admission_sha256"]
    assert terminal["status"] == "sealed-complete" and seal["model_scoring_complete"]
    assert seal["native_wire_sha256"] == source["held_wire_sha256"]
    assert timing["go"] and not timing["held_wire_read_before_admission"]
    assert timing["projected_all_in_s"] <= stage["timing"]["max_projected_s"]
    assert timing["peak_observed_device_bytes"] <= stage["timing"]["allocator_cap_bytes"]
    assert score["contains_no_row_level_ids_or_values"] and score["all_context_scores_on_exact_same_original_tokens"]
    assert source["rows"] == score["rows"] == source["exact_order_cross_reader_rows"] == 5153
    assert source["groups"] == score["exact_normalized_duplicate_groups"] == 5151
    assert source["target_tokens"] == score["target_tokens"] == 6494
    assert overlap["benchmark_rows"] == 5153 and overlap["all_domains_hit_rows"] == 0
    checkpoint = score["checkpoint_scores"]
    assert len(checkpoint) == len(seal["raw_score_sha256"]) == 7
    for tag in checkpoint.values():
        assert tag["batches_by_mode"] == {"full": 646, "local": 646}
        for mode in ("full", "local"):
            row = tag["by_mode"][mode]["all"]
            assert row["rows"] == 5153 and row["target_tokens"] == 6494
            assert tight(row["greedy_word_exact"] / 5153, row["greedy_word_accuracy"])
            assert tight(row["word_perplexity"], exp(row["word_nll"]))
            assert tight(row["token_perplexity"], exp(row["token_nll"]))
    assert checkpoint["0-untouched-pretrained"]["by_mode"]["full"]["all"]["greedy_word_exact"] == 3703
    assert checkpoint["0-untouched-pretrained"]["by_mode"]["local"]["all"]["greedy_word_exact"] == 1616
    for arm in ("kam", "dot"):
        tags = [key for key in checkpoint if key.endswith("-" + arm)]
        assert len(tags) == 3
        for mode in ("full", "local"):
            aggregate = score["paired_seed_arm_means"][arm][mode]
            for metric in ("greedy_word_accuracy", "word_nll", "token_nll"):
                assert tight(aggregate[metric], mean(checkpoint[k]["by_mode"][mode]["all"][metric] for k in tags))
            assert tight(aggregate["word_perplexity"], exp(aggregate["word_nll"]))
            assert tight(aggregate["token_perplexity"], exp(aggregate["token_nll"]))
    cm = score["paired_fixed_scope_contrasts"]["full_word_accuracy"]
    mean_full = score["paired_seed_arm_means"]
    assert tight(cm["kam_minus_dot"], mean_full["kam"]["full"]["greedy_word_accuracy"] -
                 mean_full["dot"]["full"]["greedy_word_accuracy"])
    assert cm["conditional_95"][0] < 0 < cm["conditional_95"][1]
    assert score["gate"]["untouched_full_competence_ge_25pct"]
    assert not any(v for k, v in score["gate"].items() if k != "untouched_full_competence_ge_25pct")
    accounting = (RECEIPT / "slurm-accounting.txt").read_text()
    assert accounting.startswith("53731697|COMPLETED|00:08:16|joel.harley|0:0|") and "gres/gpu=1" in accounting
    print("Verified E164 public provenance, aggregate word/target denominators, and fixed scope.")


if __name__ == "__main__":
    main()
