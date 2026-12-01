"""Verify the E171 protocol-to-score chain and inference-mode arithmetic."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GPU = ROOT / "gpu"
RECEIPTS = ROOT / "receipts"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def hashes(path):
    return dict(line.split()[::-1] for line in path.read_text().splitlines())


def main():
    manifest = hashes(ROOT / "SHA256SUMS")
    files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
    assert set(manifest) == files - {"SHA256SUMS"}
    assert all(digest(ROOT / name) == wanted for name, wanted in manifest.items())
    assert all(digest(GPU / name) == wanted for name, wanted in hashes(GPU / "SOURCES.sha256").items())
    assert all(digest(RECEIPTS / name) == wanted for name, wanted in hashes(RECEIPTS / "remote-sha256.txt").items())
    result = read(RECEIPTS / "aggregate.json")
    source = digest(GPU / "source-receipt.json")
    assert source == result["source_receipt_sha256"] == digest(ROOT / "source" / "source-receipt.json")
    terminal = read(RECEIPTS / "terminal.json")
    admitted = read(RECEIPTS / "timing-admission.json")
    seal = read(RECEIPTS / "score-seal.json")
    assert terminal["status"] == "sealed-complete"
    assert terminal["score_seal_sha256"] == result["score_seal_sha256"] == digest(RECEIPTS / "score-seal.json")
    assert seal["timing_admission_sha256"] == digest(RECEIPTS / "timing-admission.json") and admitted["go"]
    assert result["aggregate_only"] and result["three_arms_share_original_position_tokens_targets"]
    assert result["rows"] == result["groups"] == 384 and result["target_tokens"] == 475
    assert result["input_source_e164_overlap_exact_normalized_count"] == 0
    assert len(result["scores_per_checkpoint_arm"]) == 7
    baseline = result["scores_per_checkpoint_arm"]["0-untouched-pretrained"]
    for arm, hits in (("full",287),("sham_mask",278),("target_mask",35)):
        values = baseline[arm]["all"]
        assert values["greedy_word_exact"] == hits
        assert isclose(values["greedy_word_accuracy"], hits / 384)
    means = result["paired_seed_means"]
    change = {arm: means[arm]["target_mask"]["word_nll"]-means[arm]["sham_mask"]["word_nll"]
              for arm in ("kam", "dot")}
    contrast = result["kam_minus_dot_interaction"]["target_minus_sham_word_nll"]
    assert isclose(contrast["effect"], change["kam"]-change["dot"], abs_tol=1e-14)
    assert contrast["effect"] >= 0.10 and contrast["conditional_95"][0] > 0 and contrast["positive_seeds"] == 3
    accuracy = result["kam_minus_dot_interaction"]["target_minus_sham_word_accuracy"]
    assert accuracy["conditional_95"][0] < 0 < accuracy["conditional_95"][1]
    assert result["prespecified_decisions"] == {"dot_larger_distal_sensitivity": False,
        "kam_larger_distal_sensitivity": True, "untouched_competence": True,
        "untouched_meaningful_distal_access": True}
    allocation = (RECEIPTS / "slurm-accounting.txt").read_text()
    assert allocation.startswith("53736419|COMPLETED|00:02:32|joel.harley|0:0|") and "gres/gpu=1" in allocation
    print("Verified E171 blinded custody, the target/sham effect and the registered sensitivity decision.")


if __name__ == "__main__":
    main()
