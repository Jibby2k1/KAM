"""Verify the matched E170 provenance and compute its point contrast from numeric aggregates."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
RECEIPTS = ROOT / "receipts"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def hashes(path):
    return dict(line.split()[::-1] for line in path.read_text().splitlines())


def main():
    files = {entry.relative_to(ROOT).as_posix() for entry in ROOT.rglob("*") if entry.is_file()}
    manifest = hashes(ROOT / "SHA256SUMS")
    assert set(manifest) == files - {"SHA256SUMS"}
    assert all(digest(ROOT / name) == wanted for name, wanted in manifest.items())
    assert all(digest(SOURCE / name) == wanted for name, wanted in hashes(SOURCE / "SOURCES.sha256").items())
    assert all(digest(RECEIPTS / name) == wanted for name, wanted in hashes(RECEIPTS / "remote-sha256.txt").items())
    sample = read(SOURCE / "source-receipt.json")
    result = read(RECEIPTS / "aggregate.json")
    timing = read(RECEIPTS / "timing-admission.json")
    terminal = read(RECEIPTS / "terminal.json")
    seal = read(RECEIPTS / "score-seal.json")
    assert result["aggregate_only"] and result["checkpoint_step"] == 1024
    assert result["score_seal_sha256"] == terminal["score_seal_sha256"] == digest(RECEIPTS / "score-seal.json")
    assert terminal["status"] == "sealed-complete"
    assert timing["go"] and not timing["held_wire_read_before_admission"]
    assert timing["all_original_checkpoints_passed_local_causal_gate"]
    assert timing["modes"] == result["mode_scope"] == ["full", "local"]
    assert result["rows"] == sample["rows"] == 5153
    assert result["groups"] == sample["groups"] == 5151
    assert result["target_tokens"] == sample["target_tokens"] == 6494
    assert len(result["checkpoint_metrics"]) == len(timing["checkpoints"]) == 6
    assert set(result["checkpoint_metrics"]) == set(timing["checkpoints"])
    assert seal["timing_admission_sha256"] == digest(RECEIPTS / "timing-admission.json")
    primary = result["matched_top4_minus_soft"]["full_word_accuracy"]
    means = result["paired_policy_means"]
    exact_difference = (means["top4-linear"]["full"]["greedy_word_accuracy"] -
                        means["soft-linear"]["full"]["greedy_word_accuracy"])
    assert isclose(primary["hard_minus_soft"], exact_difference, abs_tol=1e-15)
    assert primary["conditional_95"][0] < 0 < primary["conditional_95"][1]
    assert not any(result["decisions"].values())
    assert not result["pg19_lambada_or_pretraining_overlap_known"]
    assert result["selector_eager_dense_attention_latency_scope_not_production_sparse"]
    allocation = (RECEIPTS / "slurm-accounting.txt").read_text()
    assert allocation.startswith("53734821|COMPLETED|00:06:43|joel.harley|0:0|") and "gres/gpu=1" in allocation
    print("Verified E170 exact source, previous-baseline scope, six checkpoint means and no promoted endpoint.")


if __name__ == "__main__":
    main()
