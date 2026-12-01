"""Verify E154 public artifact scope, provenance, and width-specific counts."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT / "receipts"
STAGE = ROOT / "e154-stage"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def hashes(path):
    return dict(line.split()[::-1] for line in path.read_text().splitlines())


def main():
    manifest = hashes(ROOT / "SHA256SUMS")
    files = {entry.relative_to(ROOT).as_posix() for entry in ROOT.rglob("*") if entry.is_file()}
    assert set(manifest) == files - {"SHA256SUMS"}
    assert all(digest(ROOT / name) == want for name, want in manifest.items())
    assert all(digest(STAGE / name) == want for name, want in hashes(STAGE / "SOURCES.sha256").items())
    rows = read(RECEIPTS / "aggregate-public.json")
    terminal = read(RECEIPTS / "terminal.json")
    score = read(RECEIPTS / "score-seal.json")
    timing = read(RECEIPTS / "timing-admission.json")
    formatting = read(RECEIPTS / "format-diagnostic.json")
    seal = digest(RECEIPTS / "score-seal.json")
    assert seal == rows["sealed_outcomes_sha256"] == terminal["score_seal_sha256"] == formatting["score_seal_sha256"]
    assert score["stage_lock_sha256"] == rows["scoring_stage_lock_sha256"] == digest(STAGE / "stage-lock.json")
    assert score["panel_admission_sha256"] == rows["panel_admission_sha256"] == digest(STAGE / "panel-admission.json")
    assert timing["go"] and not timing["held_prompts_opened"] and not timing["held_truth_opened"]
    assert score["timing_admission_sha256"] == digest(RECEIPTS / "timing-admission.json")
    assert score["complete_assignments"] == len(score["raw_continuation_sha256"]) == 7
    assert terminal["status"] == rows["status"] == "sealed-complete" and not terminal["held_truth_opened"]
    assert formatting["all_extractions_frozen_before_opening_truth"]
    assert formatting["ambiguous_or_absent_outputs_abstain"]
    assert not rows["cross_width_paired"]
    for width, expected in (("4096", {"pretrained": 128, "kam": 384, "dot": 384}),
                            ("8192", {"pretrained": 122, "kam": 364, "dot": 361})):
        checkpoint = rows["by_width"][width]["checkpoints"]
        for arm, total in expected.items():
            keys = [key for key in checkpoint if key.endswith(f"-{arm}")]
            assert sum(checkpoint[k]["official_hits"] for k in keys) == total
            assert all(checkpoint[k]["rows"] == 128 and checkpoint[k]["strict_hits"] == 0 for k in keys)
            assert all(formatting["widths"][width][k]["single_distinct"] == 128 and
                       formatting["widths"][width][k]["wrapped_with_other_text"] == 128 and
                       formatting["widths"][width][k]["unique_return_matches_gold"] ==
                       checkpoint[k]["official_hits"] for k in keys)
    accounting = (RECEIPTS / "slurm-accounting.txt").read_text()
    assert accounting.startswith("53726163|COMPLETED|00:23:37|joel.harley|0:0|") and "gres/gpu=1" in accounting
    print("Verified RULER full score seal, two independently generated widths, and exact matched counts.")


if __name__ == "__main__":
    main()
