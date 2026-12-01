"""Verify the source admission and sealed generated-only outcome."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def read(path):
    return json.loads((ROOT / path).read_bytes())


for line in (ROOT / "SHA256SUMS").read_text().splitlines():
    expected, path = line.split()
    assert expected == digest(path), path

admission = read("receipts/admission.json")
lock = read("evaluator/evaluation-lock.json")
assert lock["panel_admission_sha256"] == digest("receipts/admission.json")
assert lock["render_and_evaluation_protocol_sha256"] == admission["protocol_sha256"] == digest("PROTOCOL.md")
assert admission["execution_lock_sha256"] == digest("execution-lock.json")
assert all(digest("evaluator/" + name) == value for name, value in lock["source_sha256"].items())
assert admission["raw_original_files_byte_identical"] and admission["condition_factors_commute"]
for phase, views in (("generated", 32), ("development", 64), ("test", 864)):
    count = admission["counts"][phase]
    assert count["views_per_arm"] == count["oracle_verified_views_per_arm"] == views
    assert count["changed_numeric_views_both_options_retained_per_target_arm"] == views // 4
    assert count["stable_numeric_views_one_option_retained_per_target_arm"] == views // 4

seal_path = "receipts/score-seal-generated.json"
score_seal = read(seal_path)
result = read("receipts/decision-generated.json")
assert score_seal["phase"] == result["phase"] == "generated"
assert score_seal["blind_only"] and result["opened_truth_after_its_score_seal"]
assert score_seal["trial_sha256"] == result["trial_sha256"] == digest("evaluator/evaluation-lock.json")
assert result["score_seal_sha256"] == digest(seal_path)
assert result["decision"] == "generated_competence_stop" and not result["advance"] and not result["b4_competence"]
assert result["numerical_parity"]["aligned_sign_or_tie_disagreements"] == 0
assert result["numerical_parity"]["maximum_abs_aligned_margin_difference"] == .375
assert not result["numerical_parity"]["passed"]
assert result["inherited_standalone_canary"]["bit_matches"] == 12
assert result["tables"]["target_iso"]["overall"]["changed"]["strict_joint_both_cutoffs"]["correct"] == 0
assert result["tables"]["target_iso"]["overall"]["stable"]["strict_support_both_cutoffs"]["correct"] == 0
scheduler, *steps = (ROOT / "receipts/slurm-53712953.txt").read_text().splitlines()
assert scheduler.startswith("53712953|COMPLETED|00:01:04|joel.harley|hpg-rtx6000|") and scheduler.endswith("|0:0")
assert [step.split("|")[:2] for step in steps] == [["53712953.batch", "COMPLETED"], ["53712953.extern", "COMPLETED"]]
print("Verified the four admitted renderings, sealed generated gate and HPG stop receipt.")
