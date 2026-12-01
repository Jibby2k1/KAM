"""Verify aggregate integrity and the registered closed-bank decisions."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT / "receipts"
SEEDS = (731201, 731211, 731221)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def strict_counts(row):
    metrics = ("value", "support", "joint")
    return tuple(row[f"strict_{metric}_both_cutoffs"]["correct"] for metric in metrics)


def verify_backend(backend, trial_path):
    directory = RECEIPTS / backend
    aggregate = read(directory / "aggregate.json")
    references = read(directory / "references.json")
    seal_path = directory / "score-seal.json"
    seal = read(seal_path)
    projected = read(directory / "generated-projection.json")
    assignments = {"untouched"}
    if backend == "hpg":
        assignments.update(f"{method}-{seed}" for method in ("kam", "dot") for seed in SEEDS)

    assert aggregate["backend"] == seal["backend"] == ("cuda" if backend == "hpg" else "metal")
    assert seal["opened_truth"] is False
    assert seal["trial_lock_sha256"] == references["trial_lock_sha256"] == digest(trial_path)
    assert seal["generated_sha256"] == digest(directory / "generated-projection.json")
    assert aggregate["score_seal_sha256"] == references["score_seal_sha256"] == digest(seal_path)
    assert set(assignments) == set(projected) == set(aggregate["tables"]) == set(seal["raw_score_sha256"])
    assert all(item == {"bit_matches": 12, "choice_or_tie_changes": 0, "max_abs_error": 0, "values": 12}
               for item in projected.values())
    assert references["score_commitments_checked_without_opening_model_files"]
    assert references["deterministic_reference_nll"] is None
    assert references["counts"]["development"]["visible_oracle_source_agreements"] == 64
    assert references["counts"]["test"]["visible_oracle_source_agreements"] == 864
    assert len(references["counts"]["test"]["blocks"]) == 8
    assert aggregate["comparisons"]["source_units"] == 27
    assert aggregate["comparisons"]["decisions"] == ({"untouched_floor": False, "adapter_gate": False}
                                                    if backend == "hpg" else {"untouched_floor": False})

    for name, table in aggregate["tables"].items():
        changed, stable = (strict_counts(table["test"][key]) for key in ("changed", "stable"))
        stable_wind = 22 if backend == "metal" else 26 if name == "kam-731201" else 27
        assert changed == (0, 0, 0) and stable == (stable_wind, 0, 0)
    for name, table in references["tables"]["test"].items():
        changed, stable = (strict_counts(table["overall"][key]) for key in ("changed", "stable"))
        if name == "typed_oracle":
            assert changed == stable == (27, 27, 27)
        else:
            assert changed == (0, 0, 0) and stable == (27, 0, 0)
    return references["tables"]


for row in (ROOT / "SHA256SUMS").read_text().splitlines():
    expected, name = row.split(maxsplit=1)
    assert digest(ROOT / name) == expected, name

trial_path = RECEIPTS / "trial-lock.json"
trial = read(trial_path)
assert trial["counts"] == {"development": 64, "test": 864}
for key, name in (("runner_sha256", "nhc_reader.py"), ("grade_sha256", "nhc_grade.py"),
                  ("protocol_sha256", "protocol.json")):
    assert trial[key] == digest(ROOT / name)
assert verify_backend("hpg", trial_path) == verify_backend("metal", trial_path)
job = (RECEIPTS / "hpg/slurm-job-53709625.txt").read_text().splitlines()[0]
assert job.startswith("53709625|COMPLETED|00:03:29|joel.harley|hpg-rtx6000|") and job.endswith("|0:0")
print("Verified 96 generated logits, HPG and Metal seals, deterministic references and both missed model gates.")
