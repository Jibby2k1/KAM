"""Verify the paired GAP public results, exact role custody and main counts."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def pin(file):
    return sha256((ROOT / file).read_bytes()).hexdigest()


def load(file):
    return json.loads((ROOT / "receipts" / file).read_bytes())


if __name__ == "__main__":
    for spec in (ROOT / "SHA256SUMS").read_text().splitlines():
        want, name = spec.split("  ", 1)
        assert pin(name) == want, name
    dev = load("dev/decision.json")
    held = load("held/aggregate.json")
    assert dev["competence"]["passed"]
    assert dev["competence"]["point_full_pooled_exact"] == 82 / 96
    assert dev["competence"]["point_nearest"] == 55 / 96
    assert held["dev_decision_sha256"] == pin("receipts/dev/decision.json")
    for role, n, outcome in (("dev", 96, dev), ("held", 384, held)):
        source = load(f"{role}/source-receipt.json")
        seal = load(f"{role}/score-seal.json")
        terminal = load(f"{role}/terminal.json")
        assert source["role"] == seal["role"] == terminal["role"] == outcome["role"] == role
        assert source["rows"] == outcome["rows"] == n and source["presentations"] == 2 * n
        assert outcome["score_complete"] and outcome["aggregate_only"]
        assert outcome["source_receipt_sha256"] == pin(f"receipts/{role}/source-receipt.json")
        assert outcome["score_seal_sha256"] == terminal["score_seal_sha256"] == pin(f"receipts/{role}/score-seal.json")
        assert terminal["status"] == "sealed-complete" and source["role_private_paths_separate"]
    full = {k: val["full"]["all"] for k, val in held["by_checkpoint_context_and_strata"].items()}
    assert len(full) == 7
    for model, pooled, both in (("pretrained", 309, 209), ("kam", 908, 555), ("dot", 902, 338)):
        chosen = [v for k, v in full.items() if k.endswith(model)]
        assert len(chosen) == (1 if model == "pretrained" else 3)
        assert sum(a["pooled"]["correct"] for a in chosen) == pooled
        assert sum(a["complete_both_exact"]["correct"] for a in chosen) == both
    assert isclose(held["untouched_full_minus_fixed_window"]["pooled_exact"]["effect"], (309 - 276) / 384)
    assert held["untouched_active_context_rows"] == 379
    print("Verified both GAP role seals, score alignment and pooled and strict counts.")
