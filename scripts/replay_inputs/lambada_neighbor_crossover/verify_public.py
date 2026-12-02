"""Verify sealed E190 scope, exact reuse controls and aggregate contrasts."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def load(path):
    return json.loads((ROOT / path).read_bytes())


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        pin, name = line.split("  ", 1)
        assert digest(name) == pin, name
    a = load("receipts/aggregate.json")
    terminal = load("receipts/terminal.json")
    timing = load("receipts/timing-admission.json")
    census = load("source-census/source-census.json")
    rows = a["diagonal_parity"]["by_checkpoint_and_original_mode"]
    assert a["status"] == "descriptive-complete"
    assert a["score_seal_sha256"] == digest("receipts/score-seal.json")
    assert terminal["score_seal_sha256"] == a["score_seal_sha256"]
    assert terminal["status"] == "sealed-complete" and timing["go"]
    assert a["source_group_count"] == 256 and a["target_token_count"] == 283
    assert not a["confirmatory_generalization"] and not a["raw_rows_exported"]
    assert a["roles_opened_only_after_both_seals_and_parity"] and a["diagonal_parity"]["exact"]
    assert census["fresh_before_geometry"] == 190
    assert census["exact_W16_dispositions"]["eligible"] == 17
    assert census["nested_W32_dispositions"]["eligible"] == 70
    assert census["unchanged_fresh_group_floor"] == 192 and not census["fresh_scope_qualified"]
    assert len(rows) == 7 and all(len(v) == 6 for v in rows.values())
    for checkpoint in rows.values():
        for mode in checkpoint.values():
            assert mode == {"rows": 256, "unequal_raw_arithmetic_rows": 0,
                            "different_greedy_token_hits": 0, "max_abs_word_nll_delta": 0}
    for architecture, cells in a["statistics"]["absolute"].items():
        for metric in ("word_nll", "token_nll", "word_accuracy"):
            scores = {name: value[metric]["point"] for name, value in cells.items()}
            improvement_direction = -1 if metric == "word_accuracy" else 1
            for center, label in (("T", "true"), ("S", "sham")):
                def delta(left, right):
                    return improvement_direction * (scores[center + left] - scores[center + right])

                content_real, content_sham = delta("SR", "RR"), delta("SS", "RS")
                location_real, location_sham = delta("RS", "RR"), delta("SS", "SR")
                contrasts = {
                    "content_at_real_location": content_real,
                    "content_at_sham_location": content_sham,
                    "location_at_real_content": location_real,
                    "location_at_sham_content": location_sham,
                    "content_average": (content_real + content_sham) / 2,
                    "location_average": (location_real + location_sham) / 2,
                    "content_location_interaction": content_real - content_sham,
                }
                for name, expected in contrasts.items():
                    effect = a["statistics"]["contrasts"][f"{label}_center_{name}"][architecture][metric]
                    assert isclose(effect["point"], expected, abs_tol=2e-14), (architecture, metric, name)
    print("Verified sealed E190 source stop, 10,752 exact original scoring rows and aggregate contrasts.")


if __name__ == "__main__":
    verify()
