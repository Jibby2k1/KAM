"""Verify public-only source, optimizer, and release commitments."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent


def digest(raw):
    return sha256(raw).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


for entry in (ROOT / "RELEASE.sha256").read_text().splitlines():
    expected, name = entry.split()
    assert digest((ROOT / name).read_bytes()) == expected, name

initial = read("receipts/width64-and-timing.json")
followup = read("receipts/width40.json")
assert initial["protocol_sha256"] == digest((ROOT / "PROTOCOL.md").read_bytes())
assert followup["protocol_sha256"] == digest((ROOT / "records40/PROTOCOL.md").read_bytes())
assert initial["source_manifest_sha256"] == followup["source_manifest_sha256"] == digest((ROOT / "SOURCES.sha256").read_bytes())
baseline = (ROOT / "experiment.py").read_bytes()
record40 = baseline.replace(b"CAPS = (4, 8, 16, 32, 64)", b"CAPS = (4, 8, 16, 32, 40)").replace(b"WIDTH = 64", b"WIDTH = 40")
assert initial["code_sha256"]["experiment.py"] == digest(baseline)
assert followup["code_sha256"]["experiment.py"] == digest(record40)
assert initial["code_sha256"]["frontier.cpp"] == followup["code_sha256"]["frontier.cpp"] == digest((ROOT / "frontier.cpp").read_bytes())
assert initial["fixture"] == followup["fixture"] == {"verified_budget_cases": 14214,
    "recurrent_first_occurrences_correct": 2, "recurrent_reference_correct": 3}

original_archive, archive = (phase["archive"] for phase in (initial, followup))
assert original_archive["series_source_sha256"] == archive["series_source_sha256"]
assert original_archive["independently_replayed_source_cells"] == archive["independently_replayed_source_cells"] == 81022
assert not original_archive["admitted"] and original_archive["selected_addresses"] == 0
assert archive["admitted"] and archive["selected_addresses"] == 192 and archive["eight_row_scope_passed"]
assert len(archive["per_series"]) == 6 and all(rows["recorded"] == rows["quarterly"] for rows in archive["per_series"].values())
cap_eight = [rows["recorded"]["8"] for rows in archive["per_series"].values()]
assert all(row["cutoffs"] == row["payload_optimal_numeric"] == 1280 for row in cap_eight)
assert sum(row["payload_optimal_support"] for row in cap_eight) == sum(row["payload_optimal_rows"] for row in cap_eight) == 598
assert sum(row["support_optimal_support"] for row in cap_eight) == 1536
runs = read("receipts/run-starts.json")
assert runs["total_histories"] == 192 and runs["total_retained_rows"] == 598 and runs["max_run_starts"] == 5
assert sum(row["correct_numeric"] for row in runs["per_series"].values()) == 7680

assert initial["timing"]["registration_passed"]
for name, cell in initial["timing"]["cells"].items():
    assert cell["n_inputs"] == 12 and len(cell["paired_ns"]) == 7
    assert all(quadratic > 0 and streaming > 0 for quadratic, streaming in cell["paired_ns"])
    assert cell["median_ratio"] == median(streaming / quadratic for quadratic, streaming in cell["paired_ns"])
    if not name.startswith("128x"):
        assert cell["median_ratio"] <= 0.80
print("Verified the source-capacity stop, 40-record result commitments, 7,680 exact values and paired CPU timing gates.")
