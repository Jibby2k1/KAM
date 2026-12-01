"""Check the E155 content manifest and the decision provenance independently."""
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RECEIPTS = ROOT / "receipts"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def hash_lines(path):
    return dict(line.split()[::-1] for line in path.read_text().splitlines())


def main():
    manifest = hash_lines(ROOT / "SHA256SUMS")
    files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
    assert set(manifest) == files - {"SHA256SUMS"}
    assert all(digest(ROOT / name) == want for name, want in manifest.items())
    stage_file = RECEIPTS / "stage-sha256.txt"
    headline, *rest = stage_file.read_bytes().splitlines(keepends=True)
    assert sha256(b"".join(rest)).hexdigest() == headline.decode().split()[0]
    stage = hash_lines(stage_file)
    for name in ("cache_geometry.py", "geometry-aggregate.json", "protocol.json",
                 "runner.py", "shared_table.sbatch"):
        assert stage[name] == digest(ROOT / "source" / name)
    for name, wanted in hash_lines(RECEIPTS / "remote-sha256.txt").items():
        assert digest(RECEIPTS / name) == wanted
    protocol = read(ROOT / "source" / "protocol.json")
    for phase, values in protocol["phase"].items():
        assert stage[f"private-{phase}-inputs.json"] == values["sha256"]
    summary = read(RECEIPTS / "summary.json")
    calibrated = read(RECEIPTS / "commissioning-admission.json")
    audit = read(RECEIPTS / "completion-audit.json")
    assert summary["data_protocol_sha256"] == stage["protocol.json"]
    assert summary["commissioning_admission_sha256"] == digest(RECEIPTS / "commissioning-admission.json")
    assert audit["summary_sha256"] == digest(RECEIPTS / "summary.json")
    assert audit["commissioning_sha256"] == calibrated["commissioning_private_commitment"]
    assert audit["held_sha256"] == summary["held_raw_bits_commitment"]
    assert audit["passed"] and calibrated["approved"] and not calibrated["held_inputs_deserialized"]
    assert read(RECEIPTS / "gpu-generated-check.json")["passed"]
    assert summary["held_tables"] == 48 and summary["no_accuracy_metric_or_labels"]
    assert len(summary["held_route_positions"]) == 16
    assert set(summary["held_route_positions"].values()) == {48}
    for result in summary["numerical_measured"].values():
        assert result["raw_values"] == 6096 and result["views"] == 3048 and result["paired_claims"] == 1524
    same = summary["numerical_measured"]["shared_vs_recompute"]
    assert all(same[k] == 0 for k in ("raw_different", "view_sign_or_tie_changes", "pooled_sign_or_tie_changes"))
    for route, changes in (("full", 92), ("batch", 16)):
        assert summary["numerical_measured"][f"shared_vs_{route}"]["pooled_sign_or_tie_changes"] == changes
    times = summary["time_and_memory"]["contrasts"]["shared_vs_recompute"]["synced_time"]
    assert times["median_speed_or_memory_gain"] >= protocol["timing"]["registered_gain"]
    assert times["paired_95pct_reduction"][0] > 0 and summary["primary_speed_fidelity_gate_passed"]
    rows = (RECEIPTS / "accounting.txt").read_text().splitlines()
    assert rows[0].startswith("53727035|FAILED|00:00:36|joel.harley|1:0|")
    assert rows[1].startswith("53727553|COMPLETED|00:05:20|joel.harley|0:0|")
    assert "gres/gpu=1" in rows[1]
    print("Verified E155 provenance, matched exact parity, speed gate, and distinct baseline limits.")


if __name__ == "__main__":
    main()
