"""Verify the paired exactness and warm speed decisions from the sealed RTX result."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
PIN = "ab67f5c463e097c57f2e02318ae5ce9fea96130b1ce6ed3d037ca9f1ef606624"


def main():
    assert __debug__
    raw = (ROOT / "aggregate.json").read_bytes()
    assert sha256(raw).hexdigest() == PIN
    data = json.loads(raw)
    assert data["generated_only"] and data["runtime"]["gpu"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert data["protocol_sha256"] == sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest()
    assert data["inherited_e244_source_sha256"] == (ROOT / "E244_SOURCE_PIN.txt").read_text().strip()
    assert set(data["arms"]) == {"identity", "key"}
    verified = {}
    for mode, arm in data["arms"].items():
        blocks = arm["paired_blocks"]
        assert len(blocks) == 6
        savings = []
        for row in blocks:
            ref, graph = row["eager"], row["graph"]
            assert ref["steps"] == graph["steps"] == 32 and ref["labels"] == graph["labels"] == 65536
            assert all(0 < lane["device_s"] <= lane["wall_s"] + .002 for lane in (ref, graph))
            savings.append((ref["wall_s"] - graph["wall_s"]) / ref["wall_s"])
        exact = (
            arm["warm_exact_loss_blocks"] == arm["warm_exact_parameter_optimizer_states"] == 8
            and len(arm["warm_gradient_tensors"]) == 8
            and all(g["exact"] == g["total"] > 0 for g in arm["warm_gradient_tensors"])
            and all(row["last_loss_bits_exact"] and row["parameter_and_optimizer_state_exact"] for row in blocks)
        )
        point = median(savings)
        favorable = sum(x > 0 for x in savings)
        gate = exact and point >= .05 and favorable >= 5
        assert point == arm["median_host_saving"] and favorable == arm["favorable_host_blocks"]
        assert exact is arm["exact_training_trajectory"] and gate is arm["passes_speed_and_exactness"]
        verified[mode] = {"exact_at_checked_steps": exact, "median_host_saving": point, "passed": gate}
    print(json.dumps(verified, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
