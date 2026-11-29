#!/usr/bin/env python3
"""Verify exact BF16 prefix comparisons for the two response window sizes."""
import argparse
from hashlib import sha256
from pathlib import Path

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import TAIL_LAYOUTS
from prepare_kam_evidence_loss import read
from summarize_kam_answer_abstention_fit import GROUNDED, receipts

PROTOCOL = "kam-response-window-device-prefix-parity-v1"
WIDTH, BATCH, HIDDEN, LAYERS = 8192, 4, 4096, 32
WINDOWS = ("32", "256")
COUNT_KEYS = ("earlier_values", "earlier_different", "later_values", "later_different")


def summarize(work):
    choices = {layout: work / folder / "manifest.json" for layout, (folder, _) in TAIL_LAYOUTS.items()}
    key, _, hashes = receipts(work, work / "answer-abstention-fit" / "manifest.json")
    per_layout = {layout: {width: {metric: 0 for metric in COUNT_KEYS} | {"different_response_logits": 0,
                       "response_logit_count": 0} for width in WINDOWS} for layout in TAIL_LAYOUTS}
    for seed in SEEDS:
        path = work / f"response-window-prefix-{seed}-{GROUNDED}.json"
        hashes[path.stem] = digest(path)
        receipt = read(path)
        fit = key[seed, GROUNDED]
        assert receipt["protocol"] == PROTOCOL and receipt["fit_protocol"] == fit["protocol"]
        assert all(receipt[k] == v for k, v in fit.items() if k != "protocol")
        assert (receipt["width"], receipt["batch"]) == (WIDTH, BATCH)
        assert set(receipt["data"]) == set(TAIL_LAYOUTS)
        for layout, row in receipt["data"].items():
            reference = choices[layout]
            assert row["fixture_sha256"] == digest(reference)
            ids = sorted((r["id"] for r in read(reference)["cases"]),
                         key=lambda i: sha256((PROTOCOL + i).encode()).digest())[:BATCH // 2]
            assert row["case_ids"] == ids and set(row["windows"]) == set(WINDOWS)
            for window, data in row["windows"].items():
                out = per_layout[layout][window]
                assert data["response_logit_count"] == 513024 and 0 <= data["different_response_logits"] <= 513024
                for name in ("response_logit_count", "different_response_logits"):
                    out[name] += data[name]
                assert len(data["layerwise"]) == LAYERS
                for layer in data["layerwise"]:
                    n = int(window)
                    assert layer["earlier_values"] == BATCH * (WIDTH - n) * HIDDEN
                    assert layer["later_values"] == BATCH * n * HIDDEN
                    for stem in ("earlier", "later"):
                        assert 0 <= layer[f"{stem}_different"] <= layer[f"{stem}_values"]
                    for metric, value in layer.items():
                        out[metric] += value
    success = all(panel["earlier_different"] == 0 for modes in per_layout.values() for panel in modes.values())
    return {"protocol": PROTOCOL, "prefix_bitwise_gate": success, "layouts": per_layout, "raw_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))
