#!/usr/bin/env python3
"""Check selective response windows on held-out book language modeling."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from kam_adapter_preservation import digest
from kam_answer_abstention_fit import RUNS, load_trained
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import WIDE_TAIL_READERS, WINDOW_PG19_PROTOCOL
from kam_pretrained_adapters import mixed_precision
from prepare_kam_evidence_loss import read

WIDTHS = (4096, 8192)
TAIL_TARGETS = (1024, 256, 32)
OBJECTIVE = "answer_and_abstention"


def score_books(model, data, width):
    out = []
    for book in data["pg19"]:
        nll = {str(target): [] for target in TAIL_TARGETS}
        for window in book["windows"]:
            ids = torch.tensor([window], dtype=torch.long, device="cuda")
            assert ids.shape == (1, width + 1)
            with mixed_precision():
                hidden = model.model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state
                logits = model.lm_head(hidden[:, -max(TAIL_TARGETS):]).squeeze(0).float()
            loss = F.cross_entropy(logits, ids[0, -max(TAIL_TARGETS):], reduction="none")
            assert torch.isfinite(loss).all()
            for target in TAIL_TARGETS:
                nll[str(target)].append(float(loss[-target:].mean()))
        out.append({"id": book["id"], "nll": nll})
    return out


@torch.inference_mode()
def run(root, source, work, index):
    assert torch.cuda.get_device_name() == GPU and RUNS[index][1] == OBJECTIVE
    name, model, stack, attention, fit = load_trained(root, source, work, index)
    manifest = work / "transfer-manifest.json"
    spec = read(manifest)
    cases = [r["id"] for r in spec["pg19"]]
    assert len(cases) == 23
    out = {}
    with attention.installed():
        for width in WIDTHS:
            path = work / f"transfer-{width}.json"
            assert digest(path) == spec["fixture"][str(width)]["sha256"]
            data = read(path)
            assert [r["id"] for r in data["pg19"]] == cases
            stack.context(None, False)
            out[str(width)] = {}
            for mode in WIDE_TAIL_READERS:
                attention.mode = mode
                out[str(width)][mode] = score_books(model, data, width)
    write_json(work / f"response-window-pg19-{name}.json", fit | {"protocol": WINDOW_PG19_PROTOCOL,
        "fit_protocol": fit["protocol"], "pg19_fixture_sha256": digest(manifest),
        "targets": TAIL_TARGETS, "widths": out})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, choices=[i for i,r in enumerate(RUNS) if r[1] == OBJECTIVE])
    args = parser.parse_args()
    run(args.root, args.source, args.work, args.index)
