"""Generated-only checks for E160 data and outcome code without a Llama checkpoint."""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from sys import argv

import numpy as np
import torch
from torch import nn

from kam_pretrained_adapters import ResidualAdapter
import runner
from materialize import occupied_token_windows, text_hash


@contextmanager
def cpu_bf16():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        yield


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(28, 48)
        self.adapter = ResidualAdapter(48, "kam", 71043)
        self.adapter.keys.zero_()
        with torch.no_grad():
            self.adapter.up.weight.normal_(0, .003)

    def forward(self, input_ids, *, use_cache):
        assert use_cache is False
        state = self.embedding(input_ids).to(torch.bfloat16)
        return SimpleNamespace(last_hidden_state=self.adapter(state))


def main(path):
    torch.manual_seed(891371)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runner.mixed_precision = cpu_bf16
    spec = runner.read(runner.PROTOCOL_PATH)
    narrow = {**spec, "width": 12}
    body = TinyBackbone()
    model = SimpleNamespace(model=body, lm_head=nn.Linear(48, 28, bias=False))
    stack = SimpleNamespace(modules=[body.adapter])
    panel = torch.randint(28, (8, narrow["width"] + 1))
    a, val, original, _ = runner.score(model, stack, panel, narrow, audit=True)
    b, value, edited, _ = runner.score(model, stack, panel, narrow, audit=True)
    assert a == b and np.array_equal(val, value)
    assert a["fourth_fifth_ties"] == a["routed_rows"] == a["targets"] == 96
    delta = runner.route_comparison(original, edited)
    assert delta["rows"] == 96 and not any(v for k, v in delta.items() if k != "rows")
    for seed in spec["seeds"]:
        order, _ = runner.schedule(spec, seed)
        assert order.shape == (64, 4) and sorted(order.flatten()) == list(range(256))
    assert np.isclose(runner.lr(spec, 1), 1e-5) and np.isclose(runner.lr(spec, 64), 8e-6)
    assert runner.passes(runner.stats(np.full((3,96),.031), spec), .01, 2)
    assert not runner.passes(runner.stats(np.zeros((3,96)), spec), .01, 2)
    bank = [np.array([[3,4,5],[5,1,2]], dtype="uint32")]
    tape = {"fake_anchor": np.array([8,7,3,4,5,1,2])}
    assert occupied_token_windows(bank, tape) == 2
    assert text_hash("HELLO\nWorld".encode()) == text_hash(" hello WORLD ".encode())
    job = {"one_thread_generated_only": True, "source_exposure_overlap_fixture": 2, "exact_ties_tested": 96,
           "native_route_and_bf16_logits_replayed_exactly": True, "seed_schedules_exact": 3,
           "crossed_bootstrap_gate_checks": 2, "untouched_or_trained_model_forwards": 0,
           "held_text_or_scores_opened": 0, "gpu_forwards": 0, "torch": str(torch.__version__)}
    with path.open("x") as f:
        json.dump(job, f, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main(Path(argv[1]))
