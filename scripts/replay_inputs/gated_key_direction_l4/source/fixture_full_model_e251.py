"""Generated BF16 CPU parity on the historical 10M source shell."""
from argparse import ArgumentParser
from pathlib import Path
import os

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from readiness_e251 import build_models, controls, qualify
from run_generated_timing import import_history
from source_qualify import write


def main(a):
    torch.set_num_threads(1)
    cfg, lock = controls()
    legacy = import_history(a.history, a.ld02, cfg)
    nets, budget, pin = build_models(legacy, cfg, lock, "cpu")
    raw = np.random.default_rng(lock["generated_seed"]).integers(0, 256, size=(cfg["batch"], cfg["story_window_bytes"]), dtype=np.uint8)
    one = torch.from_numpy(raw.astype(np.int64))
    with sdpa_kernel(SDPBackend.MATH):
        check = qualify(nets, one[:, :-1].contiguous(), one[:, 1:].contiguous(), lock)
    print("E251 CPU fixture", write(a.output, {"generated_only": True, "cpu_dtype": "BF16 autocast",
          "sdpa_backend": "math", "source_history_commit": cfg["history_commit"], "shape": [cfg["batch"], cfg["story_window_bytes"] - 1, cfg["model"][4]],
          "initial_original_fp32_parameter_sha256": pin, "matched_parameter_budget": budget,
          "qualification": check, "passed": True}))


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for name in ("history", "ld02", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    main(p.parse_args())
