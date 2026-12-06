"""Gather prefix-only probability summaries and seal labels in a separate file."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPTNeoForCausalLM


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2)+"\n")


@torch.inference_mode()
def inspect(net, data, device, batch=128):
    result = {k: [] for k in ("record_logp", "peak_logp", "observed_logp", "target_logp")}
    def ids(x):
        return torch.as_tensor(x.astype(np.int64), device=device)
    for start in range(0, len(data["x"]), batch):
        sl = slice(start, start+batch)
        x = ids(data["x"][sl])
        h = net.transformer(x, use_cache=False).last_hidden_state[:, -2:]
        logits = net.lm_head(h).float().log_softmax(-1)
        prior, local = logits.unbind(1)
        result["observed_logp"].append(prior.gather(1, x[:, -1:]).squeeze(1).cpu().numpy())
        result["record_logp"].append(local.gather(1, ids(data["bank"][sl, 1, :, 0])).cpu().numpy())
        result["peak_logp"].append(local.max(1).values.cpu().numpy())
        labels = ids(data["y"][sl, None])
        result["target_logp"].append(local.gather(1, labels).squeeze(1).cpu().numpy())
    arrays = {key: np.concatenate(values) for key, values in result.items()}
    assert all(np.isfinite(row).all() for row in arrays.values())
    return arrays


def run(work, model, mode, names, device):
    lock_path = work/"CAPTURE_LOCK.json"
    lock = json.loads(lock_path.read_text())
    assert sha(Path(__file__)) == lock["capture"]
    assert sha(work/"sources.json") == lock["sources"]
    assert all(sha(model/k) == v for k, v in lock["models"][mode].items())
    records = json.loads((work/"sources.json").read_text())["domains"]
    kinds = {"distil": GPT2LMHeadModel, "neo": GPTNeoForCausalLM}
    net = kinds[mode].from_pretrained(model, local_files_only=True, torch_dtype=torch.float32)
    net.to(device).eval()
    for name in names:
        tape = work/f"tape-{name}.npz"
        assert sha(tape) == records[name]["sha256"]
        with np.load(tape) as bundle:
            data = {key: bundle[key] for key in bundle.files}
        assert len(data["x"]) == records[name]["targets"]
        arrays = inspect(net, data, device)
        labels = work/f"labels-{mode}-{name}.npz"
        prefix = work/f"prefix-{mode}-{name}.npz"
        np.savez_compressed(labels, y=data["y"], target_logp=arrays.pop("target_logp"))
        np.savez_compressed(prefix, **arrays)
        write(work/f"receipt-{mode}-{name}.json", dict(
            lock=sha(lock_path), tape=sha(tape), prefix=sha(prefix), labels=sha(labels),
            targets=len(data["x"]), device=str(device),
            torch=str(torch.__version__), hardware=torch.cuda.get_device_name(device) if device.type=="cuda" else str(device),
        ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("mode", choices=("distil", "neo"))
    p.add_argument("names", nargs="+")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.work, a.model, a.mode, a.names, torch.device(a.device))
