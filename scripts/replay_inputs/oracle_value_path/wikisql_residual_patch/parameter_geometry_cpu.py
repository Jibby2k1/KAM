"""Reproduce frozen adapter parameter geometry on CPU without loading Llama."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Mapping

import torch

from parameter_geometry import FACTORS, LAYERS, digest, load_prior_adapter, summarize_stack


@dataclass(frozen=True)
class CheckpointPins:
    endpoint_file: str
    parent_file: str
    endpoint_parameters: str
    parent_parameters: str


# Publisher-tracked position-train and position-eval entries in
# results/general_benchmarks_evidence_loss/position-training-outcomes.json.gz.
# Archive SHA256: 37645043396f5313945a6faaedd2da3395ebc543dacc4b668d1f8d6427c0c263.
PINS = {
    731201: CheckpointPins(
        endpoint_file="b77731adf8af396e224e9ea54d04a17210d9cc9e9ad22ffdf431ff255db5ff16",
        parent_file="7583054f8ca37b2235ec6e74ee3ee07e4e505f5cefc038aa94d8fbc57bcd2a67",
        endpoint_parameters="c690cff9fc9865648bd5970b7b6e49c3bc332e4cb25873776fecfbecf27cf45f",
        parent_parameters="05a320c24946830b65665fd4bdee2555c538c0422af43bb5c71eab141640102c",
    ),
    731211: CheckpointPins(
        endpoint_file="769708984aa8ae1254383f9980c2abf12c7553ef0752cadb27d6025da8d5f091",
        parent_file="8ee3b7f2d0ddf3e9869596a7eb08b620a66c2db897b1a766d27092fbdd313d4b",
        endpoint_parameters="1093b34e8a342f4fd21a505d49314654a48f1389284c32c1a08bc49b4cf001ac",
        parent_parameters="150ceb975b0d92280728c13d5b97bb490b87407741603ba9a26ef0c3bb11e6f6",
    ),
    731221: CheckpointPins(
        endpoint_file="9304721ba330aa5b91d65abdede8da76bd63080a8f922c2acf7b95fb1acae984",
        parent_file="4968a8d202f11293c2b7667b0c03b34394c40da817fbc841d96e1c7648cf1e19",
        endpoint_parameters="66420ee813c715513416131e806122fbaf45ab22314757e0477789972583c3be",
        parent_parameters="aa81d173e73083dcf521c1411e8357cfc78906371bfb2f204cf698f78ca0c492",
    ),
}
TRAINING_IDENTITY = {
    "protocol": "kam-direct-route-position-training-v1",
    "objective": "endpoint",
    "position_plan_sha256": "c375b7408f20c073264294337b74477be9e450ba517124a46665cb834c971bf6",
    "route_weight": 0.0,
    "steps": 128,
    "parameters": 2_170_880,
    "training_width": 4096,
    "lm_kl": 0.5,
    "peak_lr": 0.00008,
    "endpoint_weight": 0.25,
}
FACTOR_SHAPES = {
    "down": (64, 4096),
    "up": (4096, 64),
    "qkv": (192, 64),
    "out": (64, 64),
    "query_in": (16, 64),
    "query_out": (64, 16),
}


class LinearTopFourSlot:
    silu = torch.tensor(False)
    sparse = torch.tensor(True)


@dataclass(frozen=True)
class AdapterSlots:
    weights: Mapping[str, torch.Tensor]

    def __len__(self):
        return len(LAYERS)

    def __iter__(self):
        return (LinearTopFourSlot() for _ in LAYERS)

    def state_dict(self):
        return self.weights


@dataclass(frozen=True)
class AdapterStack:
    modules: AdapterSlots


def parameter_fingerprint(state):
    """Use the frozen ModuleList key order and original FP32 fingerprint."""
    shapes = {f"{slot}.{factor}.weight": FACTOR_SHAPES[factor]
              for slot in range(len(LAYERS)) for factor in FACTORS}
    if set(state) != set(shapes):
        raise ValueError("Saved adapter keys differ from the frozen stack")
    fingerprint = sha256()
    for name, shape in shapes.items():
        value = state[name]
        if (not torch.is_tensor(value) or value.device.type != "cpu"
                or value.dtype != torch.float32 or tuple(value.shape) != shape):
            raise ValueError(f"Saved parameter has unexpected representation: {name}")
        fingerprint.update(name.encode() + value.detach().contiguous().numpy().tobytes())
    return fingerprint.hexdigest()


@torch.no_grad()
def summarize_checkpoint(source: Path, work: Path, seed: int):
    pins = PINS[seed]
    path = work / f"position-adapter-{seed}-endpoint.pt"
    receipt = json.loads((work / f"position-train-{seed}-endpoint.json").read_text())
    if digest(path) != pins.endpoint_file or receipt["adapter_sha256"] != pins.endpoint_file:
        raise ValueError("Endpoint checkpoint bytes disagree with the frozen receipt")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    expected = TRAINING_IDENTITY | {
        "seed": seed,
        "source_checkpoint_sha256": pins.parent_file,
        "initial_adapter_sha256": pins.parent_parameters,
    }
    if (saved["step"] != expected["steps"] or any(identity.get(k) != v for k, v in expected.items())
            or any(receipt.get(k) != v for k, v in identity.items())
            or receipt["parameter_sha256"] != pins.endpoint_parameters):
        raise ValueError("Endpoint training identity disagrees with the frozen protocol")
    endpoint = saved["adapter"]
    parent, parent_sha = load_prior_adapter(source, seed, identity)
    if (parameter_fingerprint(endpoint) != pins.endpoint_parameters
            or parameter_fingerprint(parent) != pins.parent_parameters):
        raise ValueError("Saved parameter tensors disagree with their frozen fingerprints")
    return summarize_stack(AdapterStack(AdapterSlots(endpoint)), seed=seed,
                           adapter_sha256=pins.endpoint_file, prior_state=parent,
                           prior_adapter_sha256=parent_sha)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original top-four linear training directory")
    parser.add_argument("--work", type=Path, required=True, help="Frozen position-training endpoint directory")
    parser.add_argument("--seed", type=int, choices=tuple(PINS), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New aggregate JSON receipt path")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.threads <= 16:
        parser.error("--threads must be between 1 and 16")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    result = summarize_checkpoint(args.source, args.work, args.seed)
    with args.out.open("x") as handle:
        json.dump(result, handle, allow_nan=False, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
