"""Replay the native live-token reader with controlled SiLU query edits."""

import argparse
import gzip
import json
import math
import os
import struct
from pathlib import Path

from even_intervention import EvenIntervention


SCHEMA = "kam-live-token-even-development-v1"
ARCHIVE_SHA256 = "baf87f157725def78043a88f993e9ab96c8d9b68ecf4980027ba60116c2a85bf"
SEEDS = (731201, 731211, 731221)
AGES = (64, 256)
MODES = ("stock", "odd", "amplify")
ARM = "top4-silu"
LAYER = 23


def stable_words(value):
    if isinstance(value, float):
        return struct.pack("!d", value)
    if isinstance(value, dict):
        return {key: stable_words(item) for key, item in value.items()}
    if isinstance(value, list):
        return [stable_words(item) for item in value]
    return value


class Dose:
    def __init__(self):
        self.calls = 0
        self.coordinates = {name: [0, 0.0, 0.0, 0.0]
                            for name in ("activation", "projected_branch", "query")}

    def record(self, record):
        if record["unselected_activation_words_exact"] is not True:
            raise ValueError("an unselected transformed activation word changed")
        self.calls += 1
        for name, summary in self.coordinates.items():
            value = record[name]
            summary[0] += value["elements"]
            summary[1] += value["stock_to_odd_l2"] ** 2
            summary[2] += value["issued_from_stock_l2"] ** 2
            summary[3] += value["inner_product"]

    def results(self):
        out = {}
        for name, (count, odd_energy, issued_energy, inner) in self.coordinates.items():
            if count <= 0 or not all(map(math.isfinite, (odd_energy, issued_energy, inner))):
                raise ValueError("missing or nonfinite realized intervention dose")
            scale = math.sqrt(odd_energy * issued_energy)
            out[name] = {"elements": count, "odd_from_stock_rms": math.sqrt(odd_energy / count),
                         "issued_from_stock_rms": math.sqrt(issued_energy / count),
                         "cosine_to_even": inner / scale if scale else None}
        return {"observations": self.calls, "coordinates": out}


def admitted_weights(work, archive, seed, age, device):
    import torch

    from kam_adapter_preservation import digest

    tag = f"{seed}-{ARM}"
    original = archive[f"eval-{tag}"]
    training = archive[f"train-{tag}"]
    prior = original["checkpoints"][str(age)]
    path = work / f"adapter-{tag}-{age}.pt"
    fit, = [item for item in training["history"] if item["step"] == age]
    if digest(path) != prior["adapter_sha256"] or fit["adapter_sha256"] != prior["adapter_sha256"]:
        raise ValueError("checkpoint file differs from the archived fit and score")
    saved = torch.load(path, map_location=device, weights_only=True)
    # Training serialized layer tuples as JSON arrays in the public outcomes.
    actual_identity = json.dumps(saved["identity"], sort_keys=True, allow_nan=False)
    expected_identity = json.dumps(training["identity"], sort_keys=True, allow_nan=False)
    if actual_identity != expected_identity or saved["step"] != age:
        raise ValueError("checkpoint metadata differs from the registered fit")
    return saved["adapter"], prior


def run(args):
    import torch

    from eval_kam_live_token_factorial import measure
    from kam_adapter_preservation import digest, layers_for, load_registered_model, model_identity
    from kam_live_token_factorial import GPU, LiveTokenStack, fingerprint
    from prepare_kam_live_transfer import PROTOCOL

    if args.stage.stat().st_mode & 0o777 != 0o700:
        raise ValueError("the new diagnostic stage must be owner-only")
    if digest(args.archive) != ARCHIVE_SHA256:
        raise ValueError("historic outcome archive commitment differs")
    with gzip.open(args.archive, "rt") as handle:
        archive = json.load(handle)
    if args.admit_only:
        for seed in SEEDS:
            for age in AGES:
                admitted_weights(args.work, archive, seed, age, "cpu")
        print("All six archived checkpoints match both source file pins and serialized metadata", flush=True)
        return
    if torch.cuda.get_device_name() != GPU:
        raise ValueError("native development comparison requires the original RTX PRO 6000")

    tag = f"{args.seed}-{ARM}"
    original = archive[f"eval-{tag}"]
    manifest_path, data_path = args.work / "input-manifest.json", args.work / "inputs.json"
    manifest = json.loads(manifest_path.read_text())
    model_id, revision, _ = model_identity(args.root)
    if (manifest["protocol"] != PROTOCOL or original["input_manifest_sha256"] != digest(manifest_path)
            or manifest["inputs_sha256"] != digest(data_path)
            or (manifest["model"], manifest["revision"]) != (model_id, revision)):
        raise ValueError("development inputs differ from the frozen natural panel")
    data = json.loads(data_path.read_text())

    model, tokenizer = load_registered_model(args.root)
    stack = LiveTokenStack(model, args.seed, ARM)
    slot = layers_for(model).index(LAYER)
    adapter = stack.modules[slot]
    results = {}
    try:
        for age in AGES:
            adapter_state, prior = admitted_weights(args.work, archive, args.seed, age, "cuda")
            stack.modules.load_state_dict(adapter_state, strict=True)
            reference = {key: prior[key] for key in ("pg19", "retrieval")}
            initial = fingerprint(stack.modules.state_dict())
            output = {}
            for mode in MODES:
                dose = Dose()
                experiment = EvenIntervention(adapter, mode, on_audit=dose.record)
                with experiment.installed():
                    observed = measure(model, tokenizer, stack, data)
                if mode == "stock" and stable_words(observed) != stable_words(reference):
                    raise ValueError("the stock intervention hooks did not reproduce original score words")
                if fingerprint(stack.modules.state_dict()) != initial:
                    raise ValueError("an intervention modified checkpoint parameters")
                output[mode] = {"scores": observed, "dose": dose.results()}
                print(f"replayed step {age} mode {mode}", flush=True)
            results[str(age)] = {"adapter_sha256": prior["adapter_sha256"], "modes": output}
    finally:
        stack.close()

    destination = args.stage / f"even-{args.seed}.private.json"
    with destination.open("x") as handle:
        json.dump({"study": SCHEMA, "arm": ARM, "seed": args.seed, "layer": LAYER, "ages": results,
                   "stock_words_exact": True, "job": os.environ.get("SLURM_JOB_ID"),
                   "input_manifest_sha256": digest(manifest_path)}, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "stage", "archive"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--admit-only", action="store_true")
    args = parser.parse_args()
    if not args.admit_only and args.seed is None:
        parser.error("--seed is required for native scoring")
    run(args)


if __name__ == "__main__":
    main()
