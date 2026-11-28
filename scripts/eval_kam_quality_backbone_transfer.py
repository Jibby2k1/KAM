#!/usr/bin/env python3
"""Score native-document choices and time fixed attention policies on MLX."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
import numpy as np

from kam_mlx_block_attention import BlockShortlist, fixture_gate
from prepare_kam_quality_backbone_transfer import (
    CONFIG_SHA256, MODEL_REVISION, PROTOCOL, WEIGHT_SHA256, dump, file_sha,
)

POLICIES = ("dense", "protected", "tail256", "tail1024")
WINDOWS = {"protected": 0, "tail256": 256, "tail1024": 1024}
PROFILE_WIDTHS = (2048, 4096, 8192)


class Reader:
    def __init__(self, directory, option_ids):
        assert file_sha(directory / "config.json") == CONFIG_SHA256
        assert file_sha(directory / "model.safetensors") == WEIGHT_SHA256
        self.model, _ = load(directory, tokenizer_config={"trust_remote_code": False})
        self.model.eval()
        self.original = [layer.self_attn for layer in self.model.layers]
        self.shortlisted = [BlockShortlist(layer) for layer in self.original]
        weights = (self.model.model.embed_tokens.weight if self.model.args.tie_word_embeddings
                   else self.model.lm_head.weight)
        self.options = weights[mx.array(option_ids)]
        mx.eval(self.model.parameters(), self.options)

    def install(self, name):
        modules = self.original if name in ("dense", "short") else self.shortlisted
        for layer, module in zip(self.model.layers, modules, strict=True):
            if name in WINDOWS:
                module.tail = WINDOWS[name]
            layer.self_attn = module

    def run(self, tokens):
        hidden = self.model.model(tokens)
        logits = (hidden[0, -1] @ self.options.T).astype(mx.float32)
        mx.eval(logits)
        return logits


def checked_fixture(panel, split):
    manifest_path = panel / f"{split}-manifest.json"
    source_path = panel / f"{split}-inputs.json"
    inputs, manifest = (json.loads(file.read_text()) for file in (source_path, manifest_path))
    assert manifest["protocol"] == PROTOCOL and manifest["split"] == split
    assert manifest["inputs_sha256"] == file_sha(source_path)
    assert [r["id"] for r in inputs["inputs"]] == [r["id"] for r in manifest["selected"]]
    assert all([len(v) for v in x["full"]] == y["lengths"]
               for x, y in zip(inputs["inputs"], manifest["selected"], strict=True))
    return inputs, manifest_path


def score(reader, inputs, policies, start=0):
    for i, row in enumerate(inputs, start=start):
        record = {}
        shift = i % len(policies)
        for name in policies[shift:] + policies[:shift]:
            reader.install(name)
            choices = row["short"] if name == "short" else row["full"]
            result, lengths, elapsed = [], [], []
            for j in range(4):
                tokens = choices[(j + i) % 4]
                mx.synchronize()
                now = perf_counter()
                logits = reader.run(mx.array(tokens)[None])
                elapsed.append((perf_counter() - now) * 1000)
                result.append(logits.tolist())
                lengths.append(len(tokens))
            by_order = [(j - i) % 4 for j in range(4)]
            order = lambda values: [values[j] for j in by_order]
            record[name] = {"logits": order(result), "widths": order(lengths), "elapsed_ms": order(elapsed)}
        yield {"id": row["id"], "policies": record}


def timing(reader, inputs, completed_widths):
    text = [v for question in inputs[:4] for v in question["full"][0]]
    assert len(text) >= 8192
    for width in PROFILE_WIDTHS[completed_widths:]:
        tokens = mx.array(text[:width])[None]
        mx.eval(tokens)
        for name in POLICIES:
            reader.install(name)
            for _ in range(2):
                reader.run(tokens)
        measures = {name: {"wall_ms": [], "incremental_peak_MiB": []} for name in POLICIES}
        for i in range(9):
            start = i % len(POLICIES)
            for name in POLICIES[start:] + POLICIES[:start]:
                reader.install(name)
                mx.synchronize()
                resident = mx.get_active_memory()
                mx.reset_peak_memory()
                clock = perf_counter()
                logits = reader.run(tokens)
                delta = (perf_counter() - clock) * 1000
                peak = max(0, mx.get_peak_memory() - resident) / (1024**2)
                assert bool(mx.isfinite(logits).all().item())
                measures[name]["wall_ms"].append(delta)
                measures[name]["incremental_peak_MiB"].append(peak)
        record = {"width": width, "policies": {
            name: {**state, "p50_ms": float(np.median(state["wall_ms"])),
                   "p95_ms": float(np.quantile(state["wall_ms"], .95)),
                   "max_incremental_peak_MiB": max(state["incremental_peak_MiB"])}
            for name, state in measures.items()}}
        print("profiled input width", width, flush=True)
        yield record


def resume_partial(path, common, inputs, policies):
    if not path.exists():
        return []
    saved = json.loads(path.read_text())
    assert all(saved[key] == value for key, value in common.items())
    rows = saved["records"]
    assert len(rows) <= len(inputs)
    assert [row["id"] for row in rows] == [row["id"] for row in inputs[:len(rows)]]
    assert all(set(row["policies"]) == set(policies) for row in rows)
    return rows


def checkpoint(temporary, partial, value):
    dump(temporary, value)
    temporary.replace(partial)


def main(args):
    mx.set_default_device(mx.Device(mx.gpu))
    receipt = fixture_gate()
    split = "test" if args.phase == "test" else "dev"
    inputs, manifest = checked_fixture(args.panel, split)
    reader = Reader(args.model, inputs["options"])
    common = {"protocol": PROTOCOL, "phase": args.phase, "revision": MODEL_REVISION, "weights_sha256": WEIGHT_SHA256,
              "manifest_sha256": file_sha(manifest), "fixture_max_error": receipt, "mlx": mx.__version__}
    partial = args.output.with_suffix(".partial")
    temporary = args.output.with_suffix(".writing")
    if args.phase == "profile":
        profiles = []
        if partial.exists():
            saved = json.loads(partial.read_text())
            assert all(saved[key] == value for key, value in common.items())
            profiles = saved["profiles"]
            assert tuple(row["width"] for row in profiles) == PROFILE_WIDTHS[:len(profiles)]
        for state in timing(reader, inputs["inputs"], len(profiles)):
            profiles.append(state)
            checkpoint(temporary, partial, {**common, "profiles": profiles})
        partial.replace(args.output)
        return
    if args.phase == "test":
        assert args.gate is not None
        gate = json.loads(args.gate.read_text())
        assert gate["protocol"] == PROTOCOL and gate["gate"]["passed"]
        assert gate["dev_manifest_sha256"] == file_sha(args.panel / "dev-manifest.json")
        common["gate_sha256"] = file_sha(args.gate)
    policies = ("dense", "short") if args.phase == "dev" else POLICIES
    recipes = inputs["inputs"][:1] if args.phase == "smoke" else inputs["inputs"]
    rows = resume_partial(partial, common, recipes, policies)
    for row in score(reader, recipes[len(rows):], policies, start=len(rows)):
        rows.append(row)
        checkpoint(temporary, partial, {**common, "complete": len(rows) == len(recipes), "records": rows})
        elapsed = {name: round(np.median(v["elapsed_ms"])) for name, v in row["policies"].items()}
        print("scored", row["id"], elapsed, flush=True)
    partial.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "dev", "test", "profile"))
    for name in ("model", "panel", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gate", type=Path)
    main(parser.parse_args())
