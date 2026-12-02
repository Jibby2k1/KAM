"""E239 read-time key transform crossover at six frozen E229 fit endpoints."""

from argparse import ArgumentParser
from gc import collect
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from fit_common import load_snapshot, make_model, metric, panel, runtime, score
from held_release import fit_release, precheck
from run_fit import shared
from run_generated_timing import canary, cuda_peak, import_history, move, param_pin
from source_qualify import checked, digest, require, write


FIT_SHA = "2c6cf921fb555c91c99513d24b6f4e6848bdb69603fd719123a50bc892525bb9"
CELLS = ("A", "B", "C", "D")


def apply_condition(model, active_layers):
    count = len(model.blocks)
    require(set(active_layers) <= set(range(count)), "unregistered contextual layer")
    for i, layer in enumerate(model.blocks):
        require(not layer.attn.shape_query, "query transform must stay inactive")
        layer.attn.shape_key = i in active_layers


def effects(cells, layers):
    a, b, c, d = (cells[tag] for tag in CELLS)
    values = {
        "trained_system_A_minus_D": a - d,
        "swap_on_at_identity_weights_A_minus_B": a - b,
        "swap_on_at_key_weights_C_minus_D": c - d,
        "trained_weights_gain_with_identity_A_minus_C": a - c,
        "trained_weights_gain_with_key_transform_B_minus_D": b - d,
        "train_read_interaction": (c - d) - (a - b),
    }
    for path in ((a - b) + (b - d), (a - c) + (c - d)):
        require(np.allclose(path, values["trained_system_A_minus_D"], rtol=0, atol=1e-14),
                "crossover decomposition failed")
    for i, row in layers.items():
        values[f"bypass_layer_{i}_minus_D"] = row - d
    return values


def summarize(values, seeds, draws):
    mean_by_story = values.mean(0)
    by_seed = values.mean(1)
    return {
        "fixed_seed_mean": float(mean_by_story.mean()),
        "by_seed": {str(seed): float(value) for seed, value in zip(seeds, by_seed, strict=True)},
        "positive_seed_count": int((by_seed > 0).sum()),
        "story_bootstrap95_fixed_seeds": np.quantile(mean_by_story[draws].mean(1), [.025, .975]).tolist(),
    }


def generated_algebra():
    a = np.array([[3., 2.], [2., 1.]])
    b = a + np.array([[0.4, 0.2], [0.3, 0.1]])
    c = a + np.array([[0.1, 0.2], [0.1, 0.2]])
    d = a - np.array([[0.2, 0.3], [0.4, 0.5]])
    out = effects(dict(zip(CELLS, (a, b, c, d), strict=True)), {0: d + .25})
    assert np.all(out["swap_on_at_identity_weights_A_minus_B"] < 0)
    assert np.all(out["swap_on_at_key_weights_C_minus_D"] > 0)
    assert np.all(out["train_read_interaction"] > 0)
    assert np.allclose(out["bypass_layer_0_minus_D"], .25, rtol=0, atol=1e-15)


def evaluate(net, data, batch):
    torch.cuda.synchronize()
    start = monotonic()
    outcome = score(net, data, "cuda", batch)
    torch.cuda.synchronize()
    return outcome, monotonic() - start


def main(a):
    start = monotonic()
    generated_algebra()
    fit, cfg, source, pins = precheck(a)
    env = runtime(cfg)
    archive = fit_release(a.fit_release, FIT_SHA, pins, source, cfg, fit)
    legacy = import_history(a.history, a.ld02, cfg)
    records = [row for row in archive["ordered_cells"] if row["cell"] in ("identity", "key")]
    end = cfg["fit_steps"]
    states = [a.fit_root / f"seed-{row['seed']}" / row["cell"] / f"checkpoint-{end}.pt" for row in records]
    require(len(records) == 6 and all(digest(path) == row["final_checkpoint_sha256"]
                                     for path, row in zip(states, records, strict=True)),
            "Frozen E229 six-checkpoint crossover roster changed")
    rng = np.random.default_rng(239331)
    generated = rng.integers(0, 256, size=(cfg["batch"], cfg["story_window_bytes"]), dtype=np.uint8)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        net, opt, _ = make_model(legacy, cfg, "key", cfg["seeds"][0])
        probe = canary(net, move(generated)[0], "key", cfg)
        projections = net.blocks[0].attn
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.zeros((cfg["batch"], 128, net.config.d_model), device="cuda")
            x[:, :, 0] = 1
            q, k, v = projections.projections(x)
            _, shaped, _ = projections.conditioned(q, k, v)
            require(not torch.equal(k, shaped), "generated test did not activate directional conditioning")
            apply_condition(net, [])
            require(torch.equal(k, projections.conditioned(q, k, v)[1]), "generated all-bypass changed keys")
        del net, opt, projections, q, k, v, shaped, x
        collect()
        torch.cuda.empty_cache()

        dev = source["fresh_role_counts_and_commits"]["development"]
        data = panel(a.source_receipt.parent / "fit-only-private" / "development.npy",
                     dev["private_numpy_file_sha256"], dev["ordered_uint8_rows_sha256"], cfg["stories_per_panel"])
        by_seed = {str(seed): {} for seed in cfg["seeds"]}
        audit = {}
        labels_per_story = cfg["story_window_bytes"] - 1
        cap = cfg["timing"]["peak_allocated_or_reserved_bytes"]
        for path, row in zip(states, records, strict=True):
            require(monotonic() - start < 240, "application time ceiling")
            torch.cuda.reset_peak_memory_stats()
            seed, cell = row["seed"], row["cell"]
            net, opt, init = make_model(legacy, cfg, cell, seed)
            require(init == row["initial_tensor_sha256"], "E229 model construction altered")
            load_snapshot(path, net, opt, seed, cell, end, row["pins"], row["final_prefix_sha256"],
                          row["final_checkpoint_sha256"], "cuda")
            params = param_pin(net)
            layers = set(range(len(net.blocks)))
            controls = layers if cell == "key" else set()
            tag, swapped = ("D", "C") if cell == "key" else ("A", "B")
            original, elapsed = evaluate(net, data, cfg["batch"])
            target = row["development_curve"][-1]
            exact = metric(*original, labels_per_story)
            require(all(target[k] == v for k, v in exact.items()), "original development aggregate was not exact")
            by_seed[str(seed)][tag] = original
            apply_condition(net, layers - controls)
            by_seed[str(seed)][swapped], switched_s = evaluate(net, data, cfg["batch"])
            if cell == "key":
                for i in sorted(layers):
                    apply_condition(net, layers - {i})
                    by_seed[str(seed)][str(i)], _ = evaluate(net, data, cfg["batch"])
            apply_condition(net, controls)
            repeated, repeat_s = evaluate(net, data, cfg["batch"])
            require(all(np.array_equal(a, b) for a, b in zip(original, repeated, strict=True))
                    and param_pin(net) == params, "state or exact original scores changed after interventions")
            peak = cuda_peak()
            require(max(peak.values()) <= cap, "E229 allocator ceiling exceeded")
            audit[row["tag"]] = {"baseline_exact": True, "original_repeat_per_story_exact": True,
                                 "input_parameter_bits_unchanged": True, "forward_wall_s": [elapsed, switched_s, repeat_s],
                                 "peak": peak}
            del net, opt
            collect()
            torch.cuda.empty_cache()
    extras = sorted(set(by_seed[str(cfg["seeds"][0])]) - set(CELLS), key=int)
    require(all(set(row) == {*CELLS, *extras} for row in by_seed.values()), "incomplete crossover")
    absolute = {seed: {tag: metric(*values, labels_per_story) for tag, values in data.items()}
                for seed, data in by_seed.items()}
    arrays = {tag: np.stack([row[tag][0] for row in by_seed.values()]) / labels_per_story for tag in (*CELLS, *extras)}
    indices = rng.integers(0, cfg["stories_per_panel"], size=(8192, cfg["stories_per_panel"]))
    estimates = {label: summarize(values, cfg["seeds"], indices)
                 for label, values in effects({tag: arrays[tag] for tag in CELLS}, {tag: arrays[tag] for tag in extras}).items()}
    result = {
        "study": "kam-e239-fixed-tinystories-key-crossover", "scope": "reused-E229-development-only",
        "protocol_sha256": digest(Path(__file__).with_name("PROTOCOL.md")), "fit_release_sha256": FIT_SHA,
        "held_opened": False, "cases": cfg["stories_per_panel"], "labels_per_case": labels_per_story,
        "frozen_states": audit, "crossed_and_layerwise_metrics": absolute, "nll_effects": estimates,
        "runtime": env, "generated_guard": probe, "no_native_rows_or_checkpoints_exported": True,
        "bootstrap_seed": 239331, "bootstrap_draws": 8192, "elapsed_s": monotonic() - start,
    }
    require(result["elapsed_s"] < 240, "application time ceiling")
    print(write(a.output, result))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    shared(p)
    for name in ("fit-release", "fit-root", "history", "ld02", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    main(p.parse_args())
