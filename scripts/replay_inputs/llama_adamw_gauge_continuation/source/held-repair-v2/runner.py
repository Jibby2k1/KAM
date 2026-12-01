"""E160 matched native Llama continuation. Held scoring needs a separate three-seed seal."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import file_digest, sha256
import json
from math import cos, pi
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from gauge import GaugeAdamW, displacement, set_tensors, update_geometry
from kam_adapter_preservation import layers_for, load_registered_model
from kam.memory.routers import pairwise_scores
from kam_pretrained_adapters import AdapterStack, mixed_precision
from train_kam_adapter_preservation import losses

ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "protocol.json"
ANCHORS_PATH = ROOT / "anchors.json"
SEAL_NAME = "fit-group-seal.json"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def write(path, value):
    content = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with path.open("x") as out:
        out.write(content)


def tensor_digest(h, tensor):
    raw = tensor.detach().contiguous().cpu()
    h.update(str((raw.dtype, list(raw.shape))).encode())
    h.update(raw.view(torch.uint8).numpy().tobytes())


def state_pins(run):
    weights, moments = sha256(), sha256()
    for value in run.unscaled_state():
        tensor_digest(weights, value)
    for slots in run.unscaled_moments():
        for item in slots:
            tensor_digest(moments, item.reshape(-1))
    return {"unscaled_model": weights.hexdigest(), "unscaled_adamw": moments.hexdigest()}


def prep(args):
    spec = read(PROTOCOL_PATH)
    seal = read(args.data / "data-seal.json")
    assert seal["protocol_sha256"] == sha(PROTOCOL_PATH)
    assert seal["panels"].keys() == spec["panels"].keys()
    assert seal["fit_development_held_books_pairwise_disjoint"] is True
    assert seal["cross_split_exact_windows"] == 0 and seal["cross_split_normalized_books"] == 0
    assert seal["anchor_tape_audit_pending"] is False and seal["prior_verified_token_interval_overlaps"] == 0
    assert seal["panels"]["fit"]["distinct_books"] >= spec["minimum_training_books"]
    assert seal["source_window_overlap_with_anchor_fit"] == 0
    for name, n in spec["panels"].items():
        assert seal["panels"][name]["rows"] == n
    assert seal["panels"]["development"]["distinct_books"] == spec["panels"]["development"]
    assert seal["panels"]["held"]["distinct_books"] == spec["panels"]["held"]
    return spec, seal


def load_panel(root, seal, spec, name, device):
    file = root / f"{name}.npy"
    assert sha(file) == seal["panels"][name]["sha256"]
    values = np.load(file, allow_pickle=False)
    assert values.shape == (spec["panels"][name], spec["width"] + 1)
    assert values.dtype == np.dtype("<u4") and values.max() < 128256
    return torch.from_numpy(values.astype(np.int64)).to(device)


def verified_model(args, spec):
    declared = read(ANCHORS_PATH)["anchors"]
    originals = {v["registered_training"]["model_fingerprints"] for v in declared.values()}
    assert len(originals) == 1
    fingerprints, = originals
    assert fingerprints == (args.model / "model-sha256.txt").read_text()
    assert (args.model / "model-origin.txt").read_text().splitlines() == [spec["model"], spec["revision"]]
    for row in fingerprints.splitlines():
        digest, name = row.split()
        assert sha(args.model / "model" / name) == digest
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == spec["expected_cuda_gpu"]
    assert str(torch.__version__) == spec["expected_torch"] and torch.cuda.is_bf16_supported()
    torch.use_deterministic_algorithms(spec["deterministic_algorithms"])
    torch.set_float32_matmul_precision(spec["matmul_precision"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    model, _ = load_registered_model(args.model)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert str(model.dtype) == "torch.bfloat16" and model.config._attn_implementation == "sdpa"
    return model


def load_parent(root, spec, seed, arm):
    row = read(ANCHORS_PATH)["anchors"][f"{seed}-{arm}"]
    origin = row["registered_training"]
    assert (origin["seed"], origin["arm"], origin["new_trainable_parameters"]) == (
        seed, arm, spec["trainable_per_adapter_stack"])
    f = root / row["snapshot_relative_path"]
    assert sha(f) == row["snapshot_sha256"]
    value = torch.load(f, weights_only=True, map_location="cpu")
    assert set(value) == {"step", "adapter", "optimizer", "cuda_rng", "cpu_rng"}
    assert value["step"] == spec["parent_snapshot_step"]
    group, = value["optimizer"]["param_groups"]
    assert (list(group["betas"]), group["eps"], group["weight_decay"]) == ([.9, .999], 1e-8, .01)
    assert {float(p["step"]) for p in value["optimizer"]["state"].values()} == {256}
    return value, row["snapshot_sha256"]


def schedule(spec, seed):
    n = spec["panels"]["fit"]
    order = np.random.default_rng(seed + 1915783).permutation(n).astype("<i8")
    assert n == spec["ages"][-1] * spec["batch"]
    return order.reshape(-1, spec["batch"]), sha256(order.tobytes()).hexdigest()


def lr(spec, step):
    warm = spec["warm_updates"]
    base = spec["peak_lr"]
    if step <= warm:
        return base * step / warm
    fraction = (step - warm) / (spec["ages"][-1] - warm)
    return base * (.1 + .45 * (1 + cos(pi * fraction)))


class Pace:
    def __init__(self, budget):
        self.start = monotonic()
        self.limit = budget

    def guard(self):
        if monotonic() - self.start > self.limit:
            raise RuntimeError("E160 allocation guard reached before final artifact seal")


class RouteCapture:
    """Precompute an audit-only fifth score using the native key dtype and autocast context."""
    def __init__(self, stack):
        self.site_ids = []
        self.site_ties = []
        self.native_scores_exact = True
        self.handles = []
        if stack is not None:
            self.handles.extend(layer.router.register_forward_hook(self.hook)
                                for layer in stack.modules if layer.arm == "kam")

    def hook(self, module, args, result):
        query, keys = args
        scores = pairwise_scores(query, keys, module.metric)
        first_five = scores.topk(5, dim=-1).values
        self.native_scores_exact &= torch.equal(result.scores, first_five[:, :4])
        self.site_ids.append(result.indices.detach().cpu())
        self.site_ties.append((first_five[:, 3] == first_five[:, 4]).detach().cpu())

    def close(self):
        for handle in self.handles:
            handle.remove()


@torch.inference_mode()
def score(model, stack, panel, spec, *, audit=False, retain_log_p=False, full_raw_probe=False):
    h, picked = sha256(), sha256()
    negative_zero = positive_zero = 0
    losses_by_source, correct_by_source, route_ids, route_ties, logps = [], [], [], [], []
    for tokens in panel.split(spec["batch"]):
        capture = RouteCapture(stack if audit else None)
        try:
            with mixed_precision():
                hidden = model.model(input_ids=tokens[:, :-1], use_cache=False).last_hidden_state
                logits = model.lm_head(hidden)
        finally:
            capture.close()
        if audit:
            assert logits.dtype == torch.bfloat16 and capture.native_scores_exact
            sample = logits if full_raw_probe else logits[:, [0, spec["width"] - 1], :]
            tensor_digest(h, sample)
            zeros = sample == 0
            signs = torch.signbit(sample)
            negative_zero += int((zeros & signs).sum())
            positive_zero += int((zeros & ~signs).sum())
            route_ids.extend(capture.site_ids)
            route_ties.extend(capture.site_ties)
        labels = tokens[:, 1:]
        if audit:
            tensor_digest(picked, logits.gather(-1, labels.unsqueeze(-1)))
        ce = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction="none")
        losses_by_source.extend(ce.reshape_as(labels).mean(1).tolist())
        correct_by_source.extend((logits.argmax(-1) == labels).float().mean(1).tolist())
        if retain_log_p:
            logps.append(logits.float().log_softmax(-1).cpu())
    nll = float(np.mean(losses_by_source))
    stats = {"nll": nll, "perplexity": float(np.exp(nll)),
             "accuracy": float(np.mean(correct_by_source)), "targets": int(len(panel) * spec["width"])}
    if audit:
        route_hash, tie_hash = sha256(), sha256()
        for ids, ties in zip(route_ids, route_ties, strict=True):
            tensor_digest(route_hash, ids)
            tensor_digest(tie_hash, ties)
        stats.update({"raw_bf16_logits_sha256": h.hexdigest(),
                      "all_target_bf16_logits_sha256": picked.hexdigest(),
                      "full_vocab_all_positions": full_raw_probe,
                      "ordered_routes_sha256": route_hash.hexdigest(),
                      "tie_positions_sha256": tie_hash.hexdigest(),
                      "positive_zero_logits": positive_zero, "negative_zero_logits": negative_zero,
                      "fourth_fifth_ties": sum(int(x.sum()) for x in route_ties),
                      "routed_rows": sum(len(x) for x in route_ids)})
    return stats, np.asarray(losses_by_source, dtype=np.float64), (route_ids, route_ties), logps


def step(model, stack, updater, tokens, spec, index):
    updater.zero_grad()
    ce, kl = losses(model, stack, tokens, spec["forward_kl"], (index - 1) % 4)
    (ce + spec["forward_kl"] * kl).backward()
    norm, factor = updater.step(lr(spec, index), max_norm=spec["clip_max"])
    return ce.detach(), kl.detach(), norm, factor


def fit_mode(model, anchor, arm, seed, mode, panels, orders, output, spec, pace):
    stack = AdapterStack(model, arm, seed=seed, layers=layers_for(model))
    try:
        stack.modules.load_state_dict(anchor["adapter"], strict=True)
        assert sum(p.numel() for p in stack.modules.parameters()) == spec["trainable_per_adapter_stack"]
        updater = GaugeAdamW(stack.modules, anchor["optimizer"], mode,
                             native_fused=True, expected_step=spec["parent_snapshot_step"])
        generated, fit, development = panels
        baseline_generated, _, _, _ = score(model, stack, generated, spec, audit=True, full_raw_probe=True)
        baseline_dev, _, _, _ = score(model, stack, development[:1], spec, audit=True, full_raw_probe=True)
        score_table, route_table = {}, {}
        scoring_s = monotonic()
        sc, _, route_table["0"], _ = score(model, stack, development, spec, audit=True)
        score_table["0"] = {**sc, **state_pins(updater)}
        scoring_s = monotonic() - scoring_s
        canonical_start = tuple(p.clone() for p in updater.unscaled_state())
        first_update = None
        fit_wall = 0.0
        dispatch_steps = set(spec["ages"][1:])
        torch.cuda.reset_peak_memory_stats()
        baseline_alloc = torch.cuda.memory_allocated()
        for i, order in enumerate(orders, 1):
            pace.guard()
            torch.cuda.synchronize()
            start = monotonic()
            details = step(model, stack, updater, fit[order], spec, i)
            torch.cuda.synchronize()
            fit_wall += monotonic() - start
            if i in dispatch_steps:
                record_started = monotonic()
                loss_record = dict(zip(("ce", "kl", "unclipped_norm", "clip_factor"),
                                       (float(x) for x in details), strict=True))
                sc, _, route_table[str(i)], _ = score(model, stack, development, spec, audit=True)
                score_table[str(i)] = {**sc, **state_pins(updater), **loss_record}
                if i == 1:
                    first_update = displacement(canonical_start, updater.unscaled_state())
                    score_table[str(i)]["first_state_group_geometry"] = {
                        name: {"canonical_parameter_l2": float(p.norm()), "canonical_update_l2": float(dw.norm()),
                               "canonical_moment_1_l2": float(m.norm()), "canonical_moment_2_l2": float(v.norm())}
                        for name, p, dw, (_, m, v) in zip(updater.scales, canonical_start, first_update,
                                                          updater.unscaled_moments(), strict=True)}
                scoring_s += monotonic() - record_started
        save = output / f"{arm}-{mode}.pt"
        torch.save({"model": stack.modules.state_dict(), "optimizer": updater.optimizer.state_dict(),
                    "coordinate_scales": dict(updater.scales), "mode": mode,
                    "seed": seed, "architecture": arm, "age": len(orders)}, save)
        report = {"scores": score_table, "initial_generated": baseline_generated,
                  "initial_development_full_logits": baseline_dev, "fit_sync_s": fit_wall, "scoring_and_audit_s": scoring_s,
                  "peak_added_allocated_b": torch.cuda.max_memory_allocated() - baseline_alloc,
                  "checkpoint_sha256": sha(save)}
        assert first_update is not None
        return report, first_update, route_table
    finally:
        stack.close()


def log_kls(reference, candidate):
    total = sum(float((x.exp() * (x - y)).sum(-1).sum())
                for x, y in zip(reference, candidate, strict=True))
    return total / sum(x.shape[0] * x.shape[1] for x in reference)


def route_comparison(reference, candidate):
    reference_ids, reference_ties = reference
    candidate_ids, candidate_ties = candidate
    counts = {"rows": 0, "ordered_changed": 0, "set_changed": 0,
              "changed_at_reference_tie": 0, "changed_at_either_tie": 0, "ties_changed": 0}
    for a, b, a_ties, b_ties in zip(reference_ids, candidate_ids, reference_ties, candidate_ties, strict=True):
        changed = (a != b).any(-1)
        counts["rows"] += len(a)
        counts["ordered_changed"] += int(changed.sum())
        counts["set_changed"] += int((a.sort(-1).values != b.sort(-1).values).any(-1).sum())
        counts["changed_at_reference_tie"] += int((changed & a_ties).sum())
        counts["changed_at_either_tie"] += int((changed & (a_ties | b_ties)).sum())
        counts["ties_changed"] += int((a_ties != b_ties).sum())
    return counts


@torch.no_grad()
def matched_first_edit(model, anchor, arm, seed, dev, spec, left, right):
    matched, info = update_geometry(left, right)
    stack = AdapterStack(model, arm, seed=seed, layers=layers_for(model))
    try:
        stack.modules.load_state_dict(anchor["adapter"], strict=True)
        p = tuple(stack.modules.named_parameters())
        original = tuple(value.detach().clone() for _, value in p)
        identity = {name: 1.0 for name, _ in p}
        probe = dev[:1].contiguous()
        base, _, base_routes, base_p = score(model, stack, probe, spec, audit=True, retain_log_p=True)
        info["probe_targets"] = base["targets"]
        for label, delta in (("reference", left), ("shifted", right), ("matched_shifted", matched)):
            set_tensors(p, (x + y for x, y in zip(original, delta, strict=True)), identity)
            stats, _, routes, logp = score(model, stack, probe, spec, audit=True, retain_log_p=True)
            info[label] = {"nll_change": stats["nll"] - base["nll"],
                           "forward_kl": log_kls(base_p, logp),
                           "route_comparison": route_comparison(base_routes, routes)}
            del logp
        return info
    finally:
        stack.close()


def compare_fidelity(reports, modes):
    core = ("raw_bf16_logits_sha256", "all_target_bf16_logits_sha256", "ordered_routes_sha256", "tie_positions_sha256",
            "fourth_fifth_ties", "routed_rows", "positive_zero_logits", "negative_zero_logits")
    weights = core + ("unscaled_model", "unscaled_adamw")
    ref = reports["reference"]
    fixtures = ("initial_generated", "initial_development_full_logits")
    origin = all(all(ref[fixture][k] == reports[m][fixture][k] for fixture in fixtures for k in core)
                 and all(ref["scores"]["0"][k] == reports[m]["scores"]["0"][k] for k in weights)
                 for m in modes)
    parity = {}
    for mode in ("reference-canonical", "shifted-canonical", "native-commission-repeat"):
        record = reports.get(mode)
        if record:
            parity[mode] = {age: all(ref["scores"][age][k] == row[k] for k in weights)
                            for age, row in record["scores"].items() if age in ref["scores"]}
    return origin, parity


def fit(args):
    spec, seal = prep(args)
    assert args.seed in spec["seeds"]
    pace = Pace(spec["elapsed_s"]["fit_guard"])
    assert not (args.data / "held.npy").exists(), "fit phase must have no held tensor file"
    assert not (args.data / "retention.npy").exists(), "fit phase receives only train/development"
    output = args.work / f"seed-{args.seed}"
    output.mkdir(mode=0o700)
    model = verified_model(args, spec)
    train = load_panel(args.data, seal, spec, "fit", "cuda")
    full_dev = load_panel(args.data, seal, spec, "development", "cuda")
    dev, diagnostic_dev = full_dev[:-4], full_dev[-4:]
    order, order_pin = schedule(spec, args.seed)
    order = torch.from_numpy(order).cuda()
    gen=torch.Generator(device="cpu").manual_seed(909125)
    fixture = torch.randint(128000, (spec["batch"], spec["width"] + 1), generator=gen).cuda()
    report = {}
    task_order = [(arm, mode) for arm in spec["architectures"] for mode in spec["modes"]]
    shuffled = np.random.default_rng(25701 + args.seed).permutation(len(task_order))
    first, traces = {}, {}
    anchors = {arm: load_parent(args.parent, spec, args.seed, arm) for arm in spec["architectures"]}
    for arm in spec["architectures"]:
        report[arm] = {"snapshot_sha256": anchors[arm][1], "modes": {}}
    commission = output / "commission"
    commission.mkdir(mode=0o700)
    tiny_spec = {**spec, "ages": [0, 1, spec["ages"][-1]]}
    commissioning = []
    for arm in spec["architectures"]:
        anchor, _ = anchors[arm]
        test_reports = {}
        for mode in spec["modes"] + ["native-commission-repeat"]:
            core = "reference" if mode == "native-commission-repeat" else mode
            destination = commission / f"{arm}-{mode}"
            destination.mkdir(mode=0o700)
            started = monotonic()
            item, _, _ = fit_mode(model, anchor, arm, args.seed, core, (fixture, train, dev[:4]), order[:1],
                               destination, tiny_spec, pace)
            commissioning.append((monotonic() - started, item["fit_sync_s"], item["scoring_and_audit_s"]))
            test_reports[mode] = item
        origin, parity = compare_fidelity(test_reports, spec["modes"])
        report[arm]["commissioning"] = {"origin": origin, "parity": parity}
        assert origin and all(all(ages.values()) for ages in parity.values())
        assert torch.cuda.max_memory_allocated() <= 80 * 2**30
    startup, max_update, max_probe = map(max, zip(*commissioning, strict=True))
    remaining = len(task_order) * (64 * max_update + 18 * max_probe + startup)
    projected = monotonic() - pace.start + spec["elapsed_s"]["slack"] * remaining + 90
    assert projected <= pace.limit, "maximum observed commissioning work exceeded 28-minute fit guard"
    for i in shuffled:
        arm, mode = task_order[i]
        anchor, _ = anchors[arm]
        record, delta, route_table = fit_mode(model, anchor, arm, args.seed, mode, (fixture, train, dev), order,
                                 output, spec, pace)
        first[arm, mode] = delta
        traces[arm, mode] = route_table
        report[arm]["modes"][mode] = record
    for arm in spec["architectures"]:
        anchor, _ = anchors[arm]
        record = report[arm]
        origin, parity = compare_fidelity(record["modes"], spec["modes"])
        assert origin
        record["fidelity"] = {"origin": origin, "canonical_trajectory": parity}
        record["paired_route_census_by_age"] = {mode: {age: route_comparison(base, traces[arm, mode][age])
                                                        for age, base in traces[arm, "reference"].items()}
                                                   for mode in spec["modes"] if mode != "reference"}
        record["matched_first_update"] = matched_first_edit(model, anchor, arm, args.seed, diagnostic_dev,
                           spec, first[arm, "reference"], first[arm, "shifted-native"])
    write(output / "fit-receipt.json", {"seed": args.seed, "job_id": args.job_id, "phase": "fit-development-only",
          "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
          "protocol_sha256": sha(PROTOCOL_PATH), "anchors_sha256": sha(ANCHORS_PATH),
          "data_seal_sha256": sha(args.data / "data-seal.json"), "train_schedule_sha256": order_pin,
          "fit_order": [task_order[i] for i in shuffled], "arms": report,
          "projected_seed_gpu_s": projected, "held_inputs_opened": False, "program_s": monotonic() - pace.start})


def seal_group(args):
    spec, _ = prep(args)
    pins, gains = {}, defaultdict(list)
    for seed in spec["seeds"]:
        home = args.work / f"seed-{seed}"
        path = home / "fit-receipt.json"
        row = read(path)
        assert row["seed"] == seed and not row["held_inputs_opened"]
        assert row["protocol_sha256"] == sha(PROTOCOL_PATH)
        assert row["anchors_sha256"] == sha(ANCHORS_PATH)
        assert row["data_seal_sha256"] == sha(args.data / "data-seal.json")
        assert row["device"] == spec["expected_cuda_gpu"] and row["torch"] == spec["expected_torch"]
        cid = {}
        for arm, values in row["arms"].items():
            core = values["modes"]["reference"]["scores"]
            gains[arm].append(core["0"]["nll"] - core["64"]["nll"])
            assert values["fidelity"]["origin"] is True
            for mode, data in values["modes"].items():
                f = home / f"{arm}-{mode}.pt"
                assert sha(f) == data["checkpoint_sha256"]
                cid[f"{arm}-{mode}"] = data["checkpoint_sha256"]
        assert len(cid) == len(spec["modes"]) * len(spec["architectures"])
        pins[str(seed)] = {"fit_receipt_sha256": sha(path), "checkpoints": cid}
    pass_gate = all(np.mean(v) >= spec["gates"]["reference_dev_minimum"] and
                    sum(x > 0 for x in v) >= spec["gates"]["minimum_favorable_seeds"] for v in gains.values())
    write(args.work / SEAL_NAME, {"phase": "sealed-before-held", "data_seal_sha256": sha(args.data / "data-seal.json"),
          "protocol_sha256": sha(PROTOCOL_PATH), "checkpoint_pins": pins,
          "reference_development_gains": gains, "competence_passed": pass_gate})


def stats(values, spec):
    assert values.shape == (len(spec["seeds"]), spec["panels"]["held"])
    rng = np.random.default_rng(spec["gates"]["bootstrap_seed"])
    n, w = values.shape
    drawn = []
    total = spec["gates"]["paired_bootstrap_draws"]
    for _ in range(total // 128):
        seeds = rng.integers(0, n, (128, n))
        books = rng.integers(0, w, (128, w))
        drawn.extend(values[seeds[:, :, None], books[:, None, :]].mean((1, 2)))
    band = list(np.quantile(drawn, [.025, .975]))
    return {"mean": float(values.mean()), "paired_ci95": band, "delta_per_seed": list(values.mean(1))}


def passes(record, threshold, min_seeds):
    star, (lo, hi) = record["mean"], record["paired_ci95"]
    agree = sum(d * star > 0 for d in record["delta_per_seed"])
    return bool(abs(star) >= threshold and (lo > 0 or hi < 0) and agree >= min_seeds)


def held(args):
    spec, seal = prep(args)
    fate = args.work / SEAL_NAME
    group = read(fate)
    assert group["competence_passed"] is True and group["phase"] == "sealed-before-held"
    assert group["protocol_sha256"] == sha(PROTOCOL_PATH)
    assert group["data_seal_sha256"] == sha(args.data / "data-seal.json")
    assert set(group["checkpoint_pins"]) == set(map(str, spec["seeds"]))
    for key, entry in group["checkpoint_pins"].items():
        home = args.work / f"seed-{key}"
        assert entry["fit_receipt_sha256"] == sha(home / "fit-receipt.json")
        for label, expected in entry["checkpoints"].items():
            assert expected == sha(home / f"{label}.pt")
    pace = Pace(spec["elapsed_s"]["held_guard"])
    model = verified_model(args, spec)
    dev = load_panel(args.data, seal, spec, "retention", "cuda")
    t0 = monotonic()
    score(model, None, dev[:4], spec, audit=True)
    torch.cuda.synchronize()
    assert monotonic() - pace.start + spec["elapsed_s"]["slack"] * (monotonic() - t0) * 31 * 32 + 90 <= pace.limit
    kept = load_panel(args.data, seal, spec, "held", "cuda")
    absolute = {"untouched": {"held": score(model, None, kept, spec)[0],
                              "retention": score(model, None, dev, spec)[0]}}
    losses_by_mode = {arm: defaultdict(list) for arm in spec["architectures"]}
    for seed in spec["seeds"]:
        for arm in spec["architectures"]:
            checkpoint, _ = load_parent(args.parent, spec, seed, arm)
            stack = AdapterStack(model, arm, seed=seed, layers=layers_for(model))
            try:
                for mode in ("frozen", *spec["modes"]):
                    pace.guard()
                    if mode == "frozen":
                        model_state = checkpoint["adapter"]
                    else:
                        path = args.work / f"seed-{seed}" / f"{arm}-{mode}.pt"
                        payload = torch.load(path, weights_only=True, map_location="cpu")
                        assert (payload["seed"], payload["architecture"], payload["mode"], payload["age"]) == (
                            seed, arm, mode, spec["ages"][-1])
                        model_state = payload["model"]
                    stack.modules.load_state_dict(model_state, strict=True)
                    result, values, _, _ = score(model, stack, kept, spec, audit=True)
                    retention, _, _, _ = score(model, stack, dev, spec)
                    absolute[f"{seed}-{arm}-{mode}"] = {"held": result, "retention": retention}
                    losses_by_mode[arm][mode].append(values)
            finally:
                stack.close()
    deltas = {arm: np.asarray(m["shifted-native"]) - np.asarray(m["reference"]) for arm, m in losses_by_mode.items()}
    c = {arm: stats(v, spec) for arm, v in deltas.items()}
    c["architecture_by_gauge"] = stats(deltas["kam"] - deltas["dot"], spec)
    g = spec["gates"]
    write(args.work / "held-aggregate.json", {"phase": "held", "absolute": absolute, "contrasts": c,
          "canonical_logged_logit_and_route_parity_all_held": {
              arm: all(all(absolute[f"{seed}-{arm}-reference"]["held"][key] ==
                           absolute[f"{seed}-{arm}-{mode}"]["held"][key] for key in
                           ("raw_bf16_logits_sha256", "all_target_bf16_logits_sha256", "ordered_routes_sha256",
                            "tie_positions_sha256"))
                       for seed in spec["seeds"] for mode in ("reference-canonical", "shifted-canonical"))
              for arm in spec["architectures"]},
          "fixed_architecture_interaction_passed": passes(c["architecture_by_gauge"], g["interaction_minimum"],
                                                         g["minimum_favorable_seeds"]),
          "fixed_kam_gauge_passed": passes(c["kam"], g["primary_effect_minimum"], g["minimum_favorable_seeds"]),
          "fit_group_seal_sha256": sha(fate), "data_seal_sha256": sha(args.data / "data-seal.json"),
          "held_books": len(kept), "gpu": torch.cuda.get_device_name(), "job_id": args.job_id,
          "program_s": monotonic() - pace.start, "private_rows_exported": 0})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("fit", "seal", "held"))
    for name in ("model", "parent", "data", "work"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--job-id", default=None)
    args = cli.parse_args()
    {"fit": fit, "seal": seal_group, "held": held}[args.phase](args)
