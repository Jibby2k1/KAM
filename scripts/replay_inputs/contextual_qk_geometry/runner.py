"""Pinned CPU screen of projected contextual Q/K geometry."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import platform
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import time, perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PINNED = HERE / "pinned"
sys.path[:0] = [str(PINNED), str(PINNED / "scripts")]
import kam_mixed_capability_acquisition as base

PROTOCOL = HERE / "protocol.json"
FP64_ATOL, FP64_RTOL = 2e-12, 2e-10


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, payload):
    with path.open("x") as out:
        json.dump(payload, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_hashes():
    paths = sorted(path for path in PINNED.rglob("*") if path.is_file())
    return {path.relative_to(HERE).as_posix(): digest(path) for path in paths}


def verify_execution():
    lock = read(HERE / "execution-lock.json")
    require(lock["protocol_sha256"] == digest(PROTOCOL) and lock["runner_sha256"] == digest(Path(__file__))
            and lock["upstream_sha256"] == source_hashes(), "Code or data-generation source differs from lock")
    require(Path(base.__file__).resolve() == PINNED / "scripts/kam_mixed_capability_acquisition.py",
            "Wrong upstream core imported")
    return read(PROTOCOL)


def runtime():
    return {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "architecture": platform.machine(), "system": platform.system(), "processor": platform.processor(),
            "device": "cpu", "torch_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "fp32_matmul_precision": torch.get_float32_matmul_precision(),
            "mkl_available": torch.backends.mkl.is_available()}


def geometry(x, mode):
    if mode == "identity":
        return x
    if mode == "silu2":
        return 2 * F.silu(x)
    require(mode == "unit", "Unknown geometry")
    return F.normalize(x, p=2, dim=-1, eps=1e-12) * (x.shape[-1] ** .5)


class ContextualAttention(nn.Module):
    """Subset of MHA used by the cloned causal decoder."""

    def __init__(self, stock, query_mode, key_mode):
        super().__init__()
        require(stock.batch_first and stock.in_proj_weight is not None and stock.in_proj_bias is not None
                and stock.bias_k is None and stock.bias_v is None and not stock.add_zero_attn,
                "Unexpected inherited MHA feature")
        self.in_proj_weight = stock.in_proj_weight
        self.in_proj_bias = stock.in_proj_bias
        self.out_proj = stock.out_proj
        self.heads = stock.num_heads
        self.head_width = stock.head_dim
        self.dropout = stock.dropout
        self.query_mode, self.key_mode = query_mode, key_mode
        self.train(stock.training)

    def forward(self, query, key, value, *, attn_mask, need_weights):
        require(query is key is value and not need_weights and attn_mask.dtype == torch.bool,
                "Expected causal self-attention without weight return")
        batch, sequence, channels = query.shape
        q, k, v = (t.view(batch, sequence, self.heads, self.head_width).transpose(1, 2)
                   for t in F.linear(query, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1))
        mask = torch.zeros_like(attn_mask, dtype=query.dtype).masked_fill_(attn_mask, -torch.inf)
        update = F.scaled_dot_product_attention(geometry(q, self.query_mode), geometry(k, self.key_mode), v,
                attn_mask=mask, dropout_p=self.dropout if self.training else 0.,
                scale=self.head_width ** -.5)
        return self.out_proj(update.transpose(1, 2).reshape(batch, sequence, channels)), None


def underlying(plan, seed, arm):
    return base.model(seed, "K1" if plan["arms"][arm]["stratum"] == "learned_bank" else "T0", "cpu")


def create(plan, seed, arm):
    net = underlying(plan, seed, arm)
    mode = plan["arms"][arm]
    for block in net.blocks:
        block.attn = ContextualAttention(block.attn, mode["query"], mode["key"])
    return net


def init_hash(model):
    h = sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode() + b"\0")
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def compare(x, y):
    torch.testing.assert_close(x, y, rtol=FP64_RTOL, atol=FP64_ATOL)
    return float((x.detach() - y.detach()).abs().max())


def compare_parameter_gradients(stock, wrapped):
    real, candidate = dict(stock.named_parameters()), dict(wrapped.named_parameters())
    require(real.keys() == candidate.keys(), "MHA wrapper moved optimizer keys")
    maxima = []
    for name in real:
        left, right = real[name].grad, candidate[name].grad
        require((left is None) == (right is None), "Gradient presence differs")
        if left is not None:
            maxima.append(compare(left, right))
    return max(maxima, default=0.), len(maxima)


def fixture(plan):
    rng = torch.Generator().manual_seed(405379)
    seed = plan["fit"]["seeds"][0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(405379)
        stock = nn.MultiheadAttention(48, 4, batch_first=True, dtype=torch.float64)
        equivalent = nn.MultiheadAttention(48, 4, batch_first=True, dtype=torch.float64)
    equivalent.load_state_dict(stock.state_dict())
    wrapped = ContextualAttention(equivalent, "identity", "identity")
    require(wrapped.in_proj_weight is equivalent.in_proj_weight and
            wrapped.in_proj_bias is equivalent.in_proj_bias and wrapped.out_proj is equivalent.out_proj,
            "MHA parameters were not reused")
    x = torch.randn(3, 13, 48, dtype=torch.float64, generator=rng).requires_grad_()
    xx = x.detach().clone().requires_grad_()
    causal = torch.ones(13, 13, dtype=torch.bool).triu(1)
    a = stock(x, x, x, attn_mask=causal, need_weights=False)[0]
    b = wrapped(xx, xx, xx, attn_mask=causal, need_weights=False)[0]
    probe = torch.randn(a.shape, dtype=torch.float64, generator=rng)
    (a * probe).sum().backward()
    (b * probe).sum().backward()
    maximum, n = compare_parameter_gradients(stock, wrapped)
    direct = {"max_logit_error": compare(a, b), "max_input_gradient_error": compare(x.grad, xx.grad),
              "max_parameter_gradient_error": maximum, "compared_parameter_gradients": n}
    ids = torch.randint(base.VOCAB, (3, 17), generator=rng)
    suffix = ids.clone()
    suffix[:, 9:] = (suffix[:, 9:] + 7) % base.VOCAB
    decoders, ancestry, causality = {}, {}, {}
    for arm in ("T0", "K1"):
        reference = underlying(plan, seed, arm).double()
        candidate = create(plan, seed, arm).double()
        if arm == "K1":
            # Exercise live rather than zeroed-out memory residuals in this parity fixture.
            with torch.no_grad():
                for left, right in zip(reference.memory_layers, candidate.memory_layers, strict=True):
                    left.gate.logit.fill_(.2)
                    right.gate.logit.fill_(.2)
        logits = reference(ids)
        prediction = candidate(ids)
        cotangent = torch.randn(logits.shape, dtype=torch.float64, generator=rng)
        (logits * cotangent).sum().backward()
        (prediction * cotangent).sum().backward()
        grad, count = compare_parameter_gradients(reference, candidate)
        decoders[arm] = {"max_logit_error": compare(logits, prediction),
                         "max_parameter_gradient_error": grad, "compared_parameter_gradients": count}
    for arm, spec in plan["arms"].items():
        mod = create(plan, seed, arm).double()
        original = underlying(plan, seed, arm).double()
        require(init_hash(mod) == init_hash(original), "Initialization differs from stock")
        params = {name: list(value.shape) for name, value in mod.named_parameters()}
        ref = ancestry.setdefault(spec["stratum"], {"sha256": init_hash(mod), "names_shapes": params,
                        "stored": sum(t.numel() for t in mod.parameters()),
                        "active": mod.active_parameters_per_token})
        require(ref["names_shapes"] == params and ref["sha256"] == init_hash(mod), "Arm parameter parity fails")
        with torch.inference_mode():
            causality[arm] = compare(mod(ids)[:, :9], mod(suffix)[:, :9])
    input_to_bank = torch.randn(2, 5, base.D, dtype=torch.float64, generator=rng)
    bank = [create(plan, seed, arm).double().memory_layers for arm in ("K1", "K2")]
    for left, right in zip(*bank, strict=True):
        require(type(left.router) is type(right.router) and left.config == right.config and
                init_hash(left) == init_hash(right), "Bank router implementation/initialization changed")
        lroute, rroute = (layer.route(input_to_bank, return_diagnostics=False) for layer in (left, right))
        require(all(torch.equal(getattr(lroute, p), getattr(rroute, p))
                    for p in ("indices", "weights", "scores")), "Bank route differs on equal hidden input")
    require(torch.equal(geometry(torch.zeros(2, 12), "unit"), torch.zeros(2, 12)), "Unit zero behavior differs")
    unit = geometry(torch.randn(3, 12, dtype=torch.float64, generator=rng), "unit")
    compare(unit.norm(dim=-1), torch.full((3,), 12 ** .5, dtype=torch.float64))
    return {"direct_fp64": direct, "decoder_fp64": decoders, "fp64_prefix_errors": causality,
            "strata": {name: {k: v for k, v in data.items() if k != "names_shapes"} for name, data in ancestry.items()},
            "identical_input_bank_route_layers": len(bank[0]), "runtime": runtime()}


def task_digests(raw):
    return {task: base.bundle_hash(*data) for task, data in zip(base.TASKS, raw, strict=True)}


def save_arrays(path, raw):
    with path.open("xb") as archive:
        np.savez(archive, **{f"{t}_{k}": v for t, data in zip(base.TASKS, raw, strict=True)
                            for k, v in zip(("inputs", "labels"), data, strict=True)})
    return {"sha256": digest(path), "task_streams": task_digests(raw)}


def load_arrays(path, entry):
    require(digest(path) == entry["sha256"], "Generated array file differs from seal")
    with np.load(path, allow_pickle=False) as result:
        raw = [(result[f"{task}_inputs"], result[f"{task}_labels"]) for task in base.TASKS]
    require(task_digests(raw) == entry["task_streams"], "Generated task data differs from seal")
    return raw


def train_batches(raw, steps, batch):
    per_task = batch // len(base.TASKS)
    return tuple(torch.from_numpy(np.stack([
        data[i].reshape(steps, per_task, *data[i].shape[1:]) for data in raw
    ], axis=1).reshape(steps, batch, *raw[0][i].shape[1:])).long() for i in (0, 1))


def row_set(raw):
    return {x.tobytes() for tokens, _ in raw for x in tokens}


def freeze(work, plan):
    evidence = fixture(plan)
    work.mkdir()
    fit, panels = plan["fit"], plan["panels"]
    data = {}
    rows_by_width = defaultdict(dict)
    for seed in fit["seeds"]:
        raw = base.generate(seed, fit["train_split"], fit["steps"] * fit["batch"] // len(base.TASKS), fit["width"])
        name = f"train-{seed}.npz"
        data[name] = save_arrays(work / name, raw)
        rows_by_width[fit["width"]][name] = row_set(raw)
    for stage in ("dev", "test"):
        for width in panels["widths"]:
            env = panels[stage]
            raw = base.generate(env["seed"], env["split"], panels["count_per_task"], width)
            name = f"{stage}-{width}.npz"
            data[name] = save_arrays(work / name, raw)
            rows_by_width[width][name] = row_set(raw)
            for j,(x,y) in enumerate(raw[1:], 1):
                require(all(base.extract(row, j) == result for row, result in zip(x, y, strict=True)),
                        "Generated held-out target disagrees with reference parser")
    disjoint = {}
    for width, rows in rows_by_width.items():
        qualification = {f"{first}|{second}": len(a & b) for first, a in rows.items()
                         for second, b in rows.items() if first < second
                         and (not first.startswith("train") or not second.startswith("train"))}
        disjoint[str(width)] = qualification
        require(all(n == 0 for n in qualification.values()), "Duplicate held-out token row across locked streams")
    write(work / "manifest.json", {"protocol_sha256": digest(PROTOCOL),
          "execution_lock_sha256": digest(HERE / "execution-lock.json"),
          "arrays": data, "cross_split_exact_input_duplicates": disjoint, "admission": evidence})
    print(json.dumps(evidence, sort_keys=True), flush=True)


def fit_manifest(work):
    seal = read(work / "manifest.json")
    require(seal["protocol_sha256"] == digest(PROTOCOL) and
            seal["execution_lock_sha256"] == digest(HERE / "execution-lock.json") and
            seal["admission"]["runtime"] == runtime(), "Run environment differs from sealed preflight")
    return seal


def measured_panels(work, stage, plan, seal):
    result = {}
    for width in plan["panels"]["widths"]:
        name = f"{stage}-{width}.npz"
        raw = load_arrays(work / name, seal["arrays"][name])
        transition_probs = base.posterior_predictive(raw[0][0][:, 1:].astype(np.int64),
                            np.full((base.OPTIONS, base.OPTIONS), base.ALPHA))[:, -1]
        result[width] = [(torch.from_numpy(x).long(), y) for x, y in raw], transition_probs
    return result


def optimizer(net, plan):
    fit = plan["fit"]
    return torch.optim.AdamW(net.parameters(), lr=fit["learning_rate"], weight_decay=fit["weight_decay"],
                             fused=False, foreach=False)


def update(net, optim, x, y):
    optim.zero_grad(set_to_none=True)
    logits = net(x)[:, -1, :base.OPTIONS]
    loss = F.cross_entropy(logits, y)
    loss.backward()
    optim.step()
    return float(loss.detach())


def estimate(work, plan):
    seal = fit_manifest(work)
    fit = plan["fit"]
    steps = 20
    raw = base.generate(405397, 88411, steps * fit["batch"] // len(base.TASKS), fit["width"])
    x, y = train_batches(raw, steps, fit["batch"])
    data = {}
    for arm in ("T0", "T4", "K2"):
        net = create(plan, fit["seeds"][0], arm).train()
        optim = optimizer(net, plan)
        duration = []
        for i in range(steps):
            wall, cpu = perf_counter(), process_time()
            update(net, optim, x[i], y[i])
            if i >= 4:
                duration.append((perf_counter()-wall, process_time()-cpu))
        data[arm] = {"median_step_wall_ms": 1000 * median(a for a, _ in duration),
                     "median_step_process_cpu_ms": 1000 * median(b for _, b in duration)}
    result = {"manifest_sha256": digest(work / "manifest.json"), "runtime": runtime(),
              "warmup": 4, "timed_steps": steps-4, "cells": data, "test_opened": False}
    write(work / "cpu-cost-fixture.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)


def fit(work, plan, arm, seed):
    seal = fit_manifest(work)
    recipe = plan["fit"]
    n, b = recipe["steps"], recipe["batch"]
    train_name = f"train-{seed}.npz"
    x, y = train_batches(load_arrays(work / train_name, seal["arrays"][train_name]), n, b)
    dev = measured_panels(work, "dev", plan, seal)
    net = create(plan, seed, arm).train()
    init = init_hash(net)
    optim = optimizer(net, plan)
    out_root = work / "fits"
    out_root.mkdir(exist_ok=True)
    final = out_root / f"{arm}-{seed}"
    require(not final.exists(), "Fit already sealed")
    start_utc_epoch = time()
    wall_s, process_s, diagnostics = 0., 0., 0.
    with TemporaryDirectory(prefix=f".{arm}-{seed}-", dir=out_root) as temp:
        stage = Path(temp)
        trace = {}
        for step in range(n + 1):
            if step in recipe["checkpoints"]:
                before = perf_counter()
                snapshot = stage / f"{step}.pt"
                torch.save({"model":net.state_dict(), "optimizer":optim.state_dict(),
                    "step":step, "train_sha256":seal["arrays"][train_name]["sha256"],
                    "manifest_sha256":digest(work / "manifest.json")}, snapshot)
                net.eval()
                metrics = base.measure(net, dev, False)
                net.train()
                trace[str(step)] = {"dev": metrics, "checkpoint_sha256": digest(snapshot),
                                     "fit_wall_seconds": wall_s, "fit_process_cpu_seconds": process_s,
                                     "gate_logits": [float(layer.gate.logit.detach()) for layer in net.memory_layers]}
                diagnostics += perf_counter() - before
            if step < n:
                wall, cpu = perf_counter(), process_time()
                loss = update(net, optim, x[step], y[step])
                wall_s += perf_counter() - wall
                process_s += process_time() - cpu
                require(np.isfinite(loss), "Fit encountered nonfinite loss")
        receipt = {"arm": arm, "seed": seed, "fit_steps": n, "examples": n*b, "init_sha256": init,
                   "training_data": seal["arrays"][train_name], "manifest_sha256": digest(work / "manifest.json"),
                   "trace": trace, "runtime": runtime(), "test_opened": False, "dev_io_seconds": diagnostics,
                   "start_utc_epoch_s": start_utc_epoch, "end_utc_epoch_s": time()}
        write(stage / "fit-receipt.json", receipt)
        stage.rename(final)
    print("Fit sealed", arm, seed, flush=True)


def validate_fits(work, plan, seal):
    receipts = {}
    recipe = plan["fit"]
    hashes = {}
    for seed in recipe["seeds"]:
        for arm, design in plan["arms"].items():
            folder = work / "fits" / f"{arm}-{seed}"
            path = folder / "fit-receipt.json"
            r = read(path)
            require((r["seed"], r["arm"], r["fit_steps"], r["examples"]) ==
                    (seed, arm, recipe["steps"], recipe["steps"] * recipe["batch"]), "Fit identity differs")
            require(r["training_data"] == seal["arrays"][f"train-{seed}.npz"] and
                    r["manifest_sha256"] == digest(work / "manifest.json") and r["test_opened"] is False,
                    "Fit receipt is detached or has already evaluated")
            require(set(r["trace"]) == set(map(str, recipe["checkpoints"])) and r["runtime"] == runtime(),
                    "Checkpoint or runtime set differs")
            for age, trace in r["trace"].items():
                require(digest(folder / f"{age}.pt") == trace["checkpoint_sha256"], "Checkpoint differs")
            key = (seed, design["stratum"])
            require(hashes.setdefault(key, r["init_sha256"]) == r["init_sha256"], "Paired initialization differs")
            receipts[(seed, arm)] = digest(path)
    return receipts


def evaluate(work, plan):
    seal = fit_manifest(work)
    receipts = validate_fits(work, plan, seal)
    test = measured_panels(work, "test", plan, seal)
    output = work / "final-test"
    require(not output.exists(), "Test already evaluated")
    results = {}
    with TemporaryDirectory(prefix=".final-test-", dir=work) as temp:
        stage = Path(temp)
        write(stage / "fit-admission.json", {f"{arm}-{seed}": d for (seed, arm), d in receipts.items()})
        for seed, arm in receipts:
            net = create(plan, seed, arm).eval()
            source = work / "fits" / f"{arm}-{seed}" / f"{plan['fit']['steps']}.pt"
            state = torch.load(source, map_location="cpu", weights_only=True)
            net.load_state_dict(state["model"])
            scores = base.measure(net, test, True)
            results[seed, arm] = np.asarray(scores["80"]["association"]["right"], dtype=np.int8)
            write(stage / f"{arm}-{seed}.json", {"fit_receipt_sha256": receipts[seed, arm], "test": scores})
        summarize(results, plan, stage)
        stage.rename(output)


def summarize(values, plan, stage):
    cfg = plan["primary"]
    seeds = plan["fit"]["seeds"]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = cfg["bootstrap_draws"]
    n = plan["panels"]["count_per_task"]
    si, ei = rng.integers(0, len(seeds), size=(draws, len(seeds))), rng.integers(0, n, size=(draws, n))

    def paired(terms):
        delta = sum(weight * np.asarray([values[s, a] for s in seeds], dtype=np.int16)
                    for a, weight in terms)
        means = delta.mean(axis=1)
        bs = delta[si[:, :, None], ei[:, None, :]].mean(axis=(1, 2))
        low, high = np.quantile(bs, (.025, .975))
        return {"delta": float(delta.mean()), "per_seed": means.tolist(),
                "paired_95pct": [float(low), float(high)], "positive_seeds": int(np.count_nonzero(means > 0))}

    primary = {}
    for arm, control in cfg["contrasts"]:
        r = paired(((arm, 1), (control, -1)))
        r["passes"] = (r["delta"] >= cfg["minimum_delta"] and r["paired_95pct"][0] > 0.
                       and r["positive_seeds"] >= cfg["minimum_positive_seeds"])
        primary[f"{arm}-{control}"] = r
    secondary = {f"{arm}-T0": paired(((arm, 1), ("T0", -1))) for arm in ("T2", "T3K", "T4")}
    secondary["bank_free_interaction"] = paired((("T4", 1), ("T3", -1), ("T3K", -1), ("T0", 1)))
    rates = {arm: [float(values[s, arm].mean()) for s in seeds] for arm in plan["arms"]}
    write(stage / "decision.json", {"association_width80_accuracy_by_seed": rates,
                                      "primary": primary, "secondary_descriptive": secondary})


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    plan = verify_execution()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "estimate", "fit", "evaluate"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--arm", choices=plan["arms"])
    parser.add_argument("--seed", type=int, choices=plan["fit"]["seeds"])
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.work, plan)
    elif args.phase == "estimate":
        estimate(args.work, plan)
    elif args.phase == "fit":
        require(args.arm is not None and args.seed is not None, "Fit needs an arm and paired seed")
        fit(args.work, plan, args.arm, args.seed)
    else:
        evaluate(args.work, plan)


if __name__ == "__main__":
    main()
