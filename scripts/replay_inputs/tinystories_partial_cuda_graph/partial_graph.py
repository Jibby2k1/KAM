"""Generated CUDA graph replay with exact eager training-state comparison."""

from argparse import ArgumentParser
from gc import collect
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from fit_common import locks, make_model, runtime
from run_generated_timing import canary, cuda_peak, import_history, move, param_pin, raw_equal
from source_qualify import digest, require, write


SEED = 244131
WARMUP = 8
BLOCKS = 6
STEPS = 32
CELLS = ("identity", "key")


def backward(model, x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(x).flatten(0, 1).float()
        loss = F.cross_entropy(pred, y.flatten())
    loss.backward()
    return loss.detach()


def optimizer_update(model, optimizer):
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()


def eager_backward(model, optimizer, x, y):
    optimizer.zero_grad(set_to_none=True)
    return backward(model, x, y)


def state_pin(model, optimizer):
    value = sha256()
    value.update(param_pin(model).encode())
    for i, p in enumerate(model.parameters()):
        record = optimizer.state.get(p, {})
        for k, tensor in sorted(record.items()):
            require(torch.is_tensor(tensor), "expected numerical AdamW tensor state")
            cpu = tensor.detach().cpu().contiguous()
            value.update(f"{i}:{k}:{cpu.dtype}:{tuple(cpu.shape)}\0".encode())
            value.update(cpu.numpy().tobytes())
    return value.hexdigest()


def prepare_graph(model, optimizer, x, y):
    static_x, static_y = x.clone(), y.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            eager_backward(model, optimizer, static_x, static_y)
    torch.cuda.current_stream().wait_stream(stream)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    start = monotonic()
    with torch.cuda.graph(graph):
        static_loss = backward(model, static_x, static_y)
    torch.cuda.synchronize()
    capture_s = monotonic() - start

    def replay(new_x, new_y):
        static_x.copy_(new_x)
        static_y.copy_(new_y)
        graph.replay()
        return static_loss

    return replay, capture_s


def timed(rows, operation, model, optimizer):
    torch.cuda.synchronize()
    start_event, stop_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    before = monotonic()
    start_event.record()
    end_loss = None
    for raw in rows:
        x, y = move(raw)
        end_loss = operation(x, y)
        optimizer_update(model, optimizer)
    stop_event.record()
    torch.cuda.synchronize()
    wall = monotonic() - before
    cuda = start_event.elapsed_time(stop_event) * .001
    require(wall > 0 and 0 < cuda <= wall + .002 and torch.isfinite(end_loss), "timed lane produced invalid loss or clocks")
    labels = len(rows) * rows.shape[1] * (rows.shape[2] - 1)
    return {"wall_s": wall, "device_s": cuda, "steps": len(rows), "labels": labels}, end_loss.clone()


def one_cell(cell, legacy, cfg, rows, start):
    torch.cuda.reset_peak_memory_stats()
    initial_time = monotonic()
    reference, eager_opt, initial = make_model(legacy, cfg, cell, SEED)
    candidate, graph_opt, other = make_model(legacy, cfg, cell, SEED)
    require(initial == other and reference.config.dropout == candidate.config.dropout == 0, "initial state or dropout differs")
    probe = canary(reference, move(rows[-1])[0], cell, cfg)
    generated_setup = move(rows[-1])
    captured, capture_seconds = prepare_graph(candidate, graph_opt, *generated_setup)
    gradient_pairs = []
    exact_warm_losses = 0
    exact_warm_state = 0
    setup_seconds = monotonic() - initial_time
    pool = rows[:-1]

    def eager(x, y):
        return eager_backward(reference, eager_opt, x, y)

    for raw in pool[:WARMUP]:
        x, y = move(raw)
        loss0 = eager(x, y).clone()
        loss1 = captured(x, y).clone()
        require(torch.isfinite(loss0) and torch.isfinite(loss1), "nonfinite matched warm loss")
        exact_warm_losses += raw_equal(loss0.reshape(1), loss1.reshape(1))
        grads = [
            a.grad is not None and b.grad is not None and raw_equal(a.grad, b.grad)
            for a, b in zip(reference.parameters(), candidate.parameters(), strict=True)
        ]
        gradient_pairs.append({"exact": sum(grads), "total": len(grads)})
        optimizer_update(reference, eager_opt)
        optimizer_update(candidate, graph_opt)
        exact_warm_state += state_pin(reference, eager_opt) == state_pin(candidate, graph_opt)
    entries = []
    for i in range(BLOCKS):
        require(monotonic() - start < 240, "generated application time ceiling")
        left = WARMUP + i * STEPS
        lane = (("eager", eager, reference, eager_opt), ("graph", captured, candidate, graph_opt))
        scores, losses = {}, {}
        for tag, operation, net, opt in lane if i % 2 == 0 else lane[::-1]:
            scores[tag], losses[tag] = timed(pool[left:left + STEPS], operation, net, opt)
        same_state = state_pin(reference, eager_opt) == state_pin(candidate, graph_opt)
        entries.append({**scores, "last_loss_bits_exact": raw_equal(losses["eager"].reshape(1), losses["graph"].reshape(1)),
                        "parameter_and_optimizer_state_exact": same_state})
    paired = [(b["eager"]["wall_s"] - b["graph"]["wall_s"]) / b["eager"]["wall_s"] for b in entries]
    judge = (
        exact_warm_losses == exact_warm_state == WARMUP
        and all(g["exact"] == g["total"] for g in gradient_pairs)
        and all(b["last_loss_bits_exact"] and b["parameter_and_optimizer_state_exact"] for b in entries)
    )
    peak = cuda_peak()
    require(max(peak.values()) <= cfg["timing"]["peak_allocated_or_reserved_bytes"], "allocator envelope exceeded")
    return {
        "generated_canary": probe, "capture_s": capture_seconds, "complete_setup_s": setup_seconds,
        "warm_exact_loss_blocks": exact_warm_losses, "warm_exact_parameter_optimizer_states": exact_warm_state,
        "warm_gradient_tensors": gradient_pairs, "paired_blocks": entries,
        "exact_training_trajectory": judge, "median_host_saving": median(paired), "favorable_host_blocks": sum(x > 0 for x in paired),
        "passes_speed_and_exactness": judge and median(paired) >= .05 and sum(x > 0 for x in paired) >= 5, "peak": peak,
        "estimated_4883_seconds_eager": median(b["eager"]["wall_s"] for b in entries) / STEPS * 4883,
        "estimated_4883_seconds_graph_plus_capture": median(b["graph"]["wall_s"] for b in entries) / STEPS * 4883 + capture_seconds,
    }


def main(a):
    began = monotonic()
    _, cfg = locks(a.fit_lock)
    env = runtime(cfg)
    legacy = import_history(a.history, a.ld02, cfg)
    rng = np.random.default_rng(SEED + 1)
    raw = rng.integers(0, 256, (WARMUP + STEPS * BLOCKS + 1, cfg["batch"], cfg["story_window_bytes"]), dtype=np.uint8)
    require(len({sha256(row.tobytes()).digest() for row in raw}) == len(raw), "generated minibatches repeated")
    output = {}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for cell in CELLS:
            output[cell] = one_cell(cell, legacy, cfg, raw, began)
            collect()
            torch.cuda.empty_cache()
    elapsed = monotonic() - began
    require(elapsed < 240, "generated application time ceiling")
    print(write(a.output, {
        "study": "kam-e244-partial-cuda-graph-generated", "generated_only": True, "runtime": env,
        "protocol_sha256": digest(Path(__file__).with_name("PROTOCOL.md")), "arms": output, "elapsed_s": elapsed,
    }))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fit-lock", required=True)
    for name in ("history", "ld02", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
