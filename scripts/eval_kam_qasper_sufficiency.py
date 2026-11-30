#!/usr/bin/env python3
"""Measure the frozen QASPER evidence-sufficiency probe on HiPerGator."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
import triton

from audit_kam_natural_data import digest, stable
from eval_kam_qasper_abstention import canonical_margin
from eval_kam_qasper_open_answer import RaggedAttention, batch_tokens, generate, project, runtime_sha256 as reader_runtime
from kam_answer_abstention_fit import RUNS, load_trained
from kam_live_token_factorial import GPU
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_qasper_open_answer import measure, publisher_grader
from prepare_kam_qasper_sufficiency import BATCH, MAX_SHARD, PHASES, PROTOCOL, READERS, SEEDS, VIEWS, keyed, read


DIMENSIONS = 32
PROJECTION_SEED = 731309
WINDOW = "tail-32"
PROBE = "tail-32-sufficiency"


def runtime_sha256():
    here = Path(__file__)
    return stable(reader_runtime() + "".join(digest(here.with_name(name)) for name in (
        here.name, "eval_kam_qasper_abstention.py", "prepare_kam_qasper_abstention.py",
        "prepare_kam_qasper_sufficiency.py", "fit_kam_qasper_sufficiency.py")))


def projection(hidden):
    values = np.random.default_rng(PROJECTION_SEED).integers(0, 2, (hidden, DIMENSIONS), dtype=np.int8)
    return torch.from_numpy((2 * values.astype(np.float32) - 1) / np.float32(hidden**.5)).cuda()


def state(model, data, indices, positions):
    with mixed_precision():
        return model.model(input_ids=data, use_cache=False).last_hidden_state[indices, positions]


def unembed(model, hidden):
    with mixed_precision():
        return model.lm_head(hidden.unsqueeze(1))[:, 0].float()


def audit_prompt(model, data, indices, cursor, lengths, transform):
    expected = state(model, data, indices, cursor-1)
    logits = unembed(model, expected)
    assert torch.equal(project(model, data, indices, cursor-1), logits)
    mutated = data.clone()
    for i, length in enumerate(lengths):
        mutated[i, length:] = torch.arange(37, 37+data.size(1)-length, device=data.device)
    other = state(model, mutated, indices, cursor-1)
    assert torch.equal(expected, other)
    assert torch.isfinite(expected).all() and torch.isfinite(logits).all()
    assert torch.equal(expected.float() @ transform, other.float() @ transform)
    return {"hidden": expected.numel(), "logits": logits.numel()}


def edited_batches(attention, model, cells, transform, score, first_token, phase):
    output = []
    paired = [row for row in cells if "views" in row]
    for at in range(0, len(paired), BATCH):
        selected = paired[at:at+BATCH]
        width = len(selected)
        padded = selected + selected[-1:] * (BATCH-width)
        observations = [{} for _ in selected]
        for view in VIEWS[1:]:
            edited = [{"ids": row["views"][view]} for row in padded]
            data, indices, cursor, _ = batch_tokens(attention, edited)
            hidden = state(model, data, indices, cursor-1)
            feature = hidden.float() @ transform
            margin = canonical_margin(unembed(model, hidden), first_token)
            if phase == "test":
                values = score(feature).tolist()
            elif phase == "train":
                values = feature.tolist()
            else:
                continue
            for audit, value, logit in zip(observations, values[:width], margin.tolist()[:width], strict=True):
                audit[view] = value
                audit[view + "_margin"] = logit
        output.extend({"question_id": row["question_id"], **obs}
                      for row, obs in zip(selected, observations, strict=True))
    return output


@torch.inference_mode()
def run(root, source, checkpoints, work, seed, phase, shard):
    assert torch.cuda.get_device_name() == GPU
    path = work / "manifest.json"
    manifest = read(path)
    assert manifest["protocol"] == PROTOCOL
    assert tuple(manifest["seeds"]) == SEEDS and tuple(manifest["readers"]) == READERS
    assert manifest["batch"] == BATCH and manifest["shard_size"] == MAX_SHARD
    runtime, manifest_hash = runtime_sha256(), digest(path)
    choice_path = work / "choice.json"
    choice_hash = None
    if phase == "test":
        choice = read(choice_path)
        assert choice["protocol"] == PROTOCOL and choice["manifest_sha256"] == manifest_hash
        assert choice["runtime_sha256"] == runtime
        assert tuple(choice["fit_panels"]) == ("train", "calibration")
        assert choice["adapter_sha256"][str(seed)] == read(checkpoints / f"answer-abstention-train-{seed}-answer_and_abstention.json")["adapter_sha256"]
        choice_hash = digest(choice_path)

    raw = work / f"{phase}.json"
    assert digest(raw) == manifest["files_sha256"][phase]
    rows = read(raw)
    assert len(rows) == len(manifest["cases"][phase])
    start = MAX_SHARD * shard
    cells = rows[start:start+MAX_SHARD]
    assert cells and len(cells) % BATCH == 0
    for row, expected in zip(cells, manifest["cases"][phase][start:start+MAX_SHARD], strict=True):
        assert {k: v for k, v in row.items() if k not in {"ids", "views", "gold"}} == expected
        assert len(row["ids"]) == row["input_tokens"] and keyed(row["ids"]) == row["input_sha256"]
        for view, ids in row.get("views", {}).items():
            assert len(ids) == len(row["ids"]) and keyed(ids) == row["views_sha256"][view]
    evaluation = work / "qasper-test-and-evaluator-v0.3.tgz"
    assert digest(evaluation) == manifest["source_inputs"]["test_sha256"]
    grader, grader_hash = publisher_grader(evaluation)
    assert grader_hash == manifest["grader_sha256"]

    idx = RUNS.index((seed, "answer_and_abstention"))
    _, model, stack, _, receipt = load_trained(root, source, checkpoints, idx)
    attention = RaggedAttention(model)
    stack.context(None, False)
    tokenizer, token_path = load_locked_tokenizer(root)
    assert digest(token_path) == manifest["source_inputs"]["tokenizer_sha256"]
    assert tokenizer.encode("INSUFFICIENT", add_special_tokens=False) == manifest["abstention_ids"]
    first_token = manifest["abstention_ids"][0]
    eos = torch.tensor(model.generation_config.eos_token_id, device="cuda").reshape(1, -1)
    transform = projection(model.config.hidden_size)
    threshold, weight, bias = None, None, None
    if choice_hash is not None:
        weight = torch.tensor(choice["weights"], device="cuda", dtype=torch.float32)
        bias = torch.tensor(choice["bias"], device="cuda", dtype=torch.float32)
        threshold = choice["cutoffs"][PROBE]["threshold"]
        assert weight.shape == (DIMENSIONS,)

    def score(features):
        return (features @ weight) + bias

    records, telemetry, checks = [], [], {}
    warmed = set()
    modes = (*READERS, PROBE) if phase == "test" else (WINDOW,)
    with attention.installed():
        for index in range(0, len(cells), BATCH):
            current = cells[index:index+BATCH]
            identifiers = [row["question_id"] for row in current]
            data, indices, cursor, lengths = batch_tokens(attention, current)
            rotate = (start//BATCH + index//BATCH + SEEDS.index(seed)) % len(modes)
            order = modes[rotate:] + modes[:rotate]
            timing = {"question_ids": identifiers, "prompt_tokens": lengths, "modes": order, "timing": {}}
            for mode in order:
                attention.mode = WINDOW if mode == PROBE else mode
                shape = (attention.mode, data.size(1))
                if shape not in warmed:
                    if index == 0:
                        checks.setdefault(attention.mode, audit_prompt(model, data, indices, cursor, lengths, transform))
                    else:
                        assert torch.isfinite(project(model, data, indices, cursor-1)).all()
                    warmed.add(shape)

                if phase == "train":
                    feature = (state(model, data, indices, cursor-1).float() @ transform).tolist()
                    records.extend({"question_id": qid, "features": f} for qid, f in zip(identifiers, feature, strict=True))
                    continue

                captured, native_logits = [], []
                never = torch.zeros(BATCH, device="cuda", dtype=torch.bool)

                def first_decision(m, tokens, batch, positions):
                    hidden = state(m, tokens, batch, positions)
                    feature = hidden.float() @ transform
                    logits = unembed(m, hidden)
                    if phase == "calibration":
                        captured.append(feature)
                        native_logits.append(logits)
                        return logits, never
                    initial = score(feature)
                    reject = never if threshold is None else initial >= threshold
                    captured.append((initial, reject))
                    return logits, reject

                decision = first_decision if mode == PROBE or phase == "calibration" else None
                observer = native_logits.append if mode == WINDOW and phase == "test" else None
                output, counts, ended, secs = generate(model, data, indices, cursor, eos,
                                                     first_observer=observer, first_decision=decision)
                timing["timing"][mode] = secs
                auxiliary = [{} for _ in current]
                if native_logits:
                    margins = canonical_margin(native_logits[0], first_token).tolist()
                    for item, margin in zip(auxiliary, margins, strict=True):
                        item["margin"] = margin
                if phase == "calibration":
                    for item, feat in zip(auxiliary, captured[0].tolist(), strict=True):
                        item["features"] = feat
                if mode == PROBE:
                    values, forced = (x.tolist() for x in captured[0])
                    for item, value, force in zip(auxiliary, values, forced, strict=True):
                        item.update(score=value, forced=force)
                for row, ids, count, done, extra in zip(current, output, counts, ended, auxiliary, strict=True):
                    forced = extra.get("forced", False)
                    if forced:
                        assert count == 0 and done
                    text = "INSUFFICIENT" if forced else tokenizer.decode(ids[:count], skip_special_tokens=True)
                    records.append({"question_id": row["question_id"], "policy": mode, "tokens": count,
                                    "cap": not done, **measure(grader, text, row["gold"]), **extra})
            telemetry.append(timing)
        attention.mode = WINDOW
        edited = edited_batches(attention, model, cells, transform, score, first_token, phase) if phase != "calibration" else []
    write_json(work / f"{phase}-{seed}-{shard:02d}.json", {
        "protocol": PROTOCOL, "phase": phase, "seed": seed, "shard": shard,
        "gpu": GPU, "torch": str(torch.__version__), "transformers": transformers.__version__,
        "triton": triton.__version__, "manifest_sha256": manifest_hash, "runtime_sha256": runtime,
        "choice_sha256": choice_hash, "adapter_sha256": receipt["adapter_sha256"],
        "fit_receipt_sha256": receipt["fit_receipt_sha256"], "checks": checks,
        "batches": telemetry, "records": records, "edited": edited})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "checkpoints", "work"):
        cli.add_argument(name, type=Path)
    cli.add_argument("seed", type=int, choices=SEEDS)
    cli.add_argument("phase", choices=PHASES)
    cli.add_argument("shard", type=int)
    a = cli.parse_args()
    run(a.root, a.source, a.checkpoints, a.work, a.seed, a.phase, a.shard)
