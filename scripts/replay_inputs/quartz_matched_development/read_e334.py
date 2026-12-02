"""Read one frozen E334 checkpoint on a sealed label-free token role."""
from argparse import ArgumentParser
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
from time import monotonic

from common_e334 import (
    BATCH, CHECKPOINT_REGISTRY_PIN, CHECKS, CONTEXT, MAX_APPLICATION, MAX_PROJECTION,
    ROWS, assigned, authenticate_protocol, binding, coordinates, decode, describe_batches,
    iter_batches, load_parent, memory_ok, need, pack_cpu, positive, private_read, projected_seconds,
    sha, validate_receipt, validate_wire, verify_tokenizer, write_owner,
)
from render_e334 import render, tokenize_view


def generated_rows(width, tokenizer, registry):
    """Eight invented, distinct-length prompts at the exact physical width."""
    rows = []
    for index in range(BATCH):
        target = min(CONTEXT - 1, width) - index
        row = {"ordinal": index, "question": "Which?", "choices": ["warm", "cool"]}
        stem = ("A" if index % 2 else "B") + " talks."
        filler = " red" if index % 2 else " blue"
        repeats = max(0, target - 32)
        for _ in range(12):
            row["evidence"] = stem + filler * repeats
            text = render(row, "full", "native")
            current = len(tokenizer.encode(text, add_special_tokens=False))
            if current == target:
                break
            before = repeats
            repeats = max(0, repeats + target - current)
            need(before != repeats, "synthetic_width_cannot_be_realized")
        else:
            raise ValueError("synthetic_width_did_not_converge")
        row_tokens, _ = tokenize_view(text, tokenizer, registry)
        need(len(row_tokens) == target, "synthetic_target_width_changed")
        rows.append(row_tokens)
    return rows


class Reader:
    def __init__(self, model, stack, tokenizer, torch, precision, registry):
        self.model, self.stack, self.tokenizer, self.torch = model, stack, tokenizer, torch
        self.precision = precision
        self.registry = registry
        self.candidate = torch.tensor(registry, device="cuda", dtype=torch.long)

    def prepare(self, rows, width):
        tokens, masks = pack_cpu(rows, width, self.tokenizer.pad_token_id)
        torch = self.torch
        tokens = torch.tensor(tokens, device="cuda", dtype=torch.long)
        mask = torch.tensor(masks, device="cuda", dtype=torch.bool)
        positions = (mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        return tokens, mask, positions

    def candidate_forward(self, packed, query, *, all_hidden=False):
        torch = self.torch
        tokens, mask, positions = packed
        self.stack.context(mask, False)
        with torch.inference_mode(), self.precision():
            result = self.model.model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                                      use_cache=False, past_key_values=None)
            hidden = result.last_hidden_state
            if all_hidden:
                logits = self.model.lm_head(hidden)[:, query, :]
            else:
                logits = self.model.lm_head(hidden[:, query:query + 1, :])[:, 0, :]
            value = logits.index_select(-1, self.candidate).contiguous()
        self.stack.reset()
        return value

    def finite_bf16(self, values):
        torch = self.torch
        return (tuple(values.shape) == (BATCH, 2) and values.dtype == torch.bfloat16
                and bool(torch.isfinite(values).all().item()))

    def exact(self, left, right):
        return self.torch.equal(left.contiguous().view(self.torch.int16),
                                right.contiguous().view(self.torch.int16))

    def timed(self, rows, width):
        torch = self.torch
        torch.cuda.synchronize()
        begin = monotonic()
        packed = self.prepare(rows, width)
        values = self.candidate_forward(packed, width - 1)
        torch.cuda.synchronize()
        seconds = monotonic() - begin
        need(positive(seconds) and self.finite_bf16(values), "timed_BF16_readout_invalid")
        return values, seconds

    def generated_checks(self, rows, width):
        torch = self.torch
        packed = self.prepare(rows, width)
        tokens, mask, positions = packed
        pad_expected = [[0] * (width - len(row)) + list(range(len(row))) for row in rows]
        actual_ends = torch.where(mask, torch.arange(width, device="cuda"), -1).amax(dim=-1)
        pad_ok = (
            bool(torch.eq(actual_ends, width - 1).all().item())
            and positions.tolist() == pad_expected
            and mask.sum(dim=-1).tolist() == [len(row) for row in rows]
            and all(0 < len(row) < CONTEXT for row in rows)
        )
        last = width - 1
        base = self.candidate_forward(packed, last)
        repeat = self.candidate_forward(packed, last)
        permutation = torch.tensor((3, 0, 6, 1, 7, 2, 5, 4), device="cuda")
        permuted = self.candidate_forward(tuple(x[permutation] for x in packed), last)
        restored = permuted[permutation.argsort()]
        earlier = self.candidate_forward(packed, last - 1)

        def edited(column):
            new_tokens = tokens.clone()
            a, b = self.registry
            original = new_tokens[:, column]
            new_tokens[:, column] = torch.where(original == a, b, a)
            return (new_tokens, mask, positions)

        future = self.candidate_forward(edited(last), last - 1)
        visible = self.candidate_forward(edited(last - 1), last - 1)
        reference = self.candidate_forward(packed, last, all_hidden=True)

        def decisions(values):
            return torch.sign(values[:, 0].float() - values[:, 1].float())

        delta = (base.float() - reference.float()).abs().max().item()
        return {
            "same_shape_repeat_exact": self.exact(base, repeat),
            "row_permutation_exact": self.exact(base, restored),
            "future_isolation_exact": self.exact(earlier, future),
            "visible_mutation_positive": not self.exact(earlier, visible),
            "padding_positions_exact": pad_ok,
            "head_decisions_and_ties_exact": torch.equal(decisions(base), decisions(reference)),
            "finite_bf16": all(self.finite_bf16(value) for value in
                               (base, repeat, permuted, restored, earlier, future, visible, reference)),
        }, delta


def admission_go(setup, lanes, peak, expected):
    if (not positive(setup) or not memory_ok(peak) or
            [(lane["width"], lane["expected_batches"]) for lane in lanes] != list(expected.items())):
        return False
    for lane in lanes:
        checks = lane["generated_checks"]
        delta = lane["reference_max_candidate_delta"]
        if (set(checks) != set(CHECKS) or not all(value is True for value in checks.values()) or
                type(delta) not in (int, float) or not isfinite(delta) or not 0 <= delta <= .125 or
                len(lane["seconds"]) != 2 or not all(positive(value) for value in lane["seconds"])):
            return False
    projection = projected_seconds(setup, lanes)
    return positive(projection) and projection <= MAX_PROJECTION


def scope_guard(start, memory):
    need(monotonic() - start <= MAX_APPLICATION and memory_ok(memory()), "native_time_or_memory_bound")


def preflight(reader, receipt, start, memory):
    expected = describe_batches(receipt["width_census"])
    lanes = []
    for width, count in expected.items():
        scope_guard(start, memory)
        rows = generated_rows(width, reader.tokenizer, receipt["candidate_token_ids"])
        checks, delta = reader.generated_checks(rows, width)
        need(isfinite(delta), "generated_head_reference_nonfinite")
        reader.timed(rows, width)  # Warm this exact occupied physical width.
        clocks = [reader.timed(rows, width)[1] for _ in range(2)]
        lanes.append({"width": width, "expected_batches": count, "seconds": clocks,
                      "generated_checks": checks, "reference_max_candidate_delta": delta})
    setup, peak = monotonic() - start, memory()
    projection = projected_seconds(setup, lanes)
    need(positive(projection), "generated_projection_nonfinite")
    return {"go": admission_go(setup, lanes, peak, expected), "setup_s": setup,
            "projected_s": projection, "memory": peak, "native_wire_opened_before_admission": False,
            "per_width": lanes}


def native_inference(reader, wire, receipt, start, memory):
    expected = describe_batches(receipt["width_census"])
    stable = set()
    outputs, timings = {}, {width: [] for width in expected}
    for width, real, physical in iter_batches(wire):
        scope_guard(start, memory)
        tokens = [slot["tokens"] for slot in physical]
        values, seconds = reader.timed(tokens, width)
        timings[width].append(seconds)
        if width not in stable:
            scope_guard(start, memory)
            repeated, _ = reader.timed(tokens, width)
            need(reader.exact(values, repeated), "first_native_width_repeat_not_bitwise")
            stable.add(width)
        # Widen the two already produced BF16 values before subtracting in the grader.
        numbers = values.float().tolist()
        for i, row in enumerate(real):
            key = (row["ordinal"], row["condition"], row["layout"])
            need(key not in outputs and type(numbers[i]) is list and len(numbers[i]) == 2 and
                 all(type(v) is float and isfinite(v) for v in numbers[i]), "finite_unique_native_scores_required")
            outputs[key] = {"ordinal": key[0], "condition": key[1], "layout": key[2], "logits": numbers[i]}
    order = coordinates()
    need(set(outputs) == set(order) and len(outputs) == len(order) and stable == set(expected)
         and all(len(timings[w]) == count for w, count in expected.items()), "complete_width_or_score_scope_changed")
    summary = [{"width": w, "seconds": timings[w], "first_native_batch_repeat_exact": True} for w in expected]
    return [outputs[key] for key in order], summary


def run(args, work):
    start = monotonic()
    authenticate_protocol()
    common, engine, loader, adapters = load_parent(args.e314_stage)
    import torch

    cfg = common.plan()
    engine.require_runtime(cfg, torch)
    models = assigned(cfg)
    need(type(args.slot) is int and 0 <= args.slot < len(models), "invalid_model_slot")
    key = common.model_key(models[args.slot])
    pins = common.pins(cfg)
    verify_tokenizer(args.model_root / "model", cfg["tokenizer_files"])
    need({p.name for p in args.inference.iterdir()} == {"reader-receipt.json", "blind-wire.json"},
         "inference_folder_has_unregistered_custody_files")
    receipt = validate_receipt(decode(private_read(args.inference / "reader-receipt.json",
                                                  128 * 1024, args.reader_receipt_sha256)))
    meta_bind = binding(args.slot, key, args.reader_receipt_sha256)
    model, tok, stack, meta = loader.load_checkpoint(args.model_root, *models[args.slot])
    try:
        engine.authenticate_loaded(cfg, model, tok, meta, pins[key])
        reader = Reader(model, stack, tok, torch, adapters.mixed_precision, receipt["candidate_token_ids"])
        memory = lambda: engine.memory(torch)
        torch.cuda.reset_peak_memory_stats()
        probe = preflight(reader, receipt, start, memory)
        admit = write_owner(work / "admission.json", {**meta_bind, **probe})
        if not probe["go"]:
            write_owner(work / "terminal.json", {
                **meta_bind, "status": "generated-admission-stop", "responses": 0,
                "predictions_sha256": None, "admission_sha256": admit, "gold_accessed": False,
            })
            return 2
        wire = validate_wire(decode(private_read(args.inference / "blind-wire.json", 64 * 1024 * 1024,
                                                receipt["blind_wire_sha256"])), receipt,
                             len(tok), set(tok.all_special_ids))
        rows, clocks = native_inference(reader, wire, receipt, start, memory)
        scope_guard(start, memory)
        result = {
            **meta_bind, "status": "complete", "blind_wire_sha256": receipt["blind_wire_sha256"],
            "candidate_token_ids": receipt["candidate_token_ids"], "checkpoint_registry_sha256": CHECKPOINT_REGISTRY_PIN,
            "adapter_sha256": meta["adapter_sha256"],
            "model_fingerprints_sha256": sha(meta["model_fingerprints"].encode("utf-8")),
            "admission_sha256": admit, "application_s": monotonic() - start,
            "memory": memory(), "width_timing": clocks, "rows": rows,
        }
        need(positive(result["application_s"]) and result["application_s"] <= MAX_APPLICATION
             and memory_ok(result["memory"]), "complete_application_resource_bound")
        output = write_owner(work / "predictions.json", result)
        scope_guard(start, memory)
        write_owner(work / "terminal.json", {
            **meta_bind, "status": "complete", "responses": len(rows), "predictions_sha256": output,
            "admission_sha256": admit, "gold_accessed": False,
        })
        print(json.dumps({"slot": args.slot, "status": "complete", "responses": ROWS * 8}))
        return 0
    finally:
        stack.close()


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("e314-stage", "inference", "model-root", "work"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--reader-receipt-sha256", required=True)
    parser.add_argument("--slot", type=int, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    need(0 <= args.slot < 7, "model_slot_outside_frozen_roster")
    try:
        work = args.work / f"run-{args.slot:02d}"
        work.mkdir(mode=0o700)
        return run(args, work)
    except (AssertionError, ValueError, TypeError, RuntimeError, OSError, KeyError, AttributeError) as error:
        raw = str(error)
        code = raw if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{1,88}", raw) else "scope_limit_or_runtime_failure"
        print(json.dumps({"slot": args.slot, "status": "reader_scope_stop", "reason": code}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
