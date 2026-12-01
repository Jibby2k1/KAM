"""Matched B1 RULER generation. This process receives only blind input."""
from argparse import ArgumentParser
from gc import collect
from importlib.metadata import version
import json
from pathlib import Path
from time import monotonic

from common import HERE, TOKEN_FILES, blind_rows, check, declared_stop_ids, digest, keyed, read, spec, write


class BudgetExceeded(RuntimeError):
    pass


def enforce_time(start, seconds):
    if monotonic() - start > seconds:
        raise BudgetExceeded("Application time cutoff reached")


def runtime(torch, execution):
    info = {p: version(p) for p in ("torch", "transformers", "tokenizers")}
    info["gpu"] = torch.cuda.get_device_name()
    check(info == execution["runtime"] and torch.cuda.device_count() == 1 and
          torch.cuda.is_bf16_supported(), "Unregistered GPU or BF16 software stack")
    return info


def configure(root, execution):
    from transformers import AutoTokenizer
    from kam_adapter_preservation import model_identity

    check(model_identity(root)[:2] == (execution["model_id"], execution["model_revision"]) and
          digest(root / "model-sha256.txt") == execution["model_registry_sha256"],
          "Registered HPG Llama identity differs")
    for name, pin in TOKEN_FILES.items():
        check(digest(root / "model" / name) == pin, "Native tokenizer or context config changed")
    cfg = read(root / "model" / "config.json")
    check(cfg["max_position_embeddings"] == execution["native_context"] == 8192 and
          cfg["bos_token_id"] == execution["registered_bos"], "Native Llama sequence budget changed")
    check(digest(HERE / "selection.json") == execution["historical_selection_sha256"],
          "Checkpoint selection differs")
    pins = read(HERE / "checkpoints.json")
    check(pins["selection_sha256"] == execution["historical_selection_sha256"] and
          set(pins["models"]) == {keyed(k) for k in execution["checkpoint_order"]},
          "Assignment checkpoint manifest incomplete")
    tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True, trust_remote_code=False)
    return pins["models"], tokenizer


def model_for(loader, root, triple, pins, execution):
    model, tok, stack, meta = loader(root, *triple)
    expected = {k: v for k, v in pins[keyed(triple)].items() if k != "selection_sha256"}
    check(all(json.loads(json.dumps(meta[k])) == v for k, v in expected.items()),
          "Loaded assignment differs from the exact historical checkpoint")
    check(model.config.model_type == "llama" and model.config._attn_implementation == execution["attention"] and
          model.config.max_position_embeddings == execution["native_context"] == 8192 and
          str(model.dtype) == execution["model_dtype"] and tok.pad_token_id is not None and not model.training,
          "Unexpected BF16/SDPA context configuration")
    eos = declared_stop_ids(model.generation_config.eos_token_id, model.config.eos_token_id, tok, execution)
    return model, tok, stack, eos


def greedy_ids(step, eos, limit):
    found = []
    for i in range(limit):
        symbol = step(i)
        if symbol in eos:
            return found, "eos", i + 1
        found.append(symbol)
    return found, "budget", limit


def generated(torch, stepper, pad, model, stack, tokenizer, ids, stop, execution):
    limit = execution["generation_cap"]
    check(len(ids) + limit <= execution["native_context"], "Decoding exceeds registered input-plus-generation capacity")
    torch.cuda.synchronize()
    start = monotonic()
    x, mask = pad([ids], tokenizer.pad_token_id)
    check(mask.dtype == torch.bool and x.shape == mask.shape == (1, len(ids)), "Expected registered B1 Boolean mask")
    cache = None
    last_token = None
    stack.reset()

    def step(index):
        nonlocal mask, cache, last_token
        if index:
            mask = torch.cat((mask, torch.ones_like(last_token, dtype=torch.bool)), dim=1)
        current = x if index == 0 else last_token
        check(mask.shape[-1] == len(ids) + index <= execution["native_context"],
              "Cache/query length no longer exact")
        logits, cache = stepper(model, stack, current, mask, cache, use_cache=True)
        last_token = logits.argmax(-1).unsqueeze(1)
        return int(last_token.item())

    try:
        tokens, reason, called = greedy_ids(step, stop, limit)
        completion = tokenizer.decode(tokens, skip_special_tokens=True)
        torch.cuda.synchronize()
        elapsed = monotonic() - start
    finally:
        stack.reset()
    return completion, {"generated_tokens": len(tokens), "decode_steps": called, "stop": reason}, elapsed


def memory(torch):
    return {"allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "reserved_bytes": int(torch.cuda.max_memory_reserved())}


def unload(stack):
    stack.close()
    # Caller releases model/stack references before the actual CUDA cache eviction.


def clear_cuda(torch):
    collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def projection(preflight_s, measures, settings, expected):
    outcomes = list(measures.values())
    check(len(outcomes) == expected and all(len(v["natural"]) == 2 for v in outcomes),
          "Cannot admit incomplete hardware timing")
    extrapolated = sum(v["load_s"] + v["unload_s"] +
                       sum(16 * sum(w["seconds"] for w in items) for items in v["natural"].values())
                       for v in outcomes)
    total = preflight_s + settings["headroom_factor"] * extrapolated + settings["closure_seconds"]
    peak = max(max(v["peak"].values()) for v in outcomes)
    go = total <= settings["projection_cap_seconds"] and peak <= settings["reserved_cap_bytes"]
    return {"projected_benchmark_wall_s_before_headroom": extrapolated,
            "projected_all_in_s": total, "max_measured_device_bytes": peak, "go": go}


def preflight(args, execution, panel_protocol, admission, pins, tokenizer,
              torch, loader, stepper, pad, canary, started):
    t = execution["timing"]
    inp = {str(w): blind_rows(args.blind, f"timing-{w}", execution, panel_protocol, admission, tokenizer)
           for w in execution["widths"]}
    sampled = tokenizer.encode(" 52", add_special_tokens=False)
    check(sampled and t["forced_prompt_width"] + execution["generation_cap"] == execution["native_context"],
          "Wrong forced context boundary")
    maximum = [execution["registered_bos"]] + [sampled[-1]] * (t["forced_prompt_width"] - 1)
    measures = {}
    common_stop = None
    for triple in execution["checkpoint_order"]:
        enforce_time(started, t["application_deadline_seconds"])
        tag = keyed(triple)
        torch.cuda.reset_peak_memory_stats()
        before = monotonic()
        model, tok, stack, stops = model_for(loader, args.model_root, triple, pins, execution)
        torch.cuda.synchronize()
        load = monotonic() - before
        if common_stop is None:
            common_stop = stops
        check(stops == common_stop and sampled[-1] not in stops, "EOS IDs changed across matched assignments")
        parity = canary(model, stack, tok)
        check(parity["cases"] == parity["same_argmax"] == 2, "Inherited cached greedy parity changed")
        sampled_times, warmups = {}, {}
        for width in execution["widths"]:
            key = str(width)
            rows = inp[key]
            check(len(rows) == t["natural_per_width_per_checkpoint"], "Wrong independent timing count")
            longest = max(rows, key=lambda row: len(row[1]))
            _, _, warm = generated(torch, stepper, pad, model, stack, tok, longest[1], stops, execution)
            warmups[key] = warm
            sampled_times[key] = []
            for _, ids in rows:
                enforce_time(started, t["application_deadline_seconds"])
                _, meta, elapsed = generated(torch, stepper, pad, model, stack, tok, ids, stops, execution)
                sampled_times[key].append({"seconds": elapsed, "prompt_tokens": len(ids), **meta})
        _, forced, seconds = generated(torch, stepper, pad, model, stack, tok, maximum, (), execution)
        check(forced == {"generated_tokens": 128, "decode_steps": 128, "stop": "budget"},
              "Forced upper context did not exercise the full registered reserve")
        peak = memory(torch)
        before = monotonic()
        unload(stack)
        del model, tok, stack
        clear_cuda(torch)
        measures[tag] = {"load_s": load, "unload_s": monotonic() - before,
                         "natural": sampled_times, "warmup_s": warmups,
                         "forced_8192_context_only": {"seconds": seconds, **forced},
                         "peak": peak, "legacy_cache_parity": parity}
        print("Timing completed for", tag, flush=True)
    used = monotonic() - started
    result = {**projection(used, measures, t, len(execution["checkpoint_order"])),
              "preflight_elapsed_s": used, "checkpoints": measures, "effective_eos_token_ids": sorted(common_stop),
              "input_phase": "disjoint timing only", "held_prompts_opened": False,
              "held_truth_opened": False, "context_ceiling": execution["native_context"],
              "generation_cap": execution["generation_cap"],
              "forced_width_count_total": len(measures), "timing_commitment": {
                  str(w): admission["artifacts"][f"blind/timing-{w}.jsonl"]["sha256"] for w in execution["widths"]}}
    write(args.work / "timing-admission.json", result)
    return result


def held_scores(args, execution, panel_protocol, admission, pins, tokenizer, measured,
                torch, loader, stepper, pad, started):
    stop = frozenset(measured["effective_eos_token_ids"])
    elapsed_limit = execution["timing"]["application_deadline_seconds"]
    rows = {str(w): blind_rows(args.blind, f"test-{w}", execution, panel_protocol, admission, tokenizer)
            for w in execution["widths"]}
    complete = {}
    for triple in execution["checkpoint_order"]:
        enforce_time(started, elapsed_limit)
        tag = keyed(triple)
        torch.cuda.reset_peak_memory_stats()
        model, tok, stack, new_stop = model_for(loader, args.model_root, triple, pins, execution)
        check(new_stop == stop, "Loaded EOS changed after timing")
        result = {}
        for key, pool in rows.items():
            records, times = [], []
            for identity, ids in pool:
                enforce_time(started, elapsed_limit)
                output, trace, elapsed = generated(torch, stepper, pad, model, stack, tok, ids, stop, execution)
                check(max(memory(torch).values()) <= execution["timing"]["reserved_cap_bytes"],
                      "Held device memory exceeded predeclared cap")
                records.append({"id": identity, "completion": output, "prompt_tokens": len(ids), **trace})
                times.append(elapsed)
            result[key] = {"rows": records, "summary": {"n": len(records), "s": sum(times),
                           "prompt_tokens": sum(r["prompt_tokens"] for r in records),
                           "generated_tokens": sum(r["generated_tokens"] for r in records)}}
        peak = memory(torch)
        check(max(peak.values()) <= execution["timing"]["reserved_cap_bytes"], "Held observed device memory exceeded predeclared cap")
        p = args.work / f"private-{tag}.json"
        write(p, {"tag": tag, "peak": peak, "by_width": result})
        complete[tag] = digest(p)
        unload(stack)
        del model, tok, stack
        clear_cuda(torch)
        print("Sealed matched held continuations for", tag, flush=True)
    return complete


def main(args):
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import CONTEXT, cache_check, next_logits, pad

    check(__debug__ and CONTEXT == 4096, "Original generic helper source contract changed")
    start = monotonic()
    execution, panel_protocol, admission = spec()
    terminal = args.work / "terminal.json"
    try:
        runtime_info = runtime(torch, execution)
        pins, tokenizer = configure(args.model_root, execution)
        measured = preflight(args, execution, panel_protocol, admission, pins, tokenizer,
                             torch, load_checkpoint, next_logits, pad, cache_check, start)
    except BudgetExceeded:
        write(terminal, {"status": "preflight-budget-stop", "held_prompts_opened": False, "held_truth_opened": False})
        return
    except (RuntimeError, ValueError, AssertionError):
        write(terminal, {"status": "preflight-execution-error", "held_prompts_opened": False, "held_truth_opened": False})
        raise
    if not measured["go"]:
        write(terminal, {"status": "preflight-stop", "held_prompts_opened": False, "held_truth_opened": False,
                         "timing_admission_sha256": digest(args.work / "timing-admission.json")})
        return
    try:
        result = held_scores(args, execution, panel_protocol, admission, pins, tokenizer, measured,
                             torch, load_checkpoint, next_logits, pad, start)
    except BudgetExceeded:
        write(terminal, {"status": "held-application-budget-stop", "held_prompts_opened": True,
                         "held_truth_opened": False, "grade_ready": False})
        return
    except (RuntimeError, ValueError, AssertionError):
        write(terminal, {"status": "held-execution-error", "held_prompts_opened": True,
                         "held_truth_opened": False, "grade_ready": False})
        raise
    seal = args.work / "score-seal.json"
    write(seal, {"phase": "test", "raw_continuation_sha256": result, "runtime": runtime_info,
                 "stage_lock_sha256": digest(HERE / "stage-lock.json"),
                 "effective_eos_token_ids": measured["effective_eos_token_ids"],
                 "execution_sha256": digest(HERE / "execution.json"),
                 "panel_admission_sha256": execution["panel_admission_sha256"],
                 "timing_admission_sha256": digest(args.work / "timing-admission.json"),
                 "held_blind_sha256": {str(w): admission["artifacts"][f"blind/test-{w}.jsonl"]["sha256"]
                                       for w in execution["widths"]},
                 "held_truth_opened": False, "complete_assignments": len(result)})
    write(terminal, {"status": "sealed-complete", "score_seal_sha256": digest(seal),
                     "total_elapsed_s": monotonic() - start, "held_truth_opened": False})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("work", "blind", "model-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
