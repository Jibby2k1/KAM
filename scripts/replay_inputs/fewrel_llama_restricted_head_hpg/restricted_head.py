"""Compare the stock full vocabulary and an exact two-row LM head on unchanged full B4."""
from argparse import ArgumentParser
from hashlib import file_digest
import importlib.util
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
ROUTES = ("full", "restricted")


def load_e125(directory, plan):
    for name, expected in plan["pins"].items():
        with (directory / name).open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Pinned E125 {name} differs")
    spec = importlib.util.spec_from_file_location("frozen_e125", directory / "prefix.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    return original, original.load(directory / "protocol.json")


def reduced_weights(reader, device):
    torch = reader.torch
    head = reader.model.lm_head
    if type(head) is not torch.nn.Linear or head.bias is not None or head.weight.dtype != torch.bfloat16:
        raise ValueError("Expected the frozen bias-free BF16 Linear head")
    if len(reader.labels) != 2 or len(set(reader.labels)) != 2:
        raise ValueError("A and B must be distinct one-token rows")
    index = torch.tensor(reader.labels, dtype=torch.long, device=device)
    weights = head.weight.detach().index_select(0, index).contiguous()
    if weights.shape != (2, head.weight.shape[-1]) or not weights.is_contiguous():
        raise ValueError("Frozen two-row projection shape differs")
    if not torch.equal(weights.view(torch.int16), head.weight.detach()[reader.labels].contiguous().view(torch.int16)):
        raise ValueError("Two-row weight slice differs from the original BF16 bits")
    return weights


def get_projection(reader):
    cuda = reader.torch.cuda
    cuda.synchronize()
    start_memory = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    projection = reduced_weights(reader, "cuda")
    cuda.synchronize()
    elapsed = perf_counter_ns() - start
    resident = cuda.memory_allocated() - start_memory
    logical = projection.numel() * projection.element_size()
    if resident < logical:
        raise ValueError("Persistent projection active allocation is smaller than its storage")
    return projection, {
        "logical_weight_bytes": logical, "resident_incremental_bytes": resident,
        "setup_elapsed_ns_including_slice_check": elapsed,
        "setup_peak_incremental_bytes": cuda.max_memory_allocated() - start_memory,
    }


def hidden_rows(original, reader, ids, device):
    token_ids, mask, index = original.right_pad(reader.torch, ids, reader.codec.pad_token_id, device)
    hidden = reader.model.model(input_ids=token_ids, attention_mask=mask, use_cache=False).last_hidden_state[index]
    if hidden.shape[0] != 4 or hidden.dtype != reader.torch.bfloat16:
        raise ValueError("Expected four native BF16 last-real-token hidden rows")
    return hidden


def score_head(reader, hidden, projection, route):
    if route == "full":
        selected = reader.model.lm_head(hidden)[:, reader.labels].contiguous()
    elif route == "restricted":
        selected = reader.torch.nn.functional.linear(hidden, projection).contiguous()
    else:
        raise ValueError("Unknown LM-head route")
    if selected.shape != (4, 2) or selected.dtype != reader.torch.bfloat16:
        raise ValueError("Expected four pairs of BF16 A/B logits")
    return selected.view(reader.torch.int16).cpu().numpy().view(np.uint16)


def run_ids(original, reader, ids, projection, route, device, *, audit_hidden=False):
    with reader.torch.inference_mode():
        hidden = hidden_rows(original, reader, ids, device)
        scores = score_head(reader, hidden, projection, route)
        audit = hidden.contiguous().view(reader.torch.int16).cpu().numpy() if audit_hidden else None
    return scores, audit


def compare_logits_and_hidden(original, first, second, alignment):
    scores = original.compare(first[0], second[0], alignment)
    if first[1] is not None and second[1] is not None:
        if first[1].shape != second[1].shape:
            raise ValueError("Hidden projection inputs have different shapes")
        scores.update({"bf16_hidden_bit_matches": int((first[1] == second[1]).sum()),
                       "bf16_hidden_values": int(first[1].size)})
    return scores


def generated_fixture(original, cfg, reader, projection, source=None, device="cuda"):
    if source is not None:
        record = original.verify_source(source, cfg)
        file = source / "generated-reader.json"
        if original.digest(file) != record["files_sha256"]["generated-reader.json"]:
            raise ValueError("Inherited authored reader input differs")
        rows = original.load(file)["role_phrase"][0][0]
        original.validate_quartet(rows)
        reference, lengths = reader.forward(rows)
        ids = [reader.tokens(row) for row in rows]
        values, _ = run_ids(original, reader, ids, projection, "full", device)
        found = original.floats(values).astype(np.float32)
        if lengths != list(map(len, ids)) or not np.array_equal(found.view(np.uint32), reference.view(np.uint32)):
            raise ValueError("Full-vocabulary arm differs from the inherited Reader")
    rng = np.random.default_rng(cfg["generated"]["seed"])
    stats, attribution = {}, {}
    alignment = np.array([1, -1, -1, 1])
    shapes = []
    for prefix, suffix_widths in cfg["generated"]["shapes_prefix_then_suffix_lengths"]:
        vocab = min(reader.model.config.vocab_size, 10000)
        base = rng.integers(16, vocab, size=prefix).tolist()
        ids = [base+[32+i]+rng.integers(16,vocab,size=w-1).tolist() for i,w in enumerate(suffix_widths)]
        scores = {route: run_ids(original, reader, ids, projection, route, device, audit_hidden=True)
                  for route in ROUTES}
        row = compare_logits_and_hidden(original, scores["restricted"], scores["full"], alignment)
        with reader.torch.inference_mode():
            shared = hidden_rows(original, reader, ids, device)
            identical_input = {route: score_head(reader, shared, projection, route) for route in ROUTES}
        attributable = original.compare(identical_input["restricted"], identical_input["full"], alignment)
        original.add_row(stats, row)
        original.add_row(attribution, attributable)
        shapes.append({"prompt_lengths": list(map(len, ids)), "end_to_end": row,
                       "same_hidden_projection_only": attributable})
    return {"full_route_vs_inherited_reader_raw_bits_exact": source is not None,
            "shapes": shapes, "end_to_end": stats, "same_hidden_projection_only": attribution}


def measure(original, reader, rows, projection, route, persistent):
    cuda = reader.torch.cuda
    cuda.synchronize()
    allocated = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    ids = [reader.tokens(row) for row in rows]
    score = run_ids(original, reader, ids, projection, route, "cuda")
    cuda.synchronize()
    elapsed = perf_counter_ns() - start
    peak = cuda.max_memory_allocated() - allocated
    if elapsed <= 0 or peak <= 0:
        raise ValueError("Unexpected nonpositive timing or CUDA peak")
    return score, ids, {
        "elapsed_ns": elapsed, "peak_incremental_bytes": peak,
        "adjusted_peak_incremental_bytes": peak + (persistent if route == "restricted" else 0),
    }


def warm_pair(original, reader, rows, projection, order):
    records, ids = {}, {}
    for route in order:
        ids[route] = [reader.tokens(row) for row in rows]
        records[route] = run_ids(original, reader, ids[route], projection, route, "cuda", audit_hidden=True)
    if ids["full"] != ids["restricted"]:
        raise ValueError("Natural warmup changed the original token sequence")
    alignment = np.asarray([row["alignment"] for row in rows])
    return compare_logits_and_hidden(original, records["restricted"], records["full"], alignment)


def route_summaries(pool, families):
    result = {}
    for route in ROUTES:
        observations = [row for family in families for member in pool[family] for row in member[route]]
        summary = {"observations": len(observations)}
        for field in ("elapsed_ns", "peak_incremental_bytes", "adjusted_peak_incremental_bytes"):
            median,p95 = np.quantile([row[field] for row in observations], [0.5,0.95])
            summary[field] = {"median": float(median), "p95": float(p95)}
        result[route] = summary
    return result


def natural(original, reader, projection, persistent, panel, e125, timing):
    families = e125["natural_selection"]["families"]
    n = e125["natural_selection"]["per_family"]
    if timing["warmup_pairs_per_quartet"] != 1 or timing["timed_pairs_per_quartet"] != 3 or n != 12:
        raise ValueError("Timing schedule differs")
    rng = np.random.default_rng(timing["route_order_seed"])
    entries = [(family,index) for family in families for index in range(n)]
    orders = {family:rng.permutation([False,True]*(n//2)) for family in families}
    pool = {family:[{route:[] for route in ROUTES} for _ in panel[family]] for family in families}
    warm, timed = {}, {}
    print("Starting 36 paired natural warmups", flush=True)
    for item in rng.permutation(len(entries)):
        family,index = entries[int(item)]
        order = ROUTES[::-1] if orders[family][index] else ROUTES
        original.add_row(warm, warm_pair(original, reader, panel[family][index], projection, order))
    for sweep in range(timing["timed_pairs_per_quartet"]):
        for item in rng.permutation(len(entries)):
            family,index = entries[int(item)]
            rows = panel[family][index]
            order = ROUTES[::-1] if bool(orders[family][index]) ^ bool(sweep % 2) else ROUTES
            scores, ids = {}, {}
            for route in order:
                values, id_rows, metrics = measure(original, reader, rows, projection, route, persistent)
                scores[route], ids[route] = values, id_rows
                pool[family][index][route].append(metrics)
            if ids["full"] != ids["restricted"]:
                raise ValueError("Paired raw-prompt preparation produced different IDs")
            alignment = np.asarray([row["alignment"] for row in rows])
            original.add_row(timed, compare_logits_and_hidden(original, scores["restricted"], scores["full"], alignment))
        print(f"Completed timing sweep {sweep+1}", flush=True)
    draws = np.random.default_rng(timing["bootstrap_seed"]).integers(0,n,size=(timing["bootstrap_draws"],len(families),n))
    routes=route_summaries(pool,families)
    ratios={key:original.pair_ratio(pool,"restricted","full",key,families,draws)
            for key in ("elapsed_ns","peak_incremental_bytes","adjusted_peak_incremental_bytes")}
    if any(row["observations"] != 108 for row in routes.values()):
        raise ValueError("Incomplete timed sample")
    return {"quartets":len(entries), "warmup":warm,"timed":timed,"routes":routes,"paired_ratios":ratios}


def exact(row):
    return (row["bf16_bit_matches"] == row["bf16_logit_values"]
            and row["view_decision_or_tie_changes"] == row["view_tie_status_changes"]
            == row["pooled_decision_or_tie_changed"] == 0
            and row.get("bf16_hidden_bit_matches") == row.get("bf16_hidden_values"))


def verdict(generated, measured):
    preflight = generated["full_route_vs_inherited_reader_raw_bits_exact"]
    fidelity = {
        "generated": exact(generated["end_to_end"]) and exact(generated["same_hidden_projection_only"]),
        "natural_warmup": exact(measured["warmup"]),
        "natural_timed": exact(measured["timed"]),
    }
    strict = bool(preflight and all(fidelity.values()))
    ratio=measured["paired_ratios"]["elapsed_ns"]
    reference, candidate = (measured["routes"][route] for route in ROUTES)
    p95=candidate["elapsed_ns"]["p95"]/reference["elapsed_ns"]["p95"]
    peaks={metric:candidate["adjusted_peak_incremental_bytes"][metric]/reference["adjusted_peak_incremental_bytes"][metric]
           for metric in ("median","p95")}
    timing={"paired_median_elapsed_at_most_0p98":ratio["median"]<=0.98,
            "paired_elapsed_upper95_under_1":ratio["conditional_95pct"][1]<1,
            "p95_elapsed_at_most_1p02":p95<=1.02,
            "adjusted_median_peak_at_most_1p01":peaks["median"]<=1.01,
            "adjusted_p95_peak_at_most_1p01":peaks["p95"]<=1.01}
    return {"strict_fidelity_by_stage":fidelity,"strict_fidelity_gate":strict,
            "practical_subgates":timing,"registration_gate_passes":strict and all(timing.values()),
            "descriptive_only_for_fidelity":not strict,"elapsed_p95_ratio":p95,"adjusted_peak_ratios":peaks}


def run(args, plan):
    original,e125=load_e125(args.e125,plan)
    panel,admission=original.natural_panel(args.source,e125)
    if admission!=original.load(args.e125/"natural-selection-seal.json") or admission["selected_quartets"]!=36:
        raise ValueError("E125 roster replay differs")
    original.save(args.work/"input-seal.json",admission)
    reader=original.reader_class(args.source)(args.model)
    for name in ("torch","transformers","tokenizers"):
        if reader.runtime[name]!=e125["pins"][name]:
            raise ValueError("Frozen runtime differs")
    if (reader.runtime["registered_model_pin"]!=e125["pins"]["registered_model_pin_sha256"]
            or reader.model.config._attn_implementation!="sdpa" or reader.model.training
            or next(reader.model.parameters()).dtype!=reader.torch.bfloat16):
        raise ValueError("Frozen BF16 SDPA model differs")
    projection, setup=get_projection(reader)
    generated=generated_fixture(original,e125,reader,projection,args.source)
    original.save(args.work/"generated-fixture.json",generated)
    print("Generated comparison complete; proceeding to the fixed timing sample",flush=True)
    measured=natural(original,reader,projection,setup["resident_incremental_bytes"],panel,e125,plan["timing"])
    result=verdict(generated,measured)
    fidelity={"generated_fixture_sha256":original.digest(args.work/"generated-fixture.json"),
              "natural_selection_sha256":original.digest(args.work/"input-seal.json"),
              "warmup":measured["warmup"],"timed":measured["timed"],
              "strict_fidelity_gate":result["strict_fidelity_gate"],"strict_fidelity_by_stage":result["strict_fidelity_by_stage"]}
    original.save(args.work/"fidelity.json",fidelity)
    report={"runtime":reader.runtime,"protocol_sha256":original.digest(HERE/"protocol.json"),
            "code_sha256":original.digest(Path(__file__)),"input_seal_sha256":original.digest(args.work/"input-seal.json"),
            "fidelity_sha256":original.digest(args.work/"fidelity.json"),"natural_gold_or_prior_scores_opened":False,
            "projection_setup":setup,"natural":measured,"decision":result}
    original.save(args.work/"aggregate.json",report)
    print(result,flush=True)


def main():
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    for name in ("work","source","e125","model"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    run(parser.parse_args(),json.loads((HERE/"protocol.json").read_bytes()))


if __name__=="__main__":
    main()
