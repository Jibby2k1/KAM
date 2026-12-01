"""Independently check E153 custody and scoring, emitting commitments and counts only."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
from hashlib import file_digest
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "stage-v1"))
from common import batch_order, encode_panel, ident, models
from numeric_diagnostic import classify, reference_set
import official_drop

CHECKS = ("official_em", "official_f1", "signed_exact", "unique_numeric")


def sha(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def close(x, y):
    return isclose(x, y, rel_tol=0, abs_tol=1e-12)


def verify_sources(stage, seal, protocol, tokenizer):
    import tokenizers
    import transformers
    from transformers import AutoTokenizer

    dependencies = {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__}
    assert all(version == protocol["runtime"][name] for name, version in dependencies.items())
    assert sha(stage / "source-seal.json") == sha(ROOT / "stage-v1/source-seal.json")
    assert sha(stage / "protocol.json") == seal["protocol_sha256"]
    assert sha(stage / "checkpoints.json") == seal["checkpoint_manifest_sha256"]
    assert sha(stage / "selection.json") == protocol["selection_sha256"]
    assert sha(ROOT / "stage-v1/official_drop.py") == protocol["official_scorer_sha256"]
    assert sha(ROOT / "numeric_diagnostic.py") == protocol["signed_parser_sha256"]
    assert all(sha(tokenizer / name) == digest for name, digest in seal["tokenizer_sha256"].items())
    for line in (ROOT.parent / "receipts/stage-SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert sha(stage / name) == digest
    assert not (stage / "gold.json").exists()
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    rows, counts = {}, {}
    for panel in ("benchmark", "timing"):
        rows[panel], prompts = encode_panel(stage, panel, tok, protocol, seal)
        assert batch_order(prompts["short"], 8) == batch_order(prompts["numeric"], 8)
        assert all(len(numeric) - len(short) == 21 for short, numeric in
                   zip(prompts["short"], prompts["numeric"], strict=True))
        counts[panel] = 2 * len(rows[panel])
    assert set(r["id"] for r in rows["benchmark"]).isdisjoint(r["id"] for r in rows["timing"])
    return tok, [row["id"] for row in rows["benchmark"]], counts


def verify_timing(timing, terminal, protocol, seal):
    assert timing["go"] and not timing["benchmark_prompts_deserialized_before_admission"]
    assert timing["main_b8_batches"] == 224
    assert timing["maximum_width"] == seal["panels"]["benchmark"]["max_prompt_width"]
    times = timing["checkpoints"]
    planned = protocol["timing"]
    realtime = 0.0
    for row in times.values():
        forced = row["forced_96_worst_b8_s"]
        assert len(forced) == planned["repeats"] and len(row["natural_timing_batches_s"]) == 6
        assert all(isfinite(x) and x > 0 for x in forced + row["natural_timing_batches_s"])
        assert row["historical_exact_prefix_cases"] == 16
        assert 0 < row["peak_allocated_mib"] <= planned["max_peak_mib"]
        fixture = row["historical_cache_fixture"]
        assert fixture["cases"] == fixture["same_argmax"] == 2
        realtime += 32 * max(forced) + row["load_s"] + row["release_s"]
    projected_main = planned["slack"] * realtime
    projected_all = timing["preflight_wall_s"] + projected_main + planned["leave_s"]
    assert abs(projected_main - timing["projected_main_s"]) < 1e-8
    assert abs(projected_all - timing["projected_all_in_s"]) < 1e-8
    assert 0 < terminal["program_wall_s"] < projected_all <= planned["allow_max_s"]
    return {
        "passed": True,
        "projected_all_in_s": timing["projected_all_in_s"],
        "program_wall_s": terminal["program_wall_s"],
        "worst_forced_96_b8_s": max(max(row["forced_96_worst_b8_s"]) for row in times.values()),
        "peak_allocated_mib": max(row["peak_allocated_mib"] for row in times.values()),
        "forced_96_b8_measurements": sum(len(row["forced_96_worst_b8_s"]) for row in times.values()),
        "native_preflight_b8_batches": sum(len(row["natural_timing_batches_s"]) for row in times.values()),
        "historical_exact_prefix_cases": sum(row["historical_exact_prefix_cases"] for row in times.values()),
        "held_b8_batches": timing["main_b8_batches"],
    }


def verify_accounting(path):
    first, *steps = [row.split("|") for row in path.read_text().splitlines()]
    job, state, exit_code, elapsed, limit, resources, _, partition = first
    assert job == "53725583" and state == "COMPLETED" and exit_code == "0:0"
    assert "gres/gpu=1" in resources.split(",") and partition == "hpg-rtx6000"
    assert {row[0].rsplit(".", 1)[1] for row in steps} == {"batch", "extern"}
    assert all(row[1:4] == [state, exit_code, elapsed] for row in steps)
    return {"job": int(job), "state": state, "exit_code": exit_code, "elapsed_s": int(elapsed),
            "limit_min": int(limit), "gpus": 1, "partition": partition}


def verify_cell(tok, truth, trace_bank, cap, eos_ids):
    counts = Counter()
    tokens, decoded = {}, {}
    strict_hits = unique_hits = 0
    for key, trace in trace_bank.items():
        assert set(trace) == {"tokens", "first_eos"}
        raw = trace["tokens"]
        assert all(type(v) is int and v >= 0 and v not in eos_ids for v in raw)
        stop = trace["first_eos"]
        if stop is None:
            assert len(raw) == 96
        else:
            assert set(stop) == {"step", "token_id"} and stop["token_id"] in eos_ids
            assert type(stop["step"]) is int and 1 <= stop["step"] == len(raw) + 1 <= 96
        tokens[key] = raw[:cap]
        decoded[key] = tok.decode(tokens[key], skip_special_tokens=True).strip()
        counts["eos" if stop is not None and stop["step"] <= cap else "budget"] += 1
        counts["decoded_empty"] += not decoded[key]
        counts["generated_tokens"] += len(tokens[key])
        q, = truth[key]["qa_pairs"]
        assert q["query_id"] == key
        _, strict, unique = classify(decoded[key])
        refs = reference_set(q)
        strict_hits += strict in refs
        unique_hits += unique in refs
    with redirect_stdout(StringIO()):
        em, f1 = official_drop.evaluate_json(truth, decoded)
    n = len(truth)
    return tokens, decoded, dict(counts), (em, f1, strict_hits / n, unique_hits / n)


def audit(args):
    stage, run = args.stage, args.run
    protocol = read(stage / "protocol.json")
    seal = read(stage / "source-seal.json")
    n = seal["panels"]["benchmark"]["size"]
    checkpoint_pins = read(stage / "checkpoints.json")["models"]
    summary = read(args.aggregate)
    terminal = read(run / "terminal.json")
    timing = read(run / "timing-admission.json")
    keys = {ident(row) for row in models(protocol)}
    commits = terminal["private_output_sha256"]
    assert keys == commits.keys() == timing["checkpoints"].keys() == checkpoint_pins.keys()
    assert keys == summary["checkpoint_results"].keys()
    assert terminal["status"] == "complete" and terminal["benchmark_prompts_deserialized"]
    assert terminal["completed_benchmark_checkpoints"] == len(keys) == 7
    assert terminal["protocol_sha256"] == summary["protocol_sha256"] == sha(stage / "protocol.json")
    assert terminal["timing_admission_sha256"] == sha(run / "timing-admission.json")
    assert summary["raw_terminal_sha256"] == sha(run / "terminal.json")
    files = {key: run / f"output-{key}.json" for key in keys}
    assert set(run.glob("output-*.json")) == set(files.values())
    assert all(sha(path) == commits[key] for key, path in files.items())
    assert sha(args.gold) == seal["scorer_gold_sha256"]
    tok, order, prompt_counts = verify_sources(stage, seal, protocol, args.tokenizer)
    truth = read(args.gold)
    assert list(truth) == order and len(order) == n == summary["held_components"] == 128
    time_summary = verify_timing(timing, terminal, protocol, seal)
    timing_and_stop_configs = []
    cells = Counter()
    action_totals = {}
    numeric_same = Counter()
    all_cell_means = {}
    for key in sorted(keys):
        result = read(files[key])
        expect = summary["checkpoint_results"][key]
        assert result["run"] == key and result["source_seal_sha256"] == sha(stage / "source-seal.json")
        assert result["selection_sha256"] == protocol["selection_sha256"]
        assert result["adapter_sha256"] == checkpoint_pins[key]["adapter_sha256"]
        assert result["runtime_gpu"] == protocol["runtime"]["expected_gpu"]
        history = result["b8_timings_s"]
        assert len(history) == 32 and all(isfinite(x) and x > 0 for x in history)
        assert close((sorted(history)[15] + sorted(history)[16]) / 2, expect["b8_batch_p50_s"])
        assert result["peak_allocated_mib"] == expect["peak_allocated_mib"]
        config = result["original_effective_stop_config"]
        assert config == timing["checkpoints"][key]["effective_stop_config"] == expect["effective_stop_config"]
        assert config["base_config_sha256"] == seal["tokenizer_sha256"]["config.json"]
        expected_pad = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
        assert config["pad_token_id"] == expected_pad
        assert config["effective_eos_ids"] == [128001, 128009]
        assert len(config["generation_config_file_sha256"]) == 64
        timing_and_stop_configs.append(config)
        assert result["token_traces"].keys() == protocol["wording"].keys()
        all_cell_means[key] = {}
        for wording, bank in result["token_traces"].items():
            assert list(bank) == order
            by_cap = {}
            for cap in (32, 96):
                cell = f"{wording}{cap}"
                by_cap[cap] = verify_cell(tok, truth, bank, cap, set(config["effective_eos_ids"]))
                _, _, counts, actual = by_cap[cap]
                assert counts == expect["stop_counts"][cell]
                vals = expect["cell_means"][cell]
                assert all(close(x, vals[name]) for x, name in zip(actual, CHECKS, strict=True))
                cells[cell] += 1
                action_totals.setdefault(cell, Counter()).update(counts)
                all_cell_means[key][cell] = dict(zip(CHECKS, actual, strict=True))
            if wording == "numeric":
                a, b = by_cap[32], by_cap[96]
                assert a == b
                numeric_same["by_tokens"] += len(a[0])
                numeric_same["by_decoded_text"] += len(a[1])
                numeric_same["stopped_by_eos_at_both_caps"] += a[2]["eos"]
    assert all(row == timing_and_stop_configs[0] for row in timing_and_stop_configs)
    for arch, block in summary["paired_summary"]["arms"].items():
        arms = [x for x in keys if x.endswith(f"-{arch}")]
        assert len(arms) == (1 if arch == "pretrained" else 3)
        for name, vals in block["cells"].items():
            for metric in CHECKS:
                assert close(sum(all_cell_means[x][name][metric] for x in arms) / len(arms), vals["mean"][metric])
    accounting = verify_accounting(run / "slurm-accounting.txt")
    assert time_summary["program_wall_s"] < accounting["elapsed_s"] < accounting["limit_min"] * 60
    assert summary["official_grader_exact_per_cell"] and summary["private_rows_exported"] == 0
    return {
        "experiment": "E153",
        "status": "independent-custody-and-cell-checks-passed",
        "private_rows_exported": 0,
        "checkpoint_count": len(keys),
        "checkpoint_cells_checked": dict(cells),
        "whole_prompt_token_fingerprints": prompt_counts,
        "independent_official_evaluate_json_per_cell": True,
        "matched_aggregate_architecture_cell_means": True,
        "numeric_caps_exact": dict(numeric_same),
        "aggregate_stops": {name: dict(rows) for name, rows in action_totals.items()},
        "common_effective_stop_config": timing_and_stop_configs[0],
        "timing": time_summary,
        "accounting": accounting,
        "commitments": {"aggregate": sha(args.aggregate), "source_seal": sha(stage / "source-seal.json"),
                        "terminal": sha(run / "terminal.json"), "timing": sha(run / "timing-admission.json"),
                        "accounting": sha(run / "slurm-accounting.txt"),
                        "outputs": commits},
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("stage", "run", "gold", "tokenizer", "aggregate", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    arguments = parser.parse_args()
    result = audit(arguments)
    with arguments.output.open("x") as out:
        json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
