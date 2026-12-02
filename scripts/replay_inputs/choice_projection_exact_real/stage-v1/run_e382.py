"""Audit the origin of matched generated device projection mismatches."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter

from dyadic_e382 import SIGN, decode_bits, dot


STUDY = "kam-e382-frozen-head-real-dot-localization-v1"
E373_STAGE = "27cf0d0aba4ea4f8102f76eb21e9ec984910b2c067ebcb4ed61435ff553299fa"
E373_SAFE = {"l4": "0ea3ebf05de2acc78310bd53e2b00f5b4e082a89b38dc4122d8706089a6ecc6b",
             "rtx": "be3e8fca6bf04820d21af850fb0fd43dcac5ec76b67804caaebcee1840dc04c7"}
EXPECTED = ("run_e373", "run_e355", "head_e355", "history_e373", "projection_e355", "reduction_e373")
HERE = Path(__file__).resolve().parent


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pin(data):
    return sha256(data).hexdigest()


def inherit(args):
    directory = args.e373_stage.resolve()
    manifest = (directory / "E373_STAGE.sha256").read_bytes()
    need(pin(manifest) == E373_STAGE, "unexpected E373 source manifest")
    for line in manifest.decode("ascii").splitlines():
        expected, name = line.split(maxsplit=1)
        path = directory / name
        need(path.resolve().parent == directory and not path.is_symlink()
             and pin(path.read_bytes()) == expected, "E373 inherited file changed")
    sys.path.insert(0, str(directory))
    modules = tuple(import_module(name) for name in EXPECTED)
    need(all(Path(module.__file__).resolve() == directory / (name + ".py")
             for module, name in zip(modules, EXPECTED, strict=True)), "E373 inherited module shadowed")
    receipt = args.e373_safe.read_bytes()
    need(pin(receipt) == E373_SAFE[args.device], "E373 prior complete aggregate changed")
    return (*modules, json.loads(receipt))


def bits_rows(torch, tensor):
    return [[int(item) & 0xFFFF for item in row] for row in
            tensor.detach().cpu().contiguous().view(torch.int16).reshape(-1, tensor.shape[-1]).tolist()]


def oracle(torch, panels, selected, source, bench, begin):
    decoded_weight = [tuple(map(decode_bits, row)) for row in bits_rows(torch, selected)]
    result = {}
    for panel, batches in panels.items():
        for batch, cases in batches.items():
            for family, payload in cases.items():
                bench.check_envelope(torch, begin)
                x = [tuple(map(decode_bits, row)) for row in bits_rows(torch, payload)]
                facts = []
                for row in x:
                    row_facts = []
                    for w in decoded_weight:
                        value = dot(row, w)
                        status, code = value.bracket()
                        nearest = value.nearest()
                        need(status != "certified" or code == nearest, "conditional bracket differs from exact oracle")
                        row_facts.append((nearest, status))
                    facts.append(row_facts)
                result[panel, batch, family] = facts
    need(len(result) == 2 * len(source.BATCHES) * len(source.FAMILIES), "missing exact-dot source panels")
    return result


def numerical_same(a, b):
    return a == b or (a in (0, SIGN) and b in (0, SIGN))


def count_lanes(torch, tensors, facts, sources, native):
    bit_sets = {name: bits_rows(torch, sample) for name, sample in tensors.items()}
    stock = bit_sets[native]
    compared = defaultdict(Counter)
    for name, values in bit_sets.items():
        counts = compared[name]
        for exact_row, output_row, stock_row in zip(facts, values, stock, strict=True):
            for (nearest, status), observed, native_value in zip(
                    exact_row[:len(output_row)], output_row, stock_row, strict=True):
                counts["compared"] += 1
                counts["interval/" + status] += 1
                if observed != nearest:
                    counts["exact_real_bit_mismatches"] += 1
                    counts["exact_real_numeric_mismatches"] += int(not numerical_same(observed, nearest))
                    counts["exact_real_signed_zero_only"] += int(numerical_same(observed, nearest))
                    counts["exact_real_certified_bit_mismatches"] += int(status == "certified")
                if name in sources and observed != native_value:
                    counts["division_of_paths/discordant"] += 1
                    counts["division_of_paths/interval/" + status] += 1
                    if nearest == native_value:
                        counts["division_of_paths/stock_nearest"] += 1
                    elif nearest == observed:
                        counts["division_of_paths/restriction_nearest"] += 1
                    else:
                        counts["division_of_paths/neither_nearest"] += 1
    return {name: dict(counts) for name, counts in compared.items()}


def run(args, torch):
    start = perf_counter()
    parent, bench, head, history, projection, sweep, reference = inherit(args)
    runtime = bench.authenticate_runtime(torch, args.device)
    need(runtime["BF16_reduced_precision_reduction_setting"] is True and runtime["TF32_matmul_setting"] is False,
         "untouched backend not equal to pinned defaults")
    preferred = torch.backends.cuda.preferred_blas_library()
    need(str(preferred) == reference["runtime"]["preferred_blas"], "E373 BLAS preference differs")
    e355 = parent.lock_history(args.device, runtime)
    base = args.model_root / "model"
    pins = head.verify_registry(args.e314_stage)
    token_ids = bench.verify_token_vocabulary(base / "tokenizer.json", pins["tokenizer.json"])
    torch.cuda.reset_peak_memory_stats()
    weight, provenance = head.load_head(torch, base, pins, device="cuda", shape=head.HEAD_SHAPE)
    need({key: value for key, value in provenance.items() if key != "loader_wall"}
         == {key: value for key, value in reference["weight_provenance"].items() if key != "loader_wall"},
         "E373 decoded head differs")
    panels, panel_pins = parent.gpu_panel(torch, weight, e355["generated_input_hashes_by_batch"])
    need(panel_pins == reference["input"]["generated_hashes"], "E373 reused fixture is not bit exact")
    packs = {count: projection.pack(torch, weight, projection.CANDIDATE_IDS[:count])[0]
             for count in projection.CANDIDATE_COUNTS}
    exact = oracle(torch, panels, packs[4][0], projection, bench, start)
    geometry = [(name, count, batch, index, family, scale) for name in sweep.PANEL_NAMES
                for count in projection.CANDIDATE_COUNTS for batch in projection.BATCHES
                for index, (family, scale) in enumerate(projection.FAMILIES)]

    def block(mode):
        out = {}
        for name, count, batch, index, family, scale in geometry:
            if index == 0:
                bench.check_envelope(torch, start)
            out[name, count, batch, index] = sweep.observe_case(
                torch, panels[name][batch][family, scale], weight, packs[count])
        need(torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cuda.preferred_blas_library() == preferred,
             "unregistered runtime drift")
        return out

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        blocks = sweep.reduction_sweep(torch.backends.cuda.matmul, torch.cuda.synchronize, block)
    parent_rows = reference["case_count_only_contrasts"]
    need(len(parent_rows) == len(geometry), "E373 exact template rows changed")
    pools = defaultdict(lambda: defaultdict(Counter))
    scoped = []
    native = "on_initial/stock_full"
    candidates = ("off/contiguous_candidates", "off/zero_padded_128")
    for (name, count, batch, index, family, scale), ref in zip(geometry, parent_rows, strict=True):
        key = (name, count, batch, index)
        cells = {mode: blocks[mode][key][0] for mode in sweep.MODES}
        need((ref["panel"], ref["choice_count"], ref["batch"], ref["family"], ref["scale"])
             == (name, count, batch, family, scale)
             and all(blocks[m][key][2] for m in sweep.MODES)
             and sweep.grade_cell(torch, cells) == ref["contrasts"],
             "matched GPU numeric fields fail exact original sealed counts")
        tensors = {mode + "/" + lane: data for mode, lanes in cells.items() if mode != "on_restored"
                   for lane, data in lanes.items()}
        metric = count_lanes(torch, tensors, exact[name, batch, (family, scale)], candidates, native)
        for sub in ("complete", name):
            for lane, value in metric.items():
                pools[sub][lane].update(value)
        scoped.append({"panel": name, "choices": count, "batch": batch, "family": family, "scale": scale,
                       "aggregate_counts": metric})
    overall = {scope: {name: dict(totals) for name, totals in lanes.items()} for scope, lanes in pools.items()}
    stock = overall["complete"][native]
    compact = overall["complete"][candidates[0]]
    need(stock["compared"] == compact["compared"] == 6318, "registered geometry count changed")
    peak = bench.check_envelope(torch, start)
    answers = {name: {reason: overall["complete"][name].get(reason, 0) for reason in (
        "division_of_paths/discordant", "division_of_paths/interval/certified", "division_of_paths/stock_nearest",
        "division_of_paths/restriction_nearest", "division_of_paths/neither_nearest",
        "exact_real_certified_bit_mismatches")} for name in candidates}
    return {"study": STUDY, "stage_manifest_sha256": args.stage_sha256, "generated_only": True,
            "protocol_sha256": pin((HERE/"PROSPECTIVE_E382.md").read_bytes()),
            "E373_safe_sha256": E373_SAFE[args.device], "all_312_E373_contrast_rows_exact": True,
            "runtime": runtime, "candidate_token_ids": token_ids, "E373_stage_sha256": E373_STAGE,
            "aggregate": overall, "residual_shape_disagreements": answers,
            "scoped_aggregate_counts": scoped, "peak": peak, "wall_s": perf_counter() - start,
            "stock_certified_bit_mismatches": stock.get("exact_real_certified_bit_mismatches", 0),
            "raw_sources_exact_sums_or_logits_exported": False, "native_scores_read": False}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("e373-stage", "e373-safe", "e314-stage", "model-root", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--device", choices=tuple(E373_SAFE), required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    aggregate = run(args, torch)
    raw = (json.dumps(aggregate, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    with args.output.open("xb") as handle:
        handle.write(raw)
    print(pin(raw))
