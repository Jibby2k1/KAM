"""Reduce authenticated E436 completions to label-blind format counts."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat

import program_readout


STUDY = "kam-finqa-reader-shape-e447-v1"
PARENT_STUDY = "kam-finqa-operand-reader-e436-v1"
PARENT_PROTOCOL = "7dcc84f33cc29698dc0e9fb0b4570c91c4af9b0599dc25fc313d57f519f1cab8"
PARENT_STAGE = "b77f6a14108fe3887267f2e93c84bec295d97b1fb39085673e3f473b08bf56d0"
PARENT_QUALIFICATION = "620b6576763533e9997b6f8b14ad67259dd7802384627596ad1327b71883b56b"
SOURCE_INPUT = "7bb94831d6d21f146edef62f4eb095b3d8b3f0005ce157acd5dba0ee9a29e14e"
PARENT_RECEIPT = "bf9883798da2dd3dca4a1689cdedef22cc495c82e8ce479cf735b4bdac47f3f5"
PARENT_PREDICTIONS = "a3daa06e4462c62f86286604f08c48390ccd45b2a60feef3107848e581117120"
PARENT_PARSER_PIN = "2048c2227a90311353c48864fbd5c1d39040f37bf0e2850b69fc27bd5774c40b"
ROOT = Path(__file__).resolve().parent
MANIFEST = "E447_SHAPE.sha256"
FILES = {"PROSPECTIVE_SHAPE_E447.md", "program_readout.py", "shape_e447.py", "fixture_shape_e447.py",
         "GUIDE_SHAPE_E447.md", "GENERATED_SHAPE_E447.safe.json"}
COUNT = 690
MAX_PROMPT = 611
BUCKETS = (256, 384, 512, 768)
BATCH = 16
CAP = 96
HEADER = {"study", "protocol_sha256", "stage_sha256", "qualification_sha256", "input_sha256",
          "predictions_sha256", "views", "batch_size", "max_new_tokens", "runtime", "generation",
          "no_owner_key_opened"}
RUNTIME = {"torch", "transformers", "accelerator", "cuda_runtime", "device_bytes", "dtype",
           "tf32_allowed", "backbone", "revision", "backbone_receipt_sha256", "attention_backend"}
GENERATION = {"batches_by_width", "stop_counts", "eos_token_ids", "do_sample", "model_load_s",
              "timed_generation_wall_s", "generated_tokens", "peak_allocated_bytes", "peak_reserved_bytes"}
BOOLEAN_FLAGS = ("empty_or_whitespace", "starts_array_delimiter", "starts_object_delimiter",
                 "starts_json_fence", "contains_line_fence", "whole_strict_json", "whole_array_json",
                 "whole_object_json", "whole_scalar_json", "starts_strict_json_value", "whole_original_program",
                 "whole_original_abstain", "whole_original_single_four_op_binary_syntax",
                 "has_outer_balanced_array", "has_outer_balanced_object", "has_strict_json_candidate_array",
                 "has_strict_json_candidate_object", "multiple_outer_balanced_arrays",
                 "multiple_strict_json_candidate_arrays", "first_valid_array_has_nonwhitespace_prefix",
                 "first_valid_array_has_nonwhitespace_suffix", "only_first_valid_array_and_whitespace",
                 "first_valid_array_is_empty", "first_valid_array_has_original_program_shape",
                 "first_valid_array_has_single_four_op_binary_syntax", "duplicate_strict_json_candidate_arrays",
                 "unterminated_outer_array", "unterminated_outer_object", "mismatched_delimiter",
                 "three_adjacent_repeated_lexical_blocks")
BIN_MAXIMA = (8, 16, 32, 48, 64, 80, CAP)
STOPS = ("eos", "length")
OPERATIONS = {"add", "subtract", "multiply", "divide"}
PINS = re.compile(r"[a-f0-9]{64}\Z")
FENCE = re.compile(r"(?m)^[ \t]*(?:`{3,}|~{3,})")
FIRST_JSON = re.compile(r'(?:[\[{"]|[-0-9]|true|false|null)')
LEX = re.compile(r"[\w]+|[^\w\s]", re.UNICODE)
JSON_WS = " \t\r\n"


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def pin(value):
    return type(value) is str and PINS.fullmatch(value) is not None


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def bad_constant(_):
    raise ValueError("e447-nonfinite-json-constant")


def finite_float(text):
    value = float(text)
    need(math.isfinite(value), "e447-nonfinite-json-float")
    return value


def unique_keys(items):
    result = {}
    for key, value in items:
        need(key not in result, "e447-json-duplicate-field")
        result[key] = value
    return result


DECODER = json.JSONDecoder(object_pairs_hook=unique_keys, parse_constant=bad_constant, parse_float=finite_float)


def read(path, expected, limit, *, private=True):
    need(pin(expected) and path.is_absolute() and path.parent.resolve() == path.parent, "e447-canonical-input-and-pin")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        need(stat.S_ISREG(metadata.st_mode) and 0 < metadata.st_size <= limit, "e447-bounded-input-file")
        if private:
            need(metadata.st_uid == os.geteuid() and stat.S_IMODE(metadata.st_mode) == 0o600, "e447-private-input-file")
        data = stream.read(limit + 1)
    need(len(data) == metadata.st_size and digest(data) == expected, "e447-exact-input-digest")
    return data


def verify_stage(expected):
    data = (ROOT / MANIFEST).read_bytes()
    need(pin(expected) and digest(data) == expected, "e447-stage-manifest")
    members = {}
    for line in data.decode("ascii").splitlines():
        want, name = line.split(maxsplit=1)
        p = ROOT / name
        need(name in FILES and name not in members and pin(want) and p.is_file() and not p.is_symlink()
             and digest(p.read_bytes()) == want, "e447-source-member")
        members[name] = want
    need(set(members) == FILES and members["program_readout.py"] == PARENT_PARSER_PIN, "e447-frozen-parent-parser")
    return members["PROSPECTIVE_SHAPE_E447.md"]


def canonical_record(data):
    record = DECODER.decode(data.decode("utf-8"))
    need(type(record) is dict and canonical(record) == data + b"\n", "e447-exact-utf8-wire")
    return record


def wire(raw, n):
    rows = raw.split(b"\n")
    need(len(rows) == n + 1 and rows[-1] == b"" and all(rows[:-1]), "e447-complete-wire")
    return map(canonical_record, rows[:-1])


def source_roster(raw, n, max_prompt):
    ids, widths = [], Counter()
    longest = 0
    for row in wire(raw, n):
        need(set(row) == {"id", "input_ids"} and pin(row["id"]) and (not ids or row["id"] > ids[-1]),
             "e447-exact-opaque-source-roster")
        tokens = row["input_ids"]
        need(type(tokens) is list and 2 <= len(tokens) <= max_prompt and tokens[0] == 128000 and
             all(type(x) is int and 0 <= x < 128256 for x in tokens), "e447-exact-blind-token-carrier")
        ids.append(row["id"])
        longest = max(longest, len(tokens))
        widths[str(next(width for width in BUCKETS if len(tokens) <= width))] += 1
    need(longest == max_prompt, "e447-exact-carrier-max-width")
    return ids, {width: (count + BATCH - 1) // BATCH for width, count in widths.items()}


def audit_parent_header(doc, count, source_input):
    need(set(doc) == HEADER and doc["study"] == PARENT_STUDY and doc["protocol_sha256"] == PARENT_PROTOCOL
         and doc["stage_sha256"] == PARENT_STAGE and doc["qualification_sha256"] == PARENT_QUALIFICATION
         and doc["input_sha256"] == source_input and pin(doc["predictions_sha256"])
         and doc["no_owner_key_opened"] is True and type(doc["views"]) is int and doc["views"] == count
         and type(doc["batch_size"]) is int and doc["batch_size"] == BATCH
         and type(doc["max_new_tokens"]) is int and doc["max_new_tokens"] == CAP,
         "e447-exact-sealed-parent")
    runtime, generation = doc["runtime"], doc["generation"]
    need(type(runtime) is dict and set(runtime) == RUNTIME and type(generation) is dict
         and set(generation) == GENERATION, "e447-exact-parent-runtime-envelope")
    ordered = ("torch", "accelerator", "cuda_runtime", "dtype", "tf32_allowed", "backbone",
               "revision", "attention_backend")
    target = ("2.8.0+cu128", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "12.8", "bfloat16", False,
              "meta-llama/Meta-Llama-3-8B-Instruct", "uf-hpg-2024-04-19", "sdpa")
    need(all(type(runtime[k]) is type(v) and runtime[k] == v for k,v in zip(ordered,target,strict=True))
         and type(runtime["device_bytes"]) is int and runtime["device_bytes"] > 0
         and type(runtime["transformers"]) is str and bool(runtime["transformers"])
         and pin(runtime["backbone_receipt_sha256"]), "e447-exact-parent-runtime")
    need(generation["eos_token_ids"] == [128001, 128009] and generation["do_sample"] is False
         and all(type(generation[k]) in (int,float) and math.isfinite(generation[k]) and generation[k] > 0
                 for k in ("model_load_s", "timed_generation_wall_s"))
         and all(type(generation[k]) is int and generation[k] > 0
                 for k in ("generated_tokens", "peak_allocated_bytes", "peak_reserved_bytes"))
         and generation["peak_allocated_bytes"] <= generation["peak_reserved_bytes"] <= runtime["device_bytes"],
         "e447-exact-parent-generation")


def read_predictions(raw, ids):
    rows = []
    for expected, item in zip(ids, wire(raw, len(ids)), strict=True):
        need(set(item) == {"id", "completion", "generated_tokens", "stop_reason"} and item["id"] == expected
             and type(item["completion"]) is str and len(item["completion"].encode()) <= 8192
             and type(item["generated_tokens"]) is int and 1 <= item["generated_tokens"] <= CAP
             and item["stop_reason"] in STOPS
             and (item["stop_reason"] != "length" or item["generated_tokens"] == CAP),
             "e447-exact-prediction-row-and-order")
        rows.append((item["completion"], item["generated_tokens"], item["stop_reason"]))
    return rows


def candidates(text):
    """Outer bracket groups; inner quotes and escaped characters are stateful."""
    spans, stack = [], []
    begin, quote, escape, mismatch = 0, False, False, False
    pairs = {"]": "[", "}": "{"}
    for at, char in enumerate(text):
        if quote:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                quote = False
            continue
        if stack and char == '"':
            quote = True
        elif char in "[{":
            if not stack:
                begin = at
            stack.append(char)
        elif char in pairs:
            if not stack or stack[-1] != pairs[char]:
                mismatch = True
                stack.clear()
            else:
                stack.pop()
                if not stack:
                    spans.append((begin, at + 1, text[begin]))
    return spans, (stack[0] if stack else None), mismatch


def strict_json(text, start=0):
    try:
        value, end = DECODER.raw_decode(text, start)
        return True, value, end
    except (ValueError, RecursionError):
        return False, None, start


def original_binary(status, program):
    return status == "program" and len(program) == 1 and program[0][0] in OPERATIONS


def repeat_blocks(text):
    units = LEX.findall(text.casefold())
    for size in range(1, min(24, len(units)//3) + 1):
        for pos in range(len(units) - 3*size + 1):
            middle, end = pos + size, pos + 2*size
            if units[pos:middle] == units[middle:end] == units[end:end+size]:
                return True
    return False


def shape(text):
    leading = text.lstrip()
    json_leading = text.lstrip(JSON_WS)
    offset = len(text) - len(json_leading)
    prefix, full, end = strict_json(text, offset) if FIRST_JSON.match(json_leading) else (False, None, offset)
    whole = prefix and not text[end:].strip(JSON_WS)
    spans, open_at_eof, mismatched = candidates(text)
    arrays, objects = [], []
    for lo, hi, opening in spans:
        ok, value, decoded_end = strict_json(text, lo)
        if ok and decoded_end == hi:
            (arrays if opening == "[" else objects).append((lo, hi, value))
    first = arrays[0] if arrays else None
    outer_array = sum(opening == "[" for _, _, opening in spans)
    outer_object = len(spans) - outer_array
    status, program = program_readout.parse_completion(text)
    first_status, first_program = program_readout.parse_completion(text[first[0]:first[1]]) if first else (None, [])
    normalized = [json.dumps(item[2], ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
                  for item in arrays]
    return {
        "empty_or_whitespace": not leading, "starts_array_delimiter": leading.startswith("["),
        "starts_object_delimiter": leading.startswith("{"), "starts_json_fence": bool(FENCE.match(leading)),
        "contains_line_fence": bool(FENCE.search(text)), "whole_strict_json": whole,
        "whole_array_json": whole and type(full) is list, "whole_object_json": whole and type(full) is dict,
        "whole_scalar_json": whole and type(full) not in (list, dict), "starts_strict_json_value": prefix,
        "whole_original_program": status == "program", "whole_original_abstain": status == "abstain",
        "whole_original_single_four_op_binary_syntax": original_binary(status, program),
        "has_outer_balanced_array": bool(outer_array), "has_outer_balanced_object": bool(outer_object),
        "has_strict_json_candidate_array": bool(arrays), "has_strict_json_candidate_object": bool(objects),
        "multiple_outer_balanced_arrays": outer_array > 1, "multiple_strict_json_candidate_arrays": len(arrays) > 1,
        "first_valid_array_has_nonwhitespace_prefix": bool(first and text[:first[0]].strip()),
        "first_valid_array_has_nonwhitespace_suffix": bool(first and text[first[1]:].strip()),
        "only_first_valid_array_and_whitespace": bool(first and not text[:first[0]].strip() and not text[first[1]:].strip()),
        "first_valid_array_is_empty": bool(first and not first[2]),
        "first_valid_array_has_original_program_shape": first_status == "program",
        "first_valid_array_has_single_four_op_binary_syntax": original_binary(first_status, first_program),
        "duplicate_strict_json_candidate_arrays": len(set(normalized)) < len(normalized),
        "unterminated_outer_array": open_at_eof == "[", "unterminated_outer_object": open_at_eof == "{",
        "mismatched_delimiter": mismatched, "three_adjacent_repeated_lexical_blocks": repeat_blocks(text),
    }


def rollup(rows):
    flags = {axis: Counter(dict.fromkeys(BOOLEAN_FLAGS, 0)) for axis in ("all", *STOPS)}
    sizes = Counter(dict.fromkeys(BIN_MAXIMA, 0))
    stop_counts = Counter()
    for text, token_count, stop in rows:
        indicators = shape(text)
        need(set(indicators) == set(BOOLEAN_FLAGS) and all(type(v) is bool for v in indicators.values()),
             "e447-complete-shape-roster")
        for axis in ("all", stop):
            flags[axis].update(indicators)
        sizes[next(upper for upper in BIN_MAXIMA if token_count <= upper)] += 1
        stop_counts[stop] += 1
    limits = (0, *BIN_MAXIMA)
    bins = {f"{lo+1}-{hi}": sizes[hi] for lo,hi in zip(limits[:-1], limits[1:], strict=True)}
    return {"views": len(rows), "stop_counts": {r: stop_counts[r] for r in STOPS},
            "at_token_cap": sum(number == CAP for _, number, _ in rows), "generated_token_count_bins": bins,
            "shape_counts_by_stop_reason": {k: dict(v) for k,v in flags.items()}}


def analyze(args, protocol, *, count=COUNT, max_prompt=MAX_PROMPT, source_input=SOURCE_INPUT,
            parent_receipt=PARENT_RECEIPT, parent_predictions=PARENT_PREDICTIONS):
    need(args.prediction_receipt_sha256 == parent_receipt, "e447-parent-receipt-pin")
    reader = DECODER.decode(read(args.prediction_receipt, args.prediction_receipt_sha256, 64_000).decode("utf-8"))
    need(type(reader) is dict, "e447-parent-receipt-mapping")
    audit_parent_header(reader, count, source_input)
    need(reader["predictions_sha256"] == parent_predictions, "e447-parent-predictions-pin")
    ids, batches = source_roster(read(args.blind_input, source_input, 4_000_000), count, max_prompt)
    rows = read_predictions(read(args.predictions, reader["predictions_sha256"], 8_000_000), ids)
    generation = reader["generation"]
    need(generation["batches_by_width"] == batches
         and generation["stop_counts"] == dict(Counter(stop for _,_,stop in rows))
         and generation["generated_tokens"] == sum(number for _,number,_ in rows),
         "e447-reconciled-original-batches-stops-and-generated-tokens")
    return {"study": STUDY, "prospective_sha256": protocol, "stage_sha256": args.stage_sha256,
            "parent_prediction_receipt_sha256": args.prediction_receipt_sha256,
            "parent_predictions_sha256": reader["predictions_sha256"], "parent_blind_input_sha256": source_input,
            "whole_source_roster_reconciled": True, "safe_aggregate_only": True, "owner_key_opened": False,
            "arithmetic_or_answer_graded": False, "first_array_used_for_scoring": False, **rollup(rows)}


def output(path, report):
    need(path.is_absolute() and path.parent == path.parent.resolve(), "e447-canonical-output")
    raw = canonical(report)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    return digest(raw)


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("prediction-receipt", "predictions", "blind-input", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    for flag in ("stage-sha256", "prediction-receipt-sha256"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    try:
        protocol = verify_stage(args.stage_sha256)
        print(output(args.output, analyze(args, protocol)))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError, OverflowError) as error:
        reason = str(error)
        if type(error) is ValueError and reason.startswith("e447-"):
            raise SystemExit(reason) from None
        raise SystemExit("e447-shape-audit-custody-or-format") from None


if __name__ == "__main__":
    main()
