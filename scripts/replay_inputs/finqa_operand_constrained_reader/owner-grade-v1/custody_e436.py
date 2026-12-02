"""Authenticate the E434 source, role-oblivious E436 predictions, and owner triplets."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math

from arithmetic_e436 import AUTHOR_SHA, editable_lexeme, evaluate_binary, read_target, reference
from e424_io import digest, encode, lines, need, pin, read_bytes, stable_json

PROTOCOL = "7dcc84f33cc29698dc0e9fb0b4570c91c4af9b0599dc25fc313d57f519f1cab8"
INFERENCE_STAGE = "b77f6a14108fe3887267f2e93c84bec295d97b1fb39085673e3f473b08bf56d0"
READER = "kam-finqa-operand-reader-e436-v1"
QUALIFICATION = "620b6576763533e9997b6f8b14ad67259dd7802384627596ad1327b71883b56b"
PACKET = "5150599fa134c4a06f99dc37013fa7f65a0fffd1926c9e414d1f11332eba1d6d"
INPUT_PIN = "7bb94831d6d21f146edef62f4eb095b3d8b3f0005ce157acd5dba0ee9a29e14e"
KEY_PIN = "9e56d5acdc4897ba987f328b58f734ded9c08582dc7f3e323e601d13f3e7481b"
E434_PROTOCOL = "6864f1d478bd5bf6d00c36d1a18e4c5e5c9e350759f37b78b8d7a90f8f6ca5db"
E434_STAGE = "66f4dbf08f87e4b028706dc7643cde5058b4cae1f9cd7377affaa0d796b67d12"
E434_STUDY = "kam-finqa-native-operand-intervention-e434-v1"
E429_SOURCE = "7f3b5dfc9a0ca8f96cd4b89cbde29c7043926460dff66663959b452d7c0da7e1"
E429_WIRE = "6d05edf0f2921104c3ea01a5fa8d575c45f6d95aaf7e2c91e6113d44a4146876"
E429_EXPOSURE = "e5d5b6b8b23fb1eb2b55be6a24bef57b776284472d05fc6b6ceef73339db9ba2"
TOKENIZER = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
BATCH = 16
MAX_NEW = 96
BUCKETS = (256, 384, 512, 768)
RUNTIME = {"torch", "transformers", "accelerator", "cuda_runtime", "device_bytes", "dtype",
           "tf32_allowed", "backbone", "revision", "backbone_receipt_sha256", "attention_backend"}
GENERATION = {"batches_by_width", "stop_counts", "eos_token_ids", "do_sample", "model_load_s",
              "timed_generation_wall_s", "generated_tokens", "peak_allocated_bytes", "peak_reserved_bytes"}
ROLES = ("original", "operand", "same_row_nonoperand_sham")
INFERENCE_WIRE = "inference-private/reader.jsonl"
OWNER_WIRE = "owner-private/grounding-and-role-key.jsonl"
INPUT_FIELDS = {"id", "input_ids"}
PREDICTION_FIELDS = {"id", "completion", "generated_tokens", "stop_reason"}
HEADER_FIELDS = {"study", "protocol_sha256", "stage_sha256", "qualification_sha256", "input_sha256",
                 "predictions_sha256", "views", "batch_size", "max_new_tokens", "runtime", "generation",
                 "no_owner_key_opened"}
KEY_FIELDS = {"id", "paired_case", "opaque_report_component", "original_question_ordinal", "role",
              "display_slot", "original_visible_candidate_ordinals", "candidate_kind",
              "reference_program", "author_execution_five_decimal", "edit", "input_ids_commitment"}
EDIT_FIELDS = {"prompt_character_offset", "prompt_utf8_byte_offset", "token_span", "visible_occurrence",
               "within_payload_ndigit", "old_lexeme", "new_lexeme", "program_argument_index"}


@dataclass(frozen=True)
class Scope:
    cases: int = 230
    components: int = 148
    table: int = 187
    prose: int = 43
    max_context: int = 611
    max_component_size: int = 2

    @property
    def views(self):
        return 3 * self.cases


NATIVE = Scope()


@dataclass(frozen=True)
class Case:
    ordinal: int
    component: str
    kind: str
    predictions: tuple
    references: tuple
    targets: tuple


def doc(path, expected, limit=128_000, *, private=False):
    value = stable_json(read_bytes(path, expected, limit, private=private))
    need(type(value) is dict, "e436-receipt-schema")
    return value


def qualify(base, packet, scope=NATIVE):
    need(base["study"] == E434_STUDY and base["protocol_sha256"] == E434_PROTOCOL
         and base["stage_sha256"] == E434_STAGE and base["e429_source_sha256"] == E429_SOURCE
         and base["author_code_sha256"] == AUTHOR_SHA and base["tokenizer_sha256"] == TOKENIZER
         and base["tokenizer_config_sha256"] == TOKENIZER_CONFIG and base["cohort_admitted"] is True
         and base["qualification_aggregate_only"] is True and base["private_wires_written"] is False
         and base["status"] == "qualified_fixed_arithmetic_capacity"
         and base["shared_official_test_source_sensitivity"] is True and base["predictions_or_model_opened"] is False,
         "e436-source-qualified-original-scope")
    counts = base["counts"]
    need((counts["selected_pairs_after_component_cap"], counts["selected_conservative_e429_report_components"],
          counts["selected_source_type_counts"], counts["selected_max_input_tokens"],
          counts["max_pairs_per_conservative_component"]) ==
         (scope.cases, scope.components, {"table": scope.table, "text": scope.prose}, scope.max_context,
          scope.max_component_size)
         and counts["tokens_changed_per_edited_view_by_case"] == {"1": scope.cases}
         and counts["main_pair_floor_at_least_80"] is True and counts["main_conservative_report_floor_at_least_45"] is True
         and counts["original_e429_report_separation_gate_promoted"] is False,
         "e436-source-qualified-original-counts")
    rest = {k: v for k, v in packet.items() if k not in ("private_file_sha256", "private_wires_written")}
    baseline = {k: v for k, v in base.items() if k != "private_wires_written"}
    files = packet["private_file_sha256"]
    need(rest == baseline and packet["private_wires_written"] is True
         and set(files) == {INFERENCE_WIRE, OWNER_WIRE} and all(pin(s) for s in files.values()),
         "e436-source-exact-redisclosed-packet")
    return files


def valid_ints(values, lo, hi):
    return type(values) is list and all(type(x) is int and lo <= x <= hi for x in values)


def load_inputs(raw, scope=NATIVE):
    ids, prior = {}, ""
    for r in lines(raw, scope.views):
        need(type(r) is dict and set(r) == INPUT_FIELDS and pin(r["id"]) and r["id"] > prior
             and valid_ints(r["input_ids"], 0, 128255) and 2 <= len(r["input_ids"]) <= scope.max_context
             and r["input_ids"][0] == 128000,
             "e436-blind-view-order-or-source-tokens")
        prior = r["id"]
        ids[prior] = tuple(r["input_ids"])
    need(max(map(len, ids.values())) == scope.max_context, "e436-blind-native-max-context")
    return ids


def verify_header(data, stage, input_pin, scope=NATIVE):
    need(set(data) == HEADER_FIELDS and data["study"] == READER and data["protocol_sha256"] == PROTOCOL
         and data["stage_sha256"] == stage == INFERENCE_STAGE and data["qualification_sha256"] == QUALIFICATION
         and data["input_sha256"] == input_pin and pin(input_pin) and pin(data["predictions_sha256"])
         and type(data["views"]) is int and data["views"] == scope.views and data["batch_size"] == BATCH
         and data["max_new_tokens"] == MAX_NEW and data["no_owner_key_opened"] is True
         and type(data["runtime"]) is dict and data["runtime"] and type(data["generation"]) is dict and data["generation"],
         "e436-sealed-reader-scope")
    runtime = data["runtime"]
    generation = data["generation"]
    need(set(runtime) == RUNTIME and runtime["torch"] == "2.8.0+cu128"
         and runtime["accelerator"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
         and runtime["cuda_runtime"] == "12.8" and runtime["dtype"] == "bfloat16"
         and runtime["tf32_allowed"] is False and runtime["revision"] == "uf-hpg-2024-04-19"
         and runtime["backbone"] == "meta-llama/Meta-Llama-3-8B-Instruct" and runtime["attention_backend"] == "sdpa"
         and type(runtime["device_bytes"]) is int and runtime["device_bytes"] > 0
         and type(runtime["transformers"]) is str and runtime["transformers"] and pin(runtime["backbone_receipt_sha256"]),
         "e436-frozen-reader-runtime")
    need(set(generation) == GENERATION and generation["eos_token_ids"] == [128001, 128009]
         and generation["do_sample"] is False and all(type(generation[key]) in (int, float)
             and math.isfinite(generation[key]) and generation[key] > 0 for key in ("model_load_s", "timed_generation_wall_s"))
         and all(type(generation[key]) is int and generation[key] > 0 for key in
                 ("generated_tokens", "peak_allocated_bytes", "peak_reserved_bytes"))
         and generation["peak_allocated_bytes"] <= generation["peak_reserved_bytes"] <= runtime["device_bytes"],
         "e436-frozen-greedy-generation")


def prediction_wire(raw, count):
    pieces = raw.split(b"\n")
    need(len(pieces) == count + 1 and pieces[-1] == b"" and all(pieces[:-1]), "e436-complete-prediction-wire")
    for row in pieces[:-1]:
        parsed = json.loads(row)
        locked = json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        need(locked == row, "e436-original-utf8-canonical-prediction-wire")
        yield parsed


def load_predictions(raw, inputs, scope=NATIVE):
    result = {}
    for wanted_id, row in zip(inputs, prediction_wire(raw, scope.views), strict=True):
        number, reason = row["generated_tokens"], row["stop_reason"]
        need(type(row) is dict and set(row) == PREDICTION_FIELDS and row["id"] == wanted_id and
             type(row["completion"]) is str and len(row["completion"].encode()) <= 8192
             and type(number) is int and 1 <= number <= MAX_NEW and reason in ("eos", "length")
             and (reason != "length" or number == MAX_NEW), "e436-prediction-full-roster-or-rows")
        result[wanted_id] = row
    return result


def verify_inference_counts(header, inputs, preds):
    widths = Counter(str(next(w for w in BUCKETS if len(tokens) <= w)) for tokens in inputs.values())
    batches = {width: (count + BATCH - 1) // BATCH for width, count in widths.items()}
    stops = dict(Counter(row["stop_reason"] for row in preds.values()))
    totals = sum(row["generated_tokens"] for row in preds.values())
    g = header["generation"]
    need(g["stop_counts"] == stops and g["batches_by_width"] == batches and g["generated_tokens"] == totals,
         "e436-original-inference-batch-stop-and-token-reconciliation")


def exact_edit(edit, role, before, after):
    need(type(edit) is dict and set(edit) == EDIT_FIELDS and len(before) == len(after)
         and all(type(edit[k]) is int and 0 <= edit[k] < 65536
                 for k in ("prompt_character_offset", "prompt_utf8_byte_offset", "within_payload_ndigit"))
         and edit["prompt_utf8_byte_offset"] >= edit["prompt_character_offset"]
         and valid_ints(edit["token_span"], 0, len(before)) and len(edit["token_span"]) == 2
         and valid_ints(edit["visible_occurrence"], 0, 65535) and len(edit["visible_occurrence"]) == 2,
         "e436-owner-edit-coordinates")
    start, end = edit["token_span"]
    old_start, old_end = edit["visible_occurrence"]
    old, new = edit["old_lexeme"], edit["new_lexeme"]
    old_value, new_value = editable_lexeme(old), editable_lexeme(new)
    need(old_value is not None and new_value is not None and old_value != new_value
         and len(old) == len(new) == old_end - old_start and 0 <= start < end <= len(before)
         and end - start == 1 and
         [p for p, (l, r) in enumerate(zip(before, after, strict=True)) if l != r] == [start],
         "e436-owner-exact-one-token-edit")
    digit_places = [p for p, c in enumerate(old) if "0" <= c <= "9"]
    need(bool(digit_places), "e436-owner-registered-digit-shift")
    last = digit_places[-1]
    replacement = str((int(old[last]) + 5) % 10)
    need(edit["within_payload_ndigit"] == old_start + last
         and new == old[:last] + replacement + old[last+1:],
         "e436-owner-registered-digit-shift")
    if role == "operand":
        need(type(edit["program_argument_index"]) is int and edit["program_argument_index"] in (0, 1),
             "e436-owner-edited-reference-operand-index")
    else:
        need(edit["program_argument_index"] is None, "e436-owner-sham-has-no-edited-operand")
    return old_value, new_value


def owner_join(raw, inputs, predictions, author, scope=NATIVE):
    grouped = defaultdict(dict)
    for v, r in zip(inputs, lines(raw, scope.views), strict=True):
        need(type(r) is dict and set(r) == KEY_FIELDS and r["id"] == v and v in predictions
             and pin(r["paired_case"]) and pin(r["opaque_report_component"]) and r["role"] in ROLES
             and type(r["original_question_ordinal"]) is int and 0 <= r["original_question_ordinal"] < 1147
             and r["candidate_kind"] in ("table", "text")
             and type(r["display_slot"]) is int and 1 <= r["display_slot"] <= 3
             and valid_ints(r["original_visible_candidate_ordinals"], 0, 4095)
             and len(r["original_visible_candidate_ordinals"]) == len(set(r["original_visible_candidate_ordinals"])) == 3
             and digest(encode(list(inputs[v]))) == r["input_ids_commitment"],
             "e436-owner-blinded-input-or-case-member")
        cell = grouped[r["paired_case"]]
        need(r["role"] not in cell, "e436-owner-duplicate-case-lane")
        cell[r["role"]] = r
    need(len(grouped) == scope.cases, "e436-owner-all-case-denominator")
    assembled, ordinal_set = [], set()
    for lanes in grouped.values():
        need(set(lanes) == set(ROLES), "e436-owner-complete-triplet-role-roster")
        o, e, s = (lanes[k] for k in ROLES)
        stable_fields = ("original_question_ordinal", "opaque_report_component", "display_slot",
                         "original_visible_candidate_ordinals", "candidate_kind")
        need(all(o[k] == e[k] == s[k] for k in stable_fields) and o["edit"] is None
             and type(s["edit"]) is dict and o["original_question_ordinal"] not in ordinal_set,
             "e436-owner-identical-fixed-source-and-components")
        ordinal_set.add(o["original_question_ordinal"])
        inputs_o, inputs_e, inputs_s = (inputs[d["id"]] for d in (o, e, s))
        old_e, new_e = exact_edit(e["edit"], "operand", inputs_o, inputs_e)
        old_s, new_s = exact_edit(s["edit"], "same_row_nonoperand_sham", inputs_o, inputs_s)
        need(e["edit"]["prompt_character_offset"] != s["edit"]["prompt_character_offset"],
             "e436-owner-distinct-operand-sham-locations")
        rb, re, rs = (reference(thing["reference_program"]) for thing in (o, e, s))
        ans_o, ans_e, ans_s = (read_target(thing["author_execution_five_decimal"]) for thing in (o, e, s))
        i = e["edit"]["program_argument_index"]
        need(rb == rs and rb.operation == re.operation and rb.literal[1-i] == re.literal[1-i]
             and (rb.numeric[i], re.numeric[i]) == (old_e, new_e) and not rb.literal[i].startswith("const_")
             and rb.numeric[0] != rb.numeric[1] and ans_o == ans_s and ans_o != ans_e
             and old_s not in rb.numeric and new_s not in rb.numeric and new_s != new_e,
             "e436-owner-only-operand-changes-reference")
        for rb_i, ans in ((rb, ans_o), (re, ans_e)):
            reproduced = evaluate_binary(author, rb_i)
            need(reproduced.author_value == reproduced.exact_value == ans,
                 "e436-owner-author-and-rational-reference-replay")
        assembled.append(Case(o["original_question_ordinal"], o["opaque_report_component"], o["candidate_kind"],
                              tuple(predictions[d["id"]] for d in (o, e, s)),
                              (rb, re, rs), (ans_o, ans_e, ans_s)))
    components = Counter(case.component for case in assembled)
    kinds = Counter(case.kind for case in assembled)
    need(len(components) == scope.components and max(components.values()) <= scope.max_component_size
         and kinds == {"table": scope.table, "text": scope.prose}, "e436-owner-components-and-source-types")
    return sorted(assembled, key=lambda case: case.ordinal)


def audit_report_separated(safe, exposure, cases):
    need(safe["source_role"] == "official-test" and safe["status"] == "official_test_source_qualified"
         and safe["artifacts"]["source-exposure-membership.private.json"] == E429_EXPOSURE
         and safe["exposure_audit"]["official_primary_source_floor_pass"] is False
         and exposure["blind_wire_sha256"] == E429_WIRE, "e436-prelocked-e429-source-role")
    codes = exposure["origin_component_by_test_ordinal"]
    clean = exposure["original_test_ordinals_for_primary"]
    need(valid_ints(codes, 0, 30000) and len(codes) == 1147 and len(set(codes)) == 273
         and valid_ints(clean, 0, 1146) and clean == sorted(set(clean)) and len(clean) == 109
         and len({codes[i] for i in clean}) == 36, "e436-prelocked-source-separated-denominator")
    forward, reverse = {}, {}
    for case in cases:
        native = codes[case.ordinal]
        held = case.component
        need(forward.setdefault(native, held) == held and reverse.setdefault(held, native) == native,
             "e436-opaque-and-original-report-component-bijection")
    sensitivity = frozenset(clean).intersection(c.ordinal for c in cases)
    need(len(sensitivity) == 21, "e436-registered-small-source-separated-count")
    return sensitivity
