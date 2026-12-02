"""E434 owner-only exact FinQA arithmetic operand edit and sham capacity."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha1, sha256
import importlib.util
from io import StringIO
import math
import operator
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
E425 = "59c3ddead43ddec63f8f016819f4debafffa066fbb89b9b4a930f04fa6c9916f"
if sha256((ROOT / "qualify_e425.py").read_bytes()).hexdigest() != E425:
    raise RuntimeError("e434 inherited renderer digest")
import qualify_e425 as common


STUDY = "kam-finqa-native-operand-intervention-e434-v1"
PROTOCOL = "6864f1d478bd5bf6d00c36d1a18e4c5e5c9e350759f37b78b8d7a90f8f6ca5db"
AUTHOR = "845cd131cab843eceff256cf6d392978cc470a7da4a80107beb56027fdca5c13"
AUTHOR_GIT = "4829a4ca58a5725fb3f7a46b3b23b7f7e848a512"
E429 = "7f3b5dfc9a0ca8f96cd4b89cbde29c7043926460dff66663959b452d7c0da7e1"
E429_PROTOCOL = "cfa4860fcf82b4359ca3028263844b2718ef588ca27844103d42cb5b73c83dc8"
WIRE = "6d05edf0f2921104c3ea01a5fa8d575c45f6d95aaf7e2c91e6113d44a4146876"
NATIVE_Q, NATIVE_CANDIDATES = 1147, 35862
MIN_CASES, MIN_GROUPS, MAX_GROUP, MIN_TYPE = 80, 45, 2, 15
OPS = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul, "divide": operator.truediv}
NUM = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
PLAIN = re.compile(rf"[+\-−]?{NUM}%?\Z")
CONST = re.compile(r"const_(?:m1|[0-9]{1,8}(?:\.[0-9]{1,8})?)\Z")
ATOM = re.compile(rf"(?<![\w.,%])(?:[+\-−]?(?:[$€£¥] ?)?|[$€£¥] ?[+\-−]){NUM}%?(?![\w,%]|\.[0-9])")
ALIASES = re.compile(r"(?<![\w.,%])[+\-−]?(?:(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
                     r"[eE][+\-]?[0-9]{1,3}|\.[0-9]+)(?![\w,.])")
COORDS = {"ordinal", "author_id", "company", "report", "page", "component", "candidate_ids",
          "candidate_pool_sha256", "normalized_candidate_pool_sha256", "normalized_question_sha256"}
GOLD = {"ordinal", "author_id", "candidate_pool_sha256", "gold_ordinals", "gold_ids", "program", "exe_ans", "table"}
MEMBERS = {"origin_component_by_test_ordinal", "original_test_ordinals_for_primary",
           "original_test_ordinals_stricter", "unseen_structural_twins_original_ordinals", "blind_wire_sha256"}
ROSTER = {"PROSPECTIVE_E434.md", "qualify_e434.py", "qualify_e425.py", "fixture_e434.py",
          "README.md", "GENERATED_E434.safe.json"}
need = common.require


def verify_stage(pin):
    raw = common.read(ROOT / "E434_STAGE.sha256", pin, 4096)
    members = {}
    for line in raw.decode("ascii").splitlines():
        fields = line.split("  ", maxsplit=1)
        need(len(fields) == 2 and common.is_pin(fields[0]) and fields[1] in ROSTER
             and fields[1] not in members, "stage-member-roster")
        members[fields[1]] = fields[0]
    need(set(members) == ROSTER and members["PROSPECTIVE_E434.md"] == PROTOCOL
         and members["qualify_e425.py"] == E425, "stage-protocol-or-renderer")
    for name, wanted in members.items():
        common.read(ROOT / name, wanted, 192 * 1024)


def author_module(path):
    source = common.read(path, AUTHOR, 14305)
    need(len(source) == 14305 and sha1(b"blob 14305\0" + source).hexdigest() == AUTHOR_GIT,
         "official-author-executor-identity")
    spec = importlib.util.spec_from_file_location("author_finqa_e434", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, "<pinned FinQA evaluator>", "exec"), module.__dict__)
    return module


def exact_decimal(value):
    if type(value) is not str or len(value) > 48 or not (PLAIN.fullmatch(value) or CONST.fullmatch(value)):
        return None
    if value == "const_m1":
        return Fraction(-1)
    raw = value.removeprefix("const_").replace(",", "").replace("−", "-")
    return Fraction(raw[:-1]) / 100 if raw.endswith("%") else Fraction(raw)


def clean_display(value):
    return re.sub(r"[$€£¥ ]", "", value)


def rounded5(value):
    return Fraction(round(value * 100_000), 100_000)


def observed_fraction(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        return None
    return Fraction(str(value))


@dataclass(frozen=True)
class Step:
    name: str
    literals: tuple

    @property
    def reference(self):
        return (self.name, *self.literals)

    def native(self):
        return [self.name + "(", *(arg.replace("−", "-") for arg in self.literals), ")", "EOF"]

    def rational(self):
        lhs, rhs = map(exact_decimal, self.literals)
        return OPS[self.name](lhs, rhs) if self.name != "divide" or rhs != 0 else None

    def change(self, position, new):
        args = list(self.literals)
        args[position] = new
        return Step(self.name, tuple(args))


def one_step(raw, author):
    expected = author.program_tokenization(raw)
    # The independent parser matches the author comma-space delimiter and rejects extra steps.
    match = re.fullmatch(r"([a-z]+)\(([^()\r\n]+), ([^()\r\n]+)\)", raw)
    if match is None or match[1] not in OPS:
        return None
    args = (match[2], match[3])
    if not all(exact_decimal(x) is not None and "−" not in x for x in args):
        return None
    step = Step(match[1], args)
    return step if expected == step.native() else None


def verified_execution(author, step, table):
    exact = step.rational()
    if exact is None:
        return None
    with redirect_stdout(StringIO()):
        flag, value = author.eval_program(step.native(), table)
    expected = rounded5(exact)
    return expected if flag == 0 and observed_fraction(value) == expected else None


@dataclass(frozen=True)
class Atom:
    start: int
    end: int
    shown: str
    value: Fraction
    shape: str
    editable: bool


def visible(text):
    occurrences, extra = [], set()
    for m in ATOM.finditer(text):
        shown = m.group()
        numeric = clean_display(shown)
        value = exact_decimal(numeric)
        if value is None:
            continue
        accounting = text[:m.start()].endswith("(") and text[m.end():].startswith(")")
        if accounting:
            extra.add(-value)
        supported = not accounting
        occurrences.append(Atom(m.start(), m.end(), shown, value, re.sub(r"[0-9]", "D", shown), supported))
    # Scientific and compatibility spellings are collision aliases only.
    for m in ALIASES.finditer(text):
        extra.add(Fraction(m.group().replace("−", "-")))
    normalized = unicodedata.normalize("NFKC", text)
    if normalized != text:
        normalized_counts = Counter(exact_decimal(clean_display(m.group())) for m in ATOM.finditer(normalized))
        original_counts = Counter(atom.value for atom in occurrences)
        extra.update(v for v in normalized_counts - original_counts if v is not None)
    return occurrences, extra


def changed_literal(operand):
    idx = max(i for i, ch in enumerate(operand.shown) if "0" <= ch <= "9")
    original = int(operand.shown[idx])
    shifted = operand.shown[:idx] + str((original + 5) % 10) + operand.shown[idx + 1:]
    return shifted, operand.start + idx


def changed_surface(surface, atom, shifted):
    return surface[:atom.start] + shifted + surface[atom.end:]


def rounded_form(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def lexical_key_for_changed(original, edited_display):
    # Preserve the exact new value while keeping an official-compatible literal spelling.
    shown = clean_display(edited_display).replace("−", "-")
    wanted = exact_decimal(shown)
    if wanted is None or original.startswith("const_"):
        return None
    # Prefer the visible lexical form; the author interpreter discards commas exactly.
    return shown


def full_token_change(tokenizer, base, changed, slot):
    if len(base.raw) != len(changed.raw) or not common.match_geometry(base, changed, (slot,)):
        return None
    char_changes = [i for i, (a, b) in enumerate(zip(base.raw, changed.raw, strict=True)) if a != b]
    raw, new_raw = base.raw.encode("utf-8"), changed.raw.encode("utf-8")
    if len(raw) != len(new_raw) or len(char_changes) != 1:
        return None
    ch, = char_changes
    i = len(base.raw[:ch].encode("utf-8"))
    if raw[i] == new_raw[i] or raw[:i] != new_raw[:i] or raw[i+1:] != new_raw[i+1:]:
        return None
    need("0" <= base.raw[ch] <= "9" and "0" <= changed.raw[ch] <= "9" and
         (int(base.raw[ch]) + 5) % 10 == int(changed.raw[ch]), "exact-edit-digit")
    token_changes = [i for i, (a, b) in enumerate(zip(base.ids, changed.ids, strict=True)) if a != b]
    if not token_changes or token_changes != list(range(token_changes[0], token_changes[-1] + 1)):
        return None
    tlo, thi = token_changes[0], token_changes[-1] + 1
    slo, shi = base.tokens[slot]
    clo, chi = base.chars[slot]
    if not slo <= tlo < thi <= shi or not clo <= ch < chi:
        return None
    for render in (base, changed):
        offsets = tokenizer.encode(render.raw, add_special_tokens=False).offsets
        geometry = offsets[tlo:thi]
        if not all(clo <= a < b <= chi for a, b in geometry):
            return None
        if not any(a <= ch < b for a, b in geometry):
            return None
    return {"prompt_character_offset": ch, "prompt_utf8_byte_offset": i, "token_span": (tlo, thi)}


@dataclass(frozen=True)
class Record:
    ordinal: int
    question: str
    candidates: tuple
    gold: tuple
    program: str
    answer: object
    table: list
    group: int


@dataclass(frozen=True)
class Accepted:
    record: Record
    chosen: tuple
    slot: int
    candidate_kind: str
    original: Step
    changed: Step
    base_value: Fraction
    new_value: Fraction
    views: tuple
    edits: tuple


def choose_slots(record):
    choose = list(record.gold)
    originals = [common.payload(record.candidates[i]) for i in choose]
    canonical = [common.normal(x) for x in originals]
    if len(choose) < 1 or len(choose) > 3 or any(not x for x in canonical) or len(set(canonical)) != len(canonical):
        return None
    for i, candidate in enumerate(record.candidates):
        if len(choose) == 3:
            break
        text = common.normal(common.payload(candidate))
        if i not in record.gold and text and text not in canonical:
            choose.append(i)
            canonical.append(text)
    return tuple(choose) if len(choose) == 3 else None


def qualify_row(record, author, tokenizer):
    if not 1 <= len(record.gold) <= 3:
        return None, "outside_support_budget"
    step = one_step(record.program, author)
    if step is None:
        return None, "outside_single_canonical_binary_arithmetic"
    original_answer = observed_fraction(record.answer)
    base_result = verified_execution(author, step, record.table)
    if original_answer is None or base_result is None or base_result != original_answer:
        return None, "original_official_and_exact_arithmetic_mismatch"
    chosen = choose_slots(record)
    if chosen is None:
        return None, "three_distinct_nonempty_slots_unavailable"
    surfaces = [common.payload(record.candidates[i]) for i in chosen]
    if not all(common.no_marker(x) for x in (*surfaces, record.question)):
        return None, "reserved_chat_marker_in_source"
    groups, alias_sets = zip(*(visible(s) for s in (*surfaces, record.question)), strict=True)
    aliases = set().union(*alias_sets)
    seen = Counter(a.value for row in groups for a in row)
    args = tuple(map(exact_decimal, step.literals))
    events = [
        (slot, atom, i)
        for slot, candidate_id in enumerate(chosen) if candidate_id in record.gold
        for atom in groups[slot] if atom.editable and seen[atom.value] == 1 and atom.value not in aliases
        for i, value in enumerate(args) if not step.literals[i].startswith("const_") and value == atom.value
        and value != args[1-i]
    ]
    if not events:
        return None, "no_unique_delivered_authored_operand"
    base = common.renderer(tokenizer, record.question, surfaces)
    stage = Counter()
    for slot, effect, arg_position in events:
        for sham in groups[slot]:
            if not sham.editable or sham.shape != effect.shape or sham.value in args:
                continue
            stage["same_shape_nonoperand_found"] += 1
            altered, edited_char = changed_literal(effect)
            control, control_char = changed_literal(sham)
            changed_arg = lexical_key_for_changed(step.literals[arg_position], altered)
            replacement = exact_decimal(changed_arg)
            sham_value = exact_decimal(clean_display(control))
            edited = {replacement, sham_value}
            if None in edited or len(edited) != 2 or any(seen[v] or v in aliases or v in args for v in edited):
                continue
            stage["collision_free_replacements_found"] += 1
            alt_step = step.change(arg_position, changed_arg)
            alt_result = verified_execution(author, alt_step, record.table)
            if alt_result is None or alt_result == base_result:
                continue
            stage["counterfactual_arithmetic_verified"] += 1
            # Sham leaves both official and independent arguments and result unchanged.
            e = list(surfaces)
            h = list(surfaces)
            e[slot] = changed_surface(surfaces[slot], effect, altered)
            h[slot] = changed_surface(surfaces[slot], sham, control)
            views = (base, common.renderer(tokenizer, record.question, e),
                     common.renderer(tokenizer, record.question, h))
            ge = full_token_change(tokenizer, views[0], views[1], slot)
            gh = full_token_change(tokenizer, views[0], views[2], slot)
            if ge is None or gh is None or ge["token_span"][1] - ge["token_span"][0] != (
                    gh["token_span"][1] - gh["token_span"][0]):
                continue
            surface_checks = (
                [c for c, (a, b) in enumerate(zip(surfaces[slot], e[slot], strict=True)) if a != b] == [edited_char],
                [c for c, (a, b) in enumerate(zip(surfaces[slot], h[slot], strict=True)) if a != b] == [control_char],
            )
            need(all(surface_checks) and common.match_geometry(views[1], views[2], (slot,)),
                 "raw-carrier-pair-invariance")
            need(verified_execution(author, step, record.table) == base_result,
                 "sham-unchanged-author-exact-execution")
            m1 = ge | {"visible_occurrence": [effect.start, effect.end], "within_payload_ndigit": edited_char,
                       "old_lexeme": effect.shown, "new_lexeme": altered, "program_argument_index": arg_position}
            m2 = gh | {"visible_occurrence": [sham.start, sham.end], "within_payload_ndigit": control_char,
                       "old_lexeme": sham.shown, "new_lexeme": control, "program_argument_index": None}
            return Accepted(record, chosen, slot, record.candidates[chosen[slot]]["kind"], step,
                            alt_step, base_result, alt_result, views, (m1, m2)), "qualified"
    if stage["counterfactual_arithmetic_verified"]:
        return None, "exact_prompt_or_token_edit_geometry_miss"
    if stage["collision_free_replacements_found"]:
        return None, "changed_official_and_exact_execution_mismatch_or_equal"
    if stage["same_shape_nonoperand_found"]:
        return None, "edit_replacement_collides_in_visible_carrier"
    return None, "no_same_lexical_shape_nonoperand"


def sequential_array(value, maximum):
    return (type(value) is list and all(type(x) is int and 0 <= x < maximum for x in value)
            and value == sorted(set(value)))


def parsed_lines(raw, n):
    require_valid = raw.endswith(b"\n")
    lines = raw.splitlines()
    need(require_valid and len(lines) == n, "source-jsonl-denominator")
    return [common.decode(line) for line in lines]


def verify_source_receipt(source):
    need(source["study"] == "kam-finqa-official-test-e429-v1" and source["source_role"] == "official-test"
         and source["status"] == "official_test_source_qualified" and source["protocol_sha256"] == E429_PROTOCOL
         and source["source_rows"] == NATIVE_Q and source["private_wires_written"] is True
         and source["source_ordinal_invalid_evidence_count"] == 0
         and source["any_model_checkpoints_scores_or_predictions_opened"] is False
         and source["source_blind_wire_sha256"] == source["artifacts"]["blind-wire.jsonl"] == WIRE
         and source["full_native_census"]["ordered_candidate_instances"] == NATIVE_CANDIDATES
         and source["exposure_audit"]["official_report_components"] == 273
         and source["exposure_audit"]["primary_unseen_questions"] == 109
         and source["exposure_audit"]["primary_unseen_components"] == 36
         and source["exposure_audit"]["official_primary_source_floor_pass"] is False,
         "e429-source-authority")


def bind_scope(blind, ledger, gold, members, nrows, ncandidates):
    need(type(members) is dict and set(members) == MEMBERS, "e429-membership-schema")
    groups = members["origin_component_by_test_ordinal"]
    clean = members["original_test_ordinals_for_primary"]
    strict = members["original_test_ordinals_stricter"]
    need(len(blind) == len(ledger) == len(gold) == len(groups) == nrows
         and all(type(x) is int and x >= 0 for x in groups)
         and sequential_array(clean, nrows) and sequential_array(strict, nrows)
         and set(strict) <= set(clean), "e429-scope-census")
    clean_rows, clean_groups = set(clean), {groups[i] for i in clean}
    need(all((g in clean_groups) == (i in clean_rows) for i, g in enumerate(groups)),
         "e429-report-closed-clean-sensitivity")
    cases, seen, report_groups = [], set(), {}
    candidate_count = 0
    for i, (r, l, y) in enumerate(zip(blind, ledger, gold, strict=True)):
        need(type(r) is dict and set(r) == {"ordinal", "question", "candidates"} and type(l) is dict
             and set(l) == COORDS and type(y) is dict and set(y) == GOLD
             and all(type(x["ordinal"]) is int and x["ordinal"] == i for x in (r, l, y)), "e429-ordinal-join")
        job_id = l["author_id"]
        m = common.SITE.fullmatch(job_id) if type(job_id) is str else None
        need(m is not None and job_id not in seen and job_id == y["author_id"]
             and type(l["component"]) is int and 0 <= l["component"] < nrows, "e429-report-and-author-id-join")
        cp, yr, pg, _ = m.groups()
        need((l["company"], l["report"], l["page"]) == (cp, f"{cp}/{yr}", f"{cp}/{yr}/page_{pg}.pdf")
             and report_groups.setdefault(l["component"], groups[i]) == groups[i], "e429-report-group-geometry")
        seen.add(job_id)
        question, choices = r["question"], r["candidates"]
        common.checked_text(question)
        need(question.strip() and type(choices) is list and choices, "e429-neutral-carrier")
        ids = common.candidate_ids(choices)
        expected_pool = common.pool_fingerprint(choices, normalized=False)
        need(ids == l["candidate_ids"] and y["candidate_pool_sha256"] == expected_pool == l["candidate_pool_sha256"]
             and l["normalized_candidate_pool_sha256"] == common.pool_fingerprint(choices, normalized=True)
             and l["normalized_question_sha256"] == common.sha(common.encode(common.normal(question, "NFC"))),
             "e429-candidate-fingerprints")
        targets = y["gold_ordinals"]
        need(sequential_array(targets, len(ids)) and targets
             and [ids[j] for j in targets] == y["gold_ids"], "e429-exact-author-support-ids")
        expected_table = [[c["row_label"], *c["cells"]] for c in choices if c["kind"] == "table"]
        need(y["table"] == expected_table and type(y["program"]) is str, "e429-author-executor-table-and-program")
        candidate_count += len(choices)
        cases.append(Record(i, question, tuple(choices), tuple(targets), y["program"], y["exe_ans"],
                            y["table"], groups[i]))
    need(candidate_count == ncandidates and common.report_components(ledger) == [x["component"] for x in ledger],
         "e429-rebuilt-original-report-totals")
    return cases, clean_rows


def read_native(projection):
    source = common.decode(common.read(projection / "source.safe.json", E429, 128_000, private=True))
    verify_source_receipt(source)
    private = projection / "owner-private"

    def get(name, limit):
        return common.read(private / name, source["artifacts"][name], limit, private=True)

    # Authenticate and decode blind data and grouping before opening evidence/program gold.
    raw = get("blind-wire.jsonl", 32 * 1024**2)
    blind = parsed_lines(raw, NATIVE_Q)
    ledger = parsed_lines(get("owner-group-index.jsonl", 12 * 1024**2), NATIVE_Q)
    members = common.decode(get("source-exposure-membership.private.json", 2 * 1024**2))
    need(members["blind_wire_sha256"] == WIRE == common.sha(raw), "e429-source-membership-binding")
    need(len(members["original_test_ordinals_for_primary"]) == 109
         and len(members["original_test_ordinals_stricter"]) == 85
         and len(set(members["origin_component_by_test_ordinal"])) == 273
         and len({members["origin_component_by_test_ordinal"][i]
                  for i in members["original_test_ordinals_for_primary"]}) == 36,
         "e429-known-sensitivity-census")
    gold = parsed_lines(get("owner-grade-key.jsonl", 32 * 1024**2), NATIVE_Q)
    need(sum(len(item["gold_ordinals"]) > 3 for item in gold) == 41, "e429-support-arity-fixed")
    return bind_scope(blind, ledger, gold, members, NATIVE_Q, NATIVE_CANDIDATES)


def capacity(records, clean, author, tokenizer):
    need([r.ordinal for r in records] == list(range(len(records))) and clean <= set(range(len(records))),
         "fixed-source-order")
    all_reasons, clean_reasons = Counter(), Counter()
    potential, selected, counts_by_group = [], [], Counter()
    for r in records:
        candidate, reason = qualify_row(r, author, tokenizer)
        all_reasons[reason] += 1
        if r.ordinal in clean:
            clean_reasons[reason] += 1
        if candidate is None:
            continue
        potential.append(candidate)
        if counts_by_group[r.group] < MAX_GROUP:
            selected.append(candidate)
            counts_by_group[r.group] += 1
    kinds = Counter(x.candidate_kind for x in selected)
    exact_type = {k: int(kinds[k]) for k in ("table", "text")}
    scope = {
        "native_questions": len(records), "conservative_e429_report_components": len({r.group for r in records}),
        "reason_counts_full_before_cap": dict(all_reasons),
        "qualified_candidates_before_component_cap": len(potential),
        "qualified_components_before_component_cap": len({c.record.group for c in potential}),
        "selected_pairs_after_component_cap": len(selected),
        "selected_conservative_e429_report_components": len(counts_by_group),
        "selected_source_type_counts": exact_type,
        "max_pairs_per_conservative_component": MAX_GROUP,
        "main_pair_floor_at_least_80": len(selected) >= MIN_CASES,
        "main_conservative_report_floor_at_least_45": len(counts_by_group) >= MIN_GROUPS,
        "optional_type_pair_floor_at_least_15_each": min(exact_type.values()) >= MIN_TYPE,
        "original_e429_report_separation_gate_promoted": False,
    }
    eligible_clean = [x for x in potential if x.record.ordinal in clean]
    retained_clean = [x for x in selected if x.record.ordinal in clean]
    groups_clean = {records[i].group for i in clean}
    scope["prelocked_report_separated_sensitivity"] = {
        "questions": len(clean), "conservative_report_components": len(groups_clean),
        "maximum_possible_after_two_per_component": min(len(clean), MAX_GROUP * len(groups_clean)),
        "reason_counts_before_cap": dict(clean_reasons), "eligible_before_cap": len(eligible_clean),
        "selected_after_cap": len(retained_clean),
        "selected_components": len({c.record.group for c in retained_clean}),
        "selected_type_counts": {k: sum(c.candidate_kind == k for c in retained_clean) for k in ("table", "text")},
    }
    widths, edits = Counter(), Counter()
    bds = (256, 384, 512, 768, 1024, 2048, 4096, 8192)
    for child in selected:
        width = len(child.views[0].ids)
        widths[str(next((k for k in bds if width <= k), "above_8192"))] += 1
        t = child.edits[0]["token_span"]
        edits[t[1]-t[0]] += 1
    scope["all_three_sharing_prompt_width_buckets_by_case"] = dict(widths)
    scope["tokens_changed_per_edited_view_by_case"] = dict(sorted(edits.items()))
    scope["selected_max_input_tokens"] = max((len(x.views[0].ids) for x in selected), default=0)
    return scope, selected


def writer_products(selected, nonce_key):
    model, owners = [], []
    for case in selected:
        idx = case.record.ordinal
        for lane, role in enumerate(("original", "operand", "same_row_nonoperand_sham")):
            picked = case.views[lane]
            vid = common.nonce(nonce_key, STUDY + "/view", (idx, lane))
            pair = common.nonce(nonce_key, STUDY + "/case", (idx,))
            component = common.nonce(nonce_key, STUDY + "/component", (case.record.group,))
            target = case.changed if lane == 1 else case.original
            result = case.new_value if lane == 1 else case.base_value
            model.append({"id": vid, "input_ids": picked.ids})
            owners.append({"id": vid, "paired_case": pair, "opaque_report_component": component,
                          "original_question_ordinal": idx, "role": role, "display_slot": case.slot + 1,
                          "original_visible_candidate_ordinals": case.chosen, "candidate_kind": case.candidate_kind,
                          "reference_program": target.reference, "author_execution_five_decimal": rounded_form(result),
                          "edit": case.edits[lane-1] if lane else None,
                          "input_ids_commitment": common.sha(common.encode(picked.ids))})
    need(len({x["id"] for x in model}) == len(model) and len(model) == len(owners), "blind-view-id-collision")
    return {name: b"".join(common.encode(x) for x in sorted(items, key=lambda x: x["id"]))
            for name, items in (("inference-private/reader.jsonl", model),
                                ("owner-private/grounding-and-role-key.jsonl", owners))}


def release_status(counts, selected, key):
    admission = counts["main_pair_floor_at_least_80"] and counts["main_conservative_report_floor_at_least_45"]
    aggregates = {
        "status": "qualified_fixed_arithmetic_capacity" if admission else "stopped_below_pair_or_report_floor",
        "cohort_admitted": admission, "private_wires_written": admission and key is not None,
    }
    return aggregates, writer_products(selected, key) if admission and key is not None else {}


def write_output(path, safe, assets):
    import os
    import shutil
    import tempfile

    need(path.is_absolute() and path.parent == path.parent.resolve() and not path.exists()
         and not path.is_symlink(), "fresh-owner-output")
    staging = Path(tempfile.mkdtemp(dir=path.parent, prefix=".finqa-e434-"))
    try:
        for name, value in assets.items():
            part = staging / name
            part.parent.mkdir(mode=0o700, exist_ok=True)
            common.write_new(part, value)
        if assets:
            safe["private_file_sha256"] = {name: common.sha(value) for name, value in assets.items()}
        raw = common.encode(safe)
        common.write_new(staging / "qualification.safe.json", raw)
        need(not path.exists() and not path.is_symlink(), "fresh-owner-output")
        staging.rename(path)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return common.sha(raw)


def main():
    p = ArgumentParser(description=__doc__)
    for a in ("projection", "author-code", "tokenizer", "tokenizer-config", "output"):
        p.add_argument("--" + a, type=Path, required=True)
    p.add_argument("--stage-sha256", required=True)
    p.add_argument("--blinding-key", type=Path)
    args = p.parse_args()
    try:
        verify_stage(args.stage_sha256)
        official = author_module(args.author_code)
        tok = common.load_tokenizer(args.tokenizer, args.tokenizer_config)
        records, clean = read_native(args.projection)
        counts, selected = capacity(records, clean, official, tok)
        key = None
        if args.blinding_key is not None and counts["main_pair_floor_at_least_80"] and counts[
                "main_conservative_report_floor_at_least_45"]:
            import os

            need(args.blinding_key.is_absolute() and args.blinding_key.parent == args.blinding_key.parent.resolve(),
                 "owner-key-path")
            f = os.open(args.blinding_key, os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY)
            with os.fdopen(f, "rb") as stream:
                import stat

                meta = os.fstat(stream.fileno())
                need(stat.S_ISREG(meta.st_mode) and meta.st_uid == os.geteuid()
                     and stat.S_IMODE(meta.st_mode) == 0o600 and meta.st_size == 32,
                     "owner-key-custody")
                key = stream.read(33)
            need(len(key) == 32, "owner-key-length")
        verdict, wires = release_status(counts, selected, key)
        print(write_output(args.output, {
            "study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": args.stage_sha256,
            "e429_source_sha256": E429, "render_sha256": E425, "author_code_sha256": AUTHOR,
            "tokenizer_sha256": common.TOKENIZER, "tokenizer_config_sha256": common.TOKENIZER_CONFIG,
            "counts": counts, "predictions_or_model_opened": False, "qualification_aggregate_only": True,
            "shared_official_test_source_sensitivity": True, **verdict,
        }, wires))
    except (ValueError, KeyError, OSError, TypeError, OverflowError):
        raise SystemExit("e434 stopped at source, custody, exact author, or geometry invariant") from None


if __name__ == "__main__":
    main()
