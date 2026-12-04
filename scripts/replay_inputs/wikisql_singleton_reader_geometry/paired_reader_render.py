"""Pure exact prompt and token qualification for a same-table WikiSQL answer swap."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
import json

from qualify_e641 import Program, Unqualified, collision_value, comparable, direct_matches, printable, text_key


BOS = "<|begin_of_text|>"
USER_HEADER = "<|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT_HEADER = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
LEAD = BOS + USER_HEADER + "Answer the question. Reply with A or B.\n\n"
DELIMITER = " |"
ROW_END = " End row\n"
TABLE_END = "End table"
CHOICES = ("A", "B")
TOKENS = (32, 33)
NATIVE_USER_TOKENS = (128000, 128006, 882, 128007, 271)
NATIVE_ASSISTANT_TOKENS = (128009, 128006, 78191, 128007, 271)
MAX_LENGTH = 8192
VOCAB_SIZE = 128256
WORLDS = ("original", "swapped")
ORDERS = ((0, 1), (1, 0))
REASONS = (
    "invalid_source_shape", "invalid_answer_cells", "active_chat_marker", "reserved_display_delimiter",
    "verified_program_or_row_mismatch", "table_byte_swap_mismatch",
    "invalid_tokenizer_record", "table_prefix_boundary", "answer_cell_token_boundary", "row_end_token_boundary",
    "row_end_not_after_cells", "native_context_limit", "native_chat_template", "choice_token_identity", "nonconstant_table_positions",
    "unequal_answer_token_width", "swap_token_changed_outside_cells", "one_or_both_answer_cells_token_identical",
)


class RenderStop(ValueError):
    """One fixed source component fails rendering qualification."""

    def __init__(self, reason, related=()):
        if reason not in REASONS or any(item not in REASONS for item in related):
            raise ValueError("unregistered rendering attrition reason")
        self.reason = reason
        self.reasons = tuple(dict.fromkeys((reason, *related)))
        super().__init__(reason)


def _need(ok, reason):
    if not ok:
        raise RenderStop(reason)


@dataclass(frozen=True)
class TableText:
    prefix: str
    cells: tuple[tuple[int, int], tuple[int, int]]
    row_ends: tuple[tuple[int, int], ...]
    row_contents_end: tuple[int, ...]


@dataclass(frozen=True)
class WireView:
    world: str
    question_index: int
    option_order: tuple[int, int]
    prompt: str
    input_ids: tuple[int, ...]


@dataclass(frozen=True)
class KeyView:
    world: str
    question_index: int
    option_order: tuple[int, int]
    selected_original_row: int
    correct_option_index: int
    correct_output_token_id: int


@dataclass(frozen=True)
class QualifiedPair:
    wire: tuple[WireView, ...]
    key: tuple[KeyView, ...]
    neutral_wire: tuple[WireView, ...]
    row_end_token_indices: tuple[int, ...]
    oracle_row_end_token_indices: tuple[int, int]
    answer_token_spans: tuple[tuple[int, int], tuple[int, int]]
    table_prefix_token_count: int
    answer_tokens_exchanged_exact: bool

    def safe_inventory(self):
        return {
            "qualified_presentations": len(self.wire),
            "paired_questions": 2,
            "neutral_presentations": len(self.neutral_wire),
            "table_rows": len(self.row_end_token_indices),
            "answer_cell_token_width": self.answer_token_spans[0][1] - self.answer_token_spans[0][0],
            "max_prompt_tokens": max(len(view.input_ids) for view in self.wire),
            "max_prompt_and_choice_tokens": max(len(view.input_ids) + 1 for view in (*self.wire, *self.neutral_wire)),
            "answer_tokens_exchanged_exact": self.answer_tokens_exchanged_exact,
        }


def _display_source(text):
    _need("<|" not in text and "|>" not in text, "active_chat_marker")
    reserved_lines = ("Row:", "Columns:", "Table:", "Question:", "A:", "B:", TABLE_END, ROW_END.strip())
    _need(DELIMITER not in text and not any(part.lstrip().startswith(reserved_lines) for part in text.splitlines())
          and ROW_END.strip() not in text, "reserved_display_delimiter")
    return text


def _surface(value):
    return _display_source(printable(value))


def _field(text):
    return json.dumps(text, ensure_ascii=False, separators=(",", ":"))


def _validate_source(table, questions, selected_column, target_rows):
    _need(type(questions) is tuple and len(questions) == 2
          and all(type(q) is str and q.strip() for q in questions)
          and text_key(questions[0]) != text_key(questions[1])
          and type(table.header) is tuple and table.header
          and all(type(name) is str for name in table.header)
          and type(selected_column) is int and 0 <= selected_column < len(table.header)
          and type(table.rows) is tuple and len(table.rows) >= 2
          and all(type(row) is tuple and len(row) == len(table.header) for row in table.rows)
          and type(target_rows) is tuple and len(target_rows) == 2 and target_rows[0] != target_rows[1]
          and all(type(row) is int and 0 <= row < len(table.rows) for row in target_rows),
          "invalid_source_shape")
    values = tuple(table.rows[row][selected_column] for row in target_rows)
    _need(all(answer is not None for answer in values), "invalid_answer_cells")
    _need(collision_value(values[0]) != collision_value(values[1])
          and all(text_key(_surface(answer)) for answer in values), "invalid_answer_cells")
    for text in (*table.header, *questions):
        _display_source(text)
    return tuple(_surface(answer) for answer in values)


def _table_text(table, selected_column, target_rows, answers, *, swapped):
    columns = DELIMITER.join(" " + _field(name) for name in table.header)
    pieces = [LEAD, "Columns:", columns, "\nTable:\n"]
    character_count = sum(map(len, pieces))
    cell_spans = [None, None]
    row_ends, contents = [], []
    targets = dict(zip(target_rows, range(2), strict=True))

    def add(text):
        nonlocal character_count
        start = character_count
        character_count += len(text)
        pieces.append(text)
        return start, character_count

    for number, row in enumerate(table.rows):
        add("Row:")
        for column, value in enumerate(row):
            if column != 0:
                add(DELIMITER)
            if number in targets and column == selected_column:
                side = targets[number]
                cell_spans[side] = add(" " + _field(answers[1 - side if swapped else side]))
            else:
                add(" " + ("null" if value is None else _field(_surface(value))))
        contents.append(character_count)
        row_ends.append(add(ROW_END))
    add(TABLE_END)
    _need(all(span is not None for span in cell_spans), "invalid_answer_cells")
    return TableText("".join(pieces), tuple(cell_spans), tuple(row_ends), tuple(contents))


def _rewrite_answers(original, swapped):
    patched = original.prefix
    for source, donor in sorted(zip(original.cells, swapped.cells, strict=True), reverse=True):
        patched = patched[:source[0]] + swapped.prefix[donor[0]:donor[1]] + patched[source[1]:]
    return patched


def _encode(tokenizer, text):
    record = tokenizer(text, add_special_tokens=False, truncation=False,
                       return_attention_mask=False, return_offsets_mapping=True)
    _need(isinstance(record, Mapping) and {"input_ids", "offset_mapping"} <= record.keys(),
          "invalid_tokenizer_record")
    tokens, offsets = record["input_ids"], record["offset_mapping"]
    _need(type(tokens) in (list, tuple) and type(offsets) in (list, tuple) and len(tokens) == len(offsets)
          and len(tokens) > 0 and all(type(i) is int and 0 <= i < VOCAB_SIZE for i in tokens),
          "invalid_tokenizer_record")
    previous_start = 0
    for interval in offsets:
        _need(type(interval) in (list, tuple) and len(interval) == 2 and all(type(i) is int for i in interval),
              "invalid_tokenizer_record")
        start, stop = interval
        _need(previous_start <= start <= stop <= len(text) and (stop > start or (start, stop) == (0, 0)),
              "invalid_tokenizer_record")
        previous_start = start
    return tuple(tokens), tuple(tuple(interval) for interval in offsets)


def _exact_token_span(text, offsets, character_span, reason):
    start, stop = character_span
    indices = tuple(index for index, (lo, hi) in enumerate(offsets) if lo < stop and start < hi)
    _need(bool(indices) and indices == tuple(range(indices[0], indices[-1] + 1))
          and all(start <= offsets[index][0] < offsets[index][1] <= stop for index in indices), reason)
    covered = set()
    for index in indices:
        covered.update(range(*offsets[index]))
    _need(all(position in covered or text[position].isspace() for position in range(start, stop)), reason)
    return indices[0], indices[-1] + 1


def _table_token_end(offsets, boundary):
    _need(not any(start < boundary < stop for start, stop in offsets), "table_prefix_boundary")
    positions = [index for index, (start, stop) in enumerate(offsets) if start < boundary and stop <= boundary]
    _need(bool(positions) and positions == list(range(positions[-1] + 1))
          and positions[-1] < len(offsets) - 1, "table_prefix_boundary")
    return positions[-1] + 1


def _geometry(text, offsets, table_text, target_rows):
    failed = []

    def verify(call, *args):
        try:
            return call(*args)
        except RenderStop as error:
            failed.extend(error.reasons)
            return None

    prefix_count = verify(_table_token_end, offsets, len(table_text.prefix))
    cells = tuple(verify(_exact_token_span, text, offsets, span, "answer_cell_token_boundary")
                  for span in table_text.cells)
    ends = []
    for char_span, content_end in zip(table_text.row_ends, table_text.row_contents_end, strict=True):
        slots = verify(_exact_token_span, text, offsets, char_span, "row_end_token_boundary")
        if slots is None:
            continue
        last = slots[1] - 1
        if content_end > offsets[last][0] or (prefix_count is not None and last >= prefix_count):
            failed.append("row_end_not_after_cells")
        ends.append(last)
    if len(ends) == len(table_text.row_ends) and (ends != sorted(set(ends)) or any(
            span is not None and span[1] > ends[row] for span, row in zip(cells, target_rows, strict=True))):
        failed.append("row_end_not_after_cells")
    if failed:
        raise RenderStop(failed[0], failed[1:])
    return prefix_count, cells, tuple(ends)


def _question_and_choices(question, option_values, order):
    first, second = (option_values[index] for index in order)
    return "Question: " + question + "\nA: " + _field(first) + "\nB: " + _field(second) + ASSISTANT_HEADER


def _verify_programs(table, selected_column, target_rows, typed_programs):
    _need(type(typed_programs) is tuple and len(typed_programs) == 2
          and all(isinstance(program, Program) and program.column == selected_column and program.predicates
                  and all(col != selected_column for col, _, _ in program.predicates) for program in typed_programs),
          "verified_program_or_row_mismatch")
    try:
        native = tuple(tuple(comparable(value, kind) for value, kind in zip(row, table.types, strict=True))
                       for row in table.rows)
    except (Unqualified, ValueError):
        raise RenderStop("verified_program_or_row_mismatch") from None
    changed = list(native)
    for row, other in (target_rows, target_rows[::-1]):
        segment = list(native[row])
        segment[selected_column] = native[other][selected_column]
        changed[row] = tuple(segment)
    _need(all(direct_matches(bank, program.predicates) == frozenset((row,))
              for bank in (native, tuple(changed))
              for row, program in zip(target_rows, typed_programs, strict=True)),
          "verified_program_or_row_mismatch")


def _check_choice_tokens(tokenizer, text, tokens, offsets, max_length):
    failed = []
    if len(tokens) + 1 > max_length:
        failed.append("native_context_limit")
    if tokens[:len(NATIVE_USER_TOKENS)] != NATIVE_USER_TOKENS or tokens[-len(NATIVE_ASSISTANT_TOKENS):] != NATIVE_ASSISTANT_TOKENS:
        failed.append("native_chat_template")
    for choice, output_id in zip(CHOICES, TOKENS, strict=True):
        try:
            extended, extended_offsets = _encode(tokenizer, text + choice)
        except RenderStop as error:
            failed.extend(error.reasons)
            continue
        if extended != (*tokens, output_id) or extended_offsets != (*offsets, (len(text), len(text) + len(choice))):
            failed.append("choice_token_identity")
    if failed:
        raise RenderStop(failed[0], failed[1:])


def _arrangements(view_ids):
    for i in range(2):
        for order in ORDERS:
            yield view_ids["original", i, order], view_ids["swapped", i, order]


def qualify_pair(table, questions, selected_column, target_rows, tokenizer, *, typed_programs, max_length=MAX_LENGTH):
    """Render an already authenticated same-table source pair. No model or filesystem access."""
    if type(max_length) is not int or not 1 <= max_length <= MAX_LENGTH:
        raise ValueError("maximum context must be between one token and the pinned 8K limit")
    answers = _validate_source(table, questions, selected_column, target_rows)
    _verify_programs(table, selected_column, target_rows, typed_programs)
    display = {world: _table_text(table, selected_column, target_rows, answers, swapped=world == "swapped")
               for world in WORLDS}
    _need(_rewrite_answers(display["original"], display["swapped"]) == display["swapped"].prefix,
          "table_byte_swap_mismatch")

    failures = []

    def verify(call, *args):
        try:
            return call(*args)
        except RenderStop as failure:
            failures.extend(failure.reasons)
            return None

    def check(condition, reason):
        if not condition:
            failures.append(reason)

    wire, key, neutral, by_geometry, prefixes, view_ids = [], [], [], {}, {}, {}
    for world in WORLDS:
        for index, question in enumerate(questions):
            for order in ORDERS:
                prompt = display[world].prefix + "\n\n" + _question_and_choices(question, answers, order)
                encoded = verify(_encode, tokenizer, prompt)
                if encoded is None:
                    continue
                tokens, offsets = encoded
                verify(_check_choice_tokens, tokenizer, prompt, tokens, offsets, max_length)
                geometry = verify(_geometry, prompt, offsets, display[world], target_rows)
                if geometry is not None:
                    prefix_count = geometry[0]
                    check(geometry == by_geometry.setdefault(world, geometry)
                          and tokens[:prefix_count] == prefixes.setdefault(world, tokens[:prefix_count]),
                          "nonconstant_table_positions")
                wire.append(WireView(world, index, order, prompt, tokens))
                winner = order.index(index if world == "original" else 1 - index)
                key.append(KeyView(world, index, order, target_rows[index], winner, TOKENS[winner]))
                view_ids[world, index, order] = tokens

    for index, question in enumerate(questions):
        for order in ORDERS:
            prompt = LEAD + _question_and_choices(question, answers, order)
            encoded = verify(_encode, tokenizer, prompt)
            if encoded is not None:
                verify(_check_choice_tokens, tokenizer, prompt, *encoded, max_length)
                neutral.append(WireView("neutral", index, order, prompt, encoded[0]))

    if len(by_geometry) == len(WORLDS):
        prefix_count, cells, ends = by_geometry["original"]
        _, swapped_cells, _ = by_geometry["swapped"]
        widths = [stop - start for start, stop in (*cells, *swapped_cells)]
        check(len(set(widths)) == 1, "unequal_answer_token_width")
        check(by_geometry["original"] == by_geometry["swapped"], "nonconstant_table_positions")
        changed = set(range(*cells[0])) | set(range(*cells[1]))
        check(len(changed) == sum(widths[:2]), "answer_cell_token_boundary")
        if by_geometry["original"] == by_geometry["swapped"] and len(view_ids) == 8:
            for original, swapped in _arrangements(view_ids):
                check(len(original) == len(swapped) and all(a == b or index in changed
                      for index, (a, b) in enumerate(zip(original, swapped))), "swap_token_changed_outside_cells")
                check(all(original[start:stop] != swapped[start:stop] for start, stop in cells),
                      "one_or_both_answer_cells_token_identical")
    if failures:
        raise RenderStop(failures[0], failures[1:])
    source, alter = prefixes["original"], prefixes["swapped"]
    token_exchange = all(alter[start:stop] == source[sibling_start:sibling_stop]
                         for (start, stop), (sibling_start, sibling_stop) in zip(cells, reversed(cells), strict=True))
    return QualifiedPair(tuple(wire), tuple(key), tuple(neutral), ends, tuple(ends[row] for row in target_rows),
                         cells, prefix_count, token_exchange)


def summarize_reasons(outcomes):
    """Return only aggregate counts for a caller's already frozen roster."""
    first, overlap = Counter(), Counter()
    for outcome in outcomes:
        if isinstance(outcome, RenderStop):
            first[outcome.reason] += 1
            overlap.update(outcome.reasons)
        elif outcome in {None, *REASONS}:
            first[outcome] += 1
            if outcome is not None:
                overlap[outcome] += 1
        else:
            raise ValueError("unregistered source qualification outcome")
    return {"assigned": sum(first.values()), "qualified": first[None],
            "first_stop_counts": {reason: first[reason] for reason in REASONS},
            "overlapping_stop_counts": {reason: overlap[reason] for reason in REASONS}}


def summarize_capacity(rows):
    """Count a frozen 143-component roster of (same_shell, outcome) pairs."""
    rows = tuple(rows)
    if len(rows) != 143 or any(type(same_shell) is not bool for same_shell, _ in rows):
        raise ValueError("the registered 143-component source roster is required")
    totals = summarize_reasons(outcome for _, outcome in rows)
    by_stratum = {name: summarize_reasons(outcome for same_shell, outcome in rows if same_shell is flag)
                   for name, flag in (("same_question_shell", True), ("complement", False))}
    return {**totals, "by_stratum": by_stratum, "required_qualified": 72, "required_per_stratum": 12,
            "source_geometry_pass": totals["qualified"] >= 72
            and all(item["qualified"] >= 12 for item in by_stratum.values()),
            "candidate_or_role_issued": False, "model_run": False}
