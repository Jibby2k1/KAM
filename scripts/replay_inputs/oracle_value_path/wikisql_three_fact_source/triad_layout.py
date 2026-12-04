"""Render and verify the 24 compact WikiSQL table and option-order views."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import permutations
import json

from triad_cells import _swap, w


INSTRUCTION = "Use the table to answer the question. Choose A, B, or C."
ORDERS = tuple(permutations(range(3)))
BLOCK = 64
WIDTH_CAP = 8192
LETTERS = "ABC"


@dataclass(frozen=True)
class TextSource:
    text: str
    rows: tuple
    projected_cells: tuple
    question: int


@dataclass(frozen=True)
class View:
    ids: tuple
    question: int
    receiver: int
    row_spans: tuple
    cell_spans: tuple


@dataclass(frozen=True)
class Layout:
    worlds: tuple
    expected: tuple
    evidence: tuple
    width: int
    question: int
    receiver: int


def format_cell(cell):
    value = w.printable(cell) if cell is not None else None
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def source_text(table, question, column):
    lines = [
        INSTRUCTION + "\n",
        "Table columns: [" + ",".join(map(format_cell, table.header)) + "]\n",
    ]
    row_spans, cells = [], []
    cursor = sum(map(len, lines))
    for index, row in enumerate(table.rows, 1):
        fields = tuple(map(format_cell, row))
        prefix = f"Row {index}: ["
        start = cursor + len(prefix) + sum(len(value) + 1 for value in fields[:column])
        line = prefix + ",".join(fields) + "]\n"
        row_spans.append((cursor, cursor + len(line)))
        cells.append((start, start + len(fields[column])))
        lines.append(line)
        cursor += len(line)
    text = "".join(lines) + "Question: " + question + "\n"
    return TextSource(text, tuple(row_spans), tuple(cells), cursor)


class OffsetIndex:
    """Map character spans to BOS-inclusive native token positions."""

    def __init__(self, offsets):
        self.offsets = offsets
        self.first_at = {}
        self.prior_stop = []
        self.starts, self.ends, self.indices = [], [], []
        latest = -1
        for index, (start, stop) in enumerate(offsets):
            self.prior_stop.append(latest)
            latest = max(latest, stop)
            if stop > start:
                self.first_at.setdefault(start, index)
                self.starts.append(start)
                self.ends.append(stop)
                self.indices.append(index)
        self.monotone = all(left <= right for values in (self.starts, self.ends)
                            for left, right in zip(values, values[1:]))

    def boundary(self, position):
        index = self.first_at.get(position)
        if index is None or self.prior_stop[index] > position:
            raise ValueError("a source tokenizer word crosses a registered boundary")
        return index + 1

    def span_words(self, span):
        start, stop = span
        if self.monotone:
            left, right = bisect_right(self.ends, start), bisect_left(self.starts, stop)
            if left < right:
                first, last = self.indices[left], self.indices[right - 1]
                if last - first + 1 == right - left:
                    return first + 1, last + 2
        else:
            # Keep exact overlap semantics if a tokenizer supplies offsets
            # whose endpoints do not increase monotonically.
            words = [index for index, (lo, hi) in enumerate(self.offsets) if hi > lo and start < hi and lo < stop]
            if words and words[-1] - words[0] + 1 == len(words):
                return words[0] + 1, words[-1] + 2
        raise ValueError("a source span has no contiguous token representation")


def encode(source, options, order, tokenizer):
    if order not in ORDERS or len(options) != 3:
        raise ValueError("the native triad requires one of the six complete answer orders")
    stop = len(source.text)
    prompt = source.text + "".join(f"{letter}. {options[index]}\n" for letter, index in zip(LETTERS, order, strict=True))
    prompt += "Answer:"
    if "<|" in prompt or "|>" in prompt:
        raise ValueError("source text exposes a reserved token marker")
    rendered = tokenizer.encode(prompt, add_special_tokens=False)
    ids = (tokenizer.token_to_id("<|begin_of_text|>"), *rendered.ids)
    if ids[0] != 128000 or not 0 < len(ids) < WIDTH_CAP:
        raise ValueError("the triad prompt lost its native BOS or exceeds the registered compact context")
    if tokenizer.decode(list(ids[1:]), skip_special_tokens=False) != prompt:
        raise ValueError("the native triad prompt does not round-trip through the pinned tokenizer")
    index = OffsetIndex(rendered.offsets)
    question, receiver = index.boundary(source.question), index.boundary(stop)
    if not 0 < question < receiver < len(ids) or ids[receiver] != tokenizer.token_to_id("A"):
        raise ValueError("the first choice did not begin at the canonical receiver")
    return View(ids, question, receiver, tuple(map(index.span_words, source.rows)),
                tuple(map(index.span_words, source.projected_cells)))


def sender_positions(view, target):
    start, stop = view.row_spans[target]
    target_start, target_stop = view.cell_spans[target]
    left = max(BLOCK, BLOCK * (start // BLOCK))
    right = min(view.question, BLOCK * ((stop - 1) // BLOCK + 1))
    if not left <= target_start < target_stop <= right:
        raise ValueError("the complete selected cell lies outside non-anchor evidence")
    return tuple(range(left, right))


def initial_geometry(table, program, target, question, tokenizer):
    source = source_text(table, question, program.column)
    view = encode(source, ("first", "second", "third"), ORDERS[0], tokenizer)
    evidence = sender_positions(view, target)
    return tuple(cell[0] for cell in view.cell_spans), evidence[-1]


def verify_world_edit(base, alternate, expected_rows, target, evidence):
    if (len(base.ids) != len(alternate.ids) or base.question != alternate.question or base.receiver != alternate.receiver
            or base.row_spans != alternate.row_spans or base.cell_spans != alternate.cell_spans
            or base.ids[base.question:] != alternate.ids[base.question:]):
        raise ValueError("counterfactual tables changed token alignment or the question-and-options suffix")
    edited = {i for i, (a, b) in enumerate(zip(base.ids, alternate.ids, strict=True)) if a != b}
    union = set()
    for row in expected_rows:
        start, stop = base.cell_spans[row]
        positions = set(range(start, stop))
        if union.intersection(positions):
            raise ValueError("two registered cell edits share a tokenizer word")
        if not edited.intersection(positions):
            raise ValueError("one of the expected cell changes vanished in tokenization")
        if row != target and start <= evidence[-1]:
            raise ValueError("a balancing cell can be seen by an evidence sender")
        union.update(positions)
    if not edited.issubset(union):
        raise ValueError("token differences escaped the prescribed table cell edits")
    if target not in expected_rows and base.ids[:evidence[-1] + 1] != alternate.ids[:evidence[-1] + 1]:
        raise ValueError("the same-answer control changed the causal token prefix through evidence")
    return edited


def complete_layout(triad, question, tokenizer):
    options = triad.options
    if (len(options) != 3 or any(type(option) is not str or not w.text_key(option)
                                 or option.splitlines() != [option] or option != option.strip() for option in options)
            or len({w.text_key(option) for option in options}) != 3):
        raise ValueError("three distinct single-line answer surfaces are required")
    question_key = w.text_key(question) if type(question) is str else ""
    if not question_key or question.splitlines() != [question] or any(w.text_key(o) in question_key for o in options):
        raise ValueError("the native question is invalid or directly names one of the three answer options")
    target, column = triad.target_row, triad.answer_column
    left, right = triad.donor_rows
    if len(triad.worlds) != 3:
        raise ValueError("three table worlds are required")
    original = triad.worlds[0]
    if (not 0 <= column < len(original.header)
            or not 0 <= target < left < right < len(original.rows)
            or any(world.table_id != original.table_id or world.header != original.header
                   or world.types != original.types or len(world.rows) != len(original.rows)
                   or w.printable(world.rows[target][column]) != answer
                   for world, answer in zip(triad.worlds, options, strict=True))):
        raise ValueError("the three table worlds do not preserve identities and bound answer roles")
    placebo = _swap(original, left, right, column)
    sources = [source_text(table, question, column) for table in (*triad.worlds, placebo)]
    layouts, orientation = [[] for _ in sources], [[] for _ in sources]
    previous = None
    answer_indices = (0, 1, 2, 0)
    for order in ORDERS:
        base, *alternates = [encode(source, triad.options, order, tokenizer) for source in sources]
        evidence = sender_positions(base, target)
        common = len(base.ids), base.question, base.receiver, evidence, base.ids[:base.receiver]
        if previous is not None and common != previous:
            raise ValueError("choice order changed the source prefix or the common token geometry")
        previous = common
        target_edits = []
        for index, view in enumerate((base, *alternates)):
            if index:
                edits = ((target, left), (target, right), (left, right))[index - 1]
                changed = verify_world_edit(base, view, edits, target, evidence)
                if target in edits:
                    target_words = changed.intersection(range(*base.cell_spans[target]))
                    target_edits.append((min(target_words), max(target_words) + 1))
            layouts[index].append(view.ids)
            orientation[index].append(order.index(answer_indices[index]))
        if target_edits[0] != target_edits[1]:
            raise ValueError("the two target edits do not occupy the same changed-token interval")
    for world in layouts:
        if any(ids[:previous[2]] != world[0][:previous[2]] for ids in world):
            raise ValueError("answer order changed the causal prefix of a donor world")
    width, question_word, receiver, evidence, _ = previous
    return Layout(tuple(map(tuple, layouts)), tuple(map(tuple, orientation)), evidence, width, question_word, receiver)
