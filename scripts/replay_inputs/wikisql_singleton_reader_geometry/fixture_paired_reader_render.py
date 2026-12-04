"""Invented prompt/tokenizer fixtures. Optional pinned tokenizer smoke on invented rows."""

from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import unittest

from qualify_e641 import Program, Table, comparable
import paired_reader_render as p


PINNED_TOKENIZER = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
HEADER = {p.BOS: 128000, "<|start_header_id|>": 128006, "<|end_header_id|>": 128007,
          "<|eot_id|>": 128009, "user": 882, "assistant": 78191, "\n\n": 271}
HEAD_WORDS = tuple(sorted(HEADER, key=len, reverse=True))


def generated_tokenizer(text, *, add_special_tokens, truncation, return_attention_mask, return_offsets_mapping):
    assert not add_special_tokens and not truncation and not return_attention_mask and return_offsets_mapping
    ids, offsets = [], []
    position = 0
    while position < len(text):
        char = text[position]
        piece = next((word for word in HEAD_WORDS if text.startswith(word, position)), char)
        identity = HEADER.get(piece, {"A": 32, "B": 33}.get(char, 1_000 + ord(char)))
        ids.append(identity)
        offsets.append((position, position + len(piece)))
        position += len(piece)
    return {"input_ids": ids, "offset_mapping": offsets}


def invented(*, answers=("Paris", "RomeX"), reverse=False, selected_column=1):
    rows = [["Austin", answers[0]], ["Denver", "unanswered example"], ["Miami", answers[1]], ["Tampa", "another answer"]]
    target_rows = (0, 2)
    questions = ("What is recorded for Austin?", "What is recorded for Miami in the table?")
    if reverse:
        questions = tuple(reversed(questions))
        target_rows = tuple(reversed(target_rows))
    if selected_column == 0:
        rows = [list(reversed(row)) for row in rows]
    table = Table.parse({"id": "invented", "header": ["Category", "Output"], "types": ["text", "text"], "rows": rows})
    return table, questions, selected_column, target_rows


def qualify_pair(table, questions, selected_column, target_rows, tokenizer, **params):
    source_col = 1 - selected_column
    compiled = tuple(Program(selected_column, ((source_col, 0,
        comparable(table.rows[row][source_col], table.types[source_col])),)) for row in target_rows)
    return p.qualify_pair(table, questions, selected_column, target_rows, tokenizer,
                          typed_programs=compiled, **params)


class RenderFixture(unittest.TestCase):
    def test_fixed_full_table_eight_controls_and_labels(self):
        for reverse in (False, True):
            for column in (0, 1):
                case = invented(reverse=reverse, selected_column=column)
                result = qualify_pair(*case, generated_tokenizer)
                self.assertEqual(len(result.wire), 8)
                self.assertEqual(len(result.key), 8)
                self.assertEqual(len(result.row_end_token_indices), 4)
                self.assertTrue(result.answer_tokens_exchanged_exact)
                self.assertEqual(len(result.neutral_wire), 4)
                for full, neutral in zip(result.wire[:4], result.neutral_wire, strict=True):
                    self.assertNotIn("End table", neutral.prompt)
                    self.assertEqual(full.prompt.split("End table\n\n", 1)[1], neutral.prompt.removeprefix(p.LEAD))
                    self.assertIsNone(getattr(neutral, "correct_output_token_id", None))
                for world in p.WORLDS:
                    family = [view for view in result.wire if view.world == world]
                    self.assertEqual(len({view.input_ids[:result.table_prefix_token_count] for view in family}), 1)
                    self.assertTrue(all(view.prompt.count(p.ROW_END) == 4 for view in family))
                    self.assertTrue(all("unanswered example" in view.prompt and "another answer" in view.prompt for view in family))
                labels = [view.correct_output_token_id for view in result.key]
                self.assertEqual(labels, [32, 33, 33, 32, 33, 32, 32, 33])
                self.assertEqual([record.selected_original_row for record in result.key], [r for r in case[3] for _ in (0, 1)] * 2)
                for first, second in zip(result.wire[:4], result.wire[4:], strict=True):
                    self.assertEqual(first.prompt.split("End table", 1)[1], second.prompt.split("End table", 1)[1])
                    allowed = {idx for interval in result.answer_token_spans for idx in range(*interval)}
                    self.assertTrue({i for i, (a, b) in enumerate(zip(first.input_ids, second.input_ids, strict=True))
                                     if a != b} <= allowed)
                self.assertTrue(all(not hasattr(view, "correct_output_token_id") for view in result.wire))
                stats = result.safe_inventory()
                self.assertEqual(stats["max_prompt_and_choice_tokens"], max(len(view.input_ids) + 1 for view in result.wire))
                self.assertNotIn("Paris", repr(stats))

    def test_first_stop_controls(self):
        case = invented()
        full = qualify_pair(*case, generated_tokenizer)
        cap = full.safe_inventory()["max_prompt_and_choice_tokens"]
        qualify_pair(*case, generated_tokenizer, max_length=cap)
        with self.assertRaisesRegex(p.RenderStop, "native_context_limit"):
            qualify_pair(*case, generated_tokenizer, max_length=cap - 1)
        with self.assertRaisesRegex(p.RenderStop, "unequal_answer_token_width"):
            qualify_pair(*invented(answers=("Paris", "Tallinn")), generated_tokenizer)
        with self.assertRaisesRegex(p.RenderStop, "active_chat_marker"):
            qualify_pair(*invented(answers=("Paris", "<|eot_id|>")), generated_tokenizer)
        with self.assertRaisesRegex(p.RenderStop, "reserved_display_delimiter"):
            qualify_pair(*invented(answers=("Paris", "Aix | Marseille")), generated_tokenizer)
        with self.assertRaisesRegex(p.RenderStop, "verified_program_or_row_mismatch"):
            p.qualify_pair(*case, generated_tokenizer, typed_programs=(Program(1, ((1, 0, "rome"),)),) * 2)
        with self.assertRaisesRegex(p.RenderStop, "invalid_source_shape"):
            qualify_pair(case[0], case[1], case[2], (0, 0), generated_tokenizer)
        with self.assertRaisesRegex(p.RenderStop, "invalid_tokenizer_record"):
            qualify_pair(*case, lambda _text, **_kw: {})

        def wrong_letter(text, **kwargs):
            value = generated_tokenizer(text, **kwargs)
            if text.endswith(p.ASSISTANT_HEADER + "A"):
                value["input_ids"][-1] = 39
            return value

        with self.assertRaisesRegex(p.RenderStop, "choice_token_identity"):
            qualify_pair(*case, wrong_letter)

        def outside_mutation(text, **kwargs):
            value = generated_tokenizer(text, **kwargs)
            if text.index('"RomeX"') < text.index('"Paris"'):
                question = text.index("Question:")
                candidate = value["offset_mapping"].index((question, question + 1))
                value["input_ids"][candidate] = 6_000
            return value

        with self.assertRaisesRegex(p.RenderStop, "swap_token_changed_outside_cells"):
            qualify_pair(*case, outside_mutation)

        def crossed_delimiter(text, **kwargs):
            value = generated_tokenizer(text, **kwargs)
            at = text.index(' "Paris"')
            token = value["offset_mapping"].index((at, at + 1))
            value["offset_mapping"][token - 1] = (at - 1, at + 1)
            return value

        with self.assertRaisesRegex(p.RenderStop, "answer_cell_token_boundary"):
            qualify_pair(*case, crossed_delimiter)

        summary = p.summarize_reasons([None, None, "unequal_answer_token_width"])
        self.assertEqual(summary["assigned"], summary["qualified"] + sum(summary["first_stop_counts"].values()))
        self.assertEqual(summary["first_stop_counts"]["unequal_answer_token_width"], 1)
        self.assertRaises(ValueError, p.summarize_reasons, ["unregistered_case_identifier"])

        overlap = p.RenderStop("native_context_limit", ("choice_token_identity",))
        summary = p.summarize_reasons([overlap])
        self.assertEqual(summary["first_stop_counts"]["choice_token_identity"], 0)
        self.assertEqual(summary["overlapping_stop_counts"]["choice_token_identity"], 1)
        self.assertEqual(summary["overlapping_stop_counts"]["native_context_limit"], 1)
        nonpass = "unequal_answer_token_width"
        self.assertTrue(p.summarize_capacity([(True, None)] * 12 + [(False, None)] * 60
                                             + [(False, nonpass)] * 71)["source_geometry_pass"])
        self.assertFalse(p.summarize_capacity([(True, None)] * 11 + [(False, None)] * 61
                                              + [(True, nonpass)] * 71)["source_geometry_pass"])
        self.assertFalse(p.summarize_capacity([(True, None)] * 12 + [(False, None)] * 59
                                              + [(False, nonpass)] * 72)["source_geometry_pass"])


def pinned_generated_smoke(path):
    from tokenizers import Tokenizer

    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == PINNED_TOKENIZER
    tokenizer = Tokenizer.from_file(str(path))

    def raw_tokenize(text, **opts):
        assert not opts["add_special_tokens"] and not opts["truncation"]
        value = tokenizer.encode(text, add_special_tokens=False)
        return {"input_ids": value.ids, "offset_mapping": value.offsets}

    for column in (0, 1):
        for values in (("Paris", "London"), ("January", "February"), ("Red", "Blue")):
            result = qualify_pair(*invented(answers=values, selected_column=column), raw_tokenize)
            assert result.answer_tokens_exchanged_exact and len(result.wire) == 8
    print("Pinned native tokenizer: six invented layout passes and exact appended A/B IDs.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(RenderFixture)
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    if args.tokenizer:
        pinned_generated_smoke(args.tokenizer)
