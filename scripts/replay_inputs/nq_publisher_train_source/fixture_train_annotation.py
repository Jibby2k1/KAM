"""Invented original-format examples only. They never touch a dataset or model."""
from copy import deepcopy
import json
import unittest

from train_annotation import (
    Ineligible, SourceFormatError, check_literal_worlds, parse_identity, parse_jsonl_line,
    qualify_annotation,
)


def invented():
    pieces = [
        ("<html>", True), ("<body>", True), ("<p class='lead'>", True),
        ("Note", False), ("the", False), ("<em>", True), ("catalog", False), ("</em>", True),
        ("names", False), ("Zürich", False), ("Élan", False), ("as", False), ("winner.", False),
        ("</p>", True), ("<p>", True), ("Ceremony", False), ("notes", False),
        ("were", False), ("archived.", False), ("</p>", True), ("</body>", True), ("</html>", True),
    ]
    text, tokens, offset = [], [], 0
    for index, (word, is_markup) in enumerate(pieces):
        if index:
            text.append(" ")
            offset += 1
        encoded = word.encode("utf-8")
        tokens.append({"token": word, "html_token": is_markup, "start_byte": offset,
                       "end_byte": offset + len(encoded)})
        text.append(word)
        offset += len(encoded)

    def coordinates(lo, hi):
        return {"start_token": lo, "end_token": hi, "start_byte": tokens[lo]["start_byte"],
                "end_byte": tokens[hi - 1]["end_byte"]}

    paragraph = coordinates(2, 14)
    article = {
        "example_id": 2**63 + 217, "document_title": "Fictional Catalog",
        "document_url": "https://en.wikipedia.org/w/index.php?title=Fictional_Catalog&oldid=12345",
        "document_html": "".join(text), "document_tokens": tokens,
        "question_text": "Who won the award in the fictional catalog?",
        "question_tokens": ["Who", "won", "the", "award", "in", "the", "fictional", "catalog", "?"],
        "long_answer_candidates": [paragraph | {"top_level": True}, coordinates(14, 20) | {"top_level": True}],
        "annotations": [{"annotation_id": 2**64 - 2, "long_answer": paragraph | {"candidate_index": 0},
                         "short_answers": [coordinates(9, 11)], "yes_no_answer": "NONE"}],
    }
    return article


class TrainAnnotationTests(unittest.TestCase):
    def test_exact_source_byte_character_and_world_checks(self):
        article = invented()
        parsed = parse_jsonl_line((json.dumps(article, ensure_ascii=False) + "\n").encode("utf-8"))
        witness = qualify_annotation(parsed)
        self.assertEqual(witness.identity.title_keys, ("fictional catalog",))
        self.assertEqual(witness.identity.revision, 12345)
        self.assertEqual(witness.identity.example_id, 2**63 + 217)
        self.assertEqual(witness.raw_answer, "Zürich Élan")
        self.assertEqual(witness.canonical_alias, ("zürich", "élan"))
        self.assertEqual(witness.short_answer.first_token, 9)
        self.assertEqual(witness.short_answer.stop_token, 11)
        self.assertTrue(witness.candidate_top_level)
        self.assertGreater(witness.short_answer.stop_byte, witness.short_answer.stop_character)
        html = article["document_html"]
        self.assertEqual(html[witness.short_answer.first_character:witness.short_answer.stop_character], "Zürich Élan")
        self.assertEqual(html.encode("utf-8")[witness.short_answer.first_byte:witness.short_answer.stop_byte],
                         "Zürich Élan".encode("utf-8"))
        alias = witness.canonical_alias
        self.assertTrue(check_literal_worlds(alias, "ZÜRICH ÉLAN won.", "Award was archived.",
                                             "Zürich E\u0301lan won. Item moved."))
        self.assertFalse(check_literal_worlds(alias, "Zürich Élan won.", "Zürich, Élan in another paragraph.",
                                              "Zürich Élan won."))
        self.assertFalse(check_literal_worlds(alias, "Zürich Élan won.", "Award archived.", "Nothing to see."))
        self.assertFalse(check_literal_worlds(alias, "Zürich Élan won.", "Award archived.",
                                              "Zürich Élan won. Zürich Élan is named again."))

    def test_source_shape_boundary_and_selected_candidate_fail_closed(self):
        for line in (b'{"field": 1, "field": 2}', b'{"field": NaN}', b'{"field": "\xff"}'):
            with self.assertRaises(SourceFormatError):
                parse_jsonl_line(line)
        broken = invented()
        token = broken["document_tokens"][9]
        token["start_byte"] += 2
        with self.assertRaisesRegex(SourceFormatError, "byte boundaries"):
            qualify_annotation(broken)
        broken = invented()
        broken["annotations"][0]["short_answers"][0]["end_byte"] -= 1
        with self.assertRaisesRegex(SourceFormatError, "endpoints disagree"):
            qualify_annotation(broken)
        broken = invented()
        broken["annotations"][0]["long_answer"]["candidate_index"] = 1
        with self.assertRaisesRegex(SourceFormatError, "does not match"):
            qualify_annotation(broken)
        broken = invented()
        broken["annotations"].append(deepcopy(broken["annotations"][0]))
        with self.assertRaisesRegex(SourceFormatError, "exactly one annotation"):
            qualify_annotation(broken)
        broken = invented()
        broken["document_tokens"][9]["token"] = "Other"
        with self.assertRaisesRegex(SourceFormatError, "short token disagrees"):
            qualify_annotation(broken)

    def test_valid_rows_can_be_out_of_scope_without_losing_identity(self):
        short = invented()
        short["annotations"][0]["short_answers"].append(deepcopy(short["annotations"][0]["short_answers"][0]))
        self.assertEqual(parse_identity(short).example_id, 2**63 + 217)
        with self.assertRaisesRegex(Ineligible, "not_one"):
            qualify_annotation(short)

        labelled = invented()
        labelled["document_url"] = "https://en.wikipedia.org/wiki/Catalog_(fiction)?oldid=932#Summary"
        labelled["question_text"] = "Was Zürich Élan the winner?"
        self.assertEqual(parse_identity(labelled).title_keys, ("catalog (fiction)", "fictional catalog"))
        with self.assertRaisesRegex(Ineligible, "alias_in_title_or_question"):
            qualify_annotation(labelled)

        duplicated_alias = invented()
        # Preserve the official span bytes and add an alternate *literal* occurrence after the witness.
        raw = duplicated_alias["document_html"].encode("utf-8")
        raw += " Zürich Élan".encode("utf-8")
        start = len(raw) - len("Zürich Élan".encode("utf-8"))
        middle = start + len("Zürich".encode("utf-8"))
        duplicated_alias["document_html"] = raw.decode("utf-8")
        duplicated_alias["document_tokens"] += [
            {"token": "Zürich", "html_token": False, "start_byte": start, "end_byte": middle},
            {"token": "Élan", "html_token": False, "start_byte": middle + 1, "end_byte": len(raw)},
        ]
        with self.assertRaisesRegex(Ineligible, "alias_not_unique"):
            qualify_annotation(duplicated_alias)

        body = invented()
        body["document_html"] = body["document_html"].replace("<p class='lead'>", "<b class='lead'>", 1)
        body["document_tokens"][2]["token"] = "<b class='lead'>"
        with self.assertRaisesRegex(Ineligible, "not_ordinary_prose"):
            qualify_annotation(body)


if __name__ == "__main__":
    unittest.main()
