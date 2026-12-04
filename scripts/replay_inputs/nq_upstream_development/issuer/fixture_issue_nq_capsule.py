#!/usr/bin/env python3
"""Generated-only replay of archive authentication and capsule issuance."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest

from issue_nq_capsule import (
    FIXTURE, MANIFEST, RECEIPT, SOURCE_STUDY, WIRE, IntegrityError, Policy, Replay,
    authenticate_row, build, digest, json_bytes, load_archive, publish, stable,
)


class CharacterTokenizer:
    all_special_ids = (0,)

    def __call__(self, text, **_):
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def decode(self, ids, **_):
        return "".join(map(chr, ids))


class ReencodedPrefix(CharacterTokenizer):
    def __call__(self, text, **kw):
        result = super().__call__(text, **kw)
        if text.endswith("Amber Finch"):
            result["input_ids"][0] += 1
        return result


class InvalidTargetOffsets(CharacterTokenizer):
    def __call__(self, text, **kw):
        result = super().__call__(text, **kw)
        if text.endswith("Amber Finch"):
            result["offset_mapping"][-1] = (0, 1)
        return result


def keyed(values):
    return stable(json.dumps(values, separators=(",", ":")))


def normalize(text):
    return " ".join(text.lower().split())


def span_in(alias, text):
    return f" {alias} " in f" {text} "


def label(*_):
    # An original supported label may be multi-span but still requires new verification.
    return "supported", ["amber finch"]


def prompt(_, article, question):
    padding = "x" * (4400 if article.startswith("Wide") else 2200)
    return f"{padding}\n\nArticle:\n{article}\n\nQuestion: {question}<END><ANSWER>\n\n"


def token_geometry(row, tokenizer):
    document = row["document"]
    article = document["title"] + "\n\n" + " ".join(document["tokens"]["token"])
    rendered = prompt(tokenizer, article, row["question"]["text"])
    ids = tokenizer(rendered)["input_ids"]
    start = rendered.index("Amber Finch")
    return ids, [(start, start + len("Amber Finch"))], None


def matched_edit(tokenizer, intact, areas, _body, _aliases):
    text = tokenizer.decode(intact)
    sham = text.index("Other Notes")
    home = text.index("Plain Rocks")
    (left, right), = areas
    width = right - left
    views = {"ids": intact, "removed": intact.copy(), "sham": intact.copy()}
    views["removed"][left:right] = intact[home:home + width]
    views["sham"][sham:sham + width] = intact[home:home + width]
    return "eligible", {
        "edit_ranges": [{"removed": [left, right], "sham": [sham, sham + width], "donor": [home, home + width]}],
        "views": views, "views_sha256": {name: keyed(view) for name, view in views.items()},
    }


REPLAY = Replay(label, normalize, span_in, normalize, keyed, prompt, token_geometry, matched_edit)
PINS = {"protocol_sha256": "0" * 64}
KEY = bytes(range(32))


def invented(i):
    raw_words = ["Here", "Amber", "Finch", "was", "seen.", "Other", "Notes", "cover", "Plain", "Rocks"]
    row = {
        "id": f"PRIVATE_SOURCE_ID_{i}",
        "question": {"text": f"What bird was seen in example {i}?"},
        "document": {
            "title": f"{'Wide' if i > 1 else 'Short'} invented article {i}",
            "tokens": {"token": raw_words, "is_html": [False] * len(raw_words)},
        },
        "annotations": {
            "long_answer": [{"candidate_index": 0, "start_token": 0, "end_token": 5} for _ in range(5)],
            "short_answers": [{"start_token": [1], "end_token": [3], "text": ["Amber Finch"]} for _ in range(5)],
            "yes_no_answer": [-1] * 5,
        },
    }
    tokenizer = CharacterTokenizer()
    intact, areas, body = token_geometry(row, tokenizer)
    _, edits = matched_edit(tokenizer, intact, areas, body, ())
    archived = {
        "id": row["id"], "input_tokens": len(intact), "input_sha256": keyed(intact),
        "title_sha256": stable(normalize(row["document"]["title"])),
        "question_sha256": stable(normalize(row["question"]["text"])),
        **edits,
    }
    return row, archived


def fixture_files(root, archive):
    for row in archive:
        meta = {k: v for k, v in row.items() if k != "views"}
        authenticate_row(meta, row, keyed)
    (root / FIXTURE).write_bytes(json_bytes(archive))
    fixture_pin = digest(root / FIXTURE)
    policy = replace(Policy(), fixture_sha256=fixture_pin, former_per_band=2, required=3, required_per_band=1)
    sources = {"invented-shard": "a" * 64}
    (root / MANIFEST).write_bytes(json_bytes({
        "protocol": SOURCE_STUDY, "publisher_revision": "e8103d5", "sources": sources,
        "fixture_sha256": fixture_pin, "tokenizer_sha256": policy.tokenizer_sha256,
        "cases": [{k: v for k, v in row.items() if k != "views"} for row in archive],
    }))
    return replace(policy, manifest_sha256=digest(root / MANIFEST)), sources


class IssuerFixture(unittest.TestCase):
    def setUp(self):
        self.rows, self.archive = map(list, zip(*(invented(i) for i in range(4)), strict=True))
        self.policy = replace(Policy(), former_per_band=2, required=3, required_per_band=1)

    def run_build(self, tokenizer=None, rows=None, key=KEY):
        if tokenizer is None:
            tokenizer = CharacterTokenizer()
        if rows is None:
            rows = self.rows
        return build(self.archive, rows, tokenizer, REPLAY, PINS, key, self.policy)

    def test_archived_rows_and_reviewable_output(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            policy, sources = fixture_files(root, self.archive)
            self.assertEqual(load_archive(root, sources, policy, keyed), self.archive)
            wire, safe = self.run_build(rows=list(reversed(self.rows)))
            self.assertEqual((wire, safe), self.run_build())
            self.assertEqual(safe["status"], "source-pass")
            self.assertEqual(safe["eligible"], 4)
            self.assertEqual(len(wire["rows"]), 4)
            self.assertNotEqual(wire["rows"], self.run_build(key=b"x" * 32)[0]["rows"])
            self.assertEqual([r["id"] for r in wire["rows"]], sorted(r["id"] for r in wire["rows"]))
            for row in wire["rows"]:
                self.assertEqual(set(row), {"id", "prompt_width", "receiver", "views", "target"})
                self.assertEqual(row["target"], list(map(ord, "Amber Finch")))
                self.assertEqual(
                    {tuple(view[row["receiver"]:]) for view in row["views"].values()},
                    {tuple(row["views"]["intact"][row["receiver"]:])},
                )
                self.assertEqual(chr(row["views"]["intact"][row["receiver"]]), "?")
            self.assertNotIn("PRIVATE_SOURCE_ID_", str(wire))
            self.assertNotIn("Amber Finch", str(wire))
            self.assertNotIn("What bird", str(wire))
            self.assertNotIn(wire["rows"][0]["id"], str(safe))
            dest = root / "owner-output"
            publish(dest, wire, safe)
            self.assertEqual(stat.S_IMODE(dest.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((dest / WIRE).stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((dest / RECEIPT).stat().st_mode), 0o600)
            self.assertEqual(digest(dest / WIRE), safe["capsule_sha256"])
            with self.assertRaises(FileExistsError):
                publish(dest, wire, safe)
            (root / FIXTURE).write_bytes((root / FIXTURE).read_bytes() + b" ")
            with self.assertRaisesRegex(IntegrityError, "pinned input hash mismatch"):
                load_archive(root, sources, policy, keyed)

    def test_expected_exclusions_stop_before_issuance(self):
        for fake, failure in ((ReencodedPrefix(), "continuation_prefix_drift"),
                              (InvalidTargetOffsets(), "continuation_boundary_invalid")):
            wire, safe = self.run_build(tokenizer=fake)
            self.assertIsNone(wire)
            self.assertEqual(safe["status"], "source-stop")
            self.assertIsNone(safe["capsule_sha256"])
            self.assertEqual(safe["counts_by_band_and_reason"]["2k-4k"][failure], 2)
        changed = deepcopy(self.rows)
        for row in changed[:2]:
            for single in row["annotations"]["short_answers"][:3]:
                single["start_token"].append(3)
                single["end_token"].append(4)
                single["text"].append("was")
        wire, safe = self.run_build(rows=changed)
        self.assertIsNone(wire)
        self.assertEqual(safe["counts_by_band_and_reason"]["2k-4k"]["single_contiguous_agreement_missing"], 2)
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "stopped"
            publish(dest, wire, safe)
            self.assertEqual([p.name for p in dest.iterdir()], [RECEIPT])

    def test_fail_closed_source_and_edit_drift(self):
        with self.assertRaisesRegex(IntegrityError, "missing"):
            self.run_build(rows=self.rows[:-1])
        with self.assertRaisesRegex(IntegrityError, "repeated"):
            self.run_build(rows=self.rows + self.rows[:1])
        changed = deepcopy(self.rows)
        changed[0]["question"]["text"] += " Wrong"
        with self.assertRaisesRegex(IntegrityError, "identity binding"):
            self.run_build(rows=changed)
        row = deepcopy(self.archive[0])
        row["views"]["removed"][-1] = ord("A")
        meta = {k: v for k, v in row.items() if k != "views"}
        with self.assertRaisesRegex(IntegrityError, "view hash"):
            authenticate_row(meta, row, keyed)
        row["views_sha256"]["removed"] = keyed(row["views"]["removed"])
        with self.assertRaisesRegex(IntegrityError, "edit replay"):
            authenticate_row(meta, row, keyed)


if __name__ == "__main__":
    unittest.main()
