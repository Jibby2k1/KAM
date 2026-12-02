"""Adversarial source-boundary tests; creates sample rows and archives in memory only."""
from io import BytesIO
import json
from stat import S_IFLNK
from unittest import TestCase, main
from unittest.mock import patch
from warnings import catch_warnings, simplefilter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import source_boundary as source

MARKER = "synthetic-closed-content-f6ca"
T1 = {"context": "  Generated Room", "question": "What happened?",
      "answerA": "A test outcome", "answerB": "A second test", "answerC": "A third test"}
T2 = {**T1, "context": "Ｇenerated  ROOM", "answerA": T1["answerB"], "answerB": T1["answerA"]}
T3 = {**T1, "context": "Another generated room"}
KEYS = b"\xff not a label file: " + MARKER.encode()
TRAIN = source.ROOT + "/train.jsonl"
TRAIN_KEY = source.ROOT + "/train-labels.lst"


def lines(*rows):
    return b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in rows)


def bundle(prompt_data=None, *, key=KEYS, extras=(), repeat_prompt=False):
    if prompt_data is None:
        prompt_data = lines(T1, T2, T3)
    stream = BytesIO()
    with catch_warnings():
        simplefilter("ignore", UserWarning)
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as f:
            f.writestr(source.PROMPTS, prompt_data)
            if key is not None:
                f.writestr(source.KEY, key)
            f.writestr(TRAIN, KEYS)
            f.writestr(TRAIN_KEY, KEYS)
            if repeat_prompt:
                f.writestr(source.PROMPTS, b"malformed redundant member")
            for name, data in extras:
                f.writestr(name, data)
    return stream.getvalue()


def release(raw, n=3):
    return source.Release(len(raw), source.digest(raw), n)


class Verification(TestCase):
    def guarded_bundle(self, raw, pin=None):
        if pin is None:
            pin = release(raw)
        original_open = ZipFile.open
        opened = []

        def watch(obj, name, *args, **kwargs):
            opened.append(name.filename)
            if name.filename != source.PROMPTS:
                raise AssertionError("attempted non-prompt member access")
            return original_open(obj, name, *args, **kwargs)

        with patch.object(ZipFile, "open", watch):
            output = source.sealed_reader_bundle(raw, pin)
        self.assertEqual(opened, [source.PROMPTS])
        return output

    def test_byte_auth_then_only_prompt_member_and_order(self):
        raw = bundle()
        rows, groups, summary = self.guarded_bundle(raw)
        self.assertEqual(groups, (1, 1, 0))
        self.assertEqual([r.ordinal for r in rows], [0, 1, 2])
        self.assertEqual([r.context for r in rows], [T1["context"], T2["context"], T3["context"]])
        self.assertEqual(rows[1].options, (T2["answerA"], T2["answerB"], T2["answerC"]))
        self.assertEqual(summary["validation_rows"], 3)
        self.assertEqual(summary["context_groups"], 2)
        self.assertEqual(summary["largest_context_group"], 2)
        self.assertEqual(summary["exact_prompt_and_option_multiset_groups"], 2)
        self.assertEqual(summary["members_decompressed"], 1)
        self.assertEqual(summary["validation_key_members_decompressed"], 0)
        self.assertEqual(summary["training_members_decompressed"], 0)
        public = json.dumps(summary)
        for sensitive in (MARKER, T1["context"], T1["question"], T1["answerA"], source.KEY):
            self.assertNotIn(sensitive, public)

    def test_key_commitment_changes_but_reader_replay_identical(self):
        before = self.guarded_bundle(bundle())
        after = self.guarded_bundle(bundle(key=b"changed " + KEYS))
        self.assertEqual(before[:2], after[:2])
        self.assertEqual(before[2]["private_native_order_reader_sha256"], after[2]["private_native_order_reader_sha256"])
        self.assertNotEqual(before[2]["scorer_key_catalog_commitment_sha256"], after[2]["scorer_key_catalog_commitment_sha256"])

    def test_digest_and_length_fail_before_open(self):
        raw = bundle()
        pin = release(raw)
        different = raw[:-1] + bytes([raw[-1] ^ 1])
        with patch.object(source, "ZipFile", side_effect=AssertionError("opened archive before pin")):
            for bad in (different, raw[:-1], raw + b"X"):
                with self.assertRaisesRegex(source.SourceStop, "original_bundle_length_or_digest_changed"):
                    source.sealed_reader_bundle(bad, pin)

    def test_bad_prompt_member_crc_fails_even_with_fixture_bundle_pin(self):
        raw = BytesIO()
        native = lines(T1, T2, T3)
        with ZipFile(raw, mode="w") as z:
            z.writestr(source.PROMPTS, native)
            z.writestr(source.KEY, KEYS)
        changed = raw.getvalue().replace(native, b"X" + native[1:], 1)
        self.assertNotEqual(changed, raw.getvalue())
        with self.assertRaisesRegex(source.SourceStop, "invalid_bounded_prompt_archive"):
            source.sealed_reader_bundle(changed, release(changed))

    def test_duplicate_alias_symlink_missing_or_excessive_key_stops(self):
        symlink = ZipInfo("socialiqa-train-dev/link")
        symlink.create_system = 3
        symlink.external_attr = (S_IFLNK | 0o777) << 16
        attempts = (
            (bundle(repeat_prompt=True), "member_name_type_or_duplicate"),
            (bundle(extras=(("socialiqa-train-dev/../dev.jsonl", KEYS),)), "member_name_type_or_duplicate"),
            (bundle(extras=((symlink, KEYS),)), "member_name_type_or_duplicate"),
            (bundle(key=None), "registered_validation_members_missing"),
            (bundle(key=b"z" * (source.KEY_SIZE_DECLARATION_CAP + 1)), "member_metadata"),
            (bundle(extras=tuple((f"unopened-{i}", KEYS) for i in range(30))), "ZIP_directory_size"),
        )
        for blob, reason in attempts:
            with patch.object(ZipFile, "open", side_effect=AssertionError("bad catalog opened member")):
                with self.assertRaisesRegex(source.SourceStop, reason):
                    source.sealed_reader_bundle(blob, release(blob))

    def test_label_field_unknown_schema_duplicate_key_and_invalid_text_stops(self):
        scenarios = (
            (lines({**T1, "label": MARKER}), "unregistered_prompt_JSON_schema"),
            (lines({**T1, "answerA": " "}), "invalid_prompt_string"),
            (lines({**T1, "answerA": [MARKER]}), "invalid_prompt_string"),
            (b'{"question":"x","questi\\u006fn":"y"}\n', "duplicate_prompt_JSON_field"),
            (b'{"answerA":NaN}\n', "nonstandard_prompt_JSON_value"),
            (b"\xff\n", "invalid_prompt_UTF8_JSON"),
            (json.dumps({**T1, "answerA": chr(0xDEAD)}).encode(), "prompt_not_UTF8_roundtrippable"),
        )
        for data, code in scenarios:
            with self.subTest(code=code):
                raw = bundle(data)
                with self.assertRaisesRegex(source.SourceStop, code) as err:
                    source.sealed_reader_bundle(raw, release(raw, 1))
                self.assertNotIn(MARKER, str(err.exception))

    def test_no_silent_missing_duplicate_or_overlong_row_removal(self):
        repeated = self.guarded_bundle(bundle(lines(T1,T1,T1)))
        self.assertEqual((len(repeated[0]), repeated[2]["exact_prompt_and_option_multiset_groups"]), (3, 1))
        tests = (
            (bundle(lines(T1, T2)), "incomplete_development_prompt_roster"),
            (bundle(lines(T1, T2, T3, T1)), "too_many_publisher_rows"),
            (bundle(lines({**T1, "context": "a" * source.LINE_BYTE_CAP})), "prompt_body_or_row_over_cap"),
            (bundle(lines(T1, T2)+b"\n"), "invalid_prompt_UTF8_JSON"),
        )
        for raw, code in tests:
            with self.assertRaisesRegex(source.SourceStop, code):
                source.sealed_reader_bundle(raw, release(raw))


if __name__ == "__main__":
    main(verbosity=2)
