"""Invented Parquet schema inversion with actual UTF-8 and source parser checks."""

from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from fixture_train_annotation import invented
import nq_parquet_source as source
from train_annotation import qualify_annotation


def columnar(records, enabled):
    if not enabled:
        return records
    return {key: [row[key] for row in records] for key in records[0]}


def emulate_builder(raw, columns):
    annotations = []
    for row in raw["annotations"]:
        short = [{**short, "text": "Convenience text is not an authority"} for short in row["short_answers"]]
        annotations.append({"id": str(row["annotation_id"]), "long_answer": row["long_answer"],
                            "short_answers": columnar(short, columns), "yes_no_answer": -1})
    tokens = [{"token": t["token"], "is_html": t["html_token"], "start_byte": t["start_byte"], "end_byte": t["end_byte"]}
              for t in raw["document_tokens"]]
    return {"id": str(raw["example_id"]), "document": {"title": raw["document_title"], "url": raw["document_url"],
                "html": raw["document_html"], "tokens": columnar(tokens, columns)},
            "question": {"text": raw["question_text"], "tokens": raw["question_tokens"]},
            "long_answer_candidates": columnar(raw["long_answer_candidates"], columns),
            "annotations": columnar(annotations, columns)}


def rejects(action, message):
    try:
        action()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("invalid converted fixture was accepted")


def run_test(root):
    raw = invented()
    raw["example_id"] = -9_888_777_666_555_444_333
    raw["annotations"][0]["annotation_id"] = 10_555_444_333_222_111_000
    assert len(raw["document_html"].encode("utf-8")) > len(raw["document_html"])
    expected = qualify_annotation(raw)
    for columnar_lists in (False, True):
        transformed = emulate_builder(raw, columnar_lists)
        restored = source.restore_example(transformed)
        assert restored == raw and qualify_annotation(restored) == expected
        original_bytes = restored["document_html"].encode("utf-8")
        assert original_bytes == raw["document_html"].encode("utf-8")
        where = expected.short_answer
        assert original_bytes[where.first_byte:where.stop_byte].decode() == expected.raw_answer
        name = f"train-{'00001' if columnar_lists else '00000'}-of-00287.parquet"
        path = root / name
        pq.write_table(pa.Table.from_pylist([transformed]), path)
        data = path.read_bytes()
        meta = {"path": f"default/{name}", "bytes": len(data), "sha256": sha256(data).hexdigest()}
        with ExitStack() as stack:
            shard = source.open_train_shard(stack, root, name, meta)
            assert list(shard.rows()) == list(shard.rows()) == [(1, raw)]
        with ExitStack() as stack:
            rejects(lambda: source.open_train_shard(stack, root, name, {**meta, "sha256": "a" * 64}), "compressed SHA")
        bad = deepcopy(transformed)
        bad["id"] = "001"
        rejects(lambda: source.restore_example(bad), "publisher decimal")
    raw_layout = emulate_builder(raw, True)
    raw_layout["document"]["tokens"]["end_byte"].pop()
    rejects(lambda: source.restore_example(raw_layout), "unequal extents")



def fixture_prefix_ladder(first_population, max_prefix, expected_prefixes, pass_expected):
    opened = []
    registered = [(f"train-{index:05d}-of-00287.parquet", 42, "a" * 64) for index in range(24)]

    class Invented:
        def __init__(self, name, ordinal):
            self.name = name
            self.ordinal = ordinal

        def rows(self):
            for within in range(first_population * 2):
                identity = self.ordinal * 100 + within
                yield within + 1, {"example_id": identity, "document_title": f"Invented full title {identity}",
                    "document_url": f"https://en.wikipedia.org/wiki/Invented_full_title_{identity}",
                    "question_text": f"Invented qualifying query {identity}", "fixture_band": "2k-4k" if within % 2 else "4k-8k"}

    def open_fixture(name):
        loaded = Invented(name, len(opened))
        opened.append(name)
        return loaded

    def render(row):
        return "eligible", {"example_id": str(row["example_id"]), "band": row["fixture_band"], "prompt_width": 4020,
            "receiver": 3020, "views_sha256": {"intact": "a" * 64}, "target_sha256": "b" * 64, "geometry": {}}

    receipts, candidates, _ = source.run_registered_prefixes(open_fixture, max_prefix, (), render, registered)
    assert [row["prefix"] for row in receipts] == expected_prefixes
    assert len(opened) == expected_prefixes[-1] and (candidates is not None) == pass_expected
    assert receipts[-1]["known_scope_independent_candidates_by_width"] == {
        "2k-4k": len(opened) * first_population, "4k-8k": len(opened) * first_population}

def main():
    with TemporaryDirectory() as folder:
        run_test(Path(folder))
    reg, _ = source.load_registry(Path(__file__).with_name("hf-default-train.authority.v2.json"))
    assert len(reg) == 24 and reg[0][0] == "train-00256-of-00287.parquet"
    fixture_prefix_ladder(10, 24, [6], True)
    fixture_prefix_ladder(5, 24, [6, 12], True)
    fixture_prefix_ladder(1, 24, [6, 12, 24], False)
    fixture_prefix_ladder(1, 6, [6], False)
    print("invented true Parquet reads, original UTF-8 inversion, larger IDs, exact authority and 6/12/24 stopping passed")


if __name__ == "__main__":
    main()
