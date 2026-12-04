"""Invert the pinned official Natural Questions training Parquet schema, source-only."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
import re

import run_source_census as census
import source_components as graph


STUDY = "kam-nq-official-hf-default-train-metadata-v2"
PREFIX_PLAN = (6, 12, 24)
REVISION = "e8103d566bef4154c2c12b17c6095ec5275840cc"
AUTHORITY_SHA256 = "e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739"
BUILDER_SHA256 = "cbc82dfc900370d6675c08c762f18d6b89a4c51347f444e60d729b92f840a2b0"
TRAIN_FIELD_ORDER = ("id", "document", "question", "long_answer_candidates", "annotations")
COORD = frozenset(("start_token", "end_token", "start_byte", "end_byte"))
DOCUMENT_FIELDS = frozenset(("title", "url", "html", "tokens"))
TOKEN_FIELDS = frozenset(("token", "is_html", "start_byte", "end_byte"))
ANNOTATION_FIELDS = frozenset(("id", "long_answer", "short_answers", "yes_no_answer"))
CLASSES = {-1: "NONE", 0: "NO", 1: "YES"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_registry(authority):
    require(authority["study"] == STUDY and authority["repository"] == "google-research-datasets/natural_questions"
            and authority["revision"] == REVISION and authority["canonical_configuration"] == "default"
            and authority["container"] == "parquet" and authority["split"] == "train"
            and authority["official_train_rows"] == 307373 and authority["predecessor_builder_sha256"] == BUILDER_SHA256
            and authority["upstream_license"] == ["cc-by-sa-3.0"] and authority["prefix_plan"] == list(PREFIX_PLAN),
            "official converted training authority differs")
    files = authority["files"]
    require(type(files) is list and len(files) == 287 and [item["number"] for item in files] == list(range(287)),
            "the immutable train registry is incomplete or unordered")
    for file in files:
        require(set(file) == {"number", "path", "sha256", "bytes", "git_blob"} and type(file["number"]) is int
                and file["path"] == f"default/train-{file['number']:05d}-of-00287.parquet"
                and type(file["bytes"]) is int and file["bytes"] > 0
                and graph.DIGEST.fullmatch(file["sha256"]) and re.fullmatch(r"[a-f0-9]{40}", file["git_blob"]),
                "official registry contains an invalid or non-train member")
    require(len({file["sha256"] for file in files}) == len(files) and sum(item["bytes"] for item in files) == 55505138617,
            "official train metadata count or LFS pins differ")
    domain = authority["rank_domain"]
    require(domain == "kam:nq:publisher-train:fresh-source:v1:shard:", "the registered shard ordering domain differs")
    chosen = sorted(files, key=lambda item: sha256((domain + Path(item["path"]).name).encode("ascii")).hexdigest())[:PREFIX_PLAN[-1]]
    require([item["path"] for item in chosen] == authority["ranked_first_twenty_four"], "the train-only alternate prefix differs")
    require(authority["prefix_compressed_bytes"] == [sum(row["bytes"] for row in chosen[:index]) for index in PREFIX_PLAN]
            == [1143087311, 2336308009, 4672587793], "expanded prefix byte totals differ from the preregistered authority")
    registered = tuple((Path(item["path"]).name, item["bytes"], item["sha256"]) for item in chosen)
    members = {Path(item["path"]).name: item for item in chosen}
    return registered, members


def load_registry(path):
    authority = census.decode_json(census.pinned_bytes(path, AUTHORITY_SHA256))
    return validate_registry(authority)


def exact_record(value, fields, context):
    require(type(value) is dict and set(value) == set(fields), f"converted {context} fields differ from the fixed schema")
    return value


def nested_sequence(value, fields, context):
    """Support Arrow list<struct> and the datasets Sequence struct-of-lists encoding."""
    if type(value) is list:
        return [exact_record(item, fields, context) for item in value]
    exact_record(value, fields, context)
    require(all(type(values) is list for values in value.values())
            and len({len(values) for values in value.values()}) == 1, f"converted {context} columns have unequal extents")
    ordered = sorted(fields)
    return [dict(zip(ordered, row, strict=True)) for row in zip(*(value[name] for name in ordered), strict=True)]


def converted_id(value, context):
    require(type(value) is str and graph.ID_PATTERN.fullmatch(value), f"converted {context} ID is not publisher decimal")
    return int(value)


def span(value, fields):
    row = exact_record(value, fields, "annotation span")
    require(all(type(row[key]) is int for key in COORD), "converted annotation span coordinates are not exact integers")
    return {key: row[key] for key in COORD}


def restore_example(value):
    """Recover parser-compatible fields without reslicing or normalizing raw HTML/URL."""
    exact_record(value, TRAIN_FIELD_ORDER, "top-level example")
    source_id = converted_id(value["id"], "example")
    document = exact_record(value["document"], DOCUMENT_FIELDS, "document")
    question = exact_record(value["question"], ("text", "tokens"), "question")
    require(all(type(document[name]) is str for name in ("title", "url", "html")) and type(question["text"]) is str
            and type(question["tokens"]) is list and all(type(word) is str for word in question["tokens"]),
            "converted document or question types differ")
    tokens = []
    for word in nested_sequence(document["tokens"], TOKEN_FIELDS, "document token"):
        require(type(word["token"]) is str and type(word["is_html"]) is bool
                and all(type(word[key]) is int for key in ("start_byte", "end_byte")), "converted original token types differ")
        tokens.append({"token": word["token"], "html_token": word["is_html"], "start_byte": word["start_byte"], "end_byte": word["end_byte"]})
    candidates = []
    for choice in nested_sequence(value["long_answer_candidates"], COORD | {"top_level"}, "long candidates"):
        require(type(choice["top_level"]) is bool, "converted top-level candidate flag differs")
        candidates.append({**span(choice, COORD | {"top_level"}), "top_level": choice["top_level"]})
    annotations = []
    for entry in nested_sequence(value["annotations"], ANNOTATION_FIELDS, "annotation"):
        id_ = converted_id(entry["id"], "annotation")
        answer, class_id = entry["long_answer"], entry["yes_no_answer"]
        long_answer = span(answer, COORD | {"candidate_index"})
        require(type(answer["candidate_index"]) is int and type(class_id) is int and class_id in CLASSES,
                "converted candidate index or original three-valued flag differs")
        short_answers = []
        for short_answer in nested_sequence(entry["short_answers"], COORD | {"text"}, "short answer"):
            require(type(short_answer["text"]) is str, "converted convenience answer text type differs")
            # Do not promote the converter's cleaned string to source authority.
            short_answers.append(span(short_answer, COORD | {"text"}))
        annotations.append({"annotation_id": id_, "long_answer": {**long_answer, "candidate_index": answer["candidate_index"]},
                            "short_answers": short_answers, "yes_no_answer": CLASSES[class_id]})
    return {"example_id": source_id, "document_title": document["title"], "document_url": document["url"],
            "document_html": document["html"], "document_tokens": tokens, "question_text": question["text"],
            "question_tokens": question["tokens"], "long_answer_candidates": candidates, "annotations": annotations}


@dataclass(frozen=True)
class ParquetTrainShard:
    name: str
    source: object
    initial: tuple

    def rows(self):
        import pyarrow.parquet as pq

        require(census.snapshot(self.source) == self.initial, "verified converted shard changed before source pass")
        self.source.seek(0)
        parquet = pq.ParquetFile(self.source)
        require(len(parquet.schema_arrow.names) == len(TRAIN_FIELD_ORDER)
                and set(parquet.schema_arrow.names) == set(TRAIN_FIELD_ORDER)
                and parquet.metadata.num_rows > 0, "converted train shard schema or row count differs")
        count = 0
        for chunk in parquet.iter_batches(batch_size=16, columns=list(TRAIN_FIELD_ORDER), use_threads=False):
            for row in chunk.to_pylist():
                count += 1
                yield count, restore_example(row)
        require(count == parquet.metadata.num_rows and census.snapshot(self.source) == self.initial,
                "converted train shard lost authenticated metadata or rows")


def open_train_shard(stack, directory, name, metadata):
    require(name == Path(metadata["path"]).name and re.fullmatch(r"train-\d{5}-of-00287\.parquet", name),
            "converted fallback only admits a registered training basename")
    source = stack.enter_context(census.ordinary_file(directory / name))
    before = census.snapshot(source)
    require(before[2] == metadata["bytes"] and file_digest(source, "sha256").hexdigest() == metadata["sha256"]
            and census.snapshot(source) == before, "converted member does not match its pinned compressed SHA-256 and size")
    return ParquetTrainShard(name, source, before)



def run_registered_prefixes(shard_factory, maximum, known, renderer, registered):
    """Evaluate the prospectively frozen 6/12/24 ladder exactly once per prefix."""
    require(maximum in PREFIX_PLAN and len(registered) == PREFIX_PLAN[-1], "invalid converted training prefix ladder")
    opened, rows, first_pass, receipts = [], [], {}, []
    cached = {}
    for prefix in PREFIX_PLAN:
        if prefix > maximum:
            break
        for name, _, _ in registered[len(opened):prefix]:
            shard = shard_factory(name)
            opened.append(shard)
            audit = Counter()
            for ordinal, raw in shard.rows():
                row, counts = census.project(name, ordinal, raw)
                rows.append(row)
                audit.update(counts)
                audit["rows_first_pass"] += 1
            require(audit["rows_first_pass"] > 0, "a registered converted training shard is empty")
            first_pass[name] = dict(audit)
        decision, ranked, cached = census.assess_prefix(opened, rows, first_pass, known, renderer, cached)
        receipts.append({"prefix": prefix, "shards": [shard.name for shard in opened], **decision})
        if decision["provisional_gate_passed"]:
            return receipts, ranked, cached
    return receipts, None, cached


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--authority", type=Path, required=True)
    cli.add_argument("--acquire-prefix", type=int, choices=PREFIX_PLAN)
    args = cli.parse_args()
    order, members = load_registry(args.authority)
    if args.acquire_prefix is not None:
        for name, size, digest in order[:args.acquire_prefix]:
            print(f"{name}\t{size}\t{digest}\t{members[name]['path']}")
    else:
        print(census.json_bytes({"repository_revision": REVISION, "prefix_plan": PREFIX_PLAN,
            "ranked_train": order, "prefix_bytes": [sum(row[1] for row in order[:n]) for n in PREFIX_PLAN]}).decode(), end="")


if __name__ == "__main__":
    main()
