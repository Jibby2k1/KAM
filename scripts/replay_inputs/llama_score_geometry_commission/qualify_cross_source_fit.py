"""Freeze the alternate-source 2WikiMultiHopQA training role for the score-geometry trial."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from qualify_cached_musique import LEGACY_PINS, PIN, QID, nested_records, old_words, paragraph_keys
from qualify_musique import content_id, pin

TRAIN_PIN = "a0f464f1604edf40ad990b605c61c03d56911c106d09ad32becf6afcf3201d52"
DEV_PIN = "408e2dbb28edc6c8b9ca3ba0c94d4fc7bf17ffb923766593a3a7f546ab4cba59"
REVISION = "6ef4eb1bc94ca4a768bb86809fafe777ad795995"
PRIOR_IDS_PIN = "76ddcb8ef585bc45ddb489265575211e21f8c608f6b52a4d5b3b71710ab49d0e"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
SALT = "kam-rare-attention-v1-cross-source-2wiki-fit"
TWOWIKI_ID = re.compile(r"(?<![a-f0-9])[a-f0-9]{32}(?![a-f0-9])")
DOCUMENT_PINS = LEGACY_PINS | {"title_sha256", "body_sha256", "paragraph_sha256",
                               "support_body_sha256", "document_sha256", "hotpot_title_hashes", "title_hashes"}
QUESTION_PINS = {"question_sha256", "question_fingerprint", "question_digest"}


def checked(path, expected):
    actual = pin(path)
    if actual != expected:
        raise ValueError(f"Source commitment mismatch for {path.name}")
    return actual


def normalized_documents(paragraph):
    return set(paragraph_keys(paragraph)) | {content_id(paragraph["paragraph_text"]), content_id(paragraph["title"])}


@dataclass
class Exposure:
    ids: set = field(default_factory=set)
    questions: set = field(default_factory=set)
    any_documents: set = field(default_factory=set)
    support_documents: set = field(default_factory=set)

    def register(self, row):
        self.ids.add(row["id"])
        self.questions.add(content_id(row["question"]))
        for paragraph in row["paragraphs"]:
            keys = normalized_documents(paragraph)
            self.any_documents.update(keys)
            if paragraph["is_supporting"]:
                self.support_documents.update(keys)

    def rejection(self, row):
        if row["id"] in self.ids:
            return "reserved_id"
        if content_id(row["question"]) in self.questions:
            return "reserved_question"
        for paragraph in row["paragraphs"]:
            keys = normalized_documents(paragraph)
            if paragraph["is_supporting"] and keys & self.any_documents:
                return "reserved_support_document"
            if keys & self.support_documents:
                return "contains_prior_role_support"
        return None


def receipt(path, exposure):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        text = handle.read()
    exposure.ids.update(TWOWIKI_ID.findall(text))
    exposure.ids.update(QID.findall(text))
    if path.suffix == ".txt":
        return
    for key, value in nested_records(json.loads(text)):
        values = value if isinstance(value, list) else [value]
        if key in DOCUMENT_PINS:
            # Historic compact manifests do not uniformly identify target versus foil hashes.
            keys = {item for item in values if isinstance(item, str) and PIN.fullmatch(item)}
            exposure.any_documents.update(keys)
            exposure.support_documents.update(keys)
        elif key in QUESTION_PINS:
            exposure.questions.update(item for item in values if isinstance(item, str) and PIN.fullmatch(item))
        elif key == "question" and isinstance(value, str):
            exposure.questions.add(content_id(value))
        elif key in {"title", "titles", "supporting_titles", "context_titles"} or key.endswith("_title"):
            keys = set().union(*(normalized_documents({"title": item, "paragraph_text": item})
                                 for item in values if isinstance(item, str) and item.strip()))
            exposure.any_documents.update(keys)
            exposure.support_documents.update(keys)
        elif key in {"paragraph_text", "passage_text", "document_text"} and isinstance(value, str) and value.strip():
            keys = {content_id(value), sha256(old_words(value).encode()).hexdigest()}
            exposure.any_documents.update(keys)
            exposure.support_documents.update(keys)


def paired_field(value, keys):
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict):
        return list(zip(*(value[key] for key in keys), strict=True))
    return value


def publisher_rows(path):
    import pyarrow.parquet as pq

    table = pq.ParquetFile(path)
    identifier = "_id" if "_id" in table.schema_arrow.names else "id"
    columns = [identifier, "type", "question", "context", "supporting_facts", "answer"]
    for batch in table.iter_batches(batch_size=1024, columns=columns):
        for row in batch.to_pylist():
            row["id"] = row.pop(identifier)
            yield row


def whole_row(row, validate=False):
    context = paired_field(row["context"], ("title", "sentences"))
    facts = paired_field(row["supporting_facts"], ("title", "sent_id"))
    supporting = defaultdict(set)
    for title, index in facts:
        supporting[title].add(index)
    if validate:
        if row["type"] != "compositional" or not row["answer"].strip() or len(supporting) != 2:
            return None
        by_title = dict(context)
        if len(by_title) != len(context) or any(
            title not in by_title or not all(0 <= index < len(by_title[title]) and by_title[title][index].strip()
                                            for index in indices)
            for title, indices in supporting.items()
        ):
            return None
    paragraphs = [{"idx": i, "title": title, "paragraph_text": " ".join(sentences),
                   "is_supporting": title in supporting}
                  for i, (title, sentences) in enumerate(context)]
    if validate:
        question = set(old_words(row["question"]).split())
        foils = [para for para in paragraphs if not para["is_supporting"]]
        if (len(foils) < 4 or len({content_id(para["title"]) for para in paragraphs}) != len(paragraphs)
                or len({content_id(para["paragraph_text"]) for para in paragraphs}) != len(paragraphs)
                or any(not para["title"].strip() or not para["paragraph_text"].strip() for para in paragraphs)
                or not any(len(question & set(old_words(para["paragraph_text"]).split())) >= 2 for para in foils)):
            return None
    return {"id": row["id"], "question": row["question"], "paragraphs": paragraphs,
            "answer": row["answer"], "answer_aliases": [], "answerable": True}


def qualify(train, exposure, fit_count, accept_prompt):
    tallies = Counter()
    train_exposed = []
    # Rank eligible candidate metadata before selecting. Store only the initial disjoint inventory's top slice
    # per pass so raw publisher context does not have to stay resident across the whole archive.
    candidates = []
    traversal = set()
    for raw in publisher_rows(train):
        identifier = raw["id"]
        if identifier in traversal:
            raise ValueError("2Wiki publisher train has duplicate identifiers")
        traversal.add(identifier)
        if identifier in exposure.ids or content_id(raw["question"]) in exposure.questions:
            train_exposed.append(whole_row(raw))
        elif raw["type"] == "compositional":
            candidates.append((sha256(f"{SALT}:{identifier}".encode()).digest(), identifier))
    for row in train_exposed:
        exposure.register(row)
    tallies["previous_exposed_train_rows"] = len(train_exposed)
    tallies["unexposed_compositional_train_rows"] = len(candidates)
    identifiers = [identifier for _, identifier in sorted(candidates)]
    accepted = []
    for start in range(0, len(identifiers), 4096):
        cohort = identifiers[start:start + 4096]
        lookup = set(cohort)
        available = {r["id"]: r for r in publisher_rows(train) if r["id"] in lookup}
        for identifier in cohort:
            row = whole_row(available[identifier], validate=True)
            if row is None:
                tallies["outside_natural_two_gold_with_lexical_foil"] += 1
                continue
            rejection = exposure.rejection(row)
            if rejection:
                tallies[rejection] += 1
                continue
            if not accept_prompt(row):
                tallies["outside_native_prompt_fence"] += 1
                continue
            exposure.register(row)
            accepted.append(row)
            if len(accepted) == fit_count:
                return accepted, tallies
    return accepted, tallies


def prior_publisher_dev(path, exposure):
    exposed = [whole_row(row) for row in publisher_rows(path)
               if row["id"] in exposure.ids or content_id(row["question"]) in exposure.questions]
    for row in exposed:
        exposure.register(row)
    return len(exposed)


def locked_rows(path, expected_pin, size, exposure):
    checked(path, expected_pin)
    rows = json.loads(path.read_bytes())["rows"]
    if (len(rows) != size or len({row["id"] for row in rows}) != size or
            any(not row["answerable"] or not row["answer"] or
                sum(para["is_supporting"] for para in row["paragraphs"]) != 2 for row in rows)):
        raise ValueError("Retained role differs from its registered two-gold group inventory")
    for row in rows:
        exposure.register(row)


def prompt_check(path):
    from natural_trial import prompt
    from tokenizers import Tokenizer

    class Codec:
        def __init__(self):
            self.tokenizer = Tokenizer.from_file(str(path))
            self.bos_token_id = self.tokenizer.token_to_id("<|begin_of_text|>")
            if self.bos_token_id != 128000:
                raise ValueError("Unexpected Llama prompt BOS")

        def encode(self, text, add_special_tokens):
            return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    codec = Codec()

    def accept(row):
        answer = codec.encode(" " + row["answer"], add_special_tokens=False)
        labels = [codec.encode(str(i), add_special_tokens=False)
                  for i in range(1, len(row["paragraphs"]) + 1)]
        if not 0 < len(answer) <= 32 or any(len(label) != 1 for label in labels):
            return False
        if len({label[0] for label in labels}) != len(labels):
            return False
        try:
            for mirrored in (False, True):
                for mode in ("answer", "support"):
                    prompt(codec, row, mirrored, mode)
        except ValueError:
            return False
        return True

    return accept


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("train", "dev", "tokenizer", "prior-ids", "held", "development", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    for name in ("held", "development"):
        cli.add_argument("--" + name + "-pin", required=True)
    cli.add_argument("--reserve", action="append", required=True, type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    if args.out.stat().st_mode & 0o077:
        raise ValueError("Private output directory required")
    for path, digest in ((args.train, TRAIN_PIN), (args.dev, DEV_PIN), (args.tokenizer, TOKENIZER_PIN),
                         (args.prior_ids, PRIOR_IDS_PIN)):
        checked(path, digest)
    exposure = Exposure()
    receipt(args.prior_ids, exposure)
    if len(exposure.ids) < 10000:
        raise ValueError("Earlier exposure roster is incomplete")
    reserve_pins = {pin(path): path for path in args.reserve}
    for path in reserve_pins.values():
        receipt(path, exposure)
    prior_dev_count = prior_publisher_dev(args.dev, exposure)
    if not prior_dev_count:
        raise ValueError("No earlier exposure resolved to the pinned 2Wiki publisher dev")
    locked_rows(args.held, args.held_pin, 96, exposure)
    locked_rows(args.development, args.development_pin, 8, exposure)
    rows, tallies = qualify(args.train, exposure, 64, prompt_check(args.tokenizer))
    ready = len(rows) == 64
    safe = {"qualified": ready, "fit_requested": 64, "fit_qualified": len(rows),
            "counts": {"fit": {**tallies, "qualified": len(rows)}},
            "prior_exposed_dev_rows": prior_dev_count,
            "publisher": "xanhho/2WikiMultihopQA", "publisher_revision": REVISION,
            "fit_publisher_split": "train", "question_type": "compositional",
            "train_sha256": TRAIN_PIN, "dev_sha256": DEV_PIN, "tokenizer_sha256": TOKENIZER_PIN,
            "prior_id_roster_sha256": PRIOR_IDS_PIN, "reserve_manifest_sha256": sorted(reserve_pins),
            "retained_roles": {"held": {"n": 96, "private_sha256": args.held_pin},
                               "development": {"n": 8, "private_sha256": args.development_pin}},
            "cross_role_support_vs_any": True, "minimum_foils": 4,
            "fit_gold_passages": 2, "minimum_lexical_question_foil_word_overlap": 2}
    if ready:
        with (args.out / "fit.private.json").open("x") as handle:
            json.dump({"rows": rows}, handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
        safe["fit_private_sha256"] = pin(args.out / "fit.private.json")
    with (args.out / "qualification.safe.json").open("x") as handle:
        json.dump(safe, handle, sort_keys=True)
        handle.write("\n")
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
