"""Qualify a same-article null without changing any archived gold or foil token."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from statistics import fmean, quantiles
from tempfile import TemporaryDirectory

import development_spans as source
import qualify_evidence_token_masks as custody
import render_null as exact_null
import tag_hotpot_evidence as provenance


STUDY = "kam-hotpot-forward-development-same-article-null-v1"
BUNDLE, SAFE, PRIVATE = "development-null", "development-null.safe.json", "development-null.private.json"
ORIGINAL_SAFE_SHA256 = "2f563f6c34d0495e6d257c031623a6d16693fba2f8e2d97b8e0eb8c8ebf1dfb0"
ORIGINAL_MASK_SHA256 = "44c4eab4833256ffc2bbb7ca54983e229cc9a24a80a40bad37c8376819ed04bd"
SOURCE_CODE_SHA256 = "65a58138dba5b9066813350de18449f683ec7e2468c5a4391e35e647f97568e2"
NULL_CODE_SHA256 = "7cbd95a053605e92dcf78433b67923538730f9bb7618985d51aeceeb26ad5fd3"
PROTOCOL_SHA256 = "6efd50094ebd9c75ecd7c320f5c388aae6e7d436974a1189e5c9b97957f1b00d"
GAP_FIELDS = ("null_tokens", "null_token_count_gap", "null_question_overlap_gap", "null_source_index_gap",
              "null_rendered_token_gap", "eligible_null_candidates")


class QualificationError(ValueError):
    """Static failed-check diagnostics without source text."""


def require(condition, message):
    if not condition:
        raise QualificationError(message)


def read_owned(path, commitment):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                "the original mask authority has to stay in owner custody")
        payload = handle.read()
    require(sha256(payload).hexdigest() == commitment, "an original span receipt or mask changed bytes")
    return payload


def read_original(bundles):
    first, second = bundles
    for bundle in bundles:
        custody.owner_dir(bundle)
    require(not first.samefile(second), "original span mask replicas must have distinct owner roots")
    for name in (source.SAFE, source.PRIVATE):
        require(not (first / name).samefile(second / name), "original span mask replicas must be distinct files")
    safe, replay_safe = (read_owned(bundle / source.SAFE, ORIGINAL_SAFE_SHA256) for bundle in bundles)
    raw, replay_raw = (read_owned(bundle / source.PRIVATE, ORIGINAL_MASK_SHA256) for bundle in bundles)
    require(safe == replay_safe and raw == replay_raw, "the two original span-mask replicas disagree")
    receipt = json.loads(safe)
    require(receipt["study"] == source.STUDY and receipt["protocol_sha256"] == source.PROTOCOL_SHA256
            and receipt["span_code_sha256"] == SOURCE_CODE_SHA256 and receipt["mask_sha256"] == ORIGINAL_MASK_SHA256
            and receipt["questions"] == 192 and receipt["presentations"] == 384
            and [receipt["by_cohort"][name]["accepted_both_orders"] for name in ("all", "linked", "unlinked")] == [188, 95, 93]
            and receipt["admitted_mirror_span_payloads_exact"] is True and receipt["held_input_opened"] is False,
            "the prior authority does not bind the original 188-family development span roster")
    return raw, json.loads(raw), receipt


def verify_original_replay(tokenizer, cases, pairs, native, n, sealed):
    replay, counts = source.make_masks(tokenizer, cases, pairs, native, n)
    require(custody.encode(replay) + b"\n" == sealed, "exact original gold or foil mask words did not replay")
    return counts


def choose_null(sentences, aliases, annotated, gold_index, gold_positions, question, make_geometry, rendered_sentence):
    """Match the fixed 2Wiki rule and keep the equally visible native index lists."""
    author_bodies = {tuple(source.normalized_words(sentences[i])) for i in annotated}
    overlap = len(question & exact_null.lexical_terms(sentences[gold_index], aliases))
    count = len(gold_positions[0])
    possible, attrition = [], Counter()
    for index, sentence in enumerate(sentences):
        if index in annotated:
            attrition["author_annotation"] += 1
            continue
        if tuple(source.normalized_words(sentence)) in author_bodies:
            attrition["duplicates_annotated_body"] += 1
            continue
        if source.blocked_mentions(sentence, aliases):
            attrition["answer_in_source_sentence"] += 1
            continue
        status, positions = make_geometry(index)
        if status != "accepted":
            attrition[status] += 1
            continue
        if source.blocked_mentions(rendered_sentence(index), aliases):
            attrition["answer_in_rendered_sentence"] += 1
            continue
        require(all(set(a).isdisjoint(b) for a, b in zip(gold_positions, positions, strict=True)),
                "a distinct source sentence shares an original gold token")
        n = len(positions[0])
        lexical = len(question & exact_null.lexical_terms(sentence, aliases))
        rank = (abs(n - count), abs(lexical - overlap), abs(index - gold_index), index)
        rendered_gap = abs(gold_positions[0][0] - positions[0][0])
        possible.append((rank, positions, rendered_gap))
        attrition["eligible_candidate"] += 1
    if not possible:
        return None, None, attrition
    rank, positions, rendered_gap = min(possible, key=lambda row: row[0])
    return positions, dict(zip(GAP_FIELDS, (len(positions[0]), *rank[:3], rendered_gap, len(possible)), strict=True)), attrition


def null_on_pair(tokenizer, case, context, facts, archived, old_rows):
    gold_title = case["titles"][1]
    gold_index = source.choose_source_sentences(case, context, facts)["gold"]
    annotated = {index for title, index in facts if title == gold_title}
    require(gold_index in annotated, "the admitted original evidence sentence was not reproduced")
    serialized, bounds, documents = {}, {}, {}
    for role, title in zip(provenance.ROLES, case["titles"], strict=True):
        serialized[role], bounds[role] = provenance._joined_document(title, context[title])
        documents[role] = provenance._decode_document(tokenizer, serialized[role])
    require(tuple(serialized.values()) == tuple(case["passages"]), "archived passage words changed after original replay")
    order_data = source.order_spans(tokenizer, case, documents, provenance._archive_orders(case, archived))
    aliases = (case["answer"],)
    blocked = (*aliases, *case["titles"], *source.SLOT_TERMS)
    special = set(tokenizer.all_special_ids)

    def make_geometry(index):
        return exact_null.span_geometry("gold", index, bounds, serialized, documents, order_data, blocked, special)

    def rendered_sentence(index):
        return exact_null.visible_sentence(documents["gold"], bounds["gold"][index])

    status, gold_positions = make_geometry(gold_index)
    require(status == "accepted" and gold_positions == tuple(tuple(row["gold"]) for row in old_rows),
            "original gold token positions differ during same-article null replay")
    question = exact_null.lexical_terms(case["question"], aliases)
    null_positions, gaps, reasons = choose_null(context[gold_title], aliases, annotated, gold_index, gold_positions,
                                                question, make_geometry, rendered_sentence)
    if null_positions is not None:
        require(all(set(new).isdisjoint(row["foil"]) for new, row in zip(null_positions, old_rows, strict=True)),
                "a same-gold-article null overlaps the original foil span")
    return null_positions, gaps, reasons


def distribution(values):
    if not values:
        return None
    quartiles = quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return {"count": len(values), "mean": fmean(values), "min": min(values), "max": max(values),
            "p25_median_p75": quartiles}


def build_null_tape(tokenizer, cases, pairs, native, original):
    originals = original["records"]
    summary = {cohort: {"families": 0, "original_span_admitted": 0, "matched_null": 0, "no_matched_null": 0,
                        "null_candidate_attrition": Counter(), "gaps": {field: [] for field in GAP_FIELDS}}
               for cohort in ("all", *custody.COHORTS)}
    records = [None] * len(originals)
    for identity, case in cases.items():
        cohorts = [summary[label] for label in ("all", case["cohort"])]
        for row in cohorts:
            row["families"] += 1
        indexed = [pairs[identity][order] for order in (0, 1)]
        old = [originals[ordinal] for ordinal, _ in indexed]
        admitted = bool(old[0]["gold"])
        require(all(bool(row[role]) == admitted for row in old for role in source.ROLE_NAMES),
                "original admission differs across mirror or role")
        indices = ((), ())
        if admitted:
            context, facts = native[identity]
            maybe, gaps, rejected = null_on_pair(tokenizer, case, context, facts, [row for _, row in indexed], old)
            for row in cohorts:
                row["original_span_admitted"] += 1
                row["matched_null"] += maybe is not None
                row["no_matched_null"] += maybe is None
                row["null_candidate_attrition"].update(rejected)
                if gaps is not None:
                    for name, value in gaps.items():
                        row["gaps"][name].append(value)
            if maybe is not None:
                indices = maybe
        for (ordinal, _), prior, null in zip(indexed, old, indices, strict=True):
            require(records[ordinal] is None and prior["ordinal"] == ordinal, "an original presentation ordinal was reused")
            records[ordinal] = {key: prior[key] for key in ("ordinal", "token_count", "token_sha256")} | {"null": list(null)}
    require(all(row is not None for row in records), "null coverage omitted original presentation ordinals")
    for row in summary.values():
        row["gaps"] = {key: distribution(values) for key, values in row["gaps"].items()}
    return {"study": STUDY, "records": records}, summary


def qualify(args):
    for module, pin in ((source, SOURCE_CODE_SHA256), (exact_null, NULL_CODE_SHA256),
                        (custody, source.CUSTODY_SHA256), (provenance, source.TAGGER_SHA256)):
        source.file_pin(Path(module.__file__), pin)
    protocol, protocol_pin = args.protocol
    require(protocol_pin == PROTOCOL_SHA256, "the independently committed null prospect is required")
    source.file_pin(Path(protocol), PROTOCOL_SHA256)
    custody.owner_dir(args.out)
    lock = args.out / ".development-null.lock"
    custody.owner_write(lock, b"")
    try:
        require(set(args.out.iterdir()) == {lock}, "null output must start in a new empty owner directory")
        original_bytes, original, safe = read_original((args.span_bundle, args.span_replay))
        pins = custody.FROZEN
        cases, pairs, n = custody.authenticate_archives(args.work, pins, 96)
        with TemporaryDirectory(prefix="kam-null-owner-source-") as temp:
            assets = Path(temp)
            local = tuple(assets / f"publisher-{i}.parquet" for i in range(2))
            for src, dest, pin in zip(args.publisher_parquet, local, pins.publisher, strict=True):
                custody.snapshot(src, dest, pin, "archived publisher train shard")
            for name, pin in (("tokenizer.json", pins.tokenizer), ("tokenizer_config.json", pins.tokenizer_config)):
                custody.snapshot(args.tokenizer_dir / name, assets / name, pin, name)
            native = custody.publisher_cases(local, set(cases), custody.open_parquet)
            tokenizer = custody.load_tokenizer(assets)
            counts = verify_original_replay(tokenizer, cases, pairs, native, n, original_bytes)
            require(custody.encode(counts) == custody.encode(safe["by_cohort"]), "original safe span counts failed exact replay")
            tape, summary = build_null_tape(tokenizer, cases, pairs, native, original)
        require([summary[cohort]["original_span_admitted"] for cohort in ("all", "linked", "unlinked")] == [188, 95, 93],
                "null qualification used a different original span family roster")
        private = custody.encode(tape) + b"\n"
        report = {"study": STUDY, "protocol_sha256": protocol_pin, "source_sha256": asdict(pins),
                  "span_safe_sha256": ORIGINAL_SAFE_SHA256, "span_mask_sha256": ORIGINAL_MASK_SHA256,
                  "span_code_sha256": SOURCE_CODE_SHA256, "matching_reference_code_sha256": NULL_CODE_SHA256,
                  "null_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                  "null_mask_sha256": sha256(private).hexdigest(), "questions": len(cases), "presentations": n,
                  "minimum_clean_tokens_per_order": source.MIN_TOKENS, "by_cohort": summary,
                  "original_replicas_and_gold_foil_words_exact": True, "admitted_null_mirror_payloads_exact": True,
                  "answer_alias_scope": "archived canonical answer plus normalized lexical variants",
                  "reused_development_only": True, "held_input_opened": False, "model_scored": False}
        with TemporaryDirectory(prefix=".development-null-tape-", dir=args.out) as temp:
            stage = Path(temp) / BUNDLE
            stage.mkdir(mode=0o700)
            custody.owner_write(stage / PRIVATE, private)
            custody.owner_write(stage / SAFE, custody.encode(report) + b"\n")
            stage.rename(args.out / BUNDLE)
    finally:
        lock.unlink()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "tokenizer-dir", "span-bundle", "span-replay", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--publisher-parquet", type=Path, action="append", required=True)
    parser.add_argument("--protocol", nargs=2, metavar=("FILE", "SHA256"), required=True)
    args = parser.parse_args()
    if len(args.publisher_parquet) != 2:
        parser.error("provide both original publisher shards in manifest order")
    try:
        qualify(args)
    except QualificationError as error:
        parser.exit(1, f"Development null qualification stopped: {error}\n")
    except Exception as error:
        parser.exit(1, f"Development null qualification stopped ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
