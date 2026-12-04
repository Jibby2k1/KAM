#!/usr/bin/env python3
"""Authenticate and reconstruct the archived NQ development capsule owner-side."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import stat
import sys


STUDY = "kam-nq-upstream-development-capsule-v1"
RECEIPT_STUDY = "kam-nq-upstream-development-capsule-receipt-v1"
SOURCE_STUDY = "kam-nq-independent-wide-evidence-probe-v1"
MANIFEST = "witness-edit-manifest.json"
FIXTURE = "witness-edit-fixture.json"
WIRE = "development-capsule.private.json"
RECEIPT = "development-capsule.safe.json"
PROTOCOL_SHA = "1c14bd319409b4bd03caea96955010d507a903543170bf848b4c7d66131808b4"
MANIFEST_SHA = "4878417ac51bc677b4aaf72cf092c202d38d4b5f7e9bc7b04b5fa1c9b598dd80"
FIXTURE_SHA = "7430fa3e484815ffafe0def448d8d67ddea31ac78a77d0335df37220858a85ac"
TOKENIZER_SHA = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG_SHA = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
SHARDS = {
    "nq-fresh-00000.parquet": "348fb27f787e68e1c6389d0fdc3453a41fc66321ec30a2f3c451f1ef82d07c20",
    "nq-fresh-00001.parquet": "5be65bc20b859c5ca6041043507fbc8f34224192a70e5e767dcb2876f04468a4",
    "nq-fresh-00003.parquet": "4d1df3bea63e9bb567bdf3b87e8955b947f8c6f998bded0840c01bb9a13968bc",
}
BANDS = ("2k-4k", "4k-8k")
VIEWS = ("ids", "removed", "sham")
TARGET_LIMIT = 32
ROW_FIELDS = {
    "id", "input_tokens", "input_sha256", "title_sha256", "question_sha256", "edit_ranges", "views_sha256"
}
REASONS = (
    "eligible", "single_contiguous_agreement_missing", "literal_target_alias_not_selective",
    "ambiguous_question_coordinate", "continuation_prefix_drift",
    "continuation_boundary_invalid", "continuation_width_invalid",
)
JOIN_LABEL = "\n\nQuestion: "


class IntegrityError(ValueError):
    """Archive, source, or custody failure. The reason contains no row data."""


class Ineligible(ValueError):
    """Expected row-level exclusion with a fixed safe reason."""


@dataclass(frozen=True)
class Policy:
    protocol_sha256: str = PROTOCOL_SHA
    manifest_sha256: str = MANIFEST_SHA
    fixture_sha256: str = FIXTURE_SHA
    tokenizer_sha256: str = TOKENIZER_SHA
    tokenizer_config_sha256: str = TOKENIZER_CONFIG_SHA
    former_per_band: int = 28
    required: int = 48
    required_per_band: int = 20


@dataclass(frozen=True)
class Replay:
    label: object
    normalize: object
    span_in: object
    title_key: object
    keyed: object
    prompt: object
    token_geometry: object
    matched_edit: object


def require(test, reason):
    if not test:
        raise IntegrityError(reason)


def omit(reason):
    require(reason in REASONS and reason != "eligible", "unregistered exclusion")
    raise Ineligible(reason)


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    result = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def signed(path, expected):
    require(path.is_file() and digest(path) == expected, "pinned input hash mismatch")


def stable(value):
    return sha256(value.encode("utf-8")).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n").encode()


def depth(width):
    require(type(width) is int and 2048 < width <= 8128, "archive width outside registered bands")
    return BANDS[int(width > 4096)]


def words(value):
    return isinstance(value, list) and bool(value) and all(type(word) is int and word >= 0 for word in value)


def range_pair(value, width):
    require(
        isinstance(value, list) and len(value) == 2 and all(type(x) is int for x in value)
        and 0 <= value[0] < value[1] <= width,
        "invalid archived range",
    )
    return tuple(value)


def authenticate_row(meta, archived, keyed):
    require(set(meta) == ROW_FIELDS and set(archived) == ROW_FIELDS | {"views"}, "unexpected archive row shape")
    require(meta == {k: archived[k] for k in meta}, "archive metadata mismatch")
    require(isinstance(meta["id"], str) and meta["id"], "invalid archived identifier")
    width = meta["input_tokens"]
    depth(width)
    views = archived["views"]
    require(set(views) == set(meta["views_sha256"]) == set(VIEWS), "archive view names changed")
    require(meta["input_sha256"] == meta["views_sha256"]["ids"], "archive intact hash disagreement")
    for name in VIEWS:
        require(words(views[name]) and len(views[name]) == width, "archive view width or words invalid")
        require(keyed(views[name]) == meta["views_sha256"][name], "archive view hash mismatch")
    require(bool(meta["edit_ranges"]), "archive edit absent")
    occupied = set()
    reconstructed = {name: views["ids"].copy() for name in VIEWS[1:]}
    for row in meta["edit_ranges"]:
        require(set(row) == {"removed", "sham", "donor"}, "archive range names changed")
        spans = {name: range_pair(rng, width) for name, rng in row.items()}
        require(len({high - low for low, high in spans.values()}) == 1, "archive matched widths drifted")
        for low, high in spans.values():
            current = set(range(low, high))
            require(not occupied.intersection(current), "archive ranges overlap")
            occupied.update(current)
        low, high = spans["donor"]
        donor = views["ids"][low:high]
        for name, target in reconstructed.items():
            low, high = spans[name]
            require(views["ids"][low:high] != donor, "archive edit did not change its region")
            target[low:high] = donor
    require(all(views[name] == result for name, result in reconstructed.items()), "archive edit replay drifted")


def load_archive(directory, shard_pins, policy, keyed):
    manifest_path, fixture_path = directory / MANIFEST, directory / FIXTURE
    signed(manifest_path, policy.manifest_sha256)
    signed(fixture_path, policy.fixture_sha256)
    manifest = json.loads(manifest_path.read_bytes())
    archive = json.loads(fixture_path.read_bytes())
    require(manifest["protocol"] == SOURCE_STUDY and manifest["publisher_revision"] == "e8103d5",
            "unexpected archive source release")
    require(manifest["sources"] == shard_pins and manifest["fixture_sha256"] == policy.fixture_sha256
            and manifest["tokenizer_sha256"] == policy.tokenizer_sha256, "archive source bindings drifted")
    require(len(manifest["cases"]) == len(archive) == 2 * policy.former_per_band, "archive roster size changed")
    for meta, archived in zip(manifest["cases"], archive, strict=True):
        authenticate_row(meta, archived, keyed)
    for name in ("id", "title_sha256", "question_sha256", "input_sha256"):
        require(len({row[name] for row in archive}) == len(archive), "archive roster identity repeated")
    require(Counter(depth(row["input_tokens"]) for row in archive)
            == {band: policy.former_per_band for band in BANDS}, "archive width balance changed")
    return archive


def canonical_answer(row, normalize):
    tokens = row["document"]["tokens"]["token"]
    markup = row["document"]["tokens"]["is_html"]
    notes = row["annotations"]
    witnesses, shorts, markers = (notes[k] for k in ("long_answer", "short_answers", "yes_no_answer"))
    require(len(tokens) == len(markup) and len(witnesses) == len(shorts) == len(markers) == 5,
            "publisher annotation geometry changed")
    candidates = {}
    for i, (witness, short, marker) in enumerate(zip(witnesses, shorts, markers, strict=True)):
        if marker != -1 or witness["candidate_index"] < 0:
            continue
        starts, stops, texts = (short[k] for k in ("start_token", "end_token", "text"))
        require(len(starts) == len(stops) == len(texts), "publisher short span columns disagree")
        if len(starts) != 1:
            continue
        lo, hi, text = starts[0], stops[0], texts[0]
        require(type(lo) is int and type(hi) is int and type(text) is str, "publisher answer types changed")
        if not (0 <= witness["start_token"] <= lo < hi <= witness["end_token"] <= len(tokens)):
            continue
        if any(markup[lo:hi]):
            continue
        raw = " ".join(tokens[lo:hi])
        answer = normalize(raw)
        if raw.strip() == raw and answer and normalize(text) == answer:
            candidates.setdefault(answer, []).append((lo, i, raw))
    supported = [(answer, members) for answer, members in candidates.items() if len(members) >= 3]
    if len(supported) != 1:
        omit("single_contiguous_agreement_missing")
    answer, members = supported[0]
    return answer, min(members)[2]


def encode(tokenizer, text):
    packed = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    return packed["input_ids"], packed["offset_mapping"]


def question_receiver(template, article, question, offsets, edits):
    anchor = template.find(article)
    require(anchor >= 0, "archived rendered article could not be located")
    start = anchor + len(article) + len(JOIN_LABEL)
    end = start + len(question.rstrip())
    if not question.strip() or template[anchor + len(article):end] != JOIN_LABEL + question.rstrip():
        omit("ambiguous_question_coordinate")
    touches = [i for i, (lo, hi) in enumerate(offsets) if hi > lo and hi > start and lo < end]
    inside = [i for i in touches if start <= offsets[i][0] < offsets[i][1] <= end]
    if not inside:
        omit("ambiguous_question_coordinate")
    first, receiver = touches[0], inside[-1]
    for region in edits:
        for low, high in region.values():
            require(high <= first and all(hi <= start for lo, hi in offsets[low:high] if hi > lo),
                    "archive edit crosses question boundary")
    return first, receiver


def decode(tokenizer, values):
    return tokenizer.decode(values, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def continuation(tokenizer, template, intact, raw):
    all_words, offsets = encode(tokenizer, template + raw)
    if all_words[:len(intact)] != intact:
        omit("continuation_prefix_drift")
    target = all_words[len(intact):]
    if not words(target) or len(target) > TARGET_LIMIT or len(all_words) > 8192:
        omit("continuation_width_invalid")
    offsets = offsets[len(intact):]
    start, end = len(template), len(template) + len(raw)
    if len(target) != len(offsets) or set(target).intersection(tokenizer.all_special_ids):
        omit("continuation_boundary_invalid")
    cover = set()
    for low, high in offsets:
        if not start <= low < high <= end:
            omit("continuation_boundary_invalid")
        cover.update(range(low - start, high - start))
    if any(i not in cover and not char.isspace() for i, char in enumerate(raw)):
        omit("continuation_boundary_invalid")
    if offsets[0][0] != start or offsets[-1][1] != end:
        omit("continuation_boundary_invalid")
    if decode(tokenizer, all_words) != decode(tokenizer, intact) + raw:
        omit("continuation_boundary_invalid")
    return target


def reconstruct(row, archived, tokenizer, replay):
    document = row["document"]
    field = document["tokens"]
    question = row["question"]["text"]
    require(row["id"] == archived["id"], "publisher row identity mismatch")
    require(stable(replay.title_key(document["title"])) == archived["title_sha256"]
            and stable(replay.normalize(question)) == archived["question_sha256"], "publisher identity binding drifted")
    group, aliases = replay.label(row, field["token"], field["is_html"])
    require(group == "supported" and any(len(alias.split()) >= 2 for alias in aliases),
            "archived publisher answer label drifted")
    intact, areas, body = replay.token_geometry(row, tokenizer)
    state, rebuilt = replay.matched_edit(tokenizer, intact, areas, body, aliases)
    require(state == "eligible" and rebuilt == {k: archived[k] for k in ("edit_ranges", "views", "views_sha256")}
            and intact == archived["views"]["ids"], "publisher prompt or matched edit replay drifted")
    alias, raw = canonical_answer(row, replay.normalize)
    require(alias in aliases, "canonical annotation and archived agreement disagree")
    views = archived["views"]
    if any(replay.span_in(alias, replay.normalize(decode(tokenizer, views[name]))) != expected
           for name, expected in zip(VIEWS, (True, False, True), strict=True)):
        omit("literal_target_alias_not_selective")
    article = document["title"] + "\n\n" + " ".join(
        token for token, markup in zip(field["token"], field["is_html"], strict=True) if not markup
    )
    template = replay.prompt(tokenizer, article, question)
    words_, offsets = encode(tokenizer, template)
    require(words_ == intact and len(offsets) == len(intact), "registered prompt offset replay drifted")
    start, receiver = question_receiver(template, article, question, offsets, archived["edit_ranges"])
    require(all(view[start:] == intact[start:] for view in views.values()), "archive question or assistant words drifted")
    target = continuation(tokenizer, template, intact, raw)
    return {
        "prompt_width": len(intact), "receiver": receiver,
        "views": {("intact" if name == "ids" else name): views[name] for name in VIEWS},
        "target": target,
    }


def build(archive, rows, tokenizer, replay, pins, key, policy):
    require(type(key) is bytes and len(key) == 32, "invalid private indexing key")
    old_cases = {row["id"]: row for row in archive}
    found = set()
    exclusions = {band: Counter({reason: 0 for reason in REASONS}) for band in BANDS}
    issued = []
    for row in rows:
        original = row["id"]
        if original not in old_cases:
            continue
        require(original not in found, "publisher case repeated across shards")
        found.add(original)
        archived = old_cases[original]
        band = depth(archived["input_tokens"])
        try:
            current = reconstruct(row, archived, tokenizer, replay)
        except Ineligible as err:
            exclusions[band][str(err)] += 1
            continue
        name = hmac.new(key, (STUDY + ":family:" + original).encode(), sha256).hexdigest()
        issued.append({"id": name, **current})
        exclusions[band]["eligible"] += 1
    require(found == old_cases.keys(), "publisher archive rows missing")
    require(len({row["id"] for row in issued}) == len(issued), "opaque index collision")
    admit = len(issued) >= policy.required and all(
        exclusions[band]["eligible"] >= policy.required_per_band for band in BANDS
    )
    wire = {"study": STUDY, "pins": pins, "rows": sorted(issued, key=lambda row: row["id"])} if admit else None
    summary = {
        "study": RECEIPT_STUDY, "pins": pins, "status": "source-pass" if admit else "source-stop",
        "registered": len(archive), "eligible": len(issued),
        "required": policy.required, "required_per_band": policy.required_per_band,
        "counts_by_band_and_reason": {band: dict(counts) for band, counts in exclusions.items()},
        "capsule_sha256": sha256(json_bytes(wire)).hexdigest() if wire else None,
        "development_only": True, "model_evaluated": False,
    }
    return wire, summary


def production_inputs(archive, sources, model, protocol, policy):
    signed(protocol, policy.protocol_sha256)
    for name, pin in SHARDS.items():
        signed(sources / name, pin)
    signed(model / "model" / "tokenizer.json", policy.tokenizer_sha256)
    signed(model / "model" / "tokenizer_config.json", policy.tokenizer_config_sha256)

    import pyarrow.parquet as pq
    from audit_kam_natural_questions_answerability import LEAVES, label
    from audit_kam_qasper_open_answer import normalize, prompt, span_in
    from prepare_kam_long_sparse import load_locked_tokenizer
    from prepare_kam_natural_router import title_key
    from prepare_kam_nq_evidence_edits import matched_edit, token_geometry
    from prepare_kam_qasper_sufficiency import keyed

    records = load_archive(archive, SHARDS, policy, keyed)
    tokenizer, pathname = load_locked_tokenizer(model)
    require(pathname == model / "model" / "tokenizer.json" and tokenizer.is_fast, "wrong registered tokenizer")
    replay = Replay(label, normalize, span_in, title_key, keyed, prompt, token_geometry, matched_edit)

    def source_rows():
        for name in SHARDS:
            for chunk in pq.ParquetFile(sources / name).iter_batches(batch_size=32, columns=list(LEAVES)):
                yield from chunk.to_pylist()

    pins = {
        "protocol_sha256": policy.protocol_sha256, "manifest_sha256": policy.manifest_sha256,
        "fixture_sha256": policy.fixture_sha256, "shards_sha256": SHARDS,
        "tokenizer_sha256": policy.tokenizer_sha256, "tokenizer_config_sha256": policy.tokenizer_config_sha256,
    }
    return records, source_rows(), tokenizer, replay, pins


def publish(out, wire, receipt):
    out.mkdir(mode=0o700, exist_ok=False)
    for name, value in ((WIRE, wire), (RECEIPT, receipt)):
        if value is not None:
            fd = os.open(out / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(json_bytes(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "sources", "model", "protocol", "key-file", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    try:
        info = args.key_file.lstat()
        require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600 and info.st_uid == os.getuid(),
                "private key must be an owner-owned mode-0600 file")
        key = args.key_file.read_bytes()
        require(len(key) == 32, "invalid private indexing key")
        require(not args.out.exists() and not args.out.is_symlink(), "capsule destination already exists")
        policy = Policy()
        inputs = production_inputs(args.archive, args.sources, args.model, args.protocol, policy)
        wire, receipt = build(*inputs, key, policy)
        publish(args.out, wire, receipt)
    except IntegrityError as err:
        print(f"capsule integrity failure: {err}", file=sys.stderr)
        return 2
    except Exception:
        print("capsule reconstruction failed while reading or validating owner inputs", file=sys.stderr)
        return 2
    print(receipt["status"], receipt["eligible"], receipt["registered"], flush=True)
    return 0 if wire is not None else 3


if __name__ == "__main__":
    raise SystemExit(main())
