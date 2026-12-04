"""Build separate owner-only inference and scoring packets for the standard contrast run."""

from argparse import ArgumentParser
from collections import Counter
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tarfile

import source_census as census


HERE = Path(__file__).resolve().parent
STUDY = "kam-ropes-author-contrast-standard-v1"
PROTOCOL_SHA256 = "d504dd2898d18707935b3196c992be3e772604f6b538aa9f2a38f4f5392f225e"
E314_ARCHIVE_SHA256 = "4fdc6244658b2bf46eeccf437492925badbe3de0ed2196cd10d3205f0dffcd48"
E314_LOCK_SHA256 = "75e4c36780d119092a83e98c29305a235e42487aa764f99d68f54c99599c28a5"
SOURCE_CENSUS_SHA256 = "2c51b5f9d4320c7f8b3d0776b7f3c3166f88fed6d1fdd888a89e19ef82397a4b"
PAIR_COUNT = 974
COMPONENT_COUNT = 97
RESERVED_PAIRS = 820
RESERVED_COMPONENTS = 76
BATCH_SIZE = 8
PROMPT_LIMIT = 4096 - 64


def require(condition, issue):
    if not condition:
        raise census.SourceError(issue)


def source_graph(paths, archive, comparators, census_receipt):
    expected = census_receipt.read_bytes()
    require(census.digest(expected) == SOURCE_CENSUS_SHA256, "Source census file does not match the frozen receipt")
    independently_replayed = census.census(paths, archive, comparators)
    replay_bytes = (json.dumps(independently_replayed, sort_keys=True, indent=2) + "\n").encode()
    require(expected == replay_bytes, "The complete original source census did not replay byte for byte")

    raw = {side: census.authenticated_member(paths[side], side) for side in census.PUBLISHER_MEMBERS}
    shape_original, originals = census.projected_rows(raw["original"], "original")
    shape_edited, edits = census.projected_rows(raw["edit"], "edit")
    require(shape_original == shape_edited == ((1,) * PAIR_COUNT,), "Unexpected native pairing geometry")
    pairs = list(zip(originals, edits, strict=True))
    require(all(left.id == right.id for left, right in pairs), "Author paired identities no longer correspond")
    reserve, _ = census.blind_reservations(archive)
    pair_roots, members, commitments, roles = census.source_components(reserve, pairs)
    flags, _ = census.pair_reservations(pairs, pair_roots, members, comparators)
    roots = sorted(set(pair_roots), key=commitments.__getitem__)
    role_pin = census.digest(census.wire(sorted((commitments[i], roles[i]) for i in roots)))
    require(role_pin == independently_replayed["contrast_component_role_commitment_sha256"] and
            len(roots) == len({commitments[root] for root in roots}) == COMPONENT_COUNT and
            sum(bool(flags[root]) for root in roots) == RESERVED_COMPONENTS and
            sum(bool(flags[root]) for root in pair_roots) == RESERVED_PAIRS,
            "Owner source-group replay or historical reservation counts differ")
    dense = {root: index for index, root in enumerate(roots)}
    component = [dense[root] for root in pair_roots]
    history = [bool(flags[root]) for root in pair_roots]
    labels = census.owner_labels(raw["original"], originals), census.owner_labels(raw["edit"], edits)
    member_sha = {side: census.digest(payload) for side, payload in raw.items()}
    require(member_sha == {side: entry["sha256"] for side, entry in independently_replayed["publisher_members"].items()},
            "Owner materialization members differ from the source census")
    return pairs, component, history, labels, member_sha


def pinned_encoder(reference, tokenizer_path):
    archive = HERE.parent / "ropes_standard_development" / "source-stage.tar.gz"
    package = archive.read_bytes()
    require(census.digest(package) == E314_ARCHIVE_SHA256, "E314 source-stage archive pin mismatch")
    with tarfile.open(fileobj=BytesIO(package), mode="r:gz") as bundle:
        for name in ("common_e314.py", "materialize_e314.py", "LOCK_E314.json", "E314_STAGE.sha256"):
            item = bundle.getmember(name)
            require(item.isfile() and (reference / name).read_bytes() == bundle.extractfile(item).read(),
                    "Unpacked E314 renderer or lock differs from the authenticated archive")
    sys.path.insert(0, str(reference.resolve()))
    try:
        import common_e314
        import materialize_e314
    finally:
        sys.path.pop(0)
    require(Path(common_e314.__file__).resolve() == (reference / "common_e314.py").resolve() and
            Path(materialize_e314.__file__).resolve() == (reference / "materialize_e314.py").resolve() and
            common_e314.LOCK == E314_LOCK_SHA256 and
            census.digest((reference / "LOCK_E314.json").read_bytes()) == E314_LOCK_SHA256,
            "E314 renderer or historical lock import differs")
    # Its purpose is archive and lock authentication, including every engine source pin.
    config = common_e314.plan()
    common_e314.validate_tok(tokenizer_path, config)
    require(version("transformers") == config["runtime"]["transformers"] and
            version("tokenizers") == config["runtime"]["tokenizers"], "Renderer runtime differs from the E314 lock")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)

    def encode(row):
        content = materialize_e314.prompt_parts(row.background, row.situation, row.question)
        transcript = tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                                   tokenize=False, add_generation_prompt=True)
        return tokenizer(transcript, add_special_tokens=False)["input_ids"]

    return encode, len(tokenizer)


def render_roles(pairs, components, history, labels, encode, vocab_size):
    blind, gold = [], []
    for i, ((left, right), component, reserved) in enumerate(zip(pairs, components, history, strict=True)):
        require(left.id == right.id and type(component) is int and component >= 0 and type(reserved) is bool,
                "Owner record has an invalid pair, source component, or history flag")
        for side, row in enumerate((left, right)):
            tokens = encode(row)
            require(type(tokens) is list and 0 < len(tokens) <= PROMPT_LIMIT and
                    all(type(token) is int and 0 <= token < vocab_size for token in tokens),
                    "Rendered prompt exceeds the frozen context limit or tokenizer vocabulary")
            blind.append({"ordinal": 2 * i + side, "tokens": tokens})
        original_answers, edited_answers = (list(table[row.id]) for table, row in zip(labels, (left, right), strict=True))
        require(all(answer and all(type(word) is str for word in answer) for answer in (original_answers, edited_answers)),
                "Publisher answer list is empty or malformed")
        gold.append({"ordinal": i, "id": left.id, "component": component, "history_reserved": reserved,
                     "edit_pattern": census.edit_pattern(left, right), "original_answers": original_answers,
                     "edited_answers": edited_answers})
    return blind, {"study": STUDY, "protocol_sha256": PROTOCOL_SHA256, "rows": gold}


def geometry(blind):
    widths = [len(row["tokens"]) for row in blind]
    require(widths and all(0 < width <= PROMPT_LIMIT for width in widths), "Empty or invalid token-width inventory")
    order = sorted(range(len(widths)), key=lambda i: (widths[i], i))
    groups = [order[i:i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]
    histogram = Counter((len(group), max(widths[i] for i in group)) for group in groups)
    return {"rows": len(widths), "batches": len(groups), "full_batches": len(widths) // BATCH_SIZE,
            "tail_batch_size": len(widths) % BATCH_SIZE, "min_native_prompt_tokens": min(widths),
            "max_native_prompt_tokens": max(widths),
            "physical_batch_width_histogram": [[size, width, count] for (size, width), count in sorted(histogram.items())]}


def serialized(value):
    return census.wire(value) + b"\n"


def packets(blind, gold, member_sha):
    wire_bytes, gold_bytes = serialized(blind), serialized(gold)
    stats = geometry(blind)
    rows = gold["rows"]
    require((len(rows), stats["rows"], stats["batches"], stats["full_batches"], stats["tail_batch_size"]) ==
            (PAIR_COUNT, 1948, 244, 243, 4), "Native batch shape differs from the frozen protocol")
    require({row["component"] for row in rows} == set(range(COMPONENT_COUNT)) and
            sum(row["history_reserved"] for row in rows) == RESERVED_PAIRS and
            len({row["component"] for row in rows if row["history_reserved"]}) == RESERVED_COMPONENTS,
            "Owner scoring packet does not preserve all source components and reservation flags")
    return {"study": STUDY, "protocol_sha256": PROTOCOL_SHA256, "e314_lock_sha256": E314_LOCK_SHA256,
            "source_census_sha256": SOURCE_CENSUS_SHA256, "pairs": PAIR_COUNT, "paired_components": COMPONENT_COUNT,
            "author_members_sha256": member_sha, "blind_wire_sha256": census.digest(wire_bytes),
            "gold_sha256": census.digest(gold_bytes), "geometry": stats}, wire_bytes, gold_bytes


def write_exclusive(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def write_custody(root, receipt, wire, gold):
    root.mkdir(mode=0o700)
    inference, scoring = root / "inference", root / "scorer"
    inference.mkdir(mode=0o700)
    scoring.mkdir(mode=0o700)
    write_exclusive(scoring / "gold.json", gold)
    write_exclusive(inference / "blind-wire.json", wire)
    receipt_bytes = serialized(receipt)
    write_exclusive(inference / "source-receipt.json", receipt_bytes)
    return census.digest(receipt_bytes)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "edit", "archive", "sciq", "openbook", "eqasc", "source-census", "e314-reference", "tokenizer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        require(census.digest((HERE / "STANDARD_EVALUATION.md").read_bytes()) == PROTOCOL_SHA256,
                "Standard-evaluation prospect differs from the frozen revision")
        require(not args.out.exists(), "Owner custody output must be a new directory")
        encode, vocabulary = pinned_encoder(args.e314_reference, args.tokenizer)
        pairs, components, reserved, labels, hashes = source_graph(
            {side: getattr(args, side) for side in census.PUBLISHER_MEMBERS}, args.archive,
            {kind: getattr(args, kind) for kind in census.COMPARATORS}, args.source_census,
        )
        blind, gold = render_roles(pairs, components, reserved, labels, encode, vocabulary)
        receipt, blind_bytes, gold_bytes = packets(blind, gold, hashes)
        seal = write_custody(args.out, receipt, blind_bytes, gold_bytes)
    except census.SourceError as exc:
        parser.exit(1, f"Standard source materialization stopped: {exc}\n")
    except (ImportError, OSError, ValueError, KeyError, tarfile.TarError):
        parser.exit(1, "Standard source materialization stopped while validating inputs or preparing owner custody.\n")
    print("Standard source-receipt SHA-256", seal)


if __name__ == "__main__":
    main()
