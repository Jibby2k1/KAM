"""Authenticate and tag the frozen HotpotQA tape in owner custody."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unicodedata

from tag_hotpot_evidence import tag_hotpot_evidence


STUDY = "kam-hotpot-evidence-token-tags-v1"
ARCHIVE_STUDY = "kam-live-token-transfer-v1"
COHORTS = ("linked", "unlinked")
ROLES = ("earlier", "gold")
SOURCE_COLUMNS = ("id", "context", "supporting_facts")
BUNDLE = "evidence-token-tags"
SAFE_FILE = "evidence-token-tags.safe.json"
MASK_FILE = "evidence-token-masks.private.json"


@dataclass(frozen=True)
class Pins:
    retrieval: str
    input_manifest: str
    data_manifest: str
    inputs: str
    publisher: tuple[str, str]
    tokenizer: str
    tokenizer_config: str


FROZEN = Pins(
    retrieval="a5f518fd5a2c5639be763b4042996bcbfd905db192acd787f1ffe986ad58136d",
    input_manifest="4b58257f2c65a138c25c3d26ec41c5b31425b0c6bec483eccc05a6a972d77d8d",
    data_manifest="ab36df349971a6fab522706ad69a02af2ad51badf1c065026376279bb005409e",
    inputs="d7b460f45738466571157862bad1d29703f212142eaf3250bf37d0457bb92180",
    publisher=("76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
               "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f"),
    tokenizer="c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78",
    tokenizer_config="f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94",
)


class QualificationError(ValueError):
    pass


def encode(document):
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def token_sha256(token_ids):
    return sha256(encode(token_ids)).hexdigest()


def digest_title(title):
    normal_title = " ".join(unicodedata.normalize("NFKC", title).casefold().replace("_", " ").split())
    return sha256(normal_title.encode()).hexdigest()


def open_regular(path):
    # Source paths may be immutable cache links. Only the authenticated bytes are used.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise QualificationError("source input is not a regular file")
    return os.fdopen(fd, "rb")


def pinned_json(path, expected):
    with open_regular(path) as handle:
        payload = handle.read()
    if sha256(payload).hexdigest() != expected:
        raise QualificationError(f"SHA256 mismatch for archived {path.name}")
    return json.loads(payload)


def snapshot(path, target, expected, category):
    digest = sha256()
    with open_regular(path) as source, target.open("xb") as destination:
        for chunk in iter(lambda: source.read(4 * 2**20), b""):
            digest.update(chunk)
            destination.write(chunk)
    if digest.hexdigest() != expected:
        raise QualificationError(f"SHA256 mismatch for {category}")


def owner_dir(path):
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700
            or info.st_uid != os.geteuid()):
        raise QualificationError("output must be an owner-owned mode-0700 directory")


def owner_write(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(text)


def authenticate_archives(work, pins, per_cohort):
    retrieval = pinned_json(work / "retrieval.json", pins.retrieval)
    data_manifest = pinned_json(work / "data-manifest.json", pins.data_manifest)
    input_manifest = pinned_json(work / "input-manifest.json", pins.input_manifest)
    inputs = pinned_json(work / "inputs.json", pins.inputs)["retrieval"]
    if (data_manifest["protocol"] != ARCHIVE_STUDY or input_manifest["protocol"] != ARCHIVE_STUDY
            or data_manifest["retrieval_sha256"] != pins.retrieval
            or data_manifest["source_sha256"] != list(pins.publisher)
            or input_manifest["data_manifest_sha256"] != pins.data_manifest
            or input_manifest["inputs_sha256"] != pins.inputs
            or input_manifest["tokenizer_sha256"] != pins.tokenizer):
        raise QualificationError("archive manifests do not bind the frozen inputs and publisher order")
    if not isinstance(retrieval, list) or not isinstance(inputs, list):
        raise QualificationError("invalid frozen retrieval or input roster")

    cases, case_manifest = {}, []
    for case in retrieval:
        identifier, cohort = case["id"], case["cohort"]
        if type(identifier) is not str or not identifier or identifier in cases or cohort not in COHORTS:
            raise QualificationError("invalid or duplicate frozen retrieval identifier")
        titles = case["titles"]
        if (type(titles) is not list or len(titles) != 3
                or any(type(title) is not str or not title for title in titles) or len(set(titles)) != 3):
            raise QualificationError("invalid archived document roster")
        cases[identifier] = case
        case_manifest.append({"id": identifier, "cohort": cohort, "titles": [digest_title(title) for title in titles]})
    expected_counts = dict.fromkeys(COHORTS, per_cohort)
    if (Counter(case["cohort"] for case in cases.values()) != expected_counts
            or data_manifest["counts"] != expected_counts or data_manifest["cases"] != case_manifest):
        raise QualificationError("frozen archive question count, order, or title pins disagree")

    pairs = {identifier: {} for identifier in cases}
    view_manifest = []
    for ordinal, row in enumerate(inputs):
        identifier, cohort, order, token_ids = row["id"], row["cohort"], row["expected"], row["ids"]
        if (identifier not in cases or cohort != cases[identifier]["cohort"]
                or type(order) is not int or order not in (0, 1) or order in pairs[identifier]
                or not isinstance(token_ids, list) or not token_ids
                or any(type(token) is not int or token < 0 for token in token_ids)):
            raise QualificationError("invalid or duplicate frozen presentation")
        pairs[identifier][order] = (ordinal, row)
        view_manifest.append({"id": identifier, "cohort": cohort, "expected": order, "tokens": len(token_ids)})
    if any(set(pair) != {0, 1} for pair in pairs.values()) or input_manifest["retrieval"] != view_manifest:
        raise QualificationError("frozen manifest and paired presentation order disagree")
    return cases, pairs, len(inputs)


def open_parquet(path):
    from pyarrow.parquet import ParquetFile

    return ParquetFile(path)


def publisher_cases(paths, expected_ids, parquet_file):
    cases = {}
    for path in paths:
        for batch in parquet_file(path).iter_batches(batch_size=1024, columns=list(SOURCE_COLUMNS)):
            for row in batch.to_pylist():
                identifier = row["id"]
                if identifier not in expected_ids:
                    continue
                if identifier in cases:
                    raise QualificationError("authorized identifier repeated across publisher rows")
                context, facts = row["context"], row["supporting_facts"]
                titles = context["title"]
                if len(set(titles)) != len(titles):
                    raise QualificationError("publisher context has duplicate document titles")
                cases[identifier] = (
                    dict(zip(titles, context["sentences"], strict=True)),
                    tuple(zip(facts["title"], facts["sent_id"], strict=True)),
                )
    if cases.keys() != expected_ids:
        raise QualificationError("publisher source cannot reproduce all authorized rows")
    return cases


def load_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_fast=True)


def sparse_indices(mask, sample_count):
    if len(mask) != sample_count or any(type(entry) is not bool for entry in mask):
        raise QualificationError("mask length or representation differs from the token tape")
    return [index for index, flag in enumerate(mask) if flag]


def count_source(aggregate, coverages, indices):
    first, second = (asdict(coverage) for coverage in coverages)
    for which, indices_in_order in zip((first, second), indices, strict=True):
        if which.pop("admitted_tokens") != len(indices_in_order):
            raise QualificationError("coverage count differs from admitted position count")
        aggregate["boundary_tokens_declined"] += which.pop("boundary_tokens_declined")
    if first != second:
        raise QualificationError("sentence visibility or document provenance changed across the archive pair")
    aggregate.update(first)
    aggregate["questions_with_author_support"] += not first["missing_author_support"]
    aggregate["presentations_with_admitted_tokens"] += sum(bool(row) for row in indices)
    aggregate["questions_with_both_orders_admitted"] += all(indices)
    aggregate["admitted_tokens"] += sum(map(len, indices))


def make_masks(tokenizer, cases, pairs, native_cases, records_count):
    masks = [None] * records_count
    strata = {cohort: {role: Counter() for role in ROLES} for cohort in ("all", *COHORTS)}
    for identifier, case in cases.items():
        cohort = case["cohort"]
        context, facts = native_cases[identifier]
        indexed = tuple(pairs[identifier][order] for order in (0, 1))
        presentations = tuple(row for _, row in indexed)
        try:
            tagged = tag_hotpot_evidence(tokenizer, case=case, context=context, supporting_facts=facts,
                                         archived_presentations=presentations)
        except ValueError as error:
            raise QualificationError("exact publisher passage or archived prompt reconstruction failed") from error
        pair = []
        for (ordinal, row), tag in zip(indexed, tagged, strict=True):
            tokens = row["ids"]
            earlier = sparse_indices(tag.earlier, len(tokens))
            gold = sparse_indices(tag.gold, len(tokens))
            if set(earlier) & set(gold):
                raise QualificationError("publisher support categories overlap in the tape")
            record = {"ordinal": ordinal, "token_count": len(tokens), "token_sha256": token_sha256(tokens),
                      "earlier": earlier, "gold": gold}
            masks[ordinal] = record
            pair.append(record)
        for role in ROLES:
            coverages = tuple(getattr(tag, role + "_coverage") for tag in tagged)
            positions = [record[role] for record in pair]
            for stratum in ("all", cohort):
                count_source(strata[stratum][role], coverages, positions)
    if any(record is None for record in masks):
        raise QualificationError("an authorized tape ordinal was not tagged")
    return {"study": STUDY, "records": masks}, strata


def qualify(args, *, pins=FROZEN, per_cohort=96, tokenizer_loader=load_tokenizer, parquet_file=open_parquet):
    owner_dir(args.out)
    lock = args.out / ".evidence-token-tags.lock"
    owner_write(lock, b"")
    try:
        if set(args.out.iterdir()) != {lock}:
            raise QualificationError("output must initially be empty")
        cases, pairs, records_count = authenticate_archives(args.work, pins, per_cohort)
        with TemporaryDirectory(prefix="kam-hotpot-tag-assets-") as temp:
            assets = Path(temp)
            parquet = tuple(assets / f"publisher-{index}.parquet" for index in range(2))
            for src, dest, digest in zip(args.publisher_parquet, parquet, pins.publisher, strict=True):
                snapshot(src, dest, digest, "publisher Parquet")
            for filename, digest in (("tokenizer.json", pins.tokenizer), ("tokenizer_config.json", pins.tokenizer_config)):
                snapshot(args.tokenizer_dir / filename, assets / filename, digest, filename)
            native = publisher_cases(parquet, set(cases), parquet_file)
            masks, strata = make_masks(tokenizer_loader(assets), cases, pairs, native, records_count)
        private_bytes = encode(masks) + b"\n"
        report = {
            "study": STUDY, "archive_study": ARCHIVE_STUDY,
            "questions": len(cases), "presentations": records_count,
            "by_cohort": {cohort: {"questions": per_cohort if cohort != "all" else len(cases),
                                   "presentations": 2 * (per_cohort if cohort != "all" else len(cases)),
                                   "by_role": counts} for cohort, counts in strata.items()},
            "source_sha256": asdict(pins),
            "protocol_sha256": sha256(Path(__file__).with_name("EVIDENCE_WEIGHT_REPLAY.md").read_bytes()).hexdigest(),
            "tagger_sha256": sha256(Path(__file__).with_name("tag_hotpot_evidence.py").read_bytes()).hexdigest(),
            "mask_sha256": sha256(private_bytes).hexdigest(),
            "mask_token_sha256_encoding": "ASCII minified JSON array of integer token IDs, no trailing newline",
            "exact_publisher_passages_and_both_token_orders": True,
        }
        with TemporaryDirectory(prefix=".evidence-token-tags-", dir=args.out) as temp:
            stage = Path(temp) / BUNDLE
            stage.mkdir(mode=0o700)
            owner_write(stage / MASK_FILE, private_bytes)
            owner_write(stage / SAFE_FILE, encode(report) + b"\n")
            stage.rename(args.out / BUNDLE)
        return report
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--tokenizer-dir", required=True, type=Path)
    parser.add_argument("--publisher-parquet", required=True, action="append", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if len(args.publisher_parquet) != 2:
        parser.error("provide the two frozen publisher Parquet files in manifest order")
    try:
        qualify(args)
    except Exception as exc:
        # Python source errors can expose document text in third-party tracebacks.
        detail = str(exc) if isinstance(exc, QualificationError) else type(exc).__name__
        parser.exit(1, f"HotpotQA evidence tag census stopped: {detail}\n")


if __name__ == "__main__":
    main()
