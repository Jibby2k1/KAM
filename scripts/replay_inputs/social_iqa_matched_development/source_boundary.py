"""Pure owner-side source boundary. No transport, filesystem CLI or answer decoder."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from stat import S_IFDIR, S_IFMT, S_IFREG
import unicodedata
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = "socialiqa-train-dev"
PROMPTS = ROOT + "/dev.jsonl"
KEY = ROOT + "/dev-labels.lst"
FIELDS = ("context", "question", "answerA", "answerB", "answerC")
PROMPT_BYTE_CAP = 2 * 1024 * 1024
KEY_SIZE_DECLARATION_CAP = 16 * 1024
LINE_BYTE_CAP = 8192
CATALOG_CAP = 32


class SourceStop(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise SourceStop(reason)


@dataclass(frozen=True)
class Release:
    length: int
    sha256: str
    validation_rows: int


AUTHOR = Release(2_198_056, "ee073914a0fc33265cfbcfc50ec20df9b2e07809c3f420f599138d1f394ef5c3", 1954)


@dataclass(frozen=True)
class ReaderRow:
    ordinal: int
    context: str
    question: str
    options: tuple


def digest(raw):
    return sha256(raw).hexdigest()


def seal_json(doc):
    return digest(json.dumps(doc, ensure_ascii=False, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8"))


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def no_duplicate_json_keys(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, "duplicate_prompt_JSON_field")
        value[key] = item
    return value


def reject_constant(_):
    raise SourceStop("nonstandard_prompt_JSON_value")


def safe_text(s):
    require(type(s) is str and bool(s.strip()), "invalid_prompt_string")
    try:
        s.encode("utf-8", "strict")
    except UnicodeError:
        raise SourceStop("prompt_not_UTF8_roundtrippable") from None
    return s


def decode_prompt(row, i):
    try:
        text = row.decode("utf-8")
        record = json.loads(text, object_pairs_hook=no_duplicate_json_keys, parse_constant=reject_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise SourceStop("invalid_prompt_UTF8_JSON") from None
    require(type(record) is dict and set(record) == set(FIELDS), "unregistered_prompt_JSON_schema")
    c, q, a, b, d = (safe_text(record[field]) for field in FIELDS)
    return ReaderRow(i, c, q, (a, b, d))


def directory(archive):
    entries = archive.infolist()
    require(2 <= len(entries) <= CATALOG_CAP, "ZIP_directory_size_outside_scope")
    table = {}
    for info in entries:
        name = info.filename
        plain = name[:-1] if info.is_dir() else name
        expected_type = S_IFDIR if info.is_dir() else S_IFREG
        require(info.orig_filename == name and "\\" not in name and "\x00" not in name
                and all(part not in ("", ".", "..") for part in plain.split("/"))
                and name not in table and S_IFMT(info.external_attr >> 16) in (0, expected_type),
                "ZIP_member_name_type_or_duplicate_outside_scope")
        table[name] = info
    require(PROMPTS in table and KEY in table, "registered_validation_members_missing")
    p, y = table[PROMPTS], table[KEY]
    for m, cap in ((p, PROMPT_BYTE_CAP), (y, KEY_SIZE_DECLARATION_CAP)):
        require(m.compress_type in (ZIP_STORED, ZIP_DEFLATED) and not m.flag_bits & 1
                and 0 < m.file_size <= cap and 0 < m.compress_size and 0 <= m.header_offset,
                "validation_member_metadata_outside_scope")
    return p, y


def key_commitment(info, release):
    return seal_json({"archive_sha256": release.sha256, "member_name": info.filename,
                      "compression": info.compress_type, "declared_crc32": info.CRC,
                      "compressed_size": info.compress_size, "uncompressed_size": info.file_size,
                      "local_header_offset": info.header_offset})


def decode_dev_rows(archive, info, expected):
    rows = []
    consumed = 0
    with archive.open(info, mode="r") as stream:
        while True:
            wire = stream.readline(LINE_BYTE_CAP + 1)
            if not wire:
                break
            consumed += len(wire)
            require(len(wire) <= LINE_BYTE_CAP and consumed <= PROMPT_BYTE_CAP, "prompt_body_or_row_over_cap")
            require(len(rows) < expected, "too_many_publisher_rows")
            rows.append(decode_prompt(wire, len(rows)))
    require(len(rows) == expected and consumed == info.file_size, "incomplete_development_prompt_roster")
    return tuple(rows)


def sealed_reader_bundle(raw, release=AUTHOR):
    """Only dev prompt data is decompressed. The key commitment uses catalog metadata."""
    require(type(raw) is bytes and len(raw) == release.length and digest(raw) == release.sha256,
            "original_bundle_length_or_digest_changed")
    try:
        with ZipFile(BytesIO(raw)) as archive:
            dev, key = directory(archive)
            gold_seal = key_commitment(key, release)
            rows = decode_dev_rows(archive, dev, release.validation_rows)
    except (BadZipFile, EOFError, OSError, RuntimeError, NotImplementedError):
        raise SourceStop("invalid_bounded_prompt_archive") from None
    context_groups = Counter(normalize(row.context) for row in rows)
    item_groups = Counter((normalize(row.context), normalize(row.question), tuple(sorted(map(normalize, row.options))))
                          for row in rows)
    groups = {context: group for group, context in enumerate(sorted(context_groups))}
    row_to_group = tuple(groups[normalize(r.context)] for r in rows)
    receipt = {
        "opaque_original_archive_sha256": release.sha256,
        "validation_rows": len(rows),
        "context_groups": len(context_groups),
        "largest_context_group": max(context_groups.values()),
        "exact_prompt_and_option_multiset_groups": len(item_groups),
        "private_context_group_assignment_sha256": seal_json(row_to_group),
        "private_native_order_reader_sha256": seal_json(
            [(r.ordinal, r.context, r.question, r.options) for r in rows]),
        "scorer_key_catalog_commitment_sha256": gold_seal,
        "members_decompressed": 1,
        "validation_key_members_decompressed": 0,
        "training_members_decompressed": 0,
    }
    return rows, row_to_group, receipt
