"""Seal and count the bounded original T-REx sample using only local files."""

from argparse import ArgumentParser
import codecs
from contextlib import contextmanager
from hashlib import md5, sha256
import json
import math
import os
from pathlib import Path
import stat
import struct
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile
import zlib

from historical_alias_bridge import BridgeError, load_bridge
from trex_census import CensusStop, ROLES, STUDY, census, is_digest, load_projection, require


ROOT = Path(__file__).resolve().parent
PROSPECT_SHA256 = "3219bca4faa8b2660c8dd2496eca67b840674a9860a8f7b36225f9673fdedd6b"
SOURCE_LOCK_SHA256 = "ba6974088f23e57c7f9107064331a7106124ab218ae9007131e89d1ec45faa66"
EOCD = struct.Struct("<4s4H2IH")
LOCAL = struct.Struct("<4s5H3I2H")
CHUNK = 64 * 1024
HISTORY_BYTE_LIMIT = 32_000_000
SEAL_STUDY = "kam-trex-original-sample-archive-seal-v1"
JSON_SPACE = " \t\r\n"


def _unique(pairs):
    values = {}
    for key, val in pairs:
        require(key not in values, "duplicate_json_key")
        values[key] = val
    return values


def _finite_float(value):
    number = float(value)
    require(math.isfinite(number), "nonfinite_json_number")
    return number


def _reject_constant(_value):
    raise CensusStop("nonfinite_json_number")


DECODER = json.JSONDecoder(object_pairs_hook=_unique, parse_float=_finite_float, parse_constant=_reject_constant)


def _safe_json(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def _absolute(path):
    require(path.is_absolute() and path.resolve(strict=True) == path, "noncanonical_owner_path")


def _owner_dir(path):
    _absolute(path)
    st = path.lstat()
    require(stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o700 and st.st_uid == os.getuid(),
            "unprotected_owner_directory")


def _fingerprint(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def owner_file(path, max_bytes):
    _absolute(path)
    _owner_dir(path.parent)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                and info.st_uid == os.getuid() and 0 < info.st_size <= max_bytes, "unprotected_or_unbounded_owner_file")
        yield stream
        require(_fingerprint(info) == _fingerprint(os.fstat(stream.fileno())), "owner_input_mutated_during_read")


def _bound_owner_json(path, pin, cap):
    require(is_digest(pin), "invalid_owner_commitment")
    with owner_file(path, cap) as stream:
        payload = stream.read(cap + 1)
    require(len(payload) <= cap and sha256(payload).hexdigest() == pin, "owner_commitment_mismatch")
    return DECODER.decode(payload.decode("utf-8", "strict"))


def _static_book():
    prospect = (ROOT / "PROSPECT.md").read_bytes()
    lock = (ROOT / "SOURCE_LOCK.json").read_bytes()
    require(sha256(prospect).hexdigest() == PROSPECT_SHA256 and sha256(lock).hexdigest() == SOURCE_LOCK_SHA256,
            "frozen_prospect_or_lock_mismatch")
    return DECODER.decode(lock.decode("ascii"))


def _seek_bytes(stream, offset, length):
    stream.seek(offset)
    raw = stream.read(length)
    require(len(raw) == length, "zip_metadata_length_mismatch")
    return raw


def _authenticate(stream, registered):
    """Return sealed metadata and the one raw deflate byte offset."""
    size, member = registered["archive_bytes"], registered["members"][0]
    md, sh = md5(usedforsecurity=False), sha256()
    count = 0
    while raw := stream.read(CHUNK):
        count += len(raw)
        require(count <= size, "archive_size_mismatch")
        md.update(raw)
        sh.update(raw)
    archive_sha = sh.hexdigest()
    require(count == size and md.hexdigest() == registered["publisher_supplied_md5"] == registered["publisher_computed_md5"],
            "archive_size_or_publisher_md5_mismatch")
    require(registered.get("owner_acquired_archive_sha256") in (None, archive_sha), "archive_owner_sha_mismatch")
    signature, disk, cd_disk, n1, n2, cd_length, cd_offset, comment = EOCD.unpack(
        _seek_bytes(stream, size - EOCD.size, EOCD.size))
    require(signature == b"PK\5\6" and disk == cd_disk == comment == 0 and n1 == n2 == 1
            and cd_length == registered["central_directory_bytes"] and cd_offset + cd_length == size - EOCD.size,
            "single_member_zip_directory_envelope")
    require(sha256(_seek_bytes(stream, cd_offset, cd_length)).hexdigest() == registered["central_directory_sha256"],
            "exact_zip_central_directory_mismatch")
    with ZipFile(stream) as archive:
        info, = archive.infolist()
        kind = stat.S_IFMT(info.external_attr >> 16)
        require(info.filename == info.orig_filename == member["name"] and "/" not in info.filename
                and info.header_offset == 0 and kind in (0, stat.S_IFREG) and not info.flag_bits & ~0x80e
                and info.compress_type == member["method"] == 8 and info.compress_size == member["compressed_bytes"]
                and info.file_size == member["uncompressed_bytes"] and format(info.CRC, "08x") == member["crc32"],
                "exact_zip_member_identity_mismatch")
        signature, _, flags, method, _, _, crc, compressed, expanded, name_len, extra_len = LOCAL.unpack(
            _seek_bytes(stream, info.header_offset, LOCAL.size))
        require(signature == b"PK\3\4" and flags == info.flag_bits and method == info.compress_type
                and name_len == len(info.filename.encode("ascii")) and
                _seek_bytes(stream, LOCAL.size, name_len) == info.filename.encode("ascii"),
                "zip_local_and_central_member_mismatch")
        offset = LOCAL.size + name_len + extra_len
        end = offset + info.compress_size
        observed = crc, compressed, expanded
        expected = info.CRC, info.compress_size, info.file_size
        if flags & 8:
            require(observed in ((0, 0, 0), expected) and cd_offset - end in (12, 16), "zip_data_descriptor_layout")
            descriptor = _seek_bytes(stream, end, cd_offset - end)
            if len(descriptor) == 16:
                require(descriptor.startswith(b"PK\x07\x08"), "zip_data_descriptor_signature")
            require(struct.unpack("<3I", descriptor[-12:]) == expected, "zip_data_descriptor_words")
        else:
            require(observed == expected and end == cd_offset, "zip_member_size_or_padding_mismatch")
    receipt = {"study": SEAL_STUDY, "archive_bytes": size, "archive_sha256": archive_sha,
               "publisher_archive_md5": md.hexdigest(), "central_directory_sha256": registered["central_directory_sha256"],
               "member_compressed_bytes": member["compressed_bytes"], "member_expanded_bytes": member["uncompressed_bytes"],
               "member_crc32": member["crc32"], "member_payload_decoded": False, "model_run": False}
    return receipt, offset


def expanded_chunks(stream, offset, member):
    """Stream a raw deflate member and validate the complete expansion, including EOF."""
    stream.seek(offset)
    remaining = member["compressed_bytes"]
    total, crc = 0, 0
    unpack = zlib.decompressobj(-15)
    while remaining:
        piece = stream.read(min(CHUNK, remaining))
        require(bool(piece), "truncated_compressed_member")
        remaining -= len(piece)
        while piece:
            data = unpack.decompress(piece, min(CHUNK, member["uncompressed_bytes"] - total + 1))
            total += len(data)
            require(total <= member["uncompressed_bytes"] and not unpack.unused_data
                    and (not unpack.eof or remaining == 0), "expanded_member_size_or_tail_mismatch")
            crc = zlib.crc32(data, crc)
            if data:
                yield data
            piece = unpack.unconsumed_tail
    require(unpack.eof and total == member["uncompressed_bytes"] and format(crc, "08x") == member["crc32"],
            "expanded_member_size_or_crc_mismatch")


class _TextStream:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.decoder = codecs.getincrementaldecoder("utf-8")("strict")
        self.text = ""
        self.eof = False

    def extend(self):
        part = next(self.chunks, None)
        self.eof = part is None
        self.text += self.decoder.decode(part or b"", final=self.eof)

    def skip_space(self):
        self.text = self.text.lstrip(JSON_SPACE)
        while not self.text and not self.eof:
            self.extend()
            self.text = self.text.lstrip(JSON_SPACE)

    def record(self):
        while True:
            try:
                document, end = DECODER.raw_decode(self.text)
            except json.JSONDecodeError:
                require(not self.eof, "invalid_or_truncated_array_document")
                self.extend()
                continue
            require(type(document) is dict, "document_envelope_shape")
            self.text = self.text[end:]
            return document


def documents(chunks):
    """Accept an array of objects or one complete JSON object per physical line."""
    source = _TextStream(chunks)
    source.skip_space()
    require(source.text.startswith(("[", "{")), "unverified_native_document_framing")
    if source.text.startswith("["):
        source.text = source.text[1:]
        source.skip_space()
        while not source.text.startswith("]"):
            yield source.record()
            source.skip_space()
            if source.text.startswith("]"):
                break
            require(source.text.startswith(","), "invalid_native_array_separator")
            source.text = source.text[1:]
            source.skip_space()
            require(source.text.startswith("{"), "invalid_native_array_object_boundary")
        source.text = source.text[1:]
        source.skip_space()
        require(source.eof and not source.text, "extra_content_after_native_array")
    else:
        while source.text or not source.eof:
            if "\n" not in source.text and not source.eof:
                source.extend()
                continue
            line, _, source.text = source.text.partition("\n")
            line = line.strip(JSON_SPACE)
            if line:
                document = DECODER.decode(line)
                require(type(document) is dict, "native_line_document_not_object")
                yield document


def _publish(path, result):
    _owner_dir(path.parent)
    require(path.is_absolute() and not os.path.lexists(path), "immutable_output_required")
    data = _safe_json(result)
    with NamedTemporaryFile(dir=path.parent, prefix=".trex-", delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path, follow_symlinks=False)
    return sha256(data).hexdigest()


def _histories(entries):
    found = {}
    for role, file, expected in entries:
        require(role not in found, "duplicate_history_role")
        source = _bound_owner_json(Path(file), expected, HISTORY_BYTE_LIMIT)
        found[role] = load_projection(role, source, expected)
    return found


def execute(args):
    _owner_dir(args.output.parent)
    require(not os.path.lexists(args.output), "immutable_output_required")
    book = _static_book()
    authority = {"prospect_sha256": PROSPECT_SHA256, "source_lock_sha256": SOURCE_LOCK_SHA256,
                 "code_sha256": {name: sha256((ROOT / name).read_bytes()).hexdigest()
                                 for name in ("run_trex_census.py", "trex_census.py", "historical_alias_bridge.py")}}
    registered = book["admitted_sample"]
    require(args.archive.name == registered["archive_name"], "unexpected_original_archive_basename")
    if args.command == "census":
        sealed = _bound_owner_json(args.seal, args.seal_sha256, 8192)
        history = _histories(args.history)
        bridge = load_bridge(legacy_code_dir=args.legacy_code_dir, nq_manifest_dir=args.nq_manifests,
                             ledger_path=args.legacy_history_ledger, ledger_sha256=args.legacy_history_ledger_sha256)
    with owner_file(args.archive, registered["archive_bytes"]) as stream:
        metadata, offset = _authenticate(stream, registered)
        envelope = {**metadata, **authority}
        if args.command == "census":
            require(sealed == envelope, "source_seal_envelope_drift")
            member, = registered["members"]
            limits = book["limits"]
            result = census(documents(expanded_chunks(stream, offset, member)), history, legacy_bridge=bridge,
                            document_count=member["expected_document_envelopes"],
                            triad_min=limits["minimum_structural_triads"],
                            predicate_min=limits["minimum_predicates_with_eight_triads_each"])
    if args.command == "seal":
        return _publish(args.output, envelope)
    return _publish(args.output, {**envelope, "study": STUDY, "archive_seal_sha256": args.seal_sha256,
                                  "member_payload_decoded": True, "source_only": True, "census": result})


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for phase in ("seal", "census"):
        active = commands.add_parser(phase)
        active.add_argument("--archive", type=Path, required=True)
        active.add_argument("--output", type=Path, required=True)
    run = commands.choices["census"]
    run.add_argument("--seal", type=Path, required=True)
    run.add_argument("--seal-sha256", required=True)
    run.add_argument("--history", action="append", nargs=3, default=[], metavar=("ROLE", "OWNER_JSON", "SHA256"))
    run.add_argument("--legacy-code-dir", type=Path, required=True)
    run.add_argument("--nq-manifests", type=Path, required=True)
    run.add_argument("--legacy-history-ledger", type=Path, required=True)
    run.add_argument("--legacy-history-ledger-sha256", required=True)
    args = parser.parse_args()
    try:
        print(execute(args), flush=True)
    except (CensusStop, BridgeError) as exc:
        raise SystemExit(f"T-REx source audit stopped ({exc})") from None
    except (BadZipFile, OSError, UnicodeError, ValueError, struct.error, zlib.error, RecursionError):
        raise SystemExit("T-REx source audit stopped (authenticated_decode_or_io)") from None


if __name__ == "__main__":
    main()
