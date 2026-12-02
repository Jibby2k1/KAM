"""Plan or inspect already authorized ContractNLI single-member ZIP ranges, offline."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from scope import (ARCHIVE_BYTES, ARCHIVE_URL, ETAG, EXPANDED_LIMIT, FOOTER_BYTES, FOOTER_PIN,
                   MEMBERS, PROTOCOL, STUDY, TRANSFER_LIMIT, bounded_read, canonical_held_plan, check_dev_authority,
                   digest, documented, exclusive_write, json_bytes, parse_json, reject_unless)


@dataclass(frozen=True)
class Archive:
    url: str = ARCHIVE_URL
    total: int = ARCHIVE_BYTES
    etag: str = ETAG
    suffix_bytes: int = FOOTER_BYTES
    suffix_pin: str = FOOTER_PIN
    transfer_limit: int = TRANSFER_LIMIT
    expanded_limit: int = EXPANDED_LIMIT


def plan_member(footer, role, cfg=Archive()):
    reject_unless(role in MEMBERS, "unsupported_member_role")
    reject_unless(len(footer) == cfg.suffix_bytes and digest(footer) == cfg.suffix_pin,
                  "official_footer_pin")
    from_offset = cfg.total - len(footer)
    reject_unless(from_offset >= 0, "archive_geometry")
    with TemporaryFile() as sparse:
        sparse.seek(from_offset)
        sparse.write(footer)
        with ZipFile(sparse) as archive:
            infos = archive.infolist()
            expected = [item for item in infos if item.filename == MEMBERS[role]]
            reject_unless(len(expected) == 1 and archive.start_dir >= from_offset,
                          "archive_member_or_directory")
            item = expected[0]
            cutoff = min([other.header_offset for other in infos
                          if other.header_offset > item.header_offset] + [archive.start_dir])
            start, length = item.header_offset, cutoff - item.header_offset
            reject_unless(sum(other.header_offset == start for other in infos) == 1
                          and 0 <= start < cutoff <= from_offset
                          and 30 + item.compress_size <= length <= cfg.transfer_limit
                          and length - item.compress_size <= 4096
                          and 0 < item.file_size <= cfg.expanded_limit
                          and item.compress_type in {ZIP_STORED, ZIP_DEFLATED}
                          and item.flag_bits & 1 == 0,
                          "archive_member_geometry")
            return {
                "study": STUDY, "protocol_sha256": PROTOCOL, "role": role,
                "url": cfg.url, "expected_etag": cfg.etag, "archive_bytes": cfg.total,
                "footer_sha256": cfg.suffix_pin, "member_name": item.filename,
                "first_byte": start, "last_byte": cutoff - 1, "range_bytes": length,
                "compressed_bytes": item.compress_size, "decoded_bytes": item.file_size,
                "member_crc32": item.CRC,
            }


def check_response(plan, header, reply):
    start, end, total = (plan[field] for field in ("first_byte", "last_byte", "archive_bytes"))
    expected = {
        "status": 206, "url": plan["url"], "etag": plan["expected_etag"],
        "content_range": f"bytes {start}-{end}/{total}", "content_length": plan["range_bytes"],
        "content_encoding": "identity", "body_sha256": digest(reply),
    }
    reject_unless(header == expected and len(reply) == plan["range_bytes"],
                  "transport_response_not_exact_206_range")


def decode_member(footer, raw, headers, role, cfg=Archive()):
    plan = plan_member(footer, role, cfg)
    check_response(plan, headers, raw)
    with TemporaryFile() as sparse:
        sparse.seek(cfg.total - len(footer))
        sparse.write(footer)
        sparse.seek(plan["first_byte"])
        sparse.write(raw)
        with ZipFile(sparse) as archive, archive.open(plan["member_name"], "r") as decoded:
            output = decoded.read(plan["decoded_bytes"] + 1)
            reject_unless(len(output) == plan["decoded_bytes"] and not decoded.read(1),
                          "archive_decoded_length")
    return output, {**plan, "http_206_and_crc_verified": True, "decoded_sha256": digest(output),
                    "response_body_sha256": digest(raw)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "extract"))
    parser.add_argument("role", choices=("test",))
    parser.add_argument("--footer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--range-file", type=Path)
    parser.add_argument("--response-receipt", type=Path)
    parser.add_argument("--response-receipt-sha256")
    parser.add_argument("--member-receipt", type=Path)
    parser.add_argument("--dev-directory", type=Path)
    parser.add_argument("--dev-verifier", type=Path)
    parser.add_argument("--dev-verifier-sha256")
    args = parser.parse_args()
    documented()
    if args.role == "test":
        reject_unless(args.dev_directory and args.dev_verifier and args.dev_verifier_sha256,
                      "independent_dev_authority_required")
        check_dev_authority(args.dev_directory, args.dev_verifier, args.dev_verifier_sha256)
    footer = bounded_read(args.footer, FOOTER_BYTES, FOOTER_PIN)
    plan = plan_member(footer, args.role)
    expected = canonical_held_plan()
    parent = {key: expected[key] for key in
              ("parent_v3_dev_aggregate_sha256", "parent_v3_dev_verifier_sha256")}
    reject_unless({**plan, **parent} == expected, "exact_inherited_test_member_range")
    if args.action == "plan":
        exclusive_write(args.output, json_bytes(expected))
        return
    reject_unless(args.range_file and args.response_receipt and args.response_receipt_sha256
                  and args.member_receipt, "two_attested_range_inputs_and_receipt_required")
    header = parse_json(bounded_read(args.response_receipt, 32_000, args.response_receipt_sha256))
    response = bounded_read(args.range_file, plan["range_bytes"])
    member, receipt = decode_member(footer, response, header, args.role)
    exclusive_write(args.output, member)
    exclusive_write(args.member_receipt, json_bytes({**receipt, **parent}))


if __name__ == "__main__":
    main()
