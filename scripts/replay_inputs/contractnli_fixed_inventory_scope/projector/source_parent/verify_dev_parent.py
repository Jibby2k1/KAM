"""Verify the exact three safe v1 dev transport receipts without opening native bytes."""
from argparse import ArgumentParser
from pathlib import Path

from scope import (ARCHIVE_BYTES, ARCHIVE_URL, ETAG, FOOTER_PIN, MEMBERS, PARENT_PROTOCOL,
                   PARENT_STUDY, V2_PROTOCOL, V2_STUDY, bounded_read, documented, exclusive_write, json_bytes,
                   parse_json, reject_unless)

PINS = {
    "dev-range-plan.safe.json": "b6e9efd98e2f7a9e8a457f125b6903d4af54962a379200caaed6eebba608db2c",
    "dev-response.safe.json": "697587ebc1ebf69897c9226722f704da177142350901bba0d21f21cdcc3c54d3",
    "dev-member.safe.json": "927e1cbb4f6fe81af425a780571e7b2289aae1003a563574ba68e0df785f1093",
}
BODY = "3357220f07cb6cd90563639c014b0a15163fab608c1ae133bced0ca6c6d2392e"
DECODED = "310af7d661d2ab50ee3700169cef524c75f39fb296bbf5a515c229eb0f42e68e"


def expected_plan():
    return {
        "study": PARENT_STUDY, "protocol_sha256": PARENT_PROTOCOL, "role": "dev",
        "url": ARCHIVE_URL, "archive_bytes": ARCHIVE_BYTES, "footer_sha256": FOOTER_PIN,
        "expected_etag": ETAG, "member_name": MEMBERS["dev"], "first_byte": 509_146,
        "last_byte": 773_553, "range_bytes": 264_408, "compressed_bytes": 264_329,
        "decoded_bytes": 1_183_107, "member_crc32": 3_915_854_428,
    }


def expected_header():
    p = expected_plan()
    return {
        "body_sha256": BODY, "content_encoding": "identity", "content_length": p["range_bytes"],
        "content_range": f"bytes {p['first_byte']}-{p['last_byte']}/{p['archive_bytes']}",
        "etag": ETAG, "status": 206, "url": ARCHIVE_URL,
    }


def expected_member():
    return {
        **expected_plan(), "http_206_and_crc_verified": True, "decoded_sha256": DECODED,
        "response_body_sha256": BODY,
    }


def expected_bridge():
    return {
        "study": V2_STUDY, "protocol_sha256": V2_PROTOCOL, "role": "dev",
        "parent_study": PARENT_STUDY, "parent_protocol_sha256": PARENT_PROTOCOL,
        "parent_receipt_sha256": PINS, "verified_v1_dev_member": expected_member(),
        "parent_stage_verified_from_safe_receipts_only": True,
    }


def verify_parent(directory):
    plan, header, member = (parse_json(bounded_read(directory / name, 32_000, pin))
                            for name, pin in PINS.items())
    reject_unless(plan == expected_plan() and header == expected_header() and member == expected_member(),
                  "v1_dev_transport_envelope")
    return expected_bridge()


def authenticate_bridge(value):
    reject_unless(value == expected_bridge(), "explicit_v1_dev_transport_bridge_required")
    return value["verified_v1_dev_member"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--v1-safe-receipts-directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    documented()
    exclusive_write(args.output, json_bytes(verify_parent(args.v1_safe_receipts_directory)))
