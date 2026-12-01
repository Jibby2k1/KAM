#!/usr/bin/env python3
"""Acquire only the size-pinned official training file into restricted scratch."""

import hashlib
import json
import os
from pathlib import Path
import urllib.request


BASE = Path(__file__).resolve().parent


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def protocol():
    raw = (BASE / "protocol.json").read_bytes()
    expected = json.loads((BASE / "lock.json").read_bytes())["protocol_sha256"]
    require(sha256(raw) == expected, "protocol changed after lock")
    return json.loads(raw), expected


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    os.umask(0o077)
    plan, commitment = protocol()
    source = plan["publisher"]["release"]
    cap = plan["bounds"]["max_bytes"]
    request = urllib.request.Request(source["url"], headers={
        "Accept-Encoding": "identity", "User-Agent": "KAM-train-source-census/1",
    })
    with urllib.request.build_opener(NoRedirect).open(request, timeout=20) as response:
        length = response.headers.get("Content-Length")
        require(response.geturl() == source["url"] and response.status == 200, "unexpected publisher response")
        require(response.headers.get("Content-Encoding", "identity").lower() == "identity", "unexpected encoding")
        require(length is not None and int(length) == source["bytes"] <= cap, "publisher training byte count changed")
        raw = response.read(int(length) + 1)
        require(len(raw) == int(length), "incomplete publisher training member")
    with (BASE / "train.private.json").open("xb") as f:
        f.write(raw)
    receipt = {
        "protocol_sha256": commitment, "url": source["url"], "revision": source["revision"],
        "member_bytes": len(raw), "member_sha256": sha256(raw),
        "protected_annotation_members_requested": 0,
        "evidence_pages_requested": 0,
    }
    with (BASE / "acquisition-receipt.json").open("x") as f:
        f.write(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print("Verified one publisher training file. No evidence URLs were contacted.")


if __name__ == "__main__":
    main()
