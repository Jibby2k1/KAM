"""Pin index size and SHA-256 from locally verified signed archive envelopes."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
import re

from fetch import FORMAT, PLAN, WORK


def verified_tarballs():
    plan = json.loads(PLAN.read_bytes())
    signature_receipt = WORK / "signature-pins.json"
    signed = json.loads(signature_receipt.read_bytes())
    assert signed["negative_control_tampered_cleartext_rejected"]
    assert len(signed["releases"]) == 18
    assert len({(r["requested_import"], r["codename"]) for r in signed["releases"]}) == 18
    clean = []
    wanted = set(plan["download_limits"]["only_archive_files"]) - {"InRelease"}
    for snapshot in signed["releases"]:
        path = WORK / snapshot["requested_import"] / snapshot["codename"] / "VerifiedRelease"
        data = path.read_bytes()
        assert sha256(data).hexdigest() == snapshot["verified_content_sha256"]
        text = data.decode()
        headers = {}
        checksums = {}
        in_sha256 = False
        for line in text.splitlines():
            if in_sha256 and line.startswith(" "):
                checksum, size, relpath = line.split()
                if relpath in wanted:
                    assert relpath not in checksums and re.fullmatch(r"[0-9a-f]{64}", checksum)
                    checksums[relpath] = {"sha256": checksum, "bytes": int(size)}
                continue
            if not line.startswith(" ") and ":" in line:
                key, value = line.split(":", 1)
                assert key not in headers
                headers[key] = value.strip()
                in_sha256 = key == "SHA256"
        assert set(checksums) == wanted
        assert headers["Origin"] == "Debian" and headers["Codename"] == snapshot["codename"]
        assert set(plan["architectures"]) <= set(headers["Architectures"].split())
        assert plan["component"] in headers["Components"].split()
        capture = datetime.strptime(snapshot["effective_import"], FORMAT).replace(tzinfo=timezone.utc)
        release_date = parsedate_to_datetime(headers["Date"])
        assert release_date <= capture and release_date.utcoffset().total_seconds() == 0
        valid_until = headers.get("Valid-Until")
        if valid_until:
            assert capture <= parsedate_to_datetime(valid_until)
        record = dict(snapshot, signed_release_date=release_date.isoformat(), signed_suite=headers["Suite"],
                      signed_valid_until=valid_until, indexes=checksums)
        clean.append(record)
    actual = sum(index["bytes"] for row in clean for index in row["indexes"].values())
    assert actual < 10_000_000
    return {
        "schema": "kam-debian-verified-index-pins-v1",
        "plan_sha256": sha256(PLAN.read_bytes()).hexdigest(),
        "signature_receipt_sha256": sha256(signature_receipt.read_bytes()).hexdigest(),
        "indexes_bytes": actual,
        "releases": clean,
    }


if __name__ == "__main__":
    result = verified_tarballs()
    (WORK / "signed-index-pins.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Authenticated 54 index SHA-256 declarations for {result['indexes_bytes']:,} compressed bytes.")
