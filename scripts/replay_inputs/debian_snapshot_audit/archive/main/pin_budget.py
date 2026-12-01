"""Verify signed historical release clocks and compute a deduplicated main-index budget."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from urllib.parse import urlsplit
import json
import re

from fetch_release import BASE, FORMAT, PLAN, PLAN_SHA256, WORK


def main():
    path = WORK / "signature-pins.json"
    signature = json.loads(path.read_bytes())
    assert signature["module_sha256"] == PLAN["auth_pins"]["verifier_module_sha256"]
    assert signature["negative_control_tampered_cleartext_rejected"]
    assert len(signature["releases"]) == 2 * PLAN["budget"]["min_release_dates"]
    captures = [(row["requested_import"], row["codename"]) for row in signature["releases"]]
    assert len(set(captures)) == len(captures)
    wanted = set(PLAN["index_paths"])
    clean, unique = [], {}
    for row in signature["releases"]:
        data = (WORK / row["requested_import"] / row["codename"] / "VerifiedRelease").read_bytes()
        assert sha256(data).hexdigest() == row["verified_content_sha256"]
        hashes = {}
        header = {}
        mode = False
        for line in data.decode().splitlines():
            if mode and line.startswith(" "):
                digest, size, filename = line.split()
                if filename in wanted:
                    assert filename not in hashes and re.fullmatch(r"[0-9a-f]{64}", digest)
                    hashes[filename] = {"bytes": int(size), "sha256": digest}
                continue
            if not line.startswith(" ") and ":" in line:
                key, value = line.split(":", 1)
                assert key not in header
                header[key] = value.strip()
                mode = key == "SHA256"
        assert set(hashes) == wanted
        assert header["Origin"] == "Debian" and header["Codename"] == row["codename"]
        assert "amd64" in header["Architectures"].split() and "main" in header["Components"].split()
        capture = datetime.strptime(row["effective_import"], FORMAT).replace(tzinfo=timezone.utc)
        released = parsedate_to_datetime(header["Date"])
        assert released.utcoffset() == timezone.utc.utcoffset(released) and released <= capture
        if "Valid-Until" in header:
            assert capture <= parsedate_to_datetime(header["Valid-Until"])
        for filename, pin in hashes.items():
            url = f'{BASE}/archive/debian/{row["effective_import"]}/dists/{row["codename"]}/{filename}'
            entry = unique.setdefault(pin["sha256"], {"bytes": pin["bytes"], "urls": []})
            assert 0 < entry["bytes"] == pin["bytes"] < 25_000_000
            entry["urls"].append(url)
        clean.append(dict(row, indexes=hashes, signed_release_date=released.isoformat(),
                          signed_valid_until=header.get("Valid-Until")))
    periods = [capture for group in PLAN["plan_time_groups"].values() for capture in group]
    by_key = {(row["requested_import"], row["codename"]): row for row in clean}
    for code in PLAN["codenames"]:
        dates = [by_key[time, code]["signed_release_date"] for time in periods]
        assert dates == sorted(dates)
        if code == PLAN["target_codename"]:
            assert len(set(dates)) == len(dates)
    for time in periods:
        assert len({by_key[time, code]["effective_import"] for code in PLAN["codenames"]}) == 1
    effective = [by_key[time, "sid"]["effective_import"] for time in periods]
    assert effective == sorted(set(effective))
    cap = PLAN["budget"]["max_compressed_bytes"]
    size = sum(record["bytes"] for record in unique.values())
    first5 = set(PLAN["plan_time_groups"]["evaluation"][:PLAN["early_chunk"]["evaluation_first_snapshots"]])
    early_unique = {pin["sha256"] for row in clean if row["requested_import"] in first5
                    for pin in row["indexes"].values()}
    assert all(urlsplit(url).hostname == "snapshot.debian.org" for row in unique.values() for url in row["urls"])
    result = {
        "protocol": PLAN["protocol"] + "-signed-budget",
        "plan_sha256": PLAN_SHA256,
        "signature_receipt_sha256": sha256(path.read_bytes()).hexdigest(),
        "authenticated_release_envelopes": len(clean),
        "declared_indexes": 2 * len(clean),
        "unique_sha256_indexes": len(unique),
        "unique_compressed_bytes": size,
        "compressed_budget_bytes": cap,
        "budget_passed": size <= cap,
        "early_eval_chunk_unique_bytes": sum(unique[digest]["bytes"] for digest in early_unique),
        "releases": clean,
        "indexes_by_sha256": unique,
    }
    (WORK / "signed-budget.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in (
        "authenticated_release_envelopes", "declared_indexes", "unique_sha256_indexes",
        "unique_compressed_bytes", "compressed_budget_bytes", "budget_passed", "early_eval_chunk_unique_bytes",
    )},indent=2))


if __name__ == "__main__":
    main()
