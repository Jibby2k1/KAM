from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlencode, urlsplit


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "plan.json"
WORK = ROOT / "snapshots"
BASE = "https://snapshot.debian.org"
FORMAT = "%Y%m%dT%H%M%SZ"
RECORD = WORK / "source-pins.json"


def get(url, destination, limit):
    assert urlsplit(url).hostname == "snapshot.debian.org"
    temporary = destination.with_suffix(destination.suffix + ".part")
    info = subprocess.run([
        "curl", "--fail", "--silent", "--show-error", "--location", "--max-redirs", "4",
        "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "5", "--max-time", "15",
        "--retry", "1", "--retry-max-time", "25", "--max-filesize", str(limit),
        "-w", "%{url_effective}", "-o", str(temporary), url,
    ], capture_output=True, text=True)
    if info.returncode:
        raise ValueError(f"public metadata request failed ({info.returncode}): {url}")
    effective = urlsplit(info.stdout)
    assert (effective.scheme, effective.hostname) == ("https", "snapshot.debian.org")
    assert temporary.stat().st_size <= limit
    temporary.replace(destination)
    return {"requested_url": url, "effective_url": info.stdout,
            "sha256": sha256(destination.read_bytes()).hexdigest(), "bytes": destination.stat().st_size}


def resolve(requested):
    timestamp = datetime.strptime(requested, FORMAT)
    query = dict(archive="debian", after=(timestamp-timedelta(days=2)).strftime(FORMAT),
                 before=(timestamp+timedelta(seconds=1)).strftime(FORMAT))
    directory = WORK / requested
    directory.mkdir(exist_ok=True)
    result = directory / "timestamp.json"
    pin = get(f"{BASE}/mr/timestamp/?{urlencode(query)}", result, 30_000)
    data = json.loads(result.read_bytes())["result"]["debian"]
    assert sorted(set(data)) == data and all(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", item) for item in data)
    effective_import = max(item for item in data if item <= requested)
    return requested, {"effective_import": effective_import, "timestamp_api": pin}


def release(details):
    requested, effective, codename, limit = details
    directory = WORK / requested / codename
    directory.mkdir(exist_ok=True)
    pin = get(f"{BASE}/archive/debian/{effective}/dists/{codename}/InRelease",
              directory / "InRelease", limit)
    return requested, codename, pin


def release_stage():
    plan = json.loads(PLAN.read_bytes())
    WORK.mkdir(exist_ok=True)
    times = [d for group in plan["plan_time_groups"].values() for d in group]
    with ThreadPoolExecutor(max_workers=plan["download_limits"]["concurrent_gets"]) as workers:
        pins = dict(workers.map(resolve, times))
        assert len({p["effective_import"] for p in pins.values()}) == len(times)
        tasks = [(requested, pins[requested]["effective_import"], codename,
                  plan["download_limits"]["single_release_bytes"])
                 for requested in times for codename in plan["codenames"]]
        for date, codename, pin in workers.map(release, tasks):
            pins[date].setdefault("releases", {})[codename] = pin
    prior = Path("/private/tmp/kam-dec01/debian_revision_source/sid-preflight.InRelease")
    current = WORK / times[0] / "sid" / "InRelease"
    assert prior.read_bytes() == current.read_bytes()
    RECORD.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    print(f"Resolved {len(pins)} unique capture imports and fetched {len(tasks)} InRelease envelopes.")


def index(details):
    requested, codename, effective, relative, size, expected_sha, maxsize = details
    directory = WORK / requested / codename
    safe_name = relative.replace("/", "_")
    assert size <= maxsize
    pin = get(f"{BASE}/archive/debian/{effective}/dists/{codename}/{relative}",
              directory / safe_name, size)
    assert (pin["bytes"], pin["sha256"]) == (size, expected_sha)
    return requested, codename, relative, pin


def index_stage():
    plan = json.loads(PLAN.read_bytes())
    metadata = json.loads((WORK / "signed-index-pins.json").read_bytes())
    paths = set(plan["download_limits"]["only_archive_files"]) - {"InRelease"}
    jobs = []
    for row in metadata["releases"]:
        assert set(row["indexes"]) == paths
        for relative, info in row["indexes"].items():
            jobs.append((row["requested_import"], row["codename"], row["effective_import"],
                         relative, info["bytes"], info["sha256"],
                         plan["download_limits"]["single_archive_index_bytes"]))
    observed = {}
    with ThreadPoolExecutor(max_workers=plan["download_limits"]["concurrent_gets"]) as workers:
        for date, code, relative, pin in workers.map(index, jobs):
            observed.setdefault(date, {}).setdefault(code, {})[relative] = pin
    (WORK / "imm-receipts.json").write_text(json.dumps(observed, indent=2, sort_keys=True) + "\n")
    print(f"Verified signed size and SHA-256 for {len(jobs)} metadata indexes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["releases", "indexes"])
    stage = parser.parse_args().stage
    if stage == "releases":
        release_stage()
    else:
        index_stage()
