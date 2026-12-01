"""Fetch bounded public timestamp and InRelease metadata for the frozen main audit."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
from urllib.parse import urlencode, urlsplit


ROOT = Path(__file__).resolve().parent
PLAN_PATH = ROOT / "plan.json"
PLAN_SHA256 = "7c7cc9ba1efa5fcefebeefcec64a17080c76ede594dcc4b4f7bc091420e2a325"
assert sha256(PLAN_PATH.read_bytes()).hexdigest() == PLAN_SHA256
PLAN = json.loads(PLAN_PATH.read_bytes())
WORK = ROOT / "snapshots"
BASE = "https://snapshot.debian.org"
FORMAT = "%Y%m%dT%H%M%SZ"


def public_get(url, destination, max_bytes, seconds):
    assert urlsplit(url).hostname == "snapshot.debian.org" and url.startswith(BASE + "/")
    temporary = destination.with_suffix(destination.suffix + ".part")
    result = subprocess.run([
        "curl", "--fail", "--silent", "--show-error", "--location", "--max-redirs", "4",
        "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "6", "--max-time", str(seconds),
        "--max-filesize", str(max_bytes), "-w", "%{url_effective}", "-o", str(temporary), url,
    ], capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"snapshot request error {result.returncode}: {url}")
    final = urlsplit(result.stdout)
    assert (final.scheme, final.hostname) == ("https", "snapshot.debian.org")
    raw = temporary.read_bytes()
    assert len(raw) <= max_bytes
    temporary.replace(destination)
    return {"requested_url": url, "effective_url": result.stdout, "sha256": sha256(raw).hexdigest(),
            "bytes": len(raw)}


def resolve(requested):
    time = datetime.strptime(requested, FORMAT)
    dates = dict(archive="debian", after=(time - timedelta(days=2)).strftime(FORMAT),
                 before=(time + timedelta(seconds=1)).strftime(FORMAT))
    target = WORK / requested
    target.mkdir(exist_ok=True)
    path = target / "timestamp.json"
    source = public_get(f"{BASE}/mr/timestamp/?{urlencode(dates)}", path, 30000, 15)
    imports = json.loads(path.read_bytes())["result"]["debian"]
    assert imports == sorted(set(imports)) and all(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", item) for item in imports)
    return requested, {"effective_import": max(item for item in imports if item <= requested), "timestamp_api": source}


def release(task):
    requested, effective, codename = task
    target = WORK / requested / codename
    target.mkdir(exist_ok=True)
    url = f"{BASE}/archive/debian/{effective}/dists/{codename}/InRelease"
    for attempt in range(2):
        try:
            result = public_get(url, target / "InRelease", PLAN["budget"]["single_release_max_bytes"], 15)
            return requested, codename, result
        except ValueError:
            if attempt:
                raise


def main():
    WORK.mkdir(exist_ok=True)
    requested = [date for group in PLAN["plan_time_groups"].values() for date in group]
    with ThreadPoolExecutor(max_workers=PLAN["budget"]["concurrent_requests"]) as group:
        pins = dict(group.map(resolve, requested))
        imports = [pins[key]["effective_import"] for key in requested]
        assert imports == sorted(set(imports)) and len(imports) == PLAN["budget"]["min_release_dates"]
        work = [(key, pins[key]["effective_import"], codename) for key in requested for codename in PLAN["codenames"]]
        for key, code, pin in group.map(release, work):
            pins[key].setdefault("releases", {})[code] = pin
    path = WORK / "source-pins.json"
    path.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    print(f"Resolved {len(pins)} disjoint requested capture imports and fetched {len(work)} InRelease files.")


if __name__ == "__main__":
    main()
