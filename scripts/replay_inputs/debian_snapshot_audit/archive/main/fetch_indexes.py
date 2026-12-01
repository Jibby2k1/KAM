"""Download signed main index content in chunks under a hard byte ledger."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

from fetch_release import BASE, PLAN, PLAN_SHA256, ROOT, WORK

CACHE = ROOT / "indexes"
LEDGER = ROOT / "bounded-fetch-ledger.json"
ROUTE = re.compile(r"/archive/debian/[0-9]{8}T[0-9]{6}Z/dists/(?:sid|trixie)/main/(?:binary-amd64/Packages|source/Sources)\.xz")


def file_hash(path):
    with path.open("rb") as file:
        result = sha256()
        for data in iter(lambda: file.read(1024 * 1024), b""):
            result.update(data)
        return result.hexdigest()


def download(job):
    digest, size, url = job
    parsed = urlsplit(url)
    assert url.startswith(BASE + "/") and ROUTE.fullmatch(parsed.path) and not parsed.query
    part = CACHE / (digest + ".part")
    result = subprocess.run([
        "curl", "--fail", "--silent", "--show-error", "--location", "--max-redirs", "4",
        "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "6", "--max-time", "40",
        "--max-filesize", str(size), "-w", "%{url_effective}", "-o", str(part), url,
    ], capture_output=True, text=True)
    if result.returncode:
        return digest, {"ok": False, "exit": result.returncode}
    final = urlsplit(result.stdout)
    assert (final.scheme, final.hostname) == ("https", "snapshot.debian.org")
    assert part.stat().st_size == size and file_hash(part) == digest
    part.replace(CACHE / (digest + ".xz"))
    return digest, {"ok": True, "effective_url": result.stdout}


def save(record):
    temp = LEDGER.with_suffix(".part")
    temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    temp.replace(LEDGER)


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("stage", choices=("early", "full"))
    options.add_argument("--max-chunk-bytes", type=int, default=160_000_000)
    args = options.parse_args()
    CACHE.mkdir(exist_ok=True)
    path = WORK / "signed-budget.json"
    manifest = json.loads(path.read_bytes())
    assert manifest["plan_sha256"] == PLAN_SHA256 and manifest["budget_passed"]
    cap = PLAN["budget"]["max_compressed_bytes"]
    assert manifest["unique_compressed_bytes"] <= cap == manifest["compressed_budget_bytes"]
    if args.stage == "full":
        early_receipt = ROOT / "early-qualification.json"
        assert json.loads(early_receipt.read_bytes())["early_stop_passed"]
    latest = sorted(PLAN["plan_time_groups"]["evaluation"][:PLAN["early_chunk"]["evaluation_first_snapshots"]])
    load_dates = set(latest) if args.stage == "early" else {
        capture for phase in PLAN["plan_time_groups"].values() for capture in phase
    }
    required = {pin["sha256"] for row in manifest["releases"] if row["requested_import"] in load_dates
                for pin in row["indexes"].values()}
    manifest_sha = file_hash(path)
    ledger = json.loads(LEDGER.read_bytes()) if LEDGER.exists() else {
        "signed_budget_sha256": manifest_sha, "reserved_transfer_bytes": 0, "attempts": [], "verified": {},
    }
    assert ledger["signed_budget_sha256"] == manifest_sha
    remaining = sorted(required - set(ledger["verified"]))
    total = 0
    batch = []
    for digest in remaining:
        entry = manifest["indexes_by_sha256"][digest]
        attempted = [p for p in ledger["attempts"] if p["sha256"] == digest]
        if total + entry["bytes"] > args.max_chunk_bytes:
            continue
        if len(attempted) > 2:
            continue
        chosen = entry["urls"][len(attempted) % len(entry["urls"])]
        batch.append((digest, entry["bytes"], chosen))
        total += entry["bytes"]
    if remaining:
        assert batch, "scheduled retrieval exhausted limits or retries"
    ledger["reserved_transfer_bytes"] += total
    assert ledger["reserved_transfer_bytes"] <= cap, "reserved transfer bytes would exceed the hard cap"
    ledger["attempts"].extend({"sha256": digest, "reserved_bytes": size, "url": url} for digest, size, url in batch)
    if batch:
        save(ledger)
        attempts = {a["sha256"]: a for a in ledger["attempts"][-len(batch):]}
        with ThreadPoolExecutor(max_workers=PLAN["budget"]["concurrent_requests"]) as worker:
            for digest, row in worker.map(download, batch):
                attempts[digest].update(row)
                if row["ok"]:
                    ledger["verified"][digest] = row
        save(ledger)
    outstanding = required - set(ledger["verified"])
    print(json.dumps({
        "stage": args.stage, "required_unique": len(required), "remaining_unique": len(outstanding),
        "global_verified_unique": len(ledger["verified"]),
        "this_chunk_signed_bytes": total,
        "cumulative_reserved_transfer_bytes": ledger["reserved_transfer_bytes"],
        "network_failures_in_batch": sum(not a.get("ok", False) for a in ledger["attempts"][-len(batch):]) if batch else 0,
    }, indent=2))


if __name__ == "__main__":
    main()
