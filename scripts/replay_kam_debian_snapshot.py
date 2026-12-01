#!/usr/bin/env python3
"""Replay the signed Debian archive and fit/development audit in new private scratch."""

from __future__ import annotations

import argparse
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256, sha512
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from urllib.parse import urlsplit


REPO = Path(__file__).resolve().parents[1]
BUNDLE = Path(__file__).resolve().parent / "replay_inputs/debian_snapshot_audit"
PINS_SHA256 = "024fedf386c80536089a363d81e891d34acc6fcccaccffc97c7a540dedd80799"
TIMESTAMP = re.compile(r"[0-9]{8}T[0-9]{6}Z")
DEBIAN = "https://snapshot.debian.org"
MAIN_PATHS = ("main/binary-amd64/Packages.xz", "main/source/Sources.xz")


def hash_file(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def json_body(data, *, compact=False):
    style = {"separators": (",", ":")} if compact else {"indent": 2}
    return (json.dumps(data, sort_keys=True, **style) + "\n").encode("ascii")


def read_json(path):
    return json.loads(path.read_bytes())


def same_fields(actual, expected, *fields):
    for key in fields:
        if actual[key] != expected[key]:
            raise ValueError(f"replay disagrees with the registered {key}")


def pinned_json(path, digest):
    if hash_file(path) != digest:
        raise ValueError(f"unexpected public receipt digest for {path.name}")
    return read_json(path)


def official_file(url, destination, limit):
    target_host = urlsplit(url).hostname
    if target_host not in {"snapshot.debian.org", "ftp-master.debian.org", "registry.npmjs.org"}:
        raise ValueError("unexpected public source host")
    partial = destination.with_suffix(destination.suffix + ".part")
    call = subprocess.run([
        "curl", "--fail", "--silent", "--show-error", "--location", "--max-redirs", "4",
        "--proto", "=https", "--proto-redir", "=https", "--connect-timeout", "6", "--max-time", "35",
        "--max-filesize", str(limit), "-o", str(partial), "-w", "%{url_effective}", url,
    ], capture_output=True, text=True)
    final = urlsplit(call.stdout)
    if call.returncode or (final.scheme, final.hostname) != ("https", target_host):
        raise RuntimeError(f"official source request failed ({call.returncode}) at {url}")
    if partial.stat().st_size > limit:
        raise ValueError("official source response exceeded its byte limit")
    partial.replace(destination)


def seed(cache, destination, digest, size=None):
    original = cache.resolve(strict=True)
    if size is not None and original.stat().st_size != size:
        raise ValueError(f"unexpected cached size for {cache.name}")
    if hash_file(original) != digest:
        raise ValueError(f"unexpected cached digest for {cache.name}")
    destination.symlink_to(original)


def restore_archive(out, archive):
    for name, digest in archive.items():
        source = BUNDLE / "archive" / name
        if hash_file(source) != digest:
            raise ValueError(f"archived program mismatch for {name}")
        destination = out / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        raw = source.read_bytes()
        if name in {"main/audit_main.py", "main/audit_main_early.py"}:
            old = b'PILOT = Path("/private/tmp/kam-debian-revision-pilot")'
            assert raw.count(old) == 1
            raw = raw.replace(old, f"PILOT = Path({str(out / 'pilot')!r})".encode())
        if name == "materialization/materialize.py":
            old = b'MAIN = Path("/private/tmp/kam-debian-main-expansion")'
            assert raw.count(old) == 1
            raw = raw.replace(old, f"MAIN = Path({str(out / 'main')!r})".encode())
        destination.write_bytes(raw)


def restore_verifier(work, keys, dependency, cache):
    archive_keys = work / "keys"
    archive_keys.mkdir()
    for name, entry in sorted(keys.items()):
        if not re.fullmatch(r"(?:archive-key-(?:11|12|13)|release-13)\.asc", name):
            raise ValueError("unexpected archived key name")
        path = archive_keys / name
        if cache:
            seed(cache / "keys" / name, path, entry["sha256"])
        else:
            official_file(f"https://ftp-master.debian.org/keys/{name}", path, 50_000)
            if hash_file(path) != entry["sha256"]:
                raise ValueError(f"published archive key bytes changed for {name}")
    module = work / "openpgp.min.mjs"
    if cache:
        seed(cache / module.name, module, dependency["module_sha256"])
        return
    package = work / "openpgp-release.tgz"
    official_file(dependency["official_release"], package, 6_500_000)
    raw = package.read_bytes()
    value = "sha512-" + b64encode(sha512(raw).digest()).decode("ascii")
    if value != dependency["registry_integrity"]:
        raise ValueError("OpenPGP release integrity mismatch")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        component = archive.getmember("package/dist/node/openpgp.min.mjs")
        assert component.isfile() and component.size < 3_000_000
        with archive.extractfile(component) as item:
            module.write_bytes(item.read())
    if hash_file(module) != dependency["module_sha256"]:
        raise ValueError("OpenPGP module digest mismatch")


def restore_envelopes(work, release_pins, cache):
    snapshots = work / "snapshots"
    snapshots.mkdir()
    duplicates = {}
    requests = {}
    for release in release_pins:
        requested, capture, code = (release[k] for k in ("requested_import", "effective_import", "codename"))
        if not TIMESTAMP.fullmatch(requested) or not TIMESTAMP.fullmatch(capture) or code not in {"sid", "trixie"}:
            raise ValueError("unexpected pinned archive identity")
        digest = release["inrelease_sha256"]
        path = snapshots / requested / code / "InRelease"
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{DEBIAN}/archive/debian/{capture}/dists/{code}/InRelease"
        duplicates.setdefault(digest, []).append((url, path, requested, code))
        entry = requests.setdefault(requested, {"effective_import": capture, "releases": {}})
        assert entry["effective_import"] == capture and code not in entry["releases"]
        entry["releases"][code] = {"sha256": digest, "requested_url": url}

    def retrieve(group):
        digest, occurrences = group
        url, path, requested, code = occurrences[0]
        if cache:
            seed(cache / "snapshots" / requested / code / "InRelease", path, digest)
        else:
            official_file(url, path, 400_000)
            if hash_file(path) != digest:
                raise ValueError("signed InRelease digest mismatch")
        for _, copy, _, _ in occurrences[1:]:
            copy.symlink_to(path)

    with ThreadPoolExecutor(max_workers=4) as workers:
        for _ in workers.map(retrieve, duplicates.items()):
            pass
    pin = snapshots / "source-pins.json"
    pin.write_bytes(json_body(requests))


def execute(program, *args, log_root):
    runner = "node" if program.suffix == ".mjs" else sys.executable
    invocation = [runner]
    if runner != "node":
        invocation.append("-B")
    invocation += [str(program), *map(str, args)]
    log = log_root / (program.stem + ".log")
    print(f"Running {program.name}", flush=True)
    with log.open("ab") as stream:
        result = subprocess.run(invocation, cwd=program.parent, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{program.name} failed. Inspect its private replay log at {log}")


def authenticate(work, expected, dependency, cache, logs, pilot):
    key = "authentication" if pilot else "authentication_and_acquisition"
    known = expected[key]
    pin_field = "signed_release_and_index_pins" if pilot else "capture_import_and_signed_release_pins"
    reference = known[pin_field]
    restore_verifier(work, known["archive_signing_key_pins"], dependency, cache)
    restore_envelopes(work, reference, cache)
    execute(work / "verify_signatures.mjs", log_root=logs)
    program = "pin_indexes.py" if pilot else "pin_budget.py"
    execute(work / program, log_root=logs)
    manifest_file = work / "snapshots" / ("signed-index-pins.json" if pilot else "signed-budget.json")
    manifest = read_json(manifest_file)
    order = lambda row: (row["requested_import"], row["codename"])
    if sorted(manifest["releases"], key=order) != sorted(reference, key=order):
        raise ValueError("authenticated import, release clock, signature or signed index pins disagreed")
    if not pilot:
        same_fields(
            manifest, known, "authenticated_release_envelopes", "declared_indexes", "unique_sha256_indexes",
            "unique_compressed_bytes", "compressed_budget_bytes", "budget_passed", "early_eval_chunk_unique_bytes",
        )
    return manifest_file, manifest


def pilot_replay(work, expected, manifest, cache, logs):
    if cache:
        metadata = {}
        for row in manifest["releases"]:
            capture, code = row["requested_import"], row["codename"]
            directory = work / "snapshots" / capture / code
            for key, credentials in row["indexes"].items():
                file = key.replace("/", "_")
                seed(cache / "snapshots" / capture / code / file, directory / file,
                     credentials["sha256"], credentials["bytes"])
            metadata.setdefault(capture, {})[code] = row["indexes"]
        (work / "snapshots/imm-receipts.json").write_bytes(json_body(metadata))
    else:
        execute(work / "fetch.py", "indexes", log_root=logs)
    execute(work / "audit.py", log_root=logs)
    actual = read_json(work / "pilot-qualification.json")
    same_fields(actual, expected, "counts", "cohorts", "gates", "plan_sha256")


def index_stage(work, file, manifest, cache, stage, logs):
    ledger_path = work / "bounded-fetch-ledger.json"
    if cache:
        if stage == "early":
            plan = read_json(work / "plan.json")
            head = plan["plan_time_groups"]["evaluation"][:plan["early_chunk"]["evaluation_first_snapshots"]]
            required = {pin["sha256"] for row in manifest["releases"] if row["requested_import"] in head
                        for pin in row["indexes"].values()}
        else:
            assert read_json(work / "early-qualification.json")["early_stop_passed"]
            required = set(manifest["indexes_by_sha256"])
        ledger = read_json(ledger_path) if ledger_path.exists() else {
            "signed_budget_sha256": hash_file(file), "reserved_transfer_bytes": 0,
            "attempts": [], "verified": {},
        }
        directory = work / "indexes"
        directory.mkdir(exist_ok=True)
        for digest in sorted(required - set(ledger["verified"])):
            row = manifest["indexes_by_sha256"][digest]
            name = digest + ".xz"
            seed(cache / "indexes" / name, directory / name, digest, row["bytes"])
            ledger["verified"][digest] = {"ok": True, "verified_read_only_cache": True}
        ledger_path.write_bytes(json_body(ledger))
        return
    if stage == "early":
        execute(work / "fetch_indexes.py", stage, log_root=logs)
        ledger = read_json(ledger_path)
        original = read_json(work / "plan.json")
        captures = original["plan_time_groups"]["evaluation"][:original["early_chunk"]["evaluation_first_snapshots"]]
        required = {pin["sha256"] for row in manifest["releases"] if row["requested_import"] in captures
                    for pin in row["indexes"].values()}
    else:
        required = set(manifest["indexes_by_sha256"])
        ledger = read_json(ledger_path)
    for _ in range(8):
        if required <= set(ledger["verified"]):
            return
        execute(work / "fetch_indexes.py", stage, log_root=logs)
        ledger = read_json(ledger_path)
    raise RuntimeError("eligible signed index retrieval did not finish within the fixed chunk count")


def compare_materialization(out, published, expected_main, logs):
    work = out / "main"
    material = out / "materialization"
    material_path = out / "fit-development"
    for field, name in (("complete_source_qualification", "main-qualification.json"),
                        ("group_unique_witness_sensitivity", "group-unique-witness.json")):
        path = work / name
        shutil.copyfile(path, work / ("replayed-" + name))
        registered = json_body(expected_main[field])
        assert sha256(registered).hexdigest() == expected_main["immutable_evidence_sha256"][name]
        path.write_bytes(registered)
    execute(material / "materialize.py", material_path, log_root=logs)
    execute(material / "readback.py", material_path, log_root=logs)
    actual = read_json(material_path / "aggregate-receipt.json")
    expected = published["materialization"]
    same_fields(actual, expected, "plan_sha256", "gates", "source_component_protection",
                "registered_source_receipt_sha256", "registered_source_group_witness_sha256")
    for phase in ("fit", "development"):
        fields = tuple(k for k in expected["cohorts"][phase] if k not in {"input_receipt_sha256", "oracle_receipt_sha256"})
        same_fields(actual["cohorts"][phase], expected["cohorts"][phase], *fields)
        for role in ("inputs", "oracles"):
            reference = published["serialized_stream_commitments"][f"{phase}_{role}"]
            checksum = sha256()
            records = 0
            with gzip.open(material_path / f"{phase}-{role}.jsonl.gz", "rb") as stream:
                for line in stream:
                    checksum.update(line)
                    records += 1
            if (checksum.hexdigest(), records) != (reference["canonical_jsonl_sha256"], reference["records"]):
                raise ValueError(f"canonical {phase} {role} stream mismatch")
    readback = read_json(material_path / "readback-receipt.json")
    same_fields(readback, published["independent_readback"], "cohorts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path, help="new output directory under a private scratch root")
    parser.add_argument("--through", choices=("pilot", "authentication", "early", "source", "materialization"),
                        default="authentication")
    parser.add_argument("--cache-root", type=Path, help="optional read-only cache with the original replay layout")
    args = parser.parse_args()
    out = args.scratch.resolve()
    cache = args.cache_root.resolve(strict=True) if args.cache_root else None
    if out == REPO or REPO in out.parents:
        raise ValueError("choose private scratch outside the repository")
    os.umask(0o077)
    out.mkdir(mode=0o700)
    logs = out / "logs"
    logs.mkdir()
    pins = pinned_json(BUNDLE / "pins.json", PINS_SHA256)
    expected = {
        key: pinned_json(REPO / value["path"], value["sha256"])
        for key, value in pins["expected_public_receipts"].items()
    }
    restore_archive(out, pins["archive_script_sha256"])
    pilot = args.through == "pilot"
    work = out / ("pilot" if pilot else "main")
    reference = expected["pilot" if pilot else "main"]
    manifest, signed = authenticate(work, reference, pins["openpgp_js"], cache, logs, pilot)
    if pilot:
        pilot_replay(work, reference, signed, cache, logs)
    if args.through in ("early", "source", "materialization"):
        index_stage(work, manifest, signed, cache, "early", logs)
        execute(work / "project_pending.py", log_root=logs)
        execute(work / "audit_main_early.py", "early", log_root=logs)
        actual = read_json(work / "early-qualification.json")
        same_fields(actual, reference["early_qualification"],
                    "archive_indexes_verified_by_sha256", "cohorts", "compressed_bytes_verified", "early_stop_passed",
                    "evaluation_block_optimistic_ceiling", "plan_sha256", "requested_effective_capture_pairs",
                    "total_compared_across_capture_indexes")
    if args.through in ("source", "materialization"):
        index_stage(work, manifest, signed, cache, "full", logs)
        execute(work / "project_pending.py", log_root=logs)
        execute(work / "audit_main.py", "full", log_root=logs)
        actual = read_json(work / "main-qualification.json")
        same_fields(actual, reference["complete_source_qualification"], "archive_indexes_verified_by_sha256",
                    "cohorts", "compressed_bytes_verified", "fixed_source_capacity_gates", "plan_sha256",
                    "qualified_for_prospective_power_design", "requested_effective_capture_pairs",
                    "total_compared_across_capture_indexes")
        execute(work / "group_unique_witness.py", log_root=logs)
        same_fields(read_json(work / "group-unique-witness.json"), reference["group_unique_witness_sensitivity"],
                    "cohorts", "registered_decision_unchanged", "source_groups_unique_across_all_roles_and_phases")
    if args.through == "materialization":
        compare_materialization(out, expected["materialization"], reference, logs)
    receipt = {
        "stage": args.through, "verified": True, "public_pins_sha256": PINS_SHA256,
        "cache_mode": cache is not None, "archived_programs_verified": len(pins["archive_script_sha256"]),
    }
    (out / "replay-verification.json").write_bytes(json_body(receipt))
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
