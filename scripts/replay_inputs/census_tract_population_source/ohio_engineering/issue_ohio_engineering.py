"""Seal one balanced owner-side Ohio role and its separate blinded model inputs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory

from llama_tokenizer_canary import ApprovedLlamaCodec, run_generated
from ohio_projection import project_ohio, require
from ohio_roles import role_payload, select_ohio

STUDY = "kam-census-ohio-engineering-issuance-v1"
VIEWS, FAMILIES, CANDIDATE_LIMIT, MAX_TOKENS = 864, 24, 8, 160
QUOTAS = (6, 6, 6, 6)
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)
PIN = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
AUTHORITY_FIELDS = {"version", "scope", "county_exclusions", "tract_exclusions", "project_history"}


def owner_dir(path):
    meta = path.lstat()
    require(stat.S_ISDIR(meta.st_mode) and meta.st_uid == os.geteuid()
            and stat.S_IMODE(meta.st_mode) in (0o700, 0o2700), "expected a protected owner directory")


def signed_key(path, expected):
    owner_dir(path.parent)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as key:
        meta = os.fstat(key.fileno())
        require(stat.S_ISREG(meta.st_mode) and meta.st_uid == os.geteuid()
                and stat.S_IMODE(meta.st_mode) == 0o600 and meta.st_size == 32,
                "expected one protected 32-byte nomination key")
        payload = key.read(33)
    require(len(payload) == 32 and sha256(payload).hexdigest() == expected, "owner nomination key failed its digest")
    return payload


def exact_authority(path, pin):
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == pin, "wrong scope authority")
    decision = json.loads(payload)
    require(set(decision) == AUTHORITY_FIELDS and decision["scope"] == "Ohio engineering only"
            and decision["version"] == 1 and type(decision["county_exclusions"]) is list
            and type(decision["tract_exclusions"]) is list and type(decision["project_history"]) is dict,
            "unexpected historic exclusion authority")
    return decision


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def exclusive_write(path, value):
    payload = encoded(value)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return sha256(payload).hexdigest()


def materialize(args, key, prior, canary, projection, selection, codec):
    owner_dir(args.out)
    target = args.out / f"ohio-role-{args.job}"
    require(not os.path.lexists(target), "the owner role output already exists")
    result = {"study": STUDY, "job_id": args.job, "stage_sha256": args.stage_sha256,
              "protocol_sha256": args.protocol_sha256, "history_authority_sha256": args.history_sha256,
              "scope": prior["scope"], "source_projection": projection.audit, "geometry": selection.audit,
              "canary": canary, "candidate_limit": CANDIDATE_LIMIT, "max_prompt_tokens": MAX_TOKENS,
              "model_run": False, "texas_role_issued": False, "held_role_issued": False}
    with TemporaryDirectory(prefix=".census-role-", dir=args.out) as scratch:
        pending = Path(scratch) / "sealed"
        pending.mkdir(mode=0o700)
        artifacts = {}
        if selection.audit["source_passed"]:
            wire, geometry, labels = role_payload(selection, key, codec.option_ids)
            require(len(wire["rows"]) == len(geometry["rows"]) == len(labels["rows"]) == VIEWS
                    and len(labels["source_families"]) == FAMILIES
                    and selection.audit["matched_position_counts"] == list(QUOTAS), "wrong complete Ohio role dimensions")
            for folder in ("worker", "owner"):
                (pending / folder).mkdir(mode=0o700)
            artifacts["worker_wire_sha256"] = exclusive_write(pending / "worker" / "wire.private.json", wire)
            artifacts["worker_geometry_sha256"] = exclusive_write(pending / "worker" / "geometry.private.json", geometry)
            artifacts["owner_label_sha256"] = exclusive_write(pending / "owner" / "orientation.private.json", labels)
        public = {**result, "geometry_pass": selection.audit["source_passed"], "view_count": VIEWS if artifacts else 0,
                  "artifacts": artifacts, "any_individual_records_exported": False}
        digest = exclusive_write(pending / "issuance.safe.json", public)
        os.rename(pending, target)
    return target / "issuance.safe.json", digest


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("archive-dir", "acquisition", "source-receipt", "model-root", "protocol", "history", "key", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("stage-sha256", "protocol-sha256", "history-sha256", "key-sha256", "job"):
        cli.add_argument(f"--{name}", required=True)
    args = cli.parse_args()
    step = "owner authority"
    try:
        require(JOB.fullmatch(args.job) and all(PIN.fullmatch(getattr(args, name + "_sha256"))
                for name in ("stage", "protocol", "history", "key")), "invalid role authority")
        owner_dir(args.out)
        key = signed_key(args.key, args.key_sha256)
        prior = exact_authority(args.history, args.history_sha256)
        step = "approved tokenizer"
        canary = run_generated(args.model_root)
        codec = ApprovedLlamaCodec(args.model_root)
        step = "authenticated Ohio projection"
        projection = project_ohio(args.archive_dir, args.acquisition, args.source_receipt,
                                  protocol_path=args.protocol, protocol_sha256=args.protocol_sha256)
        step = "case geometry and custody"
        selection = select_ohio(projection.tracts, owner_key=key, codec=codec, candidate_limit=CANDIDATE_LIMIT,
                                max_tokens=MAX_TOKENS, county_exclusions=prior["county_exclusions"],
                                tract_exclusions=prior["tract_exclusions"], quotas=QUOTAS)
        path, digest = materialize(args, key, prior, canary, projection, selection, codec)
        print(digest, path.name)
    except (OSError, KeyError, TypeError, UnicodeError, ValueError) as failure:
        raise SystemExit(f"Ohio engineering stop at {step} ({type(failure).__name__})") from None


if __name__ == "__main__":
    main()
