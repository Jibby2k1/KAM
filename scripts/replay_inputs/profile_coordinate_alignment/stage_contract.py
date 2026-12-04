"""Authenticate the dedicated aggregate-only alignment stage before importing runtime."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import os
from pathlib import Path
import re
import stat


HEX = re.compile(r"[a-f0-9]{64}")
SOURCE_MANIFEST = "SOURCE.sha256"
OWNER_PROFILE_SHA256 = "28085b151d6392e0e84c877830d7e8e535b255297abdb5d0a7f5a1e42ac7aa56"
PROTOCOL_SHA256 = "ad7bc944fbdbc18dd9af1daf2a77b8f0dd48f175774a957cdf2667f949e2dcdd"
STAGE_FILES = (
    "PROTOCOL.md", "coordinate_procrustes.py", "coordinate_procrustes.sbatch",
    "grade_coordinate_procrustes.py", "owner_profiles.py", "stage_contract.py",
    "authority/hotpot-strain.safe.json", "authority/hotpot-recurrence.safe.json",
    "authority/hotpot-strain.md", "authority/twowiki-strain.safe.json",
    "authority/twowiki-recurrence.safe.json", "authority/twowiki-strain.md",
    "authority/metric_strain.py", "authority/grade_metric_strain.py",
    "authority/grade_twowiki_strain.py", "authority/native_contract.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def owner_dir(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "owner-only ordinary stage directory required")


def _read_sha(path, *, small=False):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                "every stage member must be an owner-only ordinary file")
        if small:
            require(info.st_size <= 8192, "stage manifest is oversized")
            raw = stream.read()
            return sha256(raw).hexdigest(), raw
        return file_digest(stream, "sha256").hexdigest(), None


def verify_stage(stage, stage_sha256, protocol_sha256):
    require(HEX.fullmatch(stage_sha256) and protocol_sha256 == PROTOCOL_SHA256,
            "both independent SHA-256 commitments are required")
    owner_dir(stage)
    owner_dir(stage / "authority")
    actual, raw = _read_sha(stage / SOURCE_MANIFEST, small=True)
    require(actual == stage_sha256, "stage manifest bytes differ from the independent commitment")
    entries = {}
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([a-zA-Z0-9_./-]+)", line)
        require(match is not None, "invalid stage digest line")
        digest, name = match.groups()
        require(name in STAGE_FILES and name not in entries, "unexpected or duplicate stage member")
        entries[name] = digest
    require(set(entries) == set(STAGE_FILES), "stage manifest does not cover the exact dependency set")
    require(entries["PROTOCOL.md"] == protocol_sha256, "stage and independent protocol commitments differ")
    require(entries["owner_profiles.py"] == OWNER_PROFILE_SHA256, "canonical H0 profile loader differs")
    for name, pin in entries.items():
        require(_read_sha(stage / name)[0] == pin, "sealed stage member differs from its digest")
    return entries


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("stage_sha256")
    parser.add_argument("protocol_sha256")
    args = parser.parse_args()
    verify_stage(args.stage, args.stage_sha256, args.protocol_sha256)


if __name__ == "__main__":
    main()
