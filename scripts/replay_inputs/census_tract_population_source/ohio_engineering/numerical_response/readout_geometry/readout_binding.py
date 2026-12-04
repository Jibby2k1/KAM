"""Shared authority constants for the repeated Ohio readout geometry diagnostic."""

from hashlib import sha256
import json
from pathlib import Path
import re
from types import ModuleType

RESPONSE_CODE = "8698005fc9f524b87f30207105240c83b16c66bd806545d00f7d3c1b217ff4f0"
OLD_GRADE = "c6b2b83a923d8760068438b04429ea4841d9e74c0f07b11c2aced02143f77d3d"
OLD_PROTOCOL = "b8abdd3b9818ce18b88376fa2633bfd7282f0c52cf4e0e50000cdae577d5e22b"
OLD_ISSUANCE = "287a731bfd0b241bc30853684571a9b6fa630f230b416849516e65021ce10e53"
OLD_WORKER_RECEIPT = "ed21c7706dd8d837285489716f01d7135ffa2c6d8e02b1fa1aaac21c29d92ba1"
OLD_WORKER_TAPE = "555fb5cd67228ef8b09602a95886b1427e53c9ed431e72bb8befa10b38a12741"
OLD_ROLE_STAGE = "675f869c54cb36e2e8a4555829ed00d8a6d7b8c01065be3a1fcc1633c9c63001"
OLD_WORKER_STAGE = "93ab562900d02e46354ee61106bf6271e9211d610754c01c106226aaa2996b31"
OLD_JOB = "54252641"
WORKER_STUDY = "kam-census-ohio-readout-geometry-worker-v1"
TAPE_STUDY = "kam-census-ohio-readout-geometry-worker-results-v1"
SAFE_NAME = "readout-geometry-worker.safe.json"
TAPE_NAME = "readout-geometry.private.json"
PROMPTS = ("empty", "prefill")
INVENTORIES = {"bare": (32, 33, 34), "space": (362, 426, 356)}
PAIR_SLOTS = ((0, 1), (0, 2), (1, 2))
FAMILIES, VIEWS, WIDTH, VOCABULARY = 24, 864, 4096, 128256
DIGEST = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)
SOURCE_MEMBERS = {"PROSPECT.md", "readout_binding.py", "readout_worker.py", "reduce_readout.py",
                  "grade_readout.py", "fixture_readout_geometry.py"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_response(path):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == RESPONSE_CODE, "original Ohio scoring helper changed")
    module = ModuleType("_archived_ohio_response_for_readout")
    module.__file__ = str(path)
    exec(compile(data, str(path), "exec"), module.__dict__)
    return module


def validate_stage(stock, manifest, manifest_sha, protocol, protocol_sha, code_path):
    """Require a prospective protocol and the actual entry code under one seal."""
    envelope = stock.pinned_bytes(manifest, manifest_sha)
    parts = {}
    root = manifest.resolve().parent
    for line in envelope.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_.-]+)", line, re.ASCII)
        require(match is not None and match[2] not in parts and match[2] not in (".", ".."),
                "malformed geometry source seal")
        name = match[2]
        path = root / name
        require(path.is_file() and not path.is_symlink(), "geometry manifest member is not a regular staged source")
        stock.pinned_bytes(path, match[1])
        parts[name] = match[1]
    require(SOURCE_MEMBERS.issubset(parts) and Path(__file__).resolve().parent == root
            and protocol.resolve().parent == root and Path(code_path).resolve().parent == root
            and protocol.name == "PROSPECT.md" and parts.get(protocol.name) == protocol_sha
            and Path(code_path).name in parts and Path(__file__).name in parts,
            "stage must bind its nominated geometry protocol and actual entry code")


def old_grade(stock, path, *, issuance_sha):
    grade = json.loads(stock.pinned_bytes(path, OLD_GRADE), object_pairs_hook=stock.unique_fields)
    for key, expected in {
        "issuance_sha256": OLD_ISSUANCE, "worker_receipt_sha256": OLD_WORKER_RECEIPT,
        "worker_tape_sha256": OLD_WORKER_TAPE, "role_stage_sha256": OLD_ROLE_STAGE,
        "worker_stage_sha256": OLD_WORKER_STAGE, "job_id": OLD_JOB, "protocol_sha256": OLD_PROTOCOL,
        "prefill_available": True, "families": FAMILIES, "views_per_format": VIEWS,
        "same_fixed_views_in_all_admitted_arms": True, "individual_records_exported": False,
        "texas_role_authorized": False,
    }.items():
        require(grade[key] == expected and type(grade[key]) is type(expected), "unmatched published Ohio grade")
    require(issuance_sha == OLD_ISSUANCE, "Ohio geometry is restricted to the exactly previously scored role")
    return grade


def metadata(args, stock, native, job, widths):
    base = stock.receipt_fields(args, native, job, widths)
    return base | {"phase": "blind_crossed_readout_geometry", "old_grade_sha256": OLD_GRADE,
                   "option_token_ids": {key: list(value) for key, value in INVENTORIES.items()},
                   "canary_compared_words": 4 * VOCABULARY, "canary_native_hidden_words_exact": True,
                   "hidden_width": WIDTH, "main_native_forwards": 2 * VIEWS, "repeat_native_forwards": 4,
                   "held_source_opened": False, "hidden_vectors_serialized": False}
