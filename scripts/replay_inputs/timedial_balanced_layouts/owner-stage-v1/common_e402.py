"""Pinned TimeDial E402 constants and owner-compatible JSON boundaries."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
import re
import stat
from types import ModuleType
import sys

HERE = Path(__file__).resolve().parent
STUDY = "kam-e402-timedial-four-order-options-control-v1"
PROTOCOL = "dff85bf7aeab9276e002cdd352375b9ca872f3b6ba64ef67c9ab4f0482a7b1c8"
PARENT_STUDY = "kam-e389-timedial-native-challenge-v1"
PARENT_PROTOCOL = "42fba28280b9abbf1291646ee408eea0d0973b2a93d8f8e2142c2a1fbaee216f"
PARENT_SOURCE_STAGE = "d37bd80a19d0f1575cd170679466d204d5aa8cc4ff7fefc6c4c09d0feb789c08"
PARENT_PROJECTOR = "d650ec1dca6867c0020ceef9b27056f1131bbbac0f43a4bac262b84349e19661"
SOURCE_LOCK = "d76dd714287f13812f97dbf9b944cb7131d12765b943b40985c308569eb0c47b"
BLOB = "2684bce1aa5e53da1cc1879079e2b5c946ac7d04"
REGISTRY = "379f892c81f8141e230b9e8776c1a49478267e32a3de9a656c9ef4e04f126d52"
TOKENIZER_FILES = {
    "config.json": "2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441",
    "special_tokens_map.json": "462d91939dbc37178aa5a3eae7068d1990ccc92e09f288cc71f42cdf139d69cc",
    "tokenizer.json": "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78",
    "tokenizer_config.json": "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94",
}
QUESTIONS = 1104
BATCH = 8
WIDTHS = (64, 128, 256, 512, 1024, 2048)
MODES = tuple(f"{role}-{r}" for role in ("full", "options") for r in range(4))
ANCESTRY = {"full-0": "full-native", "full-2": "full-mirror"}
ANSWER_IDS = [362, 426, 356, 423]
SEEDS = (731201, 731211, 731221)
SLOTS = ("0-untouched-pretrained", *(f"{seed}-lower_lr_kl05-{arm}" for seed in SEEDS for arm in ("kam", "dot")))
READER_FIELDS = {
    "study", "protocol_sha256", "source_sha256", "source_lock_sha256", "source_git_blob_sha1",
    "tokenizer_files", "answer_token_ids", "rows", "wire_sha256", "geometry", "answer_key_transferred",
    "parent_source_stage_sha256", "parent_source_receipt_sha256", "parent_reader_receipt_sha256",
    "parent_reader_wire_sha256", "parent_full_02_token_rows_equal", "parent_full_02_geometry_exact",
}
OWNER_FIELDS = {
    "study", "protocol_sha256", "new_reader_receipt_sha256", "new_reader_wire_sha256", "native_questions",
    "parent_source_stage_sha256", "parent_source_receipt_sha256", "parent_reader_receipt_sha256",
    "parent_reader_wire_sha256", "parent_custody_sha256", "parent_grade_key_sha256",
}
PARENT_OWNER_FIELDS = {
    "study", "protocol_sha256", "source_lock_sha256", "source_receipt_sha256", "reader_receipt_sha256",
    "blind_wire_sha256", "grade_key_sha256", "nonce_hex", "native_questions",
}
HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, code):
    if not condition:
        raise ValueError(code)


def sha(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def digest(data):
    return sha256(data).hexdigest()


def fields(value, expected):
    return type(value) is dict and value.keys() == set(expected)


def exact(value, expected):
    return type(value) is dict and all(k in value and type(value[k]) is type(v) and value[k] == v
                                      for k, v in expected.items())


def finite(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def encode(record):
    return (json.dumps(record, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("ascii")


def pairs(items):
    record = dict(items)
    require(len(record) == len(items), "duplicate_JSON_field")
    return record


def bad_constant(_):
    raise ValueError("nonfinite_JSON_constant")


def load(data):
    record = json.loads(data, object_pairs_hook=pairs, parse_constant=bad_constant)
    require(encode(record) == data, "noncanonical_JSON_bytes")
    return record


def read(path, pin, *, limit=65_536, private=True):
    require(sha(pin), "invalid_external_SHA256")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        meta = os.fstat(stream.fileno())
        require(stat.S_ISREG(meta.st_mode) and 0 < meta.st_size <= limit, "unqualified_input_file")
        if private:
            require(meta.st_uid == os.geteuid() and not meta.st_mode & 0o077, "unqualified_owner_file_mode")
        raw = stream.read(meta.st_size + 1)
    require(len(raw) == meta.st_size and digest(raw) == pin, "bound_file_digest_or_size_changed")
    return load(raw)


def write(path, raw):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(raw)


def verify_protocol():
    require(digest((HERE / "PROSPECTIVE_E402.md").read_bytes()) == PROTOCOL, "frozen_E402_protocol_changed")


def parent_projector(path):
    require(path.is_dir() and not path.is_symlink(), "invalid_E389_projector_stage")
    stage = path.resolve()
    manifest = (stage / "E389_SOURCE_STAGE.sha256").read_bytes()
    require(digest(manifest) == PARENT_SOURCE_STAGE, "original_E389_source_stage_changed")
    for line in manifest.decode("ascii").splitlines():
        pin, name = line.split("  ", 1)
        file = stage / name
        require(file.parent == stage and not file.is_symlink() and digest(file.read_bytes()) == pin,
                "original_E389_projector_dependency_changed")
    path = stage / "project_e389.py"
    raw = path.read_bytes()
    require(digest(raw) == PARENT_PROJECTOR, "original_E389_projector_changed")
    name = "_timedial_e402_exact_e389_projector"
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    require((module.PROTOCOL_PIN, module.LOCK_PIN, module.QUESTIONS) == (PARENT_PROTOCOL, SOURCE_LOCK, QUESTIONS),
            "original_E389_source_constants_changed")
    return module


def bucket(tokens):
    require(type(tokens) is list and 1 < len(tokens) <= WIDTHS[-1] and tokens[0] == 128000
            and all(type(t) is int and 0 <= t < 128000 for t in tokens[1:]), "invalid_TimeDial_token_row")
    return next(width for width in WIDTHS if len(tokens) <= width)


def geometry(wire, n):
    require(type(wire) is list and len(wire) == n * len(MODES), "E402_wire_denominator_changed")
    counts = Counter()
    for row, (ordinal, mode) in zip(wire, product(range(n), MODES), strict=True):
        require(fields(row, ("ordinal", "mode", "tokens")) and exact(row, {"ordinal": ordinal, "mode": mode}),
                "E402_wire_coordinate_changed")
        counts[mode, bucket(row["tokens"])] += 1
    return [{"mode": mode, "width": w, "rows": counts[mode,w], "batches": (counts[mode,w] + BATCH - 1)//BATCH}
            for mode, w in product(MODES, WIDTHS) if counts[mode,w]]


def validate_reader(receipt, n):
    fixed = {"study": STUDY, "protocol_sha256": PROTOCOL, "source_lock_sha256": SOURCE_LOCK,
             "source_git_blob_sha1": BLOB, "tokenizer_files": TOKENIZER_FILES,
             "answer_token_ids": ANSWER_IDS, "rows": n * len(MODES), "answer_key_transferred": False,
             "parent_source_stage_sha256": PARENT_SOURCE_STAGE,
             "parent_full_02_token_rows_equal": 2*n, "parent_full_02_geometry_exact": True}
    pins = ("source_sha256", "wire_sha256", "parent_source_receipt_sha256",
            "parent_reader_receipt_sha256", "parent_reader_wire_sha256")
    require(fields(receipt, READER_FIELDS) and exact(receipt, fixed) and all(sha(receipt[k]) for k in pins),
            "E402_reader_receipt_mismatch")
    universe = list(product(MODES, WIDTHS))
    rows = Counter()
    ordinals = []
    diagram = receipt["geometry"]
    require(type(diagram) is list and 0 < len(diagram) <= len(universe), "invalid_E402_geometry")
    for lane in diagram:
        require(fields(lane, ("mode", "width", "rows", "batches")) and
                all(type(lane[k]) is int for k in ("width", "rows", "batches")),
                "invalid_E402_geometry")
        coordinate = lane["mode"], lane["width"]
        require(coordinate in universe and 0 < lane["rows"] <= n and
                lane["batches"] == (lane["rows"] + BATCH - 1)//BATCH, "invalid_E402_geometry")
        rows[lane["mode"]] += lane["rows"]
        ordinals.append(universe.index(coordinate))
    require(ordinals == sorted(set(ordinals)) and rows == dict.fromkeys(MODES, n), "E402_geometry_census_changed")
    return receipt
