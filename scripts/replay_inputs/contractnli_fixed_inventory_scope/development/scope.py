"""The exact local-only ContractNLI source qualification constants."""
from hashlib import sha256
from pathlib import Path
import json
import os

PARENT_STUDY = "kam-contractnli-fixed-inventory-source-v1"
PARENT_PROTOCOL = "89c646d610100ecd55efdbcc686c1388da34b93da34e8804406276123a98f199"
V2_STUDY = "kam-contractnli-fixed-inventory-source-v2"
V2_PROTOCOL = "3e3c77e48e0a4572cc96e07e26e6425cba02f6725e6e31ffdfe94c657f7b91ab"
V2_BRIDGE_PIN = "b9ec3dd5f4ca9ec411ca1a8365451a2407e10cd8ea4436a830becacf789f1f1c"
DEV_ANOMALY_CENSUS_PIN = "4614ceda225d0a3556e86caf9ef94ede85c1e1184668765dda4ee21a9921638c"
STUDY = "kam-contractnli-fixed-inventory-source-v3"
PROTOCOL = "4dd4306a4d18fd5692541280483473c70d947607e135ca96cc37be6cbc8fbb70"
ARCHIVE_URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
ARCHIVE_BYTES = 65_362_913
ETAG = '"6206ee63-3e55be1"'
FOOTER_BYTES = 131_072
FOOTER_PIN = "8d3b602659f73c201101886ad5b2b3f74cf20e2ee4a978af34198072116b3a72"
TRAIN_PIN = "dbceb356cd6203b35b27be94a5fa85e499a81c34c42c89ad53060b39f0257ba5"
TRANSFER_LIMIT = 2_000_000
EXPANDED_LIMIT = 12_000_000
AUTHOR_HYPOTHESIS_NUMBERS = (1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20)
HYPOTHESES = tuple(f"nda-{i}" for i in AUTHOR_HYPOTHESIS_NUMBERS)
TRAIN_CATALOG_PIN = "3bad5c0b4f5185f54389067bc253b26ae3488baf0e82412f031d9b96619cbc0f"
FORMATS = ("sec-text", "sec-html", "search-pdf")
MEMBERS = {"dev": "contract-nli/dev.json", "test": "contract-nli/test.json"}


def reject_unless(ok, condition):
    if not ok:
        raise ValueError(condition)


def digest(raw):
    return sha256(raw).hexdigest()


def is_pin(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def documented():
    source = Path(__file__).with_name("PROSPECTIVE.md").read_bytes()
    reject_unless(digest(source) == PROTOCOL, "protocol_digest")


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def parse_json(data):
    def unique(fields):
        result = {}
        for key, value in fields:
            reject_unless(key not in result, "duplicate_JSON_key")
            result[key] = value
        return result

    def invalid(_):
        raise ValueError("nonfinite_JSON_number")

    return json.loads(data.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid)


def bounded_read(path, maximum, expected_pin=None):
    reject_unless(path.is_file() and not path.is_symlink(), "custody_path_is_not_regular")
    with path.open("rb") as f:
        data = f.read(maximum + 1)
    reject_unless(len(data) <= maximum, "local_file_byte_limit")
    if expected_pin is not None:
        reject_unless(is_pin(expected_pin) and digest(data) == expected_pin, "custody_digest")
    return data


def exclusive_write(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def check_dev_authority(directory, verifier_path, pin):
    """Authenticate the independent prior dev release before any test input is opened."""
    certificate = parse_json(bounded_read(verifier_path, 32_000, pin))
    expected_keys = {"study", "protocol_sha256", "role", "aggregate_sha256", "carrier_sha256",
                     "owner_key_sha256", "independent_source_projection_exact", "rows"}
    reject_unless(set(certificate) == expected_keys and certificate["study"] == STUDY
                  and certificate["protocol_sha256"] == PROTOCOL and certificate["role"] == "dev"
                  and certificate["independent_source_projection_exact"] is True,
                  "independent_dev_certificate")
    aggregate_bytes = bounded_read(directory / "aggregate.safe.json", 128_000,
                                   certificate["aggregate_sha256"])
    aggregate = parse_json(aggregate_bytes)
    reject_unless(aggregate["status"] == "admitted" and aggregate["role"] == "dev"
                  and aggregate["study"] == STUDY and aggregate["protocol_sha256"] == PROTOCOL
                  and aggregate["selected_rows"] == certificate["rows"] == 24
                  and aggregate["carrier_sha256"] == certificate["carrier_sha256"]
                  and aggregate["owner_key_sha256"] == certificate["owner_key_sha256"],
                  "dev_admission_precondition")
    bounded_read(directory / "reader.private.json", 48_000_000, certificate["carrier_sha256"])
    bounded_read(directory / "owner-key.private.json", 8_000_000, certificate["owner_key_sha256"])
    return aggregate, certificate
