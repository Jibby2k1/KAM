"""Protect the exact already-qualified CPU covectors and represented endpoints."""

from hashlib import file_digest
from contextlib import contextmanager
import os
from pathlib import Path
import re
import stat
from tempfile import mkstemp

import torch


STUDY = "kam-nq-value-direction-exact-tensor-custody-v1"
SEEDS = (731201, 731211, 731221)
HOSTS, BANKS = ("removed", "sham"), ("W", "C")
ARMS = ("natural_x", "learned_u", "projected_x", "projected_u", "random_span", "oracle_span", "oracle_full")
SIGNS = ("plus", "minus")
HIDDEN, SPAN_RANK, ARTICLES = 4096, 64, 16
TENSOR_TOTAL = 4 + len(BANKS) * len(ARMS) * len(HOSTS) * len(SIGNS)
SERIALIZATION_OVERHEAD_CAP = 2 * 1024**2
BYTES_PER_BANK_ROW = HIDDEN * len(HOSTS) * (4 + len(ARMS)*len(SIGNS)*2)
BASIS_BYTES = HIDDEN*SPAN_RANK*8
MAX_TAPE_BYTES = 8*(4095+8127)*BYTES_PER_BANK_ROW + BASIS_BYTES + SERIALIZATION_OVERHEAD_CAP
PIN = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)


class WordMismatch(ValueError):
    """Only category totals may appear in mismatch diagnostics."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__("Protected geometry word digests differ: "
                         f"{diagnostics['gradient_word_mismatches']} covectors, "
                         f"{diagnostics['endpoint_word_mismatches']} endpoints, "
                         f"{diagnostics['articles_with_word_mismatch']} articles")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fields(value, expected):
    return type(value) is dict and set(value) == set(expected)


def matches(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def header(seed, job_id, geometry_tape_sha256, fit_authority_sha256):
    check(type(seed) is int and seed in SEEDS and matches(JOB, job_id)
          and matches(PIN, geometry_tape_sha256) and matches(PIN, fit_authority_sha256),
          "invalid independently bound fit or geometry authority")
    return {"study": STUDY, "seed": seed, "geometry_job_id": job_id, "geometry_tape_sha256": geometry_tape_sha256,
            "fit_authority_sha256": fit_authority_sha256, "edited_answers_scored": False}


def walk_gradients(tree):
    check(fields(tree, HOSTS), "unexpected protected covector hosts")
    for host in HOSTS:
        check(fields(tree[host], BANKS), "unexpected protected covector banks")
        for bank in BANKS:
            yield (host, bank), bank, tree[host][bank]


def walk_endpoints(tree):
    check(fields(tree, BANKS), "unexpected protected endpoint banks")
    for bank in BANKS:
        check(fields(tree[bank], ARMS), "unexpected protected endpoint arms")
        for arm in ARMS:
            node = tree[bank][arm]
            check(fields(node, HOSTS), "unexpected protected endpoint hosts")
            for host in HOSTS:
                check(fields(node[host], SIGNS), "unexpected protected endpoint signs")
                for sign in SIGNS:
                    yield (bank, arm, host, sign), bank, node[host][sign]


def checked_geometry(geometry_rows, bank_rows):
    check(type(geometry_rows) is list and len(geometry_rows) == ARTICLES and type(bank_rows) is dict,
          "every one of the sixteen geometry rows must be independently bound")
    roster, total_rows, long_articles = set(), 0, 0
    for row in geometry_rows:
        check(type(row) is dict and matches(PIN, row.get("id")) and row["id"] not in roster
              and type(row.get("width")) is int and 2048 <= row["width"] <= 8128
              and row.get("passed") is True and row.get("reason_codes") == []
              and "gradient_words" in row and "endpoint_words" in row,
              "cannot issue a tensor tape for failed, ambiguous or unordered geometry")
        article = row["id"]
        roster.add(article)
        long_articles += row["width"] > 4096
        sizes = bank_rows.get(article)
        check(fields(sizes, BANKS) and all(type(size) is int and size > 0 for size in sizes.values())
              and sum(sizes.values()) < row["width"], "physical bank sizes differ from the authenticated geometry")
        total_rows += sum(sizes.values())
        for walker, key in ((walk_gradients, "gradient_words"), (walk_endpoints, "endpoint_words")):
            check(all(matches(PIN, value) for _, _, value in walker(row[key])),
                  "invalid original geometry tensor digests")
    check(roster == set(bank_rows) and long_articles == 8, "protected scope differs from the sealed 8+8 role")
    # Per source row, each of two hosts contributes one FP32 covector and 14 BF16 endpoints.
    return total_rows*BYTES_PER_BANK_ROW + BASIS_BYTES


def check_tensor(value, shape, dtype, *, sealed):
    check(type(value) is torch.Tensor and value.device.type == "cpu" and value.layout == torch.strided
          and value.dtype == dtype and tuple(value.shape) == shape and not value.requires_grad
          and not value.is_conj() and not value.is_neg(), "protected tensor has the wrong shape, dtype or device")
    if sealed:
        check(value.is_contiguous() and value.storage_offset() == 0
              and value.untyped_storage().nbytes() == value.numel()*value.element_size(),
              "sealed tensor must own its complete compact storage")
    check(bool(torch.isfinite(value).all()), "protected tensor contains nonfinite words")


def check_basis(basis, word_commitment, *, sealed):
    check_tensor(basis, (HIDDEN, SPAN_RANK), torch.float64, sealed=sealed)
    eye = torch.eye(SPAN_RANK, dtype=torch.float64)
    check(torch.allclose(basis.T @ basis, eye, rtol=1e-10, atol=1e-10),
          "qualified SVD basis no longer has orthonormal columns")
    check(callable(word_commitment), "original tensor word commitment callback is required")
    digest = word_commitment(basis)
    check(matches(PIN, digest), "basis digest is not an exact tensor word commitment")
    return digest


def walk_records(records, geometry_rows, bank_rows, *, sealed):
    check(type(records) is list and len(records) == ARTICLES, "incomplete protected records")
    addresses = set()
    for record, authority in zip(records, geometry_rows, strict=True):
        check(fields(record, ("id", "gradients", "endpoints")) and record["id"] == authority["id"],
              "protected article order or handle differs from the sealed geometry")
        sizes = bank_rows[record["id"]]
        for name, walker, dtype in (("gradients", walk_gradients, torch.float32),
                                     ("endpoints", walk_endpoints, torch.bfloat16)):
            for _, bank, value in walker(record[name]):
                check_tensor(value, (sizes[bank], HIDDEN), dtype, sealed=sealed)
                if sealed:
                    address = value.untyped_storage().data_ptr()
                    check(address not in addresses, "sealed tensors cannot alias each other's storage")
                    addresses.add(address)
        yield record, authority


def audit_records(records, geometry_rows, bank_rows, word_commitment, *, sealed=False):
    """Compare exact original word digests, revealing only aggregate count diagnostics."""
    checked_geometry(geometry_rows, bank_rows)
    check(callable(word_commitment), "original tensor word commitment callback is required")
    result = {"articles": ARTICLES, "gradient_tensors": 4*ARTICLES, "endpoint_tensors": (TENSOR_TOTAL-4)*ARTICLES,
              "gradient_word_mismatches": 0, "endpoint_word_mismatches": 0, "articles_with_word_mismatch": 0}
    for record, authority in walk_records(records, geometry_rows, bank_rows, sealed=sealed):
        mismatch_article = False
        for field, word_field, walker, counter in (
            ("gradients", "gradient_words", walk_gradients, "gradient_word_mismatches"),
            ("endpoints", "endpoint_words", walk_endpoints, "endpoint_word_mismatches"),
        ):
            recomputed = word_commitment(record[field])
            differences = [actual != expected
                           for (_, _, actual), (_, _, expected) in zip(walker(recomputed), walker(authority[word_field]),
                                                                     strict=True)]
            count = sum(differences)
            result[counter] += count
            mismatch_article |= bool(count)
        result["articles_with_word_mismatch"] += mismatch_article
    return result


def verify_records(records, geometry_rows, bank_rows, word_commitment, *, sealed):
    result = audit_records(records, geometry_rows, bank_rows, word_commitment, sealed=sealed)
    if result["articles_with_word_mismatch"]:
        raise WordMismatch(result)
    return result


def copy_tree(node):
    if type(node) is dict:
        return {key: copy_tree(value) for key, value in node.items()}
    return node.detach().clone(memory_format=torch.contiguous_format)


def owner_directory(path):
    meta = Path(path).lstat()
    check(stat.S_ISDIR(meta.st_mode) and meta.st_uid == os.geteuid()
          and stat.S_IMODE(meta.st_mode) in (0o700, 0o2700), "tensor tape requires a protected owner directory")


def committed_size(size, raw_bytes):
    return type(size) is int and raw_bytes <= size <= raw_bytes + SERIALIZATION_OVERHEAD_CAP


def snapshot(meta):
    return (meta.st_dev, meta.st_ino, meta.st_size, meta.st_uid, meta.st_mode, meta.st_nlink,
            meta.st_mtime_ns, meta.st_ctime_ns)


def directory_sync(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_tape(path, *, seed, job_id, geometry_tape_sha256, fit_authority_sha256, basis, records,
               geometry_rows, bank_rows, word_commitment):
    """Publish a single protected tape under a new name after wordwise qualification."""
    path = Path(path)
    owner_directory(path.parent)
    check(not os.path.lexists(path), "protected tensor tape already exists")
    fixed = header(seed, job_id, geometry_tape_sha256, fit_authority_sha256)
    raw_bytes = checked_geometry(geometry_rows, bank_rows)
    basis_pin = check_basis(basis, word_commitment, sealed=False)
    basis = copy_tree(basis)
    check(check_basis(basis, word_commitment, sealed=True) == basis_pin,
          "copy changed the exact SVD basis words")
    # Check the shape/dtype before any copies from the worker's input tree.
    sealed = [{"id": record["id"], "gradients": copy_tree(record["gradients"]),
               "endpoints": copy_tree(record["endpoints"])}
              for record, _ in walk_records(records, geometry_rows, bank_rows, sealed=False)]
    verify_records(sealed, geometry_rows, bank_rows, word_commitment, sealed=True)
    fd, temp = mkstemp(prefix=".protected-ray-tape-", dir=path.parent)
    try:
        with os.fdopen(fd, "w+b") as stream:
            torch.save({**fixed, "basis": basis, "records": sealed}, stream)
            stream.flush()
            os.fsync(stream.fileno())
            info = os.fstat(stream.fileno())
            check(stat.S_IMODE(info.st_mode) == 0o600 and committed_size(info.st_size, raw_bytes),
                  "serialized tape exceeds its exact tensor allotment")
            stream.seek(0)
            digest = file_digest(stream, "sha256").hexdigest()
        os.link(temp, path, follow_symlinks=False)
        os.unlink(temp)
        temp = None
        directory_sync(path.parent)
    finally:
        if temp is not None:
            os.unlink(temp)
    return {"tensor_tape_sha256": digest, "tensor_tape_bytes": info.st_size, "basis_words_sha256": basis_pin,
            "articles": ARTICLES, "tensors": ARTICLES*TENSOR_TOTAL + 1}


@contextmanager
def verified_stream(path, *, expected_sha256, expected_bytes):
    path = Path(path)
    owner_directory(path.parent)
    check(matches(PIN, expected_sha256) and type(expected_bytes) is int and 0 < expected_bytes <= MAX_TAPE_BYTES,
          "independent protected digest or file extent is invalid")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        check(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
              and stat.S_IMODE(info.st_mode) == 0o600 and info.st_size == expected_bytes,
              "protected tensor tape failed mode, owner, link or extent checks")
        bound = snapshot(info)
        check(file_digest(stream, "sha256").hexdigest() == expected_sha256
              and snapshot(os.fstat(stream.fileno())) == bound, "protected tensor tape bytes changed")
        stream.seek(0)
        yield stream
        check(snapshot(os.fstat(stream.fileno())) == bound, "protected tensor tape changed after verification")


def verify_file(path, *, expected_sha256, expected_bytes):
    """Authenticate a bounded owner file in the CPU seal without deserializing tensors."""
    with verified_stream(path, expected_sha256=expected_sha256, expected_bytes=expected_bytes):
        return True


def load_tape(path, *, expected_sha256, expected_bytes, expected_basis_sha256, seed, job_id, geometry_tape_sha256,
              fit_authority_sha256, geometry_rows, bank_rows, word_commitment):
    """Verify custody and exact bytes before loading protected tensors on CPU."""
    fixed = header(seed, job_id, geometry_tape_sha256, fit_authority_sha256)
    raw_bytes = checked_geometry(geometry_rows, bank_rows)
    check(matches(PIN, expected_basis_sha256) and committed_size(expected_bytes, raw_bytes),
          "independent protected basis digest or exact file extent is invalid")
    with verified_stream(path, expected_sha256=expected_sha256, expected_bytes=expected_bytes) as stream:
        packet = torch.load(stream, map_location="cpu", weights_only=True)
    check(fields(packet, (*fixed, "basis", "records")) and all(type(packet[key]) is type(value) and packet[key] == value
                                                                for key, value in fixed.items()),
          "protected tensor tape fit or phase lineage does not match")
    basis, records = packet["basis"], packet["records"]
    check(check_basis(basis, word_commitment, sealed=True) == expected_basis_sha256,
          "protected basis words differ from the exact geometry basis")
    verify_records(records, geometry_rows, bank_rows, word_commitment, sealed=True)
    return basis, {record["id"]: {name: record[name] for name in ("gradients", "endpoints")} for record in records}
