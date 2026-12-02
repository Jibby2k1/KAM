"""Two exact immutable resolver HEADs, then separately admitted one-GET-per-role custody."""

from argparse import ArgumentParser
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from http.client import HTTPSConnection, HTTPException
import os
from pathlib import Path
import re
import signal
import ssl
from time import monotonic, sleep
from urllib.parse import parse_qsl, urlsplit

from common_e325 import (CAPS, REVISION, ROLES, STUDY, Stop, authority, checked_file, contained,
                         controlled_root, decode, digest, exact_files, exact_keys, expect_hash, need,
                         public_message, seal, verify_stage)


SIGNED_HOST = "cas-bridge.xethub.hf.co"
SIGNED_REDIRECT_HOSTS = frozenset({SIGNED_HOST, "us.aws.cdn.hf.co", "us.gcp.cdn.hf.co",
                                  "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co"})
CDN_HOSTS = SIGNED_REDIRECT_HOSTS - {SIGNED_HOST}
CDN_REQUIRED = frozenset({"Expires", "Hash-Algorithm", "Key-Pair-Id", "Policy", "Signature"})
CDN_KNOWN = CDN_REQUIRED | {"response-content-disposition", "response-content-type"}
CDN_PARAMETER_NAME = re.compile(r"[A-Za-z][A-Za-z0-9._-]{0,63}\Z")
REQUEST_TIMEOUT = 12
SIGNED_PATH = re.compile(r"/xet-bridge-us/[a-f0-9]{24}/[a-f0-9]{64}\Z")
REQUIRED_QUERY = {"X-Amz-Algorithm", "X-Amz-Credential", "X-Amz-Date", "X-Amz-Expires",
                  "X-Amz-SignedHeaders", "X-Amz-Signature"}
ALLOWED_QUERY = REQUIRED_QUERY | {"X-Amz-Security-Token", "X-Xet-Cas-Uid", "response-content-disposition",
                                  "response-content-type", "x-id", "X-Amz-Content-Sha256",
                                  "Expires", "Policy", "Signature", "Key-Pair-Id"}
HEADER_KEYS = ("role", "http_status", "repo_commit", "encoded_bytes", "sha256",
               "locator_kind", "locator_host", "locator_sha256")
USER_AGENT = "KAM-QuaRTz-Source-Audit/1.0"
HEAD_RECEIPT = "head-safe.json"
HEAD_PRIVATE = "locators.private.json"
ACQ_RECEIPT = "acquisition-safe.json"


def utcnow():
    return datetime.now(timezone.utc)


def one(headers, key, *, optional=False):
    values = headers.get_all(key, [])
    need(len(values) == 1 or (optional and not values), "nonunique_or_missing_http_header")
    return None if not values else values[0]


def clean_wire(response):
    encoding = one(response.headers, "Content-Encoding", optional=True)
    need(encoding in (None, "identity") and one(response.headers, "Content-Range", optional=True) is None
         and one(response.headers, "Transfer-Encoding", optional=True) is None,
         "unregistered_http_representation")


def wire_size(value, cap):
    need(type(value) is str and re.fullmatch(r"[0-9]{1,7}", value), "invalid_wire_length")
    count = int(value)
    need(0 < count <= cap, "wire_length_over_cap")
    return count


def quoted_sha(value, *, linked_header=False):
    if linked_header and type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value):
        return expect_hash(value)
    need(type(value) is str and re.fullmatch(r'"[a-f0-9]{64}"', value), "missing_strong_content_sha256")
    return expect_hash(value[1:-1])


def cdn_expiration(query, clock):
    keys = set()
    expires = None
    start = 0
    while start <= len(query):
        need(len(keys) < 16, "cdn_locator_component_overflow")
        delimiter = query.find("&", start)
        end = len(query) if delimiter == -1 else delimiter
        marker = query.find("=", start, end)
        need(marker > start and marker + 1 < end, "malformed_cdn_locator_query")
        name = query[start:marker]
        need(CDN_PARAMETER_NAME.fullmatch(name) and name not in keys, "malformed_cdn_locator_query")
        keys.add(name)
        if name == "Expires":
            value = query[marker + 1:end]
            need(re.fullmatch(r"[0-9]{1,11}", value), "invalid_cdn_locator_expiry")
            expires = int(value)
        if delimiter == -1:
            break
        start = delimiter + 1
    need(CDN_REQUIRED <= keys and len(keys - CDN_KNOWN) <= 5, "unsupported_cdn_locator_name_shape")
    now = clock().timestamp()
    need(now < expires <= now + 86_400, "invalid_cdn_locator_expiry")
    return datetime.fromtimestamp(expires, timezone.utc)


def signed_expiration(url, *, clock=utcnow):
    need(type(url) is str and len(url) <= 8_192 and all(32 < ord(c) < 127 for c in url),
         "malformed_signed_locator")
    parsed = urlsplit(url)
    need(url.startswith("https://") and parsed.scheme == "https" and parsed.netloc in SIGNED_REDIRECT_HOSTS and "#" not in url
         and SIGNED_PATH.fullmatch(parsed.path), "unapproved_redirect_destination")
    if parsed.netloc in CDN_HOSTS:
        return cdn_expiration(parsed.query, clock)
    try:
        pairs = parse_qsl(parsed.query, keep_blank_values=True, strict_parsing=True, max_num_fields=18)
    except ValueError:
        raise Stop("malformed_signed_locator_query") from None
    keys = [key for key, _ in pairs]
    need(len(set(keys)) == len(keys) and REQUIRED_QUERY <= set(keys) <= ALLOWED_QUERY,
         "unapproved_signed_locator_query")
    q = dict(pairs)
    need(q["X-Amz-Algorithm"] == "AWS4-HMAC-SHA256" and q["X-Amz-SignedHeaders"] == "host"
         and re.fullmatch(r"[a-f0-9]{64}", q["X-Amz-Signature"]) and q["X-Amz-Credential"]
         and q.get("x-id", "GetObject") == "GetObject", "invalid_signed_locator_parameters")
    need(re.fullmatch(r"[0-9]{1,5}", q["X-Amz-Expires"]), "invalid_signed_locator_expiry")
    try:
        signed = datetime.strptime(q["X-Amz-Date"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        raise Stop("invalid_signed_locator_timestamp") from None
    distribution_keys = {"Expires", "Policy", "Signature", "Key-Pair-Id"} & set(q)
    if distribution_keys:
        need({"Policy", "Signature", "Key-Pair-Id"} <= distribution_keys
             and all(re.fullmatch(r"[A-Za-z0-9_=+./~-]{1,4096}", q[key])
                     for key in distribution_keys - {"Expires"}) and
             ("Expires" not in q or re.fullmatch(r"[0-9]{1,12}", q["Expires"])),
             "invalid_signed_distribution_parameters")
    need(q.get("X-Amz-Content-Sha256", "UNSIGNED-PAYLOAD") == "UNSIGNED-PAYLOAD",
         "invalid_signed_payload_mode")
    lifetime = int(q["X-Amz-Expires"])
    need(0 < lifetime <= 86_400, "invalid_signed_locator_expiry")
    end = signed + timedelta(seconds=lifetime)
    if "Expires" in q:
        end = min(end, datetime.fromtimestamp(int(q["Expires"]), timezone.utc))
    return end


@contextmanager
def full_request_deadline():
    def alarm(_signum, _frame):
        raise Stop("single_request_full_deadline")

    remaining, interval = signal.getitimer(signal.ITIMER_REAL)
    need(remaining == interval == 0, "single_request_timer_unavailable")
    previous = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, REQUEST_TIMEOUT)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class OneRequest:
    def __init__(self):
        config = authority()
        self.resolvers = frozenset(config[role]["exact_resolver_url"] for role in ROLES)
        self.tls = ssl.create_default_context()
        self.last_start = None

    @contextmanager
    def __call__(self, method, url, headers):
        need(method in ("HEAD", "GET"), "unregistered_http_method")
        need(type(headers) is dict, "unregistered_request_headers")
        direct = url in self.resolvers
        if method == "HEAD":
            need(direct and not headers, "unregistered_head_destination")
        elif direct:
            need(set(headers) == {"If-Match"} and type(headers["If-Match"]) is str and
                 re.fullmatch(r'"[a-f0-9]{64}"', headers["If-Match"]), "unregistered_request_headers")
        else:
            need(headers == {"If-Match": "*"}, "unregistered_request_headers")
        target = urlsplit(url)
        wire_path = target.path + ("?" + target.query if target.query else "")
        if self.last_start is not None:
            sleep(max(0., 2. - (monotonic() - self.last_start)))
        if not direct:
            need(signed_expiration(url) > utcnow(), "signed_get_locator_expired")
        self.last_start = monotonic()
        try:
            with full_request_deadline(), closing(HTTPSConnection(
                    target.netloc, 443, timeout=REQUEST_TIMEOUT, context=self.tls)) as connection:
                connection.request(method, wire_path, headers={"Accept-Encoding": "identity", "User-Agent": USER_AGENT,
                                                               "Accept": "application/octet-stream", "Connection": "close",
                                                               **headers})
                with closing(connection.getresponse()) as reply:
                    reply.geturl = lambda: url
                    yield reply
        except (OSError, HTTPException):
            raise Stop("single_request_transport_unavailable") from None


def status(reply):
    return reply.status if hasattr(reply, "status") else reply.code


def inspect_head(reply, role, resolver):
    code = status(reply)
    need(reply.geturl() == resolver and code in (200, 302), "unregistered_head_status_or_final_url")
    clean_wire(reply)
    need(one(reply.headers, "X-Repo-Commit") == REVISION, "pinned_revision_header_mismatch")
    if code == 302:
        target = one(reply.headers, "Location")
        signed_expiration(target)
        count = wire_size(one(reply.headers, "X-Linked-Size"), CAPS[role])
        sha = quoted_sha(one(reply.headers, "X-Linked-ETag"), linked_header=True)
        kind, host = "single_head_signed_xet", urlsplit(target).netloc
    else:
        need(one(reply.headers, "Location", optional=True) is None, "surprise_location_on_direct_head")
        target = resolver
        count = wire_size(one(reply.headers, "Content-Length"), CAPS[role])
        sha = quoted_sha(one(reply.headers, "ETag"))
        kind, host = "direct_publisher_object", "huggingface.co"
    return {"role": role, "http_status": code, "repo_commit": REVISION,
            "encoded_bytes": count, "sha256": sha, "locator_kind": kind, "locator_host": host,
            "locator_sha256": digest(target.encode("ascii"))}, target


def head_phase(out, stage_pin, config, request, ledger):
    entries, locators = [], []
    for role in ROLES:
        url = config[role]["exact_resolver_url"]
        ledger.append({"method": "HEAD", "role": role})
        with request("HEAD", url, {}) as reply:
            ledger[-1]["http_status"] = status(reply)
            row, destination = inspect_head(reply, role, url)
        entries.append(row)
        locators.append(destination)
    need(entries[0]["sha256"] != entries[1]["sha256"], "duplicate_source_object_across_roles")
    private_pin = seal(out / HEAD_PRIVATE, {"study": STUDY, "locators": locators})
    return seal(out / HEAD_RECEIPT, {"study": STUDY, "stage_manifest_sha256": stage_pin,
                  "revision": REVISION, "objects": entries, "private_locators_sha256": private_pin,
                  "requests": ledger, "body_bytes_read": 0, "status": "head_only_ok"})


def load_head(root, stage_pin, expected, config, *, clock=utcnow):
    exact_files(root, (HEAD_PRIVATE, HEAD_RECEIPT))
    top = decode(checked_file(root / HEAD_RECEIPT, 12_000, expected, private=True))
    exact_keys(top, ("study", "stage_manifest_sha256", "revision", "objects", "private_locators_sha256",
                     "requests", "body_bytes_read", "status"), "invalid_head_receipt_schema")
    need(top["study"] == STUDY and top["stage_manifest_sha256"] == stage_pin and top["revision"] == REVISION
         and top["body_bytes_read"] == 0 and top["status"] == "head_only_ok", "invalid_head_receipt_scope")
    source = decode(checked_file(root / HEAD_PRIVATE, 28_000, top["private_locators_sha256"], private=True))
    exact_keys(source, ("study", "locators"), "invalid_private_locator_schema")
    need(source["study"] == STUDY
         and type(source["locators"]) is list and len(source["locators"]) == 2
         and type(top["objects"]) is list and len(top["objects"]) == 2, "unexpected_head_role_roster")
    for role, row, target in zip(ROLES, top["objects"], source["locators"]):
        exact_keys(row, HEADER_KEYS, "invalid_head_object_schema")
        need(row["role"] == role and row["repo_commit"] == REVISION
             and type(row["encoded_bytes"]) is int and 0 < row["encoded_bytes"] <= CAPS[role]
             and type(target) is str and digest(target.encode("ascii")) == expect_hash(row["locator_sha256"]),
             "unordered_head_roles_or_changed_locator")
        expect_hash(row["sha256"])
        if row["locator_kind"] == "direct_publisher_object":
            need(row["http_status"] == 200 and row["locator_host"] == "huggingface.co"
                 and target == config[role]["exact_resolver_url"], "invalid_direct_role_locator")
        else:
            need(row["locator_kind"] == "single_head_signed_xet" and row["http_status"] == 302
                 and row["locator_host"] == urlsplit(target).netloc
                 and signed_expiration(target, clock=clock) > clock(),
                 "invalid_or_expired_signed_role_locator")
    need(top["objects"][0]["sha256"] != top["objects"][1]["sha256"], "duplicate_source_object_across_roles")
    need(top["requests"] == [{"method": "HEAD", "role": row["role"], "http_status": row["http_status"]}
                             for row in top["objects"]], "head_request_accounting_differs")
    return tuple(zip(top["objects"], source["locators"]))


def fetch_object(request, row, target, ledger):
    is_direct = row["locator_kind"] == "direct_publisher_object"
    # Signed Xet storage ETags need not be publisher LFS SHA-256. The exact
    # HEAD-sealed representation is the local precondition and both final
    # length and LFS content SHA-256 remain mandatory. If-Match:* asks for existence.
    condition = '"' + row["sha256"] + '"' if is_direct else "*"
    need(is_direct or signed_expiration(target) > utcnow(), "signed_get_locator_expired")
    ledger.append({"method": "GET", "role": row["role"], "body_bytes": 0})
    with request("GET", target, {"If-Match": condition}) as response:
        ledger[-1]["http_status"] = status(response)
        need(response.geturl() == target and status(response) == 200
             and one(response.headers, "Location", optional=True) is None, "unregistered_get_status_or_route")
        clean_wire(response)
        count = wire_size(one(response.headers, "Content-Length"), CAPS[row["role"]])
        need(count == row["encoded_bytes"], "get_object_length_changed")
        if is_direct:
            need(quoted_sha(one(response.headers, "ETag")) == row["sha256"], "get_direct_etag_changed")
        pieces = []
        remaining = count
        while remaining:
            block = response.read(min(remaining, 32_768))
            need(type(block) is bytes and 0 < len(block) <= remaining, "truncated_or_excess_get_object")
            remaining -= len(block)
            ledger[-1]["body_bytes"] += len(block)
            pieces.append(block)
    raw = b"".join(pieces)
    need(digest(raw) == row["sha256"], "publisher_content_sha256_mismatch")
    return raw


def acquire_phase(out, stage_pin, head_pin, rows, request, ledger):
    entries = []
    for row, target in rows:
        role = row["role"]
        raw = fetch_object(request, row, target, ledger)
        name = role + ".parquet"
        pin = seal(out / name, raw)
        need(pin == row["sha256"], "sealed_acquisition_pin_mismatch")
        entries.append({"role": role, "name": name, "sha256": pin, "encoded_bytes": len(raw)})
    return seal(out / ACQ_RECEIPT, {"study": STUDY, "stage_manifest_sha256": stage_pin,
                  "head_receipt_sha256": head_pin, "revision": REVISION, "objects": entries, "requests": ledger,
                  "body_bytes_read": sum(record["body_bytes"] for record in ledger),
                  "rows_read": 0, "status": "two_named_objects_acquired"})


def verify_acquisition(root, stage_pin, expected):
    exact_files(root, (ACQ_RECEIPT, *(role + ".parquet" for role in ROLES)))
    top = decode(checked_file(root / ACQ_RECEIPT, 16_000, expected, private=True))
    exact_keys(top, ("study", "stage_manifest_sha256", "head_receipt_sha256", "revision", "objects",
                     "requests", "body_bytes_read", "rows_read", "status"), "invalid_acquisition_receipt_schema")
    expect_hash(top["head_receipt_sha256"])
    need(top["study"] == STUDY and top["stage_manifest_sha256"] == stage_pin and top["revision"] == REVISION
         and top["status"] == "two_named_objects_acquired" and top["rows_read"] == 0
         and type(top["objects"]) is list and len(top["objects"]) == 2, "invalid_acquisition_scope")
    paths = {}
    for role, row in zip(ROLES, top["objects"]):
        exact_keys(row, ("role", "name", "sha256", "encoded_bytes"), "invalid_acquired_object_schema")
        need(row["role"] == role and row["name"] == role + ".parquet", "unordered_or_unregistered_acquired_role")
        path = contained(root, row["name"])
        raw = checked_file(path, CAPS[role], row["sha256"], private=True)
        need(len(raw) == row["encoded_bytes"], "acquired_length_changed")
        paths[role] = path
    need(top["objects"][0]["sha256"] != top["objects"][1]["sha256"], "duplicate_source_object_across_roles")
    need(top["requests"] == [{"method": "GET", "role": row["role"], "http_status": 200, "body_bytes": row["encoded_bytes"]}
                             for row in top["objects"]]
         and top["body_bytes_read"] == sum(row["encoded_bytes"] for row in top["objects"]) <= sum(CAPS.values()),
         "acquisition_request_accounting_differs")
    return paths, top


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage-manifest-sha256", required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    head = actions.add_parser("head")
    head.add_argument("--output", type=Path, required=True)
    acquire = actions.add_parser("acquire")
    acquire.add_argument("--output", type=Path, required=True)
    acquire.add_argument("--head-custody", type=Path, required=True)
    acquire.add_argument("--head-receipt-sha256", required=True)
    acquire.add_argument("--owner-local-body-phase-authorized", action="store_true", required=True)
    a = parser.parse_args()
    try:
        stage_pin = verify_stage(a.stage_manifest_sha256)
        config = authority()
        entries = None
        if a.action == "acquire":
            entries = load_head(controlled_root(a.head_custody), stage_pin, a.head_receipt_sha256, config)
        out = controlled_root(a.output, create=True)
    except (Stop, OSError, ValueError) as failure:
        raise SystemExit(public_message(failure)) from None
    ledger = []
    try:
        request = OneRequest()
        if a.action == "head":
            pin = head_phase(out, stage_pin, config, request, ledger)
        else:
            pin = acquire_phase(out, stage_pin, a.head_receipt_sha256, entries, request, ledger)
        print(pin)
    except (Stop, OSError, ValueError, HTTPException) as failure:
        print(seal(out / "transport-stop.safe.json", {"study": STUDY, "phase": a.action, "requests": ledger,
                   "status": "stopped", "reason": public_message(failure)}))
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
