"""Acquire and privately freeze the exact E317 Census geography roster."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO, StringIO
from itertools import combinations
import json
import os
from pathlib import Path
from re import fullmatch
from stat import S_IFMT, S_IFREG
from time import monotonic, sleep
from unicodedata import normalize
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
from zlib import error as CompressionError

import fixture_e317 as frozen_ranking


HERE = Path(__file__).resolve().parent
PROSPECTIVE = "786c1b57dea33687a865f0cd864d918617980778f4d4669c34524110e046195c"
SOURCE_DESIGN = "633682e6c542241d2a7959ea93a1d5ecbf12bf0f054432af0d8e58defd1f1ec9"
ZIP_URL = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_place_national.zip"
PRIOR = {
    "E102": ("audited-v1/resolve-receipt.json", "dfc72e7e401fb9e30f1b3e245d0423ef088c8bcba49ec8a84f6717d9fa1f7ff9"),
    "E103": ("film_title_transfer/fixed-v1/resolve-receipt.json",
             "8b39e13b892de9c72cbbf4a55fb2e4b837537a29abc38c1f1d032e4117deb1fb"),
    "E103_history": ("film_title_transfer/fixed-v1/history-receipt.json",
                     "16f51d858680770e374668f1fcc7a4d3f11d3d0afa6b43dc394d41df84eee62b"),
    "E106_scope": ("film_title_transfer/typed_replay_v1/protocol.json",
                   "2f2b13ef0f2816f77ef5c068f74e43dfc6fb58dc0f837f4ce961efe30331991e"),
    "E106": ("film_title_transfer/typed_replay_v1/aggregate.json",
             "b4674c8bf9818dbfe27b95fde12b3ad56f9df53d33d66413f59cddbdd6a8518b"),
}
USER_AGENT = "KAMRevisionResearchBot/1.0 (+https://github.com/Jibby2k1/KAM)"


class PhaseFStop(Exception):
    def __init__(self, category, code):
        self.category = category
        self.code = code
        super().__init__(code)


def need(condition, code, category="source"):
    if not condition:
        raise PhaseFStop(category, code)


def hash_bytes(buffer):
    return sha256(buffer).hexdigest()


def canonical(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def checked(path, digest):
    raw = path.read_bytes()
    need(hash_bytes(raw) == digest, "input_pin_mismatch", "preflight")
    return raw


def write_private(directory, name, raw):
    path = directory / name
    with path.open("xb") as output:
        os.fchmod(output.fileno(), 0o600)
        output.write(raw)
        output.flush()
        os.fsync(output.fileno())
    return hash_bytes(raw)


def official_plan():
    checked(HERE / "PROSPECTIVE_E317.md", PROSPECTIVE)
    config = json.loads(checked(HERE / "SOURCE_DESIGN_E317.json", SOURCE_DESIGN))
    need(config["frame"]["url"] == ZIP_URL and config["caps"]["census_head"] == 1
         and config["caps"]["census_get"] == 2 and config["reused_api_rules"]["user_agent"] == USER_AGENT
         and config["identity"]["allow_redirects"] is False, "unexpected source authority", "preflight")
    return config


def prior_exact(prior_root, timeqa_metadata):
    payloads = {key: json.loads(checked(prior_root / path, pin)) for key, (path, pin) in PRIOR.items()}
    result = {"studies": {}, "exact_census_geoids": [],
              "other_prior_exact_geoid_input_available": False}
    for key in ("E102", "E103"):
        source = payloads[key]
        mapping = source["mapping"]
        need(source["metadata_scope_admitted"] is True and mapping
             and all(fullmatch(r"Q[1-9][0-9]*", qid) for qid in mapping.values()),
             "prior_exact_identity_scope_unverified", "preflight")
        result["studies"][key] = {"canonical_enwiki_sitelink_title_to_qid": mapping}
    known = set(payloads["E103"]["mapping"].values())
    need(all(row["qid"] in known for row in payloads["E103_history"])
         and payloads["E106_scope"]["inputs"]["fixed-v1/resolve-receipt.json"] == PRIOR["E103"][1]
         and payloads["E106"]["source_text_or_identity_emitted"] is False,
         "prior_E106_source_links_unverified", "preflight")
    result["studies"]["E106"] = {"covers_pinned_E103_film_identity_mapping_union": True}
    metadata = json.loads(timeqa_metadata.read_bytes())
    need(type(metadata["train_document_rows_opened"]) in (int, bool)
         and not metadata["train_document_rows_opened"],
         "unexpected_temporal_exposure_scope", "preflight")
    result["timeqa_exposure"] = {"metadata_only_no_document_rows": True,
                                "receipt_sha256": hash_bytes(timeqa_metadata.read_bytes())}
    return result


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class CountedRequest:
    method: str
    started_utc: str
    http_status: int = None
    content_length: int = None
    response_bytes: int = 0


class Transport:
    def __init__(self, config, private):
        self.private = private
        self.opener = build_opener(NoRedirect())
        self.limit = config["caps"]["census_file_max_encoded_bytes"]
        self.total_limit = config["caps"]["census_total_encoded_bytes"]
        self.pace = config["reused_api_rules"]["start_pacing_seconds"]
        self.timeout = config["reused_api_rules"]["request_timeout_seconds"]
        self.events = []
        self.start = None

    def fetch(self, method, expected_length=None):
        sequence = ("HEAD", "GET", "GET")
        need(len(self.events) < len(sequence) and sequence[len(self.events)] == method,
             "unregistered_request", "transport")
        if self.start is not None:
            sleep(max(0, self.pace - (monotonic() - self.start)))
        event = CountedRequest(method, stamp())
        self.events.append(event)
        write_private(self.private, f"attempt-{len(self.events)}.json", canonical(vars(event)))
        request = Request(ZIP_URL, method=method, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity",
                                                          "Accept": "application/zip, application/octet-stream"})
        self.start = monotonic()
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                event.http_status = response.status
                need(response.status == 200 and response.url == ZIP_URL, "unexpected_http_scope", "transport")
                encodings = response.headers.get_all("Content-Encoding", [])
                need(not encodings or encodings == ["identity"], "unsupported_wire_encoding", "transport")
                need(response.headers.get("Content-Range") is None, "partial_response", "transport")
                sizes = response.headers.get_all("Content-Length", [])
                need(len(sizes) <= 1 and all(fullmatch(r"[0-9]+", n) for n in sizes),
                     "invalid_content_length", "transport")
                length = int(sizes[0]) if sizes else None
                event.content_length = length
                need(length is None or 0 < length <= self.limit, "wire_size_outside_cap", "transport")
                if method == "HEAD":
                    return length
                need(length is not None or expected_length is None, "expected_declared_length_absent", "transport")
                need(expected_length is None or length == expected_length,
                     "head_and_get_declared_size_mismatch", "transport")
                remaining = min(self.limit, self.total_limit - sum(r.response_bytes for r in self.events))
                need(length is None or length <= remaining, "aggregate_wire_cap", "transport")
                parts = []
                while remaining:
                    data = response.read(min(65536, remaining))
                    if not data:
                        break
                    parts.append(data)
                    event.response_bytes += len(data)
                    remaining -= len(data)
                need(event.response_bytes > 0 and (length == event.response_bytes or
                     (length is None and remaining > 0)), "truncated_or_size_unresolved", "transport")
                return b"".join(parts)
        except HTTPError as error:
            event.http_status = error.code
            error.close()
            raise PhaseFStop("transport", "named_zip_http_denial_or_redirect") from None
        except (URLError, TimeoutError, OSError, EOFError, HTTPException):
            raise PhaseFStop("transport", "named_zip_transport_unavailable") from None


def member_bytes(raw, frame, maximum):
    try:
        need(raw.startswith(b"PK\x03\x04"), "not_a_zip_local_header")
        with ZipFile(BytesIO(raw), "r") as archive:
            members = archive.infolist()
            need(len(members) == 1 and members[0].filename == frame["expected_zip_member"],
                 "unexpected_zip_member_roster")
            member = members[0]
            need(not member.is_dir() and not member.flag_bits & 1 and
                 S_IFMT(member.external_attr >> 16) in (0, S_IFREG) and
                 member.compress_type in (ZIP_DEFLATED, ZIP_STORED),
                 "unexpected_zip_member_type")
            need(0 < member.file_size <= maximum and member.compress_size <= len(raw),
                 "zip_decoded_size_outside_cap")
            with archive.open(member) as entry:
                data = entry.read(maximum)
            need(len(data) == member.file_size, "zip_decoded_size_mismatch")
            # A complete ZipExtFile read checks the central-directory CRC.
            return data
    except (BadZipFile, RuntimeError, NotImplementedError, EOFError, CompressionError):
        raise PhaseFStop("source", "zip_integrity_failed") from None


def formal_lines(data, frame, *, csv_parser):
    try:
        text = data.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError:
        raise PhaseFStop("source", "strict_utf8_schema_failed") from None
    if csv_parser:
        records = csv.reader(StringIO(text, newline=""), delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)
    else:
        records = (line.split("\t") for line in text.splitlines())
    expected = frame["required_header_in_order"]
    fields = ([field.rstrip() for field in row] for row in records)
    need(next(fields, None) == expected, "gazetteer_header_mismatch")
    selected = []
    ids = set()
    for row in fields:
        need(len(row) == len(expected), "gazetteer_row_field_count")
        if csv_parser:
            projection = dict(zip(expected, row))
            record = tuple(projection[k] for k in frame["project_only"])
        else:
            record = (row[0], row[1], row[3], row[4])
        state, geoid, name, lsad = record
        need(fullmatch(r"[A-Z]{2}", state) and fullmatch(r"[0-9]{7}", geoid)
             and fullmatch(r"[0-9]{2}", lsad) and name and geoid not in ids,
             "gazetteer_identity_row_invalid")
        ids.add(geoid)
        selected.append(record)
    need(bool(selected), "gazetteer_rows_absent")
    return selected


def rank(frame, role, label, artifact):
    packed = canonical([frame["domain"], role, label, artifact])
    return hash_bytes(packed), packed


def qualified(rows, frame):
    stripe = {state: role for role, states in frame["roles"].items() for state in states}
    designator = frame["legal_suffix_by_lsad"]
    banks = {role: {} for role in frame["roles"]}
    accepted = []
    rejected = dict.fromkeys(banks, 0)
    for state, code, display_name, lsad in rows:
        role = stripe.get(state)
        if role is None or lsad not in designator:
            continue
        suffix = " " + designator[lsad]
        short = " ".join(normalize("NFKC", display_name).casefold().split())
        if not short.endswith(suffix) or len(short) == len(suffix):
            rejected[role] += 1
            continue
        short = short[:-len(suffix)]
        banks[role].setdefault(short, []).append((state, code))
        accepted.append((state, code, display_name, lsad))
    return banks, accepted, rejected


def exact_roster(rows, frame, reserve):
    banks, accepted, rejected = qualified(rows, frame)
    left, right = banks.values()
    cross = set(left) & set(right)
    reserved_keys = {key for bank in banks.values() for key, hits in bank.items()
                     if any(code in reserve for _, code in hits)}
    observed_rows = {code: (state, title, lsad) for state, code, title, lsad in accepted}
    reserved_codes = {code for bank in banks.values() for key in reserved_keys for _, code in bank.get(key, ())}
    filtered = [row for row in accepted if row[1] not in reserved_codes]
    chosen = {}
    reports = {}
    sort_labels = ("homonym-group", "singleton-group")
    for role, bank in banks.items():
        candidates = {key: {} for key in sort_labels}
        for short, hits in bank.items():
            if short in cross or short in reserved_keys:
                continue
            if len(hits) == 1:
                candidates["singleton-group"][short] = [hits[0][1]]
            else:
                pairs = [sorted((a[1], b[1])) for a, b in combinations(hits, 2) if a[0] != b[0]]
                if pairs:
                    candidates["homonym-group"][short] = min(pairs, key=lambda codes: rank(
                        frame, role, "homonym-pair", [short, codes]))
        groups = {}
        for category, limit in zip(sort_labels, (frame["homonym_components_per_role"],
                                                 frame["singleton_components_per_role"])):
            available = candidates[category]
            order = sorted(available, key=lambda short: rank(frame, role, category, short))
            need(len(order) >= limit, "registered_roster_shape_missed")
            for short in order[:limit]:
                codes = available[short]
                primary = min(codes, key=lambda code: rank(frame, role, "class-representative", [short, code]))
                groups[short] = [codes, primary]
        chosen[role] = groups
        reports[role] = {
            "eligible_rows_before_component_reservations": sum(map(len, bank.values())),
            "suffix_mismatch_exclusions": rejected[role],
            "eligible_homonym_components": len(candidates["homonym-group"]),
            "eligible_singleton_components": len(candidates["singleton-group"]),
            "admitted_homonym_components": sum(len(codes) == 2 for codes, _ in groups.values()),
            "admitted_singleton_components": sum(len(codes) == 1 for codes, _ in groups.values()),
            "admitted_rows": sum(len(codes) for codes, _ in groups.values()),
            "admitted_primary_components": len(groups),
            "admitted_rows_by_state": {s: sum(observed_rows[code][0] == s for codes, _ in groups.values()
                                              for code in codes) for s in frame["roles"][role]},
        }
        need(reports[role]["admitted_rows"] == 16 and reports[role]["admitted_primary_components"] == 10
             and all(len(codes) == 1 or observed_rows[codes[0]][0] != observed_rows[codes[1]][0]
                     for codes, _ in groups.values()), "registered_component_integrity_missed")
    need(chosen == frozen_ranking.frame_generated(filtered[::-1]), "independent_frame_ranking_disagrees")
    private = {role: [{"short_name": short, "primary_geoid": primary, "members": [
        {"geoid": code, "state": observed_rows[code][0], "registered_name": observed_rows[code][1],
         "lsad": observed_rows[code][2]} for code in codes]}
        for short, (codes, primary) in groups.items()] for role, groups in chosen.items()}
    return private, reports, len(cross), len(reserved_keys)


def run(args):
    config = official_plan()
    reserve = prior_exact(args.prior_root, args.timeqa_metadata)
    args.output.mkdir(mode=0o700)
    private = args.output / "owner-only"
    private.mkdir(mode=0o700)
    attempt = Transport(config, private)
    safe = {"phase": "F", "source_design_sha256": SOURCE_DESIGN, "prospective_sha256": PROSPECTIVE,
            "source_url": ZIP_URL, "scope": "population-free Census geography frame",
            "Wikidata_metadata_or_body_requests": 0, "population_fields_opened": 0,
            "prior_identity_sources_pinned": {key: pin for key, (_, pin) in PRIOR.items()},
            "temporal_exposure_receipt_metadata_only_sha256": reserve["timeqa_exposure"]["receipt_sha256"],
            "identifiers_names_or_roles_emitted": False}
    try:
        expected = attempt.fetch("HEAD")
        first = attempt.fetch("GET", expected)
        frame = config["frame"]
        cap = config["caps"]["census_member_max_decoded_bytes"]
        member = member_bytes(first, frame, cap)
        rows = formal_lines(member, frame, csv_parser=False)
        second = attempt.fetch("GET", expected)
        need(first == second, "two_native_zip_responses_differ")
        independent = member_bytes(second, frame, cap)
        need(member == independent and rows == formal_lines(independent, frame, csv_parser=True),
             "independent_zip_projection_disagrees")
        roster, counts, removed_cross, prior_removed = exact_roster(rows, frame, set(reserve["exact_census_geoids"]))
        safe.update({"status": "phase_F_roster_admitted", "two_byte_identical_native_gets": True,
                     "independent_zip_and_row_projection_agreement": True,
                     "zip_sha256": write_private(private, "named-census-geography.zip", first),
                     "decompressed_member_sha256": hash_bytes(member), "member_decoded_bytes": len(member),
                     "national_geography_rows": len(rows),
                     "projected_geography_sha256": write_private(private, "projected-geography.json",
                                                                  canonical({"columns": frame["project_only"],
                                                                             "rows": rows})),
                     "cohort_counts": counts, "cross_role_short_name_components_reserved": removed_cross,
                     "prior_exact_census_geoid_component_exclusions": prior_removed,
                     "prior_exact_Census_GEOID_input_available": bool(reserve["exact_census_geoids"]),
                     "role_roster_sha256": {role: hash_bytes(canonical(data)) for role, data in roster.items()},
                     "owner_only_roster_sha256": write_private(private, "roster.json", canonical(roster)),
                     "prior_qid_sitelink_reservation_sha256": write_private(private, "prior-exact-reservations.json",
                                                                          canonical(reserve))})
    except PhaseFStop as stop:
        safe.update({"status": "phase_F_stopped", "stop_category": stop.category, "stop_code": stop.code})
    safe["requests"] = [vars(entry) for entry in attempt.events]
    safe["total_response_body_bytes"] = sum(entry.response_bytes for entry in attempt.events)
    print(write_private(args.output, "phase-f-safe.json", canonical(safe)), flush=True)
    return 0 if safe["status"] == "phase_F_roster_admitted" else 2


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-root", type=Path, required=True)
    parser.add_argument("--timeqa-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        return run(args)
    except PhaseFStop as stop:
        raise SystemExit(f"Phase F {stop.category} stop ({stop.code})") from None


if __name__ == "__main__":
    raise SystemExit(main())
