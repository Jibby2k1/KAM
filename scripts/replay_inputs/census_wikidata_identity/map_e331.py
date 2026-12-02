"""Current identity-only WDQS scout for the fixed Census roster."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import signal
import stat
from time import monotonic, sleep
from unicodedata import normalize
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

HERE = Path(__file__).resolve().parent
PLAN_SHA = "7ff783c128922807656c813664d48a5d35a295968eda49488e9cd21e795ad290"
ROLES = {
    "development": {"IA": "19", "IL": "17", "IN": "18", "OH": "39"},
    "confirmation": {"AL": "01", "GA": "13", "NC": "37", "SC": "45"},
}
SUFFIX = {"25": "city", "43": "town", "47": "village"}
GEOID = re.compile(r"[0-9]{7}\Z")
QID = re.compile(r"Q[1-9][0-9]{0,14}\Z")
ITEM_URI = re.compile(r"http://www\.wikidata\.org/entity/(Q[1-9][0-9]{0,14})\Z")
JSON_RESULT = "application/sparql-results+json"


class Stop(Exception):
    """Only registered safe stop codes may be emitted."""


class WallTimeout(Exception):
    pass


def need(ok, reason):
    if not ok:
        raise Stop(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(document):
    return json.dumps(document, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate_json_key")
        result[key] = value
    return result


def parse(raw):
    def bad_constant(_):
        raise Stop("nonfinite_json_constant")

    try:
        return json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=unique_object,
                          parse_constant=bad_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise Stop("invalid_json") from None


def fields(value, expected):
    return type(value) is dict and value.keys() == set(expected)


def check_owner_input(path, expected):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        status = os.fstat(stream.fileno())
        need(stat.S_ISREG(status.st_mode) and status.st_uid == os.getuid()
             and (status.st_mode & 0o077) == 0 and 0 < status.st_size < 131072,
             "owner_input_permissions_or_size_invalid")
        raw = stream.read(131072)
    need(len(raw) == status.st_size and digest(raw) == expected, "owner_input_pin_changed")
    return parse(raw)


def roster_view(source):
    need(fields(source, ROLES), "roster_role_schema_invalid")
    output = {}
    all_names, all_geoids = set(), set()
    for role, states in ROLES.items():
        entries = source[role]
        need(type(entries) is list and len(entries) == 10, "roster_role_shape_invalid")
        by_component = []
        for entry in entries:
            need(fields(entry, ("short_name", "primary_geoid", "members")),
                 "roster_component_schema_invalid")
            name, primary, members = (entry[k] for k in ("short_name", "primary_geoid", "members"))
            need(type(name) is str and 0 < len(name) < 256 and name not in all_names
                 and type(members) is list and len(members) in (1, 2), "roster_component_invalid")
            all_names.add(name)
            codes, member_states = [], set()
            for member in members:
                need(fields(member, ("geoid", "state", "registered_name", "lsad")),
                     "roster_member_schema_invalid")
                code, state, spelling, lsad = (
                    member[k] for k in ("geoid", "state", "registered_name", "lsad")
                )
                need(type(code) is str and GEOID.fullmatch(code) and code not in all_geoids
                     and type(state) is str and state in states and code[:2] == states[state]
                     and state not in member_states and type(spelling) is str
                     and type(lsad) is str and lsad in SUFFIX, "roster_member_invalid")
                normalized = " ".join(normalize("NFKC", spelling).casefold().split())
                need(normalized == name + " " + SUFFIX[lsad], "roster_member_component_mismatch")
                codes.append(code)
                member_states.add(state)
                all_geoids.add(code)
            need(primary in codes, "roster_primary_invalid")
            by_component.append(tuple(sorted(codes)))
        need(sum(len(group) == 2 for group in by_component) == 6, "roster_homonym_shape_invalid")
        output[role] = sorted(by_component)
    need(len(all_geoids) == 32, "roster_geoid_count_invalid")
    return output


def prior_view(source):
    need(fields(source, ("studies", "exact_census_geoids", "other_prior_exact_geoid_input_available",
                          "timeqa_exposure")), "prior_schema_invalid")
    studies, geoids = source["studies"], source["exact_census_geoids"]
    need(fields(studies, ("E102", "E103", "E106")) and type(geoids) is list
         and all(type(code) is str and GEOID.fullmatch(code) for code in geoids)
         and type(source["other_prior_exact_geoid_input_available"]) is bool, "prior_fields_invalid")
    need(studies["E106"] == {"covers_pinned_E103_film_identity_mapping_union": True},
         "prior_E106_ancestry_unverified")
    timeqa = source["timeqa_exposure"]
    need(fields(timeqa, ("metadata_only_no_document_rows", "receipt_sha256"))
         and timeqa["metadata_only_no_document_rows"] is True
         and type(timeqa["receipt_sha256"]) is str
         and re.fullmatch(r"[0-9a-f]{64}", timeqa["receipt_sha256"]), "prior_timeqa_scope_unverified")
    reserved = set()
    for key in ("E102", "E103"):
        spec = studies[key]
        need(fields(spec, ("canonical_enwiki_sitelink_title_to_qid",)), "prior_study_schema_invalid")
        mapping = spec["canonical_enwiki_sitelink_title_to_qid"]
        need(type(mapping) is dict and mapping
             and all(type(qid) is str and QID.fullmatch(qid)
                     for qid in mapping.values()), "prior_qid_shape_invalid")
        reserved.update(mapping.values())
    return set(geoids), reserved


def exact_batches(roster):
    batches = []
    for role in ROLES:
        codes = sorted(code for group in roster[role] for code in group)
        need(len(codes) == len(set(codes)) == 16, "batch_roster_shape_invalid")
        batches.extend((tuple(codes[:8]), tuple(codes[8:])))
    need(len(set().union(*map(set, batches))) == 32, "batch_roster_overlap")
    return batches


def query_text(codes):
    need(len(codes) == len(set(codes)) == 8
         and all(type(code) is str and GEOID.fullmatch(code) for code in codes),
         "query_roster_invalid")
    literal_to_geo = {literal: code for code in codes for literal in (code, code[:2] + "-" + code[2:])}
    literals = " ".join(json.dumps(literal) for literal in literal_to_geo)
    query = (
        "PREFIX p: <http://www.wikidata.org/prop/>\n"
        "PREFIX ps: <http://www.wikidata.org/prop/statement/>\n"
        "PREFIX wikibase: <http://wikiba.se/ontology#>\n"
        "SELECT DISTINCT ?code ?item WHERE {\n"
        "  VALUES ?code { " + literals + " }\n"
        "  VALUES ?rank { wikibase:NormalRank wikibase:PreferredRank }\n"
        "  ?item p:P774 ?statement .\n"
        "  ?statement ps:P774 ?code ; wikibase:rank ?rank .\n"
        "} ORDER BY ?code ?item LIMIT 65"
    )
    return query, literal_to_geo


def response_bindings(raw, allowed, row_cap=64):
    payload = parse(raw)
    need(fields(payload, ("head", "results"))
         and fields(payload["head"], ("vars",)) and payload["head"]["vars"] == ["code", "item"]
         and fields(payload["results"], ("bindings",)), "wdqs_response_schema_invalid")
    rows = payload["results"]["bindings"]
    need(type(rows) is list and len(rows) <= row_cap, "wdqs_row_cap_or_shape_invalid")
    observed = set()
    for row in rows:
        need(fields(row, ("code", "item")) and fields(row["item"], ("type", "value")),
             "wdqs_binding_projection_invalid")
        code = row["code"]
        need(fields(code, ("type", "value")) or
             (fields(code, ("type", "value", "datatype")) and
              code["datatype"] == "http://www.w3.org/2001/XMLSchema#string"),
             "wdqs_binding_projection_invalid")
        literal, iri = row["code"]["value"], row["item"]["value"]
        need(row["code"]["type"] == "literal" and type(literal) is str and literal in allowed,
             "wdqs_outside_code_allowlist")
        match = ITEM_URI.fullmatch(iri) if isinstance(iri, str) else None
        need(row["item"]["type"] == "uri" and match, "wdqs_noncanonical_item_uri")
        observation = (literal, match.group(1))
        need(observation not in observed, "wdqs_duplicate_distinct_binding")
        observed.add(observation)
    return [(allowed[literal], qid) for literal, qid in sorted(observed)]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, stream, code, message, headers, target):
        return None


@contextmanager
def deadline(seconds):
    def expired(_signum, _frame):
        raise WallTimeout

    need(seconds > 0, "wdqs_total_wall_cap")
    prior = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Transport:
    def __init__(self, plan, *, opener=None, now=monotonic, pause=sleep):
        self.plan = plan
        self.opener = opener if opener is not None else build_opener(NoRedirect())
        self.now, self.pause = now, pause
        self.begin, self.last_start = now(), None
        self.events = []
        self.bytes_observed = 0

    def request(self, codes):
        plan = self.plan
        need(len(self.events) < plan["maximum_calls"], "unexpected_extra_wdqs_request")
        query, allow = query_text(codes)
        url = plan["endpoint"] + "?" + urlencode({"query": query, "format": "json"})
        need(len(url) <= 2048, "wdqs_query_length_outside_cap")
        if self.last_start is not None:
            self.pause(max(0, plan["request_pacing_start_seconds"] - (self.now() - self.last_start)))
        self.last_start = self.now()
        seconds = min(plan["per_request_wall_seconds"],
                      plan["whole_attempt_wall_seconds"] - (self.last_start - self.begin))
        need(seconds > 0, "wdqs_total_wall_cap")
        event = {"request": len(self.events) + 1, "start_utc": stamp(), "status": None,
                 "body_bytes": 0}
        self.events.append(event)
        request = Request(url, headers={"User-Agent": plan["user_agent"], "Accept": JSON_RESULT,
                                        "Accept-Encoding": "identity"}, method="GET")
        cap = min(plan["response_byte_cap"], plan["whole_response_byte_cap"] - self.bytes_observed)
        need(cap > 0, "wdqs_total_byte_cap")
        try:
            with deadline(seconds), self.opener.open(request, timeout=seconds) as response:
                event["status"] = response.status
                need(response.status == 200 and response.geturl() == url, "wdqs_response_route_changed")
                types = response.headers.get_all("Content-Type", [])
                need(len(types) == 1 and types[0].partition(";")[0].strip().lower() == JSON_RESULT,
                     "wdqs_result_media_type_invalid")
                encoding = response.headers.get_all("Content-Encoding", [])
                need(encoding in ([], ["identity"])
                     and response.headers.get("Content-Range") is None, "wdqs_encoded_or_partial_result")
                lengths = response.headers.get_all("Content-Length", [])
                need(len(lengths) <= 1 and all(re.fullmatch(r"[0-9]{1,6}", n) for n in lengths),
                     "wdqs_length_header_invalid")
                declared = int(lengths[0]) if lengths else None
                need(declared is None or 0 < declared <= cap, "wdqs_body_above_cap")
                raw = response.read(cap)
                event["body_bytes"] = len(raw)
                self.bytes_observed += len(raw)
                need(0 < len(raw) <= cap and
                     (len(raw) == declared if declared is not None else len(raw) < cap),
                     "wdqs_body_truncated_or_at_unconfirmed_cap")
                return response_bindings(raw, allow, plan["result_row_cap"])
        except HTTPError as error:
            event["status"] = error.code
            error.close()
            raise Stop("wdqs_http_rejected_or_redirected") from None
        except (HTTPException, URLError, OSError, WallTimeout):
            raise Stop("wdqs_transport_unavailable_or_timed_out") from None
        finally:
            event["elapsed_seconds"] = round(self.now() - self.last_start, 6)


def score(roster, observed, prior_geoids, prior_qids, plan):
    codes_in_scope = set().union(*(set(group) for groups in roster.values() for group in groups))
    per_code = {code: set() for code in codes_in_scope}
    mirrored = defaultdict(set)
    normalized_duplicates = 0
    for code, qid in observed:
        need(code in per_code, "observed_geoid_outside_roster")
        normalized_duplicates += qid in per_code[code]
        per_code[code].add(qid)
        mirrored[qid].add(code)
    contradictory = {qid for qid, codes in mirrored.items() if len(codes) > 1}
    role_reports, usable = {}, {}
    for role, groups in roster.items():
        group_reports = Counter()
        records = []
        codes = [code for group in groups for code in group]
        for group in groups:
            group_qids = set().union(*(per_code[code] for code in group))
            reasons = []
            if any(not per_code[code] for code in group):
                reasons.append("components_with_unmapped_member")
            if any(len(per_code[code]) > 1 for code in group):
                reasons.append("components_with_ambiguous_member")
            if group_qids & contradictory:
                reasons.append("components_with_shared_qid")
            if group_qids & prior_qids:
                reasons.append("components_with_prior_qid")
            if set(group) & prior_geoids:
                reasons.append("components_with_prior_geoid")
            group_reports.update(reasons)
            if reasons:
                continue
            records.append([[code, next(iter(per_code[code]))] for code in group])
        unique = sum(len(per_code[code]) == 1 for code in codes)
        usable_count = sum(map(len, records))
        complete = sum(len(group) == 2 for group in records)
        groups_blocked = {
            key: group_reports[key] for key in (
                "components_with_unmapped_member", "components_with_ambiguous_member",
                "components_with_shared_qid", "components_with_prior_qid",
                "components_with_prior_geoid"
            )
        }
        role_reports[role] = {
            "rows": len(codes),
            "unmapped": sum(not per_code[code] for code in codes),
            "unique_before_component_checks": unique,
            "ambiguous": sum(len(per_code[code]) > 1 for code in codes),
            "codes_touching_prior_qid": sum(bool(per_code[code] & prior_qids) for code in codes),
            "shared_qid_implicated_codes": sum(bool(per_code[code] & contradictory) for code in codes),
            "withheld_whole_components": len(groups) - len(records),
            "withheld_component_reasons_nonexclusive": groups_blocked,
            "usable_unique_ids": usable_count,
            "complete_two_member_homonym_components": complete,
            "failed_usable_id_floor": usable_count < plan["unique_usable_ids_floor_each"],
            "failed_complete_homonym_floor": complete < plan["complete_homonym_components_floor_each"],
        }
        usable[role] = records
    pass_gate = all(not row["failed_usable_id_floor"] and not row["failed_complete_homonym_floor"]
                    for row in role_reports.values())
    private = {role: [
        [{"geoid": code, "current_candidates": sorted(per_code[code])} for code in group]
        for group in groups] for role, groups in roster.items()}
    return {"roles": role_reports, "distinct_shared_qids_across_all_input_geoids": len(contradictory),
            "collapsed_optional_hyphen_repeat_bindings": normalized_duplicates,
            "potential_history_admission": pass_gate}, {"observed_components": private,
                                                          "usable_components": usable}


def private_write(path, raw):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(raw)


def run(args, plan):
    need(args.authorization == plan["owner_authorization_value"], "owner_authorization_missing")
    args.output.mkdir(mode=0o700)
    transport = None
    safe = {
        "study": plan["study"], "plan_sha256": PLAN_SHA, "started_utc": stamp(),
        "predecessor_pins": plan["pinned_predecessors"],
        "scope": "current WDQS P774 exact identity only",
        "records_or_queries_exported": False, "history_reads": 0, "population_reads": 0,
        "sitelink_label_edit_or_comment_fields_requested": 0, "retries": 0,
        "alternate_hosts": 0, "potential_history_admission": False,
        "status": "stop", "source_candidates_complete": False,
    }
    try:
        pins = plan["pinned_predecessors"]
        roster = roster_view(check_owner_input(args.roster, pins["E329_roster_sha256"]))
        prior = prior_view(check_owner_input(args.prior, pins["E329_prior_reservation_sha256"]))
        batches = exact_batches(roster)
        transport = Transport(plan)
        observed = [pair for batch in batches for pair in transport.request(batch)]
        need(len(transport.events) == 4, "wdqs_complete_four_call_shape_invalid")
        counts, private = score(roster, observed, *prior, plan)
        safe.update(counts)
        safe["owner_projection_sha256"] = private_write(
            args.output / "identity-projection.owner-only.json", canonical(private))
        safe["source_candidates_complete"] = True
        safe["status"] = ("current_identity_gate_passed" if safe["potential_history_admission"]
                          else "current_identity_capacity_stop")
    except Stop as error:
        safe["stop_code"] = str(error)
    except OSError:
        safe["stop_code"] = "owner_local_io_error"
    finally:
        safe["attempts"] = transport.events if transport else []
        safe["requests"] = len(safe["attempts"])
        safe["bytes"] = sum(event["body_bytes"] for event in safe["attempts"])
        safe["finished_utc"] = stamp()
        private_write(args.output / "aggregate.safe.json", canonical(safe))
    print(json.dumps({"status": safe["status"], "requests": safe["requests"],
                      "potential_history_admission": safe["potential_history_admission"]}))
    return 0 if safe["status"] != "stop" else 2


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorization", required=True)
    args = parser.parse_args()
    try:
        raw = (HERE / "SOURCE_DESIGN_E331.json").read_bytes()
        need(digest(raw) == PLAN_SHA, "design_lock_mismatch")
        return run(args, parse(raw))
    except (Stop, OSError):
        print('{"status":"local_preflight_stop","requests":0}')
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
