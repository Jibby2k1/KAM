#!/usr/bin/env python3
"""Bounded Wikimedia age-prefiltered metadata pass and a generated offline fixture."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
import json
from pathlib import Path
import sys
from time import monotonic, sleep
from unicodedata import normalize
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener
from zlib import error as CompressionError


HERE = Path(__file__).resolve().parent
PRIOR = "wikimedia_disambiguation_metadata"
PROTOCOL_SHA256 = "e3b4bac7a5a54b78d02a9ff28d3bc849da4755e5aad793f142195ad8158dc6c2"
STATUS = ("visible", "missing_page", "no_revision_at_cutoff", "hidden_or_incomplete_fields")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def import_prior(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise SystemExit("prior metadata runner differs from the frozen hash")
    scope = {"__file__": str(path), "__name__": "frozen_prior_revision_metadata"}
    exec(compile(raw, str(path), "exec"), scope)
    return scope


def read_protocol():
    path = HERE / "protocol.json"
    if digest(path) != PROTOCOL_SHA256:
        raise SystemExit("age-prefilter protocol fingerprint mismatch")
    return json.loads(path.read_bytes())


def canonical_digest(obj):
    payload = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    return sha256(payload).hexdigest()


def write_once(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=True, indent=2, sort_keys=True)
        output.write("\n")


def title_key(title):
    folded = " ".join(normalize("NFKC", title).casefold().replace("_", " ").split())
    return folded.removesuffix(" (disambiguation)")


def query_rows(payload, key, stop):
    if not isinstance(payload, dict):
        raise stop("unexpected_json_shape")
    if any(k in payload for k in ("error", "errors", "warnings")):
        error = payload.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        raise stop(code if code in {"maxlag", "ratelimited", "readonly"} else "unexpected_api_instruction")
    if set(payload) - {"batchcomplete", "continue", "query"}:
        raise stop("unexpected_envelope_fields")
    query = payload.get("query")
    if not isinstance(query, dict) or set(query) != {key} or not isinstance(query[key], list):
        raise stop("unexpected_query_result_shape")
    return query[key]


def category_rows(payload, maximum, stop):
    rows = query_rows(payload, "categorymembers", stop)
    if len(rows) > maximum:
        raise stop("unexpected_category_count")
    result = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {"pageid", "ns", "title"}
            or type(row["pageid"]) is not int
            or row["pageid"] <= 0
            or type(row["ns"]) is not int
            or row["ns"] != 0
            or not isinstance(row["title"], str)
            or not title_key(row["title"])
        ):
            raise stop("unexpected_category_member_fields")
        result.append((row["pageid"], title_key(row["title"])))
    return result


def disjoint_representatives(old, current):
    """Group across both slices before removing groups touched by the old slice."""
    all_rows = old + current
    parent = list(range(len(all_rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    seen = {}
    for index, (page_id, key) in enumerate(all_rows):
        for identity in (page_id, key):
            if identity in seen:
                parent[root(index)] = root(seen[identity])
            else:
                seen[identity] = index

    old_groups = {root(i) for i in range(len(old))}
    first = {}
    blocked = Counter()
    for index in range(len(old), len(all_rows)):
        group = root(index)
        if group in old_groups:
            blocked[group] += 1
        else:
            first.setdefault(group, all_rows[index][0])
    return list(first.values()), {
        "old_overlap_groups": len(blocked),
        "old_overlap_rows": sum(blocked.values()),
        "disjoint_unique_groups": len(first),
        "disjoint_duplicate_rows": len(current) - sum(blocked.values()) - len(first),
    }


def page_revision_rows(payload, page_id, stop):
    rows = query_rows(payload, "pages", stop)
    if len(rows) != 1 or not isinstance(rows[0], dict):
        raise stop("unexpected_page_count")
    page = rows[0]
    if set(page) - {"pageid", "title", "ns", "revisions", "missing", "invalid"}:
        raise stop("unexpected_page_fields")
    if "missing" in page or "invalid" in page:
        if page.get("revisions") or (("pageid" in page) and page["pageid"] != page_id):
            raise stop("invalid_missing_page_row")
        return None
    if type(page.get("pageid")) is not int or page["pageid"] != page_id:
        raise stop("unstable_page_id")
    if type(page.get("ns")) is not int or page["ns"] != 0:
        raise stop("unstable_page_namespace")
    revisions = page.get("revisions", [])
    if not isinstance(revisions, list) or len(revisions) > 1 or any(not isinstance(r, dict) for r in revisions):
        raise stop("unexpected_revision_count")
    return revisions


def inspect_age(payload, page_id, limit, prior):
    stop, time_of = prior["Stop"], prior["time_of"]
    revisions = page_revision_rows(payload, page_id, stop)
    if revisions is None:
        return "missing_page", None
    if not revisions:
        return "no_revision_at_cutoff", None
    revision = revisions[0]
    keys = {"revid", "parentid", "timestamp"}
    if set(revision) - keys - {"texthidden", "suppressed"}:
        raise stop("out_of_scope_age_revision_fields")
    if "timestamp" in revision and time_of(revision["timestamp"]) > time_of(limit):
        raise stop("revision_after_age_cutoff")
    if set(revision) != keys:
        return "hidden_or_incomplete_fields", None
    if (
        type(revision["revid"]) is not int
        or revision["revid"] <= 0
        or type(revision["parentid"]) is not int
        or revision["parentid"] < 0
    ):
        raise stop("invalid_age_revision_identifiers")
    return "visible", revision


class Session:
    def __init__(self, plan, prior):
        self.plan = plan
        self.prior = prior
        self.attempts = Counter(category=0, age=0, endpoint=0)
        self.body_bytes = {"wire_body_bytes": 0, "decoded_body_bytes": 0}
        self.opener = build_opener(prior["RejectRedirect"]())
        self.last_finish = None

    def query(self, stage, params):
        cfg, stop = self.plan["pacing"], self.prior["Stop"]
        if (
            sum(self.attempts.values()) >= cfg["total_attempt_cap"]
            or self.attempts[stage] >= cfg["stage_attempt_caps"][stage]
        ):
            raise stop("attempt_cap")
        if self.last_finish is not None:
            sleep(max(0, cfg["min_seconds_after_previous_end"] - (monotonic() - self.last_finish)))
        req = Request(
            self.plan["api"] + "?" + urlencode({**self.plan["base_query"], **params}),
            headers={"User-Agent": self.plan["user_agent"], "Accept": "application/json", "Accept-Encoding": "gzip"},
        )
        self.attempts[stage] += 1
        try:
            return self._fetch(req)
        finally:
            self.last_finish = monotonic()

    def _fetch(self, req):
        cfg, stop, read = self.plan["pacing"], self.prior["Stop"], self.prior["read_bounded"]
        try:
            with self.opener.open(req, timeout=cfg["timeout_seconds"]) as stream:
                if stream.status != 200 or stream.headers.get("Retry-After") is not None:
                    raise stop("status_or_retry_instruction")
                if stream.headers.get_content_type() != "application/json":
                    raise stop("unexpected_content_type")
                remaining = cfg["total_wire_bytes"] - self.body_bytes["wire_body_bytes"]
                declared = stream.headers.get("Content-Length")
                if declared is not None and (
                    not declared.isascii() or not declared.isdigit() or int(declared) > min(remaining, cfg["per_body_bytes"])
                ):
                    raise stop("content_length_budget")
                wire = read(stream, cfg["per_body_bytes"], self.body_bytes, "wire_body_bytes", cfg["total_wire_bytes"])
                coding = stream.headers.get("Content-Encoding", "").lower()
                if coding == "gzip":
                    decoded = gzip.GzipFile(fileobj=BytesIO(wire))
                elif coding in ("", "identity"):
                    decoded = BytesIO(wire)
                else:
                    raise stop("unexpected_content_encoding")
                with decoded as response:
                    raw = read(
                        response, cfg["per_body_bytes"], self.body_bytes, "decoded_body_bytes", cfg["total_decoded_bytes"]
                    )
        except HTTPError as exc:
            exc.close()
            raise stop(f"http_{exc.code}") from None
        except URLError as exc:
            if isinstance(exc.reason, PermissionError):
                raise stop("local_permission_before_response") from None
            raise stop("dns_or_transport_unavailable") from None
        except (OSError, EOFError, HTTPException, CompressionError):
            raise stop("transport_or_body_decode_failed") from None
        try:
            return json.loads(raw), sha256(raw).hexdigest()
        except (UnicodeError, ValueError):
            raise stop("response_not_json") from None


def params_for_revision(plan, page_id, date, field_name):
    return {
        **plan["revision_query"],
        "pageids": str(page_id),
        "rvstart": date,
        "rvprop": plan[field_name],
    }


def audit(plan, prior, old, session, lock_path):
    stop = prior["Stop"]
    age_counts = Counter(dict.fromkeys(STATUS, 0))
    endpoints = {
        tag: Counter(
            pages_planned=6, endpoint_attempts=0, complete_records=0, missing_page=0,
            no_revision_at_cutoff=0, hidden_or_incomplete_fields=0, complete_pairs=0,
            incomplete_pairs=0, different_visible_sha1_pairs=0, different_byte_size_pairs=0,
            different_revision_id_pairs=0, same_revision_consistency_pairs=0,
        )
        for tag in plan["cohorts"]
    }
    category_stats = selection_stats = category_sha = lock_sha = None
    selected = []
    stopped = None
    age_gate = False
    try:
        payload, category_sha = session.query("category", plan["category_query"])
        new = category_rows(payload, plan["pacing"]["stage_attempt_caps"]["age"], stop)
        reps, selection_stats = disjoint_representatives(old, new)
        category_stats = {
            "returned_rows": len(new),
            "remote_continuation_offered": "continue" in payload,
            "continuation_used": False,
        }
        for pid in reps:
            query = params_for_revision(plan, pid, plan["age_cutoff"], "age_revision_fields")
            payload, _ = session.query("age", query)
            status, parsed = inspect_age(payload, pid, plan["age_cutoff"], prior)
            age_counts[status] += 1
            if status == "visible":
                tag = "early" if len(selected) % 2 == 0 else "late"
                selected.append((pid, tag, parsed))
                if len(selected) == plan["selection"]["eligible_groups"]:
                    break
        age_gate = len(selected) == plan["selection"]["eligible_groups"]
        if not age_gate:
            raise stop("insufficient_age_qualified_groups")
        write_once(lock_path, {
            "protocol": plan["protocol"],
            "protocol_sha256": PROTOCOL_SHA256,
            "category_response_sha256": category_sha,
            "prior_category_response_sha256": plan["prior_category_response_sha256"],
            "selected_ordinal_cohort_and_age_metadata_sha256": canonical_digest(selected),
            "selection": {"early": 6, "late": 6, "age_visible_groups": 12},
            "prior_slice_members_checked": len(old),
            "endpoint_attempts_before_freeze": session.attempts["endpoint"],
            "stage_attempts_at_freeze": dict(session.attempts),
        })
        lock_sha = digest(lock_path)
        for pid, tag, _ in selected:
            row, pair = endpoints[tag], []
            for cutoff in plan["cohorts"][tag]:
                query = params_for_revision(plan, pid, cutoff, "endpoint_revision_fields")
                row["endpoint_attempts"] += 1
                payload, _ = session.query("endpoint", query)
                page_revision_rows(payload, pid, stop)
                status, parsed = prior["metadata"](payload, pid, cutoff)
                row["complete_records" if status == "complete_record" else status] += 1
                pair.append(parsed)
            prior["add_pair"](row, pair)
    except stop as exc:
        stopped = str(exc)
    gate = plan["gate"]
    endpoint_gate = (
        stopped is None
        and age_gate
        and session.attempts["endpoint"] == gate["required_endpoint_attempts"]
        and all(
            row["complete_pairs"] >= gate["min_complete_pairs_per_cohort"]
            and row["different_visible_sha1_pairs"] >= gate["min_changed_visible_sha1_pairs_per_cohort"]
            for row in endpoints.values()
        )
    )
    return {
        "protocol": plan["protocol"],
        "protocol_sha256": PROTOCOL_SHA256,
        "runner_sha256": digest(Path(__file__)),
        "prior_metadata_runner_sha256": plan["prior_metadata_runner_sha256"],
        "prior_category_response_sha256": plan["prior_category_response_sha256"],
        "prior_slice_members_checked": len(old),
        "category_response_sha256": category_sha,
        "category_counts": category_stats,
        "grouping_counts": selection_stats,
        "age_screen_counts": dict(age_counts),
        "age_prefilter_gate": age_gate,
        "prefilter_lock_sha256": lock_sha,
        "endpoint_cohorts": endpoints,
        "source_metadata_advance_gate": endpoint_gate,
        "stage_attempts": dict(session.attempts),
        "attempts_total": sum(session.attempts.values()),
        "body_bytes": session.body_bytes,
        "stop_code": stopped,
        "scope": "Dated availability of current category members and visible revision hash differences.",
        "content_requests": 0,
        "editor_field_requests": 0,
        "raw_response_rows_written": 0,
        "generated_fixture_gate": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-runner", type=Path, default=HERE.parent / PRIOR / "revision_metadata.py")
    parser.add_argument("--old-category", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = read_protocol()
    prior = import_prior(args.old_runner, plan["prior_metadata_runner_sha256"])
    prior["self_check"](plan)
    from check_fixture import check
    check(plan, prior)
    if args.old_category is None and args.output is None:
        print("Generated grouping, age admission, freeze-order and early-stop fixture passed.")
        return
    if args.old_category is None or args.output is None:
        parser.error("--old-category and --output are required together for the bounded live run")
    args.output.mkdir(mode=0o700, exist_ok=True)
    started = args.output / "started.json"
    lock = args.output / "prefilter-lock.json"
    result = args.output / "aggregate.json"
    if any(p.exists() for p in (started, lock, result)):
        raise SystemExit("A prior live attempt already occupies this output directory")
    old_raw = args.old_category.read_bytes()
    if sha256(old_raw).hexdigest() != plan["prior_category_response_sha256"]:
        raise SystemExit("Original category response fingerprint mismatch")
    old = category_rows(json.loads(old_raw), plan["prior_category_members"], prior["Stop"])
    if len(old) != plan["prior_category_members"]:
        raise SystemExit("Original category row count mismatch")
    write_once(started, {
        "protocol_sha256": PROTOCOL_SHA256,
        "runner_sha256": digest(Path(__file__)),
        "generated_fixture_sha256": digest(HERE / "check_fixture.py"),
        "started_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    report = audit(plan, prior, old, Session(plan, prior), lock)
    report["started_receipt_sha256"] = digest(started)
    write_once(result, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
