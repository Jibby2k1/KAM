"""Run the E151 frozen public metadata acquisition with count-only receipts."""
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import json
import re
import time

ROOT = Path(__file__).resolve().parent
BASE = "https://en.wikipedia.org/w/api.php"
AGENT = "KAMSourceAuditBot/2.0 (https://github.com/Jibby2k1/KAM)"
MAX_ATTEMPTS = 1200
MAX_SECONDS = 2700
MAX_BODY = 1024**2
MAX_URL = 6000
MAX_BATCH = 50
SCREEN_PER_KIND = 20
RETRYABLE_API = {"maxlag", "ratelimited", "readonly", "timeout", "internal_api_error"}
COMMON = {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5"}


class BudgetStop(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def digest_raw(raw):
    return sha256(raw).hexdigest()


def hash_file(path):
    return digest_raw(path.read_bytes())


def clock():
    return datetime.now(timezone.utc).isoformat()


def serialized(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def exclusive(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def require(ok, text):
    if not ok:
        raise ValueError(text)


def query(kind, inputs):
    params = dict(COMMON)
    if kind == "revision":
        params.update({"prop": "revisions|info", "rvprop": "ids|timestamp",
                       "revids": "|".join(map(str, inputs))})
    elif kind == "title":
        params.update({"prop": "info", "redirects": "1", "titles": "|".join(inputs)})
    else:
        raise ValueError("unknown locked request kind")
    return BASE + "?" + urlencode(params)


def build_batches(kind, values):
    bunch = []
    output = []
    for value in values:
        if bunch and (len(bunch) == MAX_BATCH or len(query(kind, [*bunch, value])) > MAX_URL):
            output.append((kind, bunch))
            bunch = []
        bunch.append(value)
        require(len(query(kind, bunch)) <= MAX_URL, "single title exceeds fixed request cap")
    if bunch:
        output.append((kind, bunch))
    return output


def full_screen(batches):
    screening = [i for i, (_, inputs) in enumerate(batches) if len(inputs) == MAX_BATCH][:SCREEN_PER_KIND]
    require(len(screening) == SCREEN_PER_KIND, "insufficient full batches for preregistered transport screen")
    return [batches[i] for i in screening], [item for i, item in enumerate(batches) if i not in screening]


def plan(inventory):
    revisions = inventory["candidate_revision_requests"]
    titles = sorted(set(inventory["reserved_title_requests"]) | set(inventory["candidate_title_requests"]),
                    key=lambda name: digest_raw(("E151:title-plan\0" + name).encode()))
    early_rev, rest_rev = full_screen(build_batches("revision", revisions))
    early_title, rest_title = full_screen(build_batches("title", titles))
    screen = [entry for pair in zip(early_rev, early_title) for entry in pair]
    rest = [*rest_rev, *rest_title]
    require(len(screen) + len(rest) <= MAX_ATTEMPTS, "planned primary requests exceed frozen limit")
    return screen, rest


def headers_delay(headers):
    if headers is None:
        return 0.0
    delay = headers.get("Retry-After")
    if delay is None:
        return 0.0
    try:
        return max(0.0, float(delay))
    except ValueError:
        try:
            return max(0.0, (parsedate_to_datetime(delay) - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError):
            return 0.0


def validate_payload(kind, raw):
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, "invalid_json", True
    if not isinstance(data, dict):
        return None, "invalid_object", True
    error = data.get("error")
    if isinstance(error, dict):
        code = error.get("code")
        safe_code = code if code in RETRYABLE_API else "other"
        return None, "api_" + safe_code, code in RETRYABLE_API
    q = data.get("query")
    if not isinstance(q, dict):
        return None, "missing_api_query", True
    if not q.get("pages") and not (kind == "revision" and q.get("badrevids")):
        return None, "missing_api_page_envelope", True
    if data.get("continue"):
        return None, "unsupported_api_continuation", False
    return data, "ok", False


class Runner:
    def __init__(self, receipt):
        self.base = receipt
        self.started = time.monotonic()
        self.started_utc = clock()
        self.opener = build_opener(NoRedirect())
        self.last_attempt = self.started - 1
        self.status = Counter()
        self.kind_count = Counter()
        self.round_count = Counter()
        self.attempts = 0
        self.ready_time = self.started
        self.cache_reuse = 0

    def remaining(self):
        return MAX_SECONDS - (time.monotonic() - self.started)

    def pace(self):
        if self.attempts >= MAX_ATTEMPTS:
            raise BudgetStop("request_ceiling")
        delay = max(0, self.last_attempt + 1 - time.monotonic(), self.ready_time - time.monotonic())
        if self.remaining() <= max(0.1, delay):
            raise BudgetStop("time_ceiling")
        if delay:
            time.sleep(delay)
        self.last_attempt = time.monotonic()
        self.attempts += 1

    def get(self, kind, inputs):
        request_url = query(kind, inputs)
        request_key = digest_raw(request_url.encode())
        cache_path = ROOT / "private" / "cache" / f"{request_key}.json"
        if cache_path.exists():
            item = json.loads(cache_path.read_bytes())
            require(item["request_sha256"] == request_key and item["capture_started_utc"] == self.started_utc,
                    "cache entry lacks exact capture provenance")
            raw = item["body"].encode()
            require(item["body_sha256"] == digest_raw(raw), "cache digest mismatch")
            data, _, _ = validate_payload(kind, raw)
            require(data is not None, "cached API response failed validation")
            self.cache_reuse += 1
            return data
        for attempt in (1, 2):
            self.pace()
            delay = 0
            status = "ok"
            response_data = None
            request = Request(request_url, headers={"User-Agent": AGENT, "Accept": "application/json"})
            try:
                with self.opener.open(request, timeout=min(12, self.remaining())) as response:
                    if response.geturl() != request_url:
                        raise ValueError("unexpected Wikimedia API redirect")
                    raw = response.read(MAX_BODY + 1)
                    delay = headers_delay(response.headers)
                    if len(raw) > MAX_BODY:
                        status, retryable = "body_cap", False
                    else:
                        response_data, status, retryable = validate_payload(kind, raw)
                        if status in {"api_maxlag", "api_ratelimited"}:
                            delay = max(delay, 5)
            except HTTPError as error:
                status = f"http_{error.code}"
                retryable = error.code in {408, 425, 429, 500, 502, 503, 504}
                delay = headers_delay(error.headers)
                if error.code in {429, 503}:
                    delay = max(delay, 5)
                error.close()
            except (TimeoutError, URLError, OSError):
                status, retryable = "network_error", True
            except ValueError:
                status, retryable = "unexpected_api_origin", False
            self.status[status] += 1
            self.kind_count[kind] += 1
            self.round_count[(kind, attempt)] += 1
            if delay:
                self.ready_time = max(self.ready_time, time.monotonic() + delay)
            event = {"request_sha256": request_key, "type": kind, "inputs": len(inputs), "attempt": attempt,
                     "status": status, "time_utc": clock(), "retry_after_seconds": delay}
            if response_data is not None:
                event["body_sha256"] = digest_raw(raw)
                exclusive(cache_path, serialized({
                    "capture_started_utc": self.started_utc,
                    "request_sha256": request_key,
                    "body_sha256": event["body_sha256"],
                    "body": raw.decode(),
                }))
            with (ROOT / "private" / "attempts.jsonl").open("a") as stream:
                stream.write(json.dumps(event, sort_keys=True) + "\n")
            if response_data is not None:
                return response_data
            if not retryable:
                break
        return None

    def counts(self):
        return {
            "capture_started_utc": self.started_utc, "readback_utc": clock(), "network_attempts": self.attempts,
            "network_attempts_by_kind": dict(self.kind_count), "transport_status": dict(self.status),
            "timing_seconds": round(time.monotonic() - self.started, 3),
            "frozen_request_ceiling": MAX_ATTEMPTS, "frozen_walltime_seconds": MAX_SECONDS,
            "exact_response_cache_hits": self.cache_reuse,
            "attempt_count_by_kind_and_round": {f"{k}/{r}": n for (k, r), n in self.round_count.items()},
        }


def current_source_redirects(captures):
    title_set = set()
    for item in captures:
        if item["kind"] != "revision":
            continue
        for page in item["response"]["query"].get("pages", ()):
            if page.get("ns") == 0 and page.get("redirect") and isinstance(page.get("title"), str):
                title_set.add(page["title"])
    return title_set


def main():
    prepared = ROOT / "private" / "inventory.json"
    local = json.loads((ROOT / "receipts" / "inventory.json").read_bytes())
    require(hash_file(prepared) == local["inventory_sha256"], "inventory does not match its pre-query lock")
    inventory = json.loads(prepared.read_bytes())
    screening, remainder = plan(inventory)
    full = [*screening, *remainder]
    lock = json.loads((ROOT / "receipts" / "execution-lock.json").read_bytes())
    for filename, expected in lock["file_commitments"].items():
        require(hash_file(ROOT / filename) == expected, "pre-acquisition implementation commitment differs")
    require(lock["primary_plan_sha256"] == digest_raw(serialized(full)), "batch plan did not match its lock")
    require(not (ROOT / "private" / "attempts.jsonl").exists(), "attempt journal already exists for this capture")
    runner = Runner(lock)
    completed, failures = Counter(), Counter()
    captures = []
    primary_ok = False
    screen_ok = False
    stopped = None
    projection = None

    def receive(batch, stage):
        kind, inputs = batch
        result = runner.get(kind, inputs)
        completed[(stage, kind)] += 1
        if result is None:
            failures[(stage, kind)] += 1
        else:
            captures.append({"kind": kind, "inputs": inputs, "response": result})
        return result

    try:
        for bat in screening:
            got = receive(bat, "screen")
            decision_counts = sum(failures.values())
            if got is None or sum(completed.values()) % 10 == 0:
                print(json.dumps({"stage": "transport_screen", "complete_batches": sum(completed.values()),
                      "failed_batches": decision_counts, **runner.counts()}, sort_keys=True), flush=True)
            if decision_counts > 2:
                raise BudgetStop("transport_screen_failed_more_than_two_batches")
        spent = time.monotonic() - runner.started
        projection = round(spent + len(remainder) * max(1.0, spent / len(screening)), 3)
        if projection > MAX_SECONDS:
            raise BudgetStop("transport_screen_projects_beyond_frozen_duration")
        screen_ok = True
        print(json.dumps({"stage": "transport_screen_passed", "projected_total_seconds": projection,
                          **runner.counts()}, sort_keys=True), flush=True)
        for bat in remainder:
            if receive(bat, "primary") is None:
                raise BudgetStop("required_metadata_unresolved_after_permitted_retry")
        if failures:
            raise BudgetStop("screen_batch_metadata_unresolved_after_permitted_retry")
        prior_lookups = set(inventory["candidate_title_requests"]) | set(inventory["reserved_title_requests"])
        missing_targets = current_source_redirects(captures) - prior_lookups
        for bat in build_batches("title", sorted(missing_targets)):
            if receive(bat, "current_redirect") is None:
                raise BudgetStop("required_current_redirect_metadata_unresolved")
        if runner.remaining() <= 0:
            raise BudgetStop("time_ceiling")
        primary_ok = True
    except BudgetStop as error:
        stopped = str(error)

    if primary_ok:
        exclusive(ROOT / "private" / "complete-metadata.json", serialized(captures))
    output = {
        **runner.counts(),
        "protocol_sha256": lock["file_commitments"]["FOLLOW_UP.md"],
        "execution_lock_sha256": hash_file(ROOT / "receipts" / "execution-lock.json"),
        "candidate_revision_inventory_size": len(inventory["candidate_revision_requests"]),
        "unique_title_inventory_size": local["deduplicated_title_requests"],
        "planned_primary_batches": len(full),
        "planned_transport_screen_batches": len(screening),
        "completed_by_stage_and_kind": {f"{s}/{k}": n for (s, k), n in completed.items()},
        "failed_by_stage_and_kind": {f"{s}/{k}": n for (s, k), n in failures.items()},
        "valid_response_batches": len(captures),
        "transport_screen_passed": screen_ok,
        "projected_total_seconds": projection,
        "required_metadata_transport_complete": primary_ok,
        "stop_reason": stopped,
        "identity_map_sealed": False,
        "roster_selected": False,
    }
    if primary_ok:
        output["private_complete_metadata_sha256"] = hash_file(ROOT / "private" / "complete-metadata.json")
    journal = ROOT / "private" / "attempts.jsonl"
    if journal.exists():
        output["private_attempt_journal_sha256"] = hash_file(journal)
    exclusive(ROOT / "receipts" / "transport.json", serialized(output))
    print(json.dumps(output, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
