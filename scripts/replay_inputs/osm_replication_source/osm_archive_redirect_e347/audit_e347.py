"""One direct TLS HEAD with a redacted Location classification and no body path."""
from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException, HTTPResponse, HTTPSConnection
import json
import os
from pathlib import Path
import signal
import ssl
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
PLAN = "e997d0f3bdae3331abcea4534bc155f68790ba34de19287d429ab9fecd70fe0c"
LOCK = "6d7ec9481bcc257c3b34a483cc0b099a3a099bbb01e82aaa05aa47351f8fbb5f"
AUTH = "owner-authorized-e347-one-head-only"
AGENT = "KAMRevisionResearchBot/1.0 (+https://github.com/Jibby2k1/KAM)"
REDIRECT_CODES = {301, 302, 303, 307, 308}


class Stop(Exception):
    pass


class WallStop(Exception):
    pass


def need(ok, code):
    if not ok:
        raise Stop(code)


def digest(raw):
    return sha256(raw).hexdigest()


def plan():
    frozen = (HERE / "LOCK_E347.json").read_bytes()
    need(digest(frozen) == LOCK and digest((HERE / "PROSPECTIVE_E347.md").read_bytes()) == PLAN,
         "prospective_or_source_lock_changed")
    return json.loads(frozen)


def historic_stop(path, lock):
    raw = path.read_bytes()
    need(digest(raw) == lock["earlier_phase_a_safe_sha256"], "E344_stop_pin_changed")
    d = json.loads(raw)
    need(d["status"] == "stop" and d["stop_code"] == "latest_publisher_redirect_not_followed"
         and d["phase_a_counts"] == {"latest_states": 1} and d["event_status_counts"] == {"302": 1}
         and d["redirects_followed"] == 0 and d["body_requests"] == 0 and d["native_OSM_diff_body_reads"] == 0
         and d["completed_upper_bound_verified"] is False, "E344_historic_scope_changed")


def location_bins(values, lock):
    report = {"count": "none" if not values else "one" if len(values) == 1 else "multiple",
              "scheme": "not_examined", "authority": "not_examined", "path": "not_examined",
              "query_delimiter_present": None, "fragment_delimiter_present": None,
              "exact_documented_destination": False}
    if len(values) != 1:
        return report
    name = values[0]
    if (type(name) is not str or not 0 < len(name) <= 2048 or
            any(not 33 <= ord(c) <= 126 or c == "\\" for c in name)):
        report["scheme"] = "malformed"
        return report
    try:
        p = urlsplit(name)
    except ValueError:
        report["scheme"] = "malformed"
        return report
    report["scheme"] = (p.scheme if p.scheme in ("https", "http") else "other"
                        if p.scheme else "scheme_relative" if p.netloc else "path_relative")
    exact_host = {lock["documented_target_authority"]: "documented_eu_replication_bucket",
                  lock["origin"]: "original_planet_authority",
                  lock["origin_documented_alias"]: "documented_origin_alias"}
    report["authority"] = exact_host.get(p.netloc, "other_authority" if p.netloc else "none")
    known_paths = {lock["path"]: "original_latest_state", lock["documented_target_path"]: "documented_rewrite_latest_state"}
    report["path"] = known_paths.get(p.path, "other_path" if p.path else "none")
    report["query_delimiter_present"] = "?" in name
    report["fragment_delimiter_present"] = "#" in name
    report["exact_documented_destination"] = (
        name == "https://" + lock["documented_target_authority"] + lock["documented_target_path"])
    return report


class HeaderOnly:
    def __init__(self, stream, budget):
        self.stream, self.budget = stream, budget
        self.used = 0
        self.last = None

    def readline(self, size=-1):
        left = self.budget - self.used
        need(left > 0, "header_parse_budget_exhausted")
        cap = left if size < 0 else min(left, size)
        data = self.stream.readline(cap)
        self.used += len(data)
        self.last = data
        need(len(data) < cap or data.endswith(b"\n"), "header_line_overrun")
        return data

    def read(self, *_args):
        raise Stop("response_body_path_forbidden")

    def readinto(self, *_args):
        raise Stop("response_body_path_forbidden")

    def flush(self):
        self.stream.flush()

    def close(self):
        self.stream.close()


class HeadResponse(HTTPResponse):
    def __init__(self, sock, *args, cap, **kwargs):
        super().__init__(sock, *args, **kwargs)
        self.only = HeaderOnly(self.fp, cap)
        self.fp = self.only

    def begin(self):
        super().begin()
        need(self.only.last in (b"\n", b"\r\n"), "header_framing_incomplete")
        need(not self.headers.defects, "header_framing_malformed")


@contextmanager
def deadline(seconds):
    def fired(_signal, _frame):
        raise WallStop

    old = signal.signal(signal.SIGALRM, fired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def attempt(lock, *, connection=HTTPSConnection):
    receipt = {
        "study": lock["study"], "protocol_sha256": PLAN, "source_lock_sha256": LOCK,
        "E344_immutable_stop_sha256": lock["earlier_phase_a_safe_sha256"], "status": "stop",
        "request_attempts": 0, "response_status": None, "parsed_header_bytes": None,
        "location_binning": None, "scope": "one original-host HEAD",
        "redirects_followed": 0, "retries": 0, "numbered_or_diff_requests": 0, "response_body_reads": 0,
        "documented_redirect_consistent_for_separate_review": False,
        "original_E344_stop_changed": False, "next_acquisition_authorized_here": False,
    }
    client = None
    reader = []
    try:
        context = ssl.create_default_context()
        need(context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED, "TLS_verification_disabled")
        with deadline(lock["wall_seconds_max"]):
            client = connection(lock["origin"], lock["port"], timeout=lock["wall_seconds_max"], context=context)
            def response_factory(sock, *args, **kwargs):
                response = HeadResponse(sock, *args, cap=lock["receive_header_byte_cap"], **kwargs)
                reader.append(response.only)
                return response
            client.response_class = response_factory
            receipt["request_attempts"] = 1
            client.request(lock["method"], lock["path"], headers={
                "Host": lock["origin"], "User-Agent": AGENT, "Connection": "close", "Accept-Encoding": "identity",
            })
            with client.getresponse() as response:
                status = response.status
                receipt["response_status"] = status
                if status in (401, 403, 407, 429) or status >= 500:
                    raise Stop("publisher_denial_rate_or_availability")
                classification = location_bins(response.headers.get_all("Location", []), lock)
                receipt["location_binning"] = classification
                if status == lock["required_status_for_pass"] and classification["exact_documented_destination"]:
                    receipt["status"] = "documented_redirect_matched"
                    receipt["documented_redirect_consistent_for_separate_review"] = True
                else:
                    receipt["stop_code"] = ("documented_redirect_destination_different_status"
                        if status in REDIRECT_CODES and classification["exact_documented_destination"]
                        else "unexpected_or_unresolved_head_response")
    except Stop as error:
        receipt["stop_code"] = str(error)
    except (HTTPException, OSError, WallStop):
        receipt["stop_code"] = "TLS_HTTP_or_wall_stop"
    finally:
        if client is not None:
            client.close()
        receipt["parsed_header_bytes"] = sum(r.used for r in reader)
    return receipt


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--historic-e344-safe", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--authorization", required=True)
    args = p.parse_args()
    os.umask(0o077)
    try:
        need(args.authorization == AUTH and not args.output.exists(), "authorization_or_output_scope_changed")
        lock = plan()
        historic_stop(args.historic_e344_safe, lock)
        receipt = attempt(lock)
        receipt["recorded_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        raw = (json.dumps(receipt, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
        with args.output.open("xb") as f:
            f.write(raw)
        print(digest(raw))
        return 0 if receipt["documented_redirect_consistent_for_separate_review"] else 2
    except (Stop, ValueError, KeyError, OSError):
        raise SystemExit("E347_metadata_preflight_or_output_stopped") from None


if __name__ == "__main__":
    raise SystemExit(main())
