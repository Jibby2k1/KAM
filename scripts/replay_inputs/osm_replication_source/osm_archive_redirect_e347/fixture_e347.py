"""Generated transport and redaction fixtures, with no network calls."""
from http.client import HTTPException
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import audit_e347 as audit

FROZEN = audit.plan()
FULL = "https://" + FROZEN["documented_target_authority"] + FROZEN["documented_target_path"]
SECRET = "synthetic-secret-614275"


class HeadStream(BytesIO):
    def read(self, *_args):
        raise AssertionError("unexpected body read")

    def readinto(self, *_args):
        raise AssertionError("unexpected body read")


class Socket:
    def __init__(self, data):
        self.stream = HeadStream(data)

    def makefile(self, mode):
        assert mode == "rb"
        return self.stream


class MockConnection:
    def __init__(self, data, error, expected):
        self.socket = Socket(data)
        self.error = error
        self.expected = expected
        self.requests = 0
        self.responses = 0
        self.close_calls = 0

    def request(self, method, path, *, headers):
        assert method == "HEAD" and path == self.expected["path"]
        assert headers == {"Host": self.expected["origin"], "User-Agent": audit.AGENT,
                           "Connection": "close", "Accept-Encoding": "identity"}
        self.requests += 1
        assert self.requests == 1

    def getresponse(self):
        self.responses += 1
        assert self.responses == self.requests == 1
        if self.error:
            raise self.error
        response = self.response_class(self.socket, method="HEAD")
        response.begin()
        return response

    def close(self):
        self.close_calls += 1


def headers(status=302, locations=(), *, extra=b"", terminator=b"\r\n"):
    if isinstance(locations, str):
        locations = (locations,)
    start = f"HTTP/1.1 {status} Generated\r\n".encode()
    loc = b"".join(b"Location: " + v.encode() + b"\r\n" for v in locations)
    return start + loc + extra + terminator


class Verification(TestCase):
    def run_head(self, data=b"", error=None, **patch):
        config = {**FROZEN, **patch}
        mock = MockConnection(data, error, config)
        seen = []

        def connect(host, port, timeout, *, context):
            self.assertEqual((host, port, timeout), (FROZEN["origin"], 443, 12))
            self.assertTrue(context.check_hostname)
            self.assertEqual(context.verify_mode, audit.ssl.CERT_REQUIRED)
            seen.append(host)
            return mock

        result = audit.attempt(config, connection=connect)
        self.assertEqual(len(seen), 1)
        self.assertEqual((mock.requests, mock.responses, mock.close_calls), (1, 1, 1))
        self.assertEqual(result["request_attempts"], 1)
        self.assertEqual(result["redirects_followed"], 0)
        self.assertEqual(result["retries"], 0)
        self.assertEqual(result["numbered_or_diff_requests"], 0)
        self.assertEqual(result["response_body_reads"], 0)
        self.assertIs(result["next_acquisition_authorized_here"], False)
        self.assertIs(result["original_E344_stop_changed"], False)
        raw = json.dumps(result)
        for blocked in (SECRET, "example.invalid", "other-secret", FULL):
            self.assertNotIn(blocked, raw)
        return result

    def test_pass_exact_only_and_no_illicit_body_path(self):
        header = headers(locations=FULL, extra=b"Content-Length: 40\r\n")
        r = self.run_head(header + SECRET.encode())
        self.assertEqual(r["status"], "documented_redirect_matched")
        self.assertEqual(r["parsed_header_bytes"], len(header))
        self.assertIs(r["documented_redirect_consistent_for_separate_review"], True)
        self.assertNotIn("stop_code", r)
        self.assertEqual(r["location_binning"], {
            "count": "one", "scheme": "https", "authority": "documented_eu_replication_bucket",
            "path": "documented_rewrite_latest_state", "query_delimiter_present": False,
            "fragment_delimiter_present": False, "exact_documented_destination": True,
        })

    def test_identical_destination_but_other_status_stops(self):
        for status in (301, 303, 307, 308, 200, 405):
            with self.subTest(status=status):
                r = self.run_head(headers(status, FULL))
                self.assertIs(r["documented_redirect_consistent_for_separate_review"], False)
                self.assertEqual(r["response_status"], status)
                reason = ("documented_redirect_destination_different_status" if status in (301, 303, 307, 308)
                          else "unexpected_or_unresolved_head_response")
                self.assertEqual(r["stop_code"], reason)

    def test_unknown_qualified_and_relative_targets_never_pass(self):
        expected_authority = FROZEN["documented_target_authority"]
        expected_path = FROZEN["documented_target_path"]
        options = (
            (FULL + "?" + SECRET, "https", "documented_eu_replication_bucket", "documented_rewrite_latest_state",
             True, False),
            (FULL + "#", "https", "documented_eu_replication_bucket", "documented_rewrite_latest_state",
             False, True),
            ("https://" + expected_authority + ":443" + expected_path, "https", "other_authority",
             "documented_rewrite_latest_state", False, False),
            ("https://" + expected_authority + ".example.invalid" + expected_path, "https", "other_authority",
             "documented_rewrite_latest_state", False, False),
            ("https://" + SECRET + "@" + expected_authority + expected_path, "https", "other_authority",
             "documented_rewrite_latest_state", False, False),
            ("https://planet.osm.org" + FROZEN["path"], "https", "documented_origin_alias",
             "original_latest_state", False, False),
            ("https://planet.openstreetmap.org" + FROZEN["path"], "https", "original_planet_authority",
             "original_latest_state", False, False),
            ("//" + expected_authority + expected_path, "scheme_relative", "documented_eu_replication_bucket",
             "documented_rewrite_latest_state", False, False),
            (expected_path, "path_relative", "none", "documented_rewrite_latest_state", False, False),
            (FULL.replace("minute", "other-secret"), "https", "documented_eu_replication_bucket",
             "other_path", False, False),
            (FULL.replace("https", "http"), "http", "documented_eu_replication_bucket",
             "documented_rewrite_latest_state", False, False),
        )
        names = ("scheme", "authority", "path", "query_delimiter_present", "fragment_delimiter_present")
        for value, *expected in options:
            with self.subTest(location_case=expected):
                r = self.run_head(headers(locations=value))
                self.assertEqual(r["status"], "stop")
                b = r["location_binning"]
                self.assertEqual(b["count"], "one")
                self.assertEqual([b[n] for n in names], expected)
                self.assertIs(b["exact_documented_destination"], False)

    def test_absent_duplicate_or_malformed_locations_stop(self):
        cases = (((), "none", "not_examined"), ((FULL, FULL), "multiple", "not_examined"),
                 (("https://[" + SECRET,), "one", "malformed"), ((FULL + "\\",), "one", "malformed"),
                 ((FULL + " " + SECRET,), "one", "malformed"), (("X" * 2049,), "one", "malformed"))
        for values, count, scheme in cases:
            with self.subTest(count=count, scheme=scheme):
                r = self.run_head(headers(locations=values))
                self.assertEqual(r["status"], "stop")
                self.assertEqual(r["location_binning"]["count"], count)
                self.assertEqual(r["location_binning"]["scheme"], scheme)

    def test_denial_rate_and_remote_failure_stop_before_location(self):
        for status in (401, 403, 407, 429, 500, 503):
            with self.subTest(status=status):
                r = self.run_head(headers(status, FULL + "?" + SECRET))
                self.assertEqual(r["response_status"], status)
                self.assertIsNone(r["location_binning"])
                self.assertEqual(r["stop_code"], "publisher_denial_rate_or_availability")

    def test_exact_byte_cap_overrun_and_unfinished_framing(self):
        header = headers(locations=FULL)
        self.assertEqual(self.run_head(header, receive_header_byte_cap=len(header))["status"],
                         "documented_redirect_matched")
        r = self.run_head(header, receive_header_byte_cap=len(header) - 1)
        self.assertEqual(r["stop_code"], "header_line_overrun")
        self.assertEqual(r["parsed_header_bytes"], len(header) - 1)
        r = self.run_head(headers(locations=FULL, terminator=b""))
        self.assertEqual(r["stop_code"], "header_framing_incomplete")
        r = self.run_head(headers(locations=FULL, extra=b"Malformed Field\r\n"))
        self.assertEqual(r["stop_code"], "header_framing_malformed")
        data = headers(locations=FULL, extra=b"X-Bulk: " + b"x" * 16384 + b"\r\n")
        r = self.run_head(data)
        self.assertEqual(r["stop_code"], "header_line_overrun")
        self.assertEqual(r["parsed_header_bytes"], FROZEN["receive_header_byte_cap"])

    def test_transport_errors_are_opaque(self):
        for error in (HTTPException(SECRET), OSError(SECRET), audit.WallStop(SECRET)):
            r = self.run_head(error=error)
            self.assertEqual(r["status"], "stop")
            self.assertEqual(r["stop_code"], "TLS_HTTP_or_wall_stop")
            self.assertIsNone(r["response_status"])

    def test_preserve_previous_stop_before_connecting(self):
        public = {
            "status": "stop", "stop_code": "latest_publisher_redirect_not_followed",
            "phase_a_counts": {"latest_states": 1}, "event_status_counts": {"302": 1},
            "redirects_followed": 0, "body_requests": 0, "native_OSM_diff_body_reads": 0,
            "completed_upper_bound_verified": False,
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generated.json"
            data = json.dumps(public).encode()
            path.write_bytes(data)
            lock = {**FROZEN, "earlier_phase_a_safe_sha256": audit.digest(data)}
            audit.historic_stop(path, lock)
            data = json.dumps({**public, "body_requests": 1}).encode()
            path.write_bytes(data)
            with self.assertRaisesRegex(audit.Stop, "E344_stop_pin_changed"):
                audit.historic_stop(path, lock)
            with self.assertRaisesRegex(audit.Stop, "E344_historic_scope_changed"):
                audit.historic_stop(path, {**lock, "earlier_phase_a_safe_sha256": audit.digest(data)})


if __name__ == "__main__":
    main(verbosity=2)
