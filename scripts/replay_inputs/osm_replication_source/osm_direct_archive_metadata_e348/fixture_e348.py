"""Simulated HTTPS and independent generated tests for E348. No native calls."""
from collections import Counter
from datetime import datetime, timedelta
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import archive_e348 as study

LOCK, ORIGINAL = study.load_design()
LATEST = "/planet/replication/minute/state.txt"
NUMBERS = tuple(n for _, _, first, last in study.EXPECTED_WINDOWS for n in range(first, last + 1))
NATIVE_REDACTION_CANARY = "generated-raw-never-export-0253"


def path_for(number, extension):
    group1, remaining = divmod(number, 1_000_000)
    group2, group3 = divmod(remaining, 1_000)
    return "/planet/replication/minute/%03d/%03d/%03d%s" % (group1, group2, group3, extension)


def make_state(sequence, stamp, *, java=True):
    value = stamp.strftime("%Y-%m-%dT%H:%M:%SZ")
    if java:
        value = value.replace(":", "\\:")
    text = "# " + NATIVE_REDACTION_CANARY + "\r\nsequenceNumber = " + str(sequence)
    return (text + "\r\ntimestamp=" + value + "\r\n").encode()


def wire(status=200, fields=(), body=b"", *, terminated=True):
    headers = [f"HTTP/1.1 {status} Synthetic\r\n".encode()]
    for name, value in fields:
        headers.append(f"{name}: {value}\r\n".encode())
    return b"".join(headers) + (b"\r\n" if terminated else b"") + body


def state_wire(body):
    return wire(fields=(("Content-Type", "text/plain"), ("Content-Length", len(body))), body=body)


class SimulatedStream(BytesIO):
    def __init__(self, raw, head):
        super().__init__(raw)
        self.head, self.body_reads = head, 0

    def read(self, size=-1):
        assert not self.head, "an osc.gz HEAD touched the response body"
        self.body_reads += 1
        return super().read(size)

    def readinto(self, target):
        assert not self.head, "an osc.gz HEAD touched the response body"
        self.body_reads += 1
        return super().readinto(target)


class Socket:
    def __init__(self, raw, head):
        self.stream = SimulatedStream(raw, head)

    def makefile(self, mode):
        assert mode == "rb"
        return self.stream


class Source:
    def __init__(self, *, overrides=None, dates=None, size=8192):
        self.overrides = {} if overrides is None else overrides
        self.dates = [datetime(2020, 2, 26, 10) + timedelta(days=i) for i in range(4)] if dates is None else dates
        self.size = size
        self.calls, self.streams, self.clock = [], [], 0.0
        self.state_files = {
            path_for(n, ".state.txt"): (n, self.dates[i] + timedelta(minutes=n - first))
            for i, (_, _, first, last) in enumerate(study.EXPECTED_WINDOWS)
            for n in range(first, last + 1)}
        self.possible_heads = {path_for(n, ".osc.gz") for n in NUMBERS}

    def now(self):
        return self.clock

    def delay(self, interval):
        self.clock += interval

    def connection(self, host, port, timeout, *, context):
        assert host == LOCK["archive_authority"] and port == 443 and timeout == 12
        assert context.check_hostname and context.verify_mode == 2
        return Connection(self)

    def response(self, method, path):
        if (method, path) in self.overrides:
            result = self.overrides[method, path]
            if isinstance(result, Exception):
                raise result
            return result
        if method == "GET" and path == LATEST:
            return state_wire(make_state(NUMBERS[-1] + 2, datetime(2020, 3, 15, 8)))
        if method == "GET" and path in self.state_files:
            return state_wire(make_state(*self.state_files[path]))
        if method == "HEAD" and path in self.possible_heads:
            return wire(fields=(("Content-Length", self.size), ("Content-Type", "application/gzip")),
                        body=NATIVE_REDACTION_CANARY.encode())
        raise AssertionError("request not in the separately expected mock route")


class Connection:
    def __init__(self, source):
        self.source = source
        self.req = None

    def request(self, method, path, *, headers):
        assert self.req is None
        assert method in ("GET", "HEAD") and "?" not in path
        assert headers["Host"] == LOCK["archive_authority"]
        assert headers["Accept-Encoding"] == "identity"
        assert "Authorization" not in headers and "Cookie" not in headers
        self.source.calls.append((method, path, self.source.now()))
        self.req = method, path

    def getresponse(self):
        method, path = self.req
        incoming = self.source.response(method, path)
        socket = Socket(incoming, head=method == "HEAD")
        self.source.streams.append((method, path, socket.stream))
        response = self.response_class(socket, method=method)
        response.begin()
        return response

    def close(self):
        pass


class Verification(TestCase):
    def observe(self, source, *, original=ORIGINAL):
        count = Counter()
        engine = study.load_engine(LOCK, count)
        transport = engine.Transport(original, NUMBERS, now=source.now, pause=source.delay,
                                     connection=source.connection)
        report = study.empty_report(engine, original, LOCK, LOCK["E347_safe_admission_sha256"])
        inventory = study.observe(engine, original, transport, report, count)
        route = [(method, path) for method, path, _ in source.calls]
        self.assertEqual(len(route), len(set(route)))
        self.assertTrue(all(b[2] - a[2] >= 2 for a, b in zip(source.calls, source.calls[1:])))
        self.assertTrue(all(stream.body_reads == 0 for method, _, stream in source.streams if method == "HEAD"))
        self.assertEqual(report["body_requests"], 0)
        self.assertEqual(report["native_OSM_diff_body_reads"], 0)
        self.assertEqual(report["redirects_followed"], 0)
        self.assertEqual(report["rerouting_or_retries"], 0)
        public = json.dumps(report)
        self.assertNotIn(NATIVE_REDACTION_CANARY, public)
        self.assertNotIn("2020-02-28T10:03:00Z", public)
        self.assertNotIn("state_response_sha256", public)
        self.assertNotIn("4100000", public)
        return report, inventory, route

    def test_full_generated_call_plan_and_redaction(self):
        r, p, calls = self.observe(Source())
        self.assertEqual(calls, [("GET", LATEST)] + [("GET", path_for(n, ".state.txt")) for n in NUMBERS]
                         + [("HEAD", path_for(n, ".osc.gz")) for n in NUMBERS])
        self.assertEqual(r["status"], "metadata_eligible")
        self.assertEqual(r["parser_attestation"], {"states_parsed_by_both": 65,
                         "joint_state_rejections": 0, "joint_state_acceptance": 65})
        self.assertTrue(r["completed_upper_bound_verified"])
        self.assertEqual(r["phase_a_counts"], {"latest_states": 1, "numbered_states": 64, "diff_head": 64})
        self.assertEqual(r["encoded_bytes_in_size_qualified_windows"], 64 * 8192)
        self.assertEqual(p["publisher_authority"], LOCK["archive_authority"])
        self.assertEqual([len(lane["members"]) for lane in p["windows"]], [16] * 4)
        self.assertFalse(p["body_requests_authorized"])

    def test_one_bad_window_never_gets_any_of_its_HEADs(self):
        bad = path_for(NUMBERS[0], ".state.txt")
        wrong = make_state(NUMBERS[0] + 1, datetime(2020, 2, 26, 10))
        r, p, calls = self.observe(Source(overrides={("GET", bad): state_wire(wrong)}))
        self.assertEqual(r["status"], "metadata_eligible")
        self.assertEqual(r["windows"][0]["state_exclusions"], {"state_embedded_sequence_mismatch": 1})
        self.assertEqual(r["parser_attestation"]["joint_state_rejections"], 1)
        self.assertEqual(r["phase_a_counts"]["diff_head"], 48)
        self.assertEqual(len(p["windows"]), 3)
        self.assertFalse(any(("HEAD", path_for(n, ".osc.gz")) in calls for n in NUMBERS[:16]))

    def test_repeated_timestamps_and_UTC_date_overlap_disqualify_lanes(self):
        dates = [datetime(2020, 3, 1, x) for x in (7, 9, 11, 13)]
        dates[2] += timedelta(days=1)
        dates[3] += timedelta(days=2)
        stamp_tie = make_state(NUMBERS[-1], dates[3] + timedelta(minutes=14))
        r, p, calls = self.observe(Source(
            dates=dates, overrides={("GET", path_for(NUMBERS[-1], ".state.txt")): state_wire(stamp_tie)}))
        self.assertEqual(r["status"], "metadata_capacity_stop")
        self.assertIsNone(p)
        self.assertEqual(r["phase_a_counts"]["diff_head"], 16)
        self.assertEqual(r["windows"][0]["state_exclusions"], {"complete_windows_share_UTC_date": 1})
        self.assertEqual(r["windows"][3]["state_exclusions"], {"nonincreasing_window_timestamps": 1})

    def test_head_object_and_total_size_are_separate_gates(self):
        target = path_for(NUMBERS[0], ".osc.gz")
        r, p, calls = self.observe(Source(overrides={("HEAD", target): wire(fields=(("Content-Length", 2**22 + 1),))}))
        self.assertEqual(r["windows"][0]["diff_head_exclusions"], {"declared_content_length_outside_cap": 1})
        self.assertEqual(r["phase_a_counts"]["diff_head"], 49)
        self.assertEqual(len(p["windows"]), 3)
        r, p, _ = self.observe(Source(size=800_000))
        self.assertEqual(r["status"], "metadata_capacity_stop")
        self.assertTrue(r["complete_size_window_gate_passes"])
        self.assertFalse(r["encoded_aggregate_size_gate_passes"])
        self.assertIsNone(p)

    def test_latest_or_direct_redirect_global_stop_without_metadata_body(self):
        low = make_state(NUMBERS[-1] - 1, datetime(2020, 3, 15, 8))
        r, p, calls = self.observe(Source(overrides={("GET", LATEST): state_wire(low)}))
        self.assertEqual(r["stop_code"], "latest_state_does_not_bound_original_scope")
        self.assertIsNone(p)
        self.assertEqual(calls, [("GET", LATEST)])
        for status in (302, 403, 429, 503):
            with self.subTest(status=status):
                target = path_for(NUMBERS[0], ".state.txt")
                response = wire(status, fields=(("Location", "https://invalid.example/" + NATIVE_REDACTION_CANARY),))
                source = Source(overrides={("GET", target): response})
                r, p, calls = self.observe(source)
                self.assertIsNone(p)
                self.assertEqual(calls, [("GET", LATEST), ("GET", target)])
                self.assertEqual(r["event_status_counts"], {"200": 1, str(status): 1})
                self.assertEqual(source.streams[-1][2].body_reads, 0)
                self.assertEqual(r["stop_code"], "direct_archive_redirect_not_followed" if status == 302
                                 else "publisher_denial_rate_limit_or_unavailable")

    def test_header_and_aggregate_caps_bound_transport(self):
        enormous = wire(fields=(("X-Excess", "x" * (LOCK["header_bytes_per_response_max"] + 1)),))
        r, p, calls = self.observe(Source(overrides={("GET", LATEST): enormous}))
        self.assertEqual(r["stop_code"], "metadata_header_or_aggregate_limit")
        self.assertEqual(r["parsed_metadata_bytes"], LOCK["header_bytes_per_response_max"])
        short_budget = {**ORIGINAL, "future_metadata_caps": {**ORIGINAL["future_metadata_caps"],
                                                            "state_and_headers_bytes": 500}}
        r, p, calls = self.observe(Source(), original=short_budget)
        self.assertEqual(r["status"], "stop")
        self.assertLessEqual(r["parsed_metadata_bytes"], 500)
        self.assertIsNone(p)
        self.assertTrue(all(method == "GET" for method, _ in calls))

    def test_two_independent_parsers_and_forced_disagreement(self):
        accepted = (
            (b"# comment\nsequenceNumber=000000001\ntimestamp=2024-02-29T01:02:03Z\n", (1, "2024-02-29T01:02:03Z")),
            (b" ! ignored\r\nsequenceNumber = 1\r\ntimestamp=2024-02-29T01\\:02\\:03Z",
             (1, "2024-02-29T01:02:03Z")),
        )
        rejected = (
            b"sequenceNumber=1\ntimestamp=2023-02-29T01:02:03Z",
            b"sequenceNumber=1\ntimestamp=2024-02-29T01\\:02:03Z",
            b"sequenceNumber=1\nsequenceNumber=1\ntimestamp=2024-02-29T00:00:00Z",
            b"sequenceNumber=1\ntimestamp=2024-02-29T24:00:00Z",
            b"sequenceNumber=1\ntimestamp=2024-02-29T01:02:60Z",
            b"sequenceNumber=1\ntimestamp=2024-02-29T01:02:03+00:00",
            b"sequenceNumber=1\nx\ntimestamp=2024-02-29T01:02:03Z",
            b"sequenceNumber=\xff\ntimestamp=2024-02-29T01:02:03Z",
        )
        counts = Counter()
        module = study.load_engine(LOCK, counts)
        for raw, expected in accepted:
            self.assertEqual(study.reference_parse_state(raw, 1), expected)
            state = module.parse_state(raw, 1)
            self.assertEqual((state.sequence, state.timestamp), expected)
        for raw in rejected:
            with self.assertRaises(study.ReferenceReject):
                study.reference_parse_state(raw, 1)
            with self.assertRaises(module.LaneStop):
                module.parse_state(raw, 1)
        self.assertEqual(counts["joint_state_rejections"], len(rejected))

        def different(raw, seq):
            return module.State(99, "2024-02-29T01:02:03Z", "synthetic")

        with self.assertRaisesRegex(module.HardStop, "independent_state_parser_disagreement"):
            study.audited_parser(module, different, Counter())(accepted[0][0], 1)

    def test_E347_precondition_fails_before_creating_output(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            fabricated = root / "stopped-safe.json"
            fabricated.write_text('{"status":"stop","response_status":302}\n')
            with self.assertRaisesRegex(study.ScopeStop, "sha256_pin_changed"):
                study.run(root / "must_not_exist", fabricated)
            self.assertFalse((root / "must_not_exist").exists())
            alternate = {**LOCK, "E347_safe_admission_sha256": study.digest(fabricated.read_bytes())}
            with self.assertRaisesRegex(study.ScopeStop, "E347_exact_HEAD_admission_required"):
                study.authenticate_e347(fabricated, alternate)


if __name__ == "__main__":
    main(verbosity=2)
