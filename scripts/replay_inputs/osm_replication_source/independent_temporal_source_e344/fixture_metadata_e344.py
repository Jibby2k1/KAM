"""Generated HTTP-wiring and metadata-only admission fixtures; no real socket."""
from copy import deepcopy
from datetime import datetime, timedelta
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
from contextlib import redirect_stdout

import metadata_e344 as m

LOCK = m.plan()
WINDOWS = LOCK["fixed_windows"]
SEQUENCES = tuple(seq for w in WINDOWS for seq in range(w["first"], w["last"]+1))
HEAD_CAP = LOCK["future_body_caps"]["encoded_bytes_per_object"]


def state(sequence, time):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ").replace(":", "\\:")
    return ("# Generated only\r\nsequenceNumber=" + str(sequence) +
            "\r\ntimestamp=" + stamp + "\r\n").encode()


def response(status=200, headers=(), body=b"", *, end=True):
    prot = f"HTTP/1.1 {status} synthetic\r\n".encode()
    return prot + b"".join(k.encode() + b": " + str(v).encode() + b"\r\n" for k, v in headers) + (
        b"\r\n" if end else b"") + body


def stated(blob):
    return response(headers=(("Content-Type", "text/plain"), ("Content-Length", len(blob))), body=blob)


class WatchStream(BytesIO):
    def __init__(self, raw):
        super().__init__(raw)
        self.body_reads = []

    def read(self, size=-1):
        self.body_reads.append(size)
        return super().read(size)

    def readinto(self, target):
        self.body_reads.append(len(target))
        return super().readinto(target)


class FakeSocket:
    def __init__(self, raw):
        self.stream = WatchStream(raw)

    def makefile(self, mode):
        assert mode == "rb"
        return self.stream


class Clock:
    value = 0.0

    def now(self):
        return self.value

    def delay(self, seconds):
        self.value += seconds


class HostFixture:
    def __init__(self, clock, *, overrides=None, dates=None, size=128):
        self.clock, self.overrides = clock, overrides or {}
        self.dates = dates or [datetime(2020, 1, 1, 8+i) + timedelta(days=i) for i in range(4)]
        self.size = size
        self.calls = []
        self.payload_streams = []
        self.numbered = {m.name(seq, ".state.txt"): (index, seq)
                         for index, w in enumerate(WINDOWS) for seq in range(w["first"], w["last"]+1)}
        self.diffs = {m.name(seq, ".osc.gz"): seq for seq in SEQUENCES}

    def connection(self, host, port, *, timeout, context):
        assert host == "planet.openstreetmap.org" and port == 443
        assert timeout == 12 and context.check_hostname and context.verify_mode == m.ssl.CERT_REQUIRED
        return FakeConnection(self)

    def route(self, method, path):
        if (method, path) in self.overrides:
            value = self.overrides[method, path]
            if isinstance(value, Exception):
                raise value
            return value
        if method == "GET" and path == m.PREFIX + "state.txt":
            return stated(state(SEQUENCES[-1] + 1, datetime(2021, 1, 1)))
        if method == "GET" and path in self.numbered:
            idx, seq = self.numbered[path]
            clock = self.dates[idx] + timedelta(seconds=61 * (seq - WINDOWS[idx]["first"]))
            return stated(state(seq, clock))
        if method == "HEAD" and path in self.diffs:
            return response(headers=(("Content-Type", "application/gzip"),
                                      ("Content-Encoding", "gzip"), ("Content-Length", self.size)),
                            body=b"fixture head payload must never be read")
        raise AssertionError(f"Unexpected synthetic request {method}")


class FakeConnection:
    def __init__(self, fixture):
        self.owner = fixture
        self.response_class = None

    def request(self, method, path, headers):
        assert headers["Host"] == "planet.openstreetmap.org" and headers["Accept-Encoding"] == "identity"
        assert headers["Connection"] == "close" and "github.com/Jibby2k1/KAM" in headers["User-Agent"]
        self.method, self.path = method, path
        self.owner.calls.append((self.owner.clock.now(), method, path))
        self.owner.clock.value += .125

    def getresponse(self):
        sock = FakeSocket(self.owner.route(self.method, self.path))
        self.owner.payload_streams.append((self.method, sock.stream))
        out = self.response_class(sock, method=self.method)
        out.begin()
        return out

    def close(self):
        pass


def fixture(*, lock=LOCK, **kwargs):
    clock = Clock()
    source = HostFixture(clock, **kwargs)
    transport = m.Transport(lock, SEQUENCES, now=clock.now, pause=clock.delay,
                            connection=source.connection)
    return source, transport, m.empty_report(lock)


class MetadataFixture(unittest.TestCase):
    def test_exact_names_state_grammar_checksum_and_calendar(self):
        self.assertEqual(m.name(4100015, ".state.txt"), "/replication/minute/004/100/015.state.txt")
        self.assertEqual(m.name(4730015, ".osc.gz"), "/replication/minute/004/730/015.osc.gz")
        data = b"# mocked\nsequenceNumber=4100000\ntimestamp=2020-02-29T08\\:12\\:00Z\n"
        parsed = m.parse_state(data, 4100000)
        self.assertEqual(parsed, m.State(4100000, "2020-02-29T08:12:00Z", m.sha(data)))
        self.assertEqual(m.parse_state(data.replace(b"\\:", b":")).timestamp, parsed.timestamp)
        cases = (
            (data + b"sequenceNumber=4100000\n", "state_duplicate_property"),
            (data.replace(b"4100000", b"4100001"), "state_embedded_sequence_mismatch"),
            (data.replace(b"2020-02-29", b"2021-02-29"), "state_timestamp_calendar_invalid"),
            (data.replace(b"00Z", b"00+00:00"), "state_timestamp_not_exact_UTC_second"),
            (data.replace(b"timestamp=", b"bad "), "state_invalid_properties_line"),
            (b"x" * (m.STATE_LIMIT + 1), "state_empty_or_overrun"),
        )
        for bad, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(m.LaneStop, error):
                m.parse_state(bad, 4100000)

    def test_complete_state_census_only_exact_heads_and_no_head_body(self):
        source, transport, report = fixture()
        plan = m.sealed_phase(transport, LOCK, report)
        self.assertEqual(transport.calls, {"latest_states": 1, "numbered_states": 64, "diff_head": 64})
        methods_and_paths = [(method, path) for _, method, path in source.calls]
        self.assertEqual(methods_and_paths, [("GET", m.PREFIX+"state.txt")] +
                         [("GET", m.name(seq, ".state.txt")) for seq in SEQUENCES] +
                         [("HEAD", m.name(seq, ".osc.gz")) for seq in SEQUENCES])
        self.assertTrue(all(t == i*2 for i, (t, _, _) in enumerate(source.calls)))
        self.assertTrue(all(not stream.body_reads for method, stream in source.payload_streams if method == "HEAD"))
        self.assertEqual(len(plan["windows"]), 4)
        self.assertTrue(report["eligible_for_separate_body_protocol_review"])
        self.assertFalse(plan["body_requests_authorized"])
        self.assertEqual(report["encoded_bytes_in_size_qualified_windows"], 8192)
        self.assertTrue(0 < transport.budget.total < transport.budget.total_cap)
        with self.assertRaisesRegex(m.HardStop, "duplicate_or_over_budget"):
            transport.request("diff_head", SEQUENCES[0])

    def test_missing_numbered_state_skips_its_entire_head_lane(self):
        key = ("GET", m.name(WINDOWS[1]["first"], ".state.txt"))
        source, transport, report = fixture(overrides={key: response(404)})
        plan = m.sealed_phase(transport, LOCK, report)
        self.assertEqual(transport.calls, {"latest_states": 1, "numbered_states": 64, "diff_head": 48})
        self.assertEqual(report["windows"][1]["state_exclusions"], {"named_metadata_not_found":1})
        self.assertFalse(report["windows"][1]["state_qualified"])
        self.assertEqual([w["name"] for w in plan["windows"]], ["A", "C", "D"])

    def test_time_reversal_foreign_seq_and_overlapping_dates_never_get_head(self):
        a, b, c, d = WINDOWS
        specs = {
            ("GET", m.name(a["first"]+1, ".state.txt")):
                stated(state(a["first"]+1, datetime(2020,1,1,7))),
            ("GET", m.name(b["first"]+2, ".state.txt")):
                stated(state(b["first"]+1, datetime(2020,1,2,9,2))),
        }
        clock = [datetime(2020,1,1,8), datetime(2020,1,2,9),
                 datetime(2020,1,4,8), datetime(2020,1,4,20)]
        source, transport, report = fixture(overrides=specs, dates=clock)
        self.assertIsNone(m.sealed_phase(transport, LOCK, report))
        self.assertEqual(transport.calls.get("diff_head", 0), 0)
        expected = ["nonincreasing_window_timestamps", "state_embedded_sequence_mismatch",
                    "complete_windows_share_UTC_date", "complete_windows_share_UTC_date"]
        self.assertEqual([list(w["state_exclusions"])[0] for w in report["windows"]], expected)

    def test_head_object_cap_and_total_cap_are_separate(self):
        r0 = ("HEAD", m.name(WINDOWS[0]["first"], ".osc.gz"))
        source, transport, report = fixture(overrides={r0: response(headers=(("Content-Length", HEAD_CAP+1),))})
        plan = m.sealed_phase(transport, LOCK, report)
        self.assertEqual(len(plan["windows"]), 3)
        self.assertEqual(transport.calls["diff_head"], 1 + 48)
        self.assertEqual(report["windows"][0]["diff_head_exclusions"],
                         {"declared_content_length_outside_cap":1})
        source, transport, report = fixture(size=HEAD_CAP)
        self.assertIsNone(m.sealed_phase(transport, LOCK, report))
        self.assertTrue(report["complete_size_window_gate_passes"])
        self.assertFalse(report["encoded_aggregate_size_gate_passes"])
        self.assertFalse(report["eligible_for_separate_body_protocol_review"])

    def test_latest_upper_bound_rate_limit_and_redirect(self):
        latest = ("GET", m.PREFIX+"state.txt")
        source, transport, report = fixture(
            overrides={latest:stated(state(SEQUENCES[-1]-1, datetime(2021,1,1)))})
        with self.assertRaisesRegex(m.HardStop, "latest_state_does_not_bound"):
            m.sealed_phase(transport, LOCK, report)
        self.assertEqual(len(source.calls), 1)
        key = ("GET", m.name(SEQUENCES[0], ".state.txt"))
        source, transport, report = fixture(overrides={key:response(429, (("Retry-After",2),))})
        with self.assertRaisesRegex(m.HardStop, "publisher_denial_rate_limit"):
            m.sealed_phase(transport, LOCK, report)
        self.assertEqual(len(source.calls), 2)
        source, transport, report = fixture(overrides={key:response(302, (("Location","https://example.invalid"),))})
        self.assertEqual(len(m.sealed_phase(transport, LOCK, report)["windows"]), 3)
        self.assertEqual(report["windows"][0]["state_exclusions"], {"publisher_redirect_not_followed":1})
        self.assertTrue(all(path.startswith(m.PREFIX) for _, _, path in source.calls))

    def test_http_parser_never_exceeds_parsed_header_body_or_aggregate_budgets(self):
        latest = ("GET", m.PREFIX+"state.txt")
        forms = (
            (response(headers=(("X-Large","x" * (m.HEADER_LIMIT+10)),)), "metadata_header_or_aggregate_limit"),
            (response(headers=(("Content-Length",14),), end=False), "metadata_headers_truncated"),
            (stated(b"x" * (m.STATE_LIMIT+1)), "latest_declared_content_length_outside_cap"),
            (response(headers=(("Content-Length",10),("Content-Length",10))),
             "latest_invalid_or_duplicate_content_length"),
        )
        for raw, error in forms:
            source, transport, report = fixture(overrides={latest:raw})
            with self.subTest(error=error), self.assertRaisesRegex(m.HardStop, error):
                m.sealed_phase(transport, LOCK, report)
            self.assertEqual(len(source.calls), 1)
            self.assertLessEqual(transport.budget.total, m.HEADER_LIMIT)
        limits = deepcopy(LOCK)
        limits["future_metadata_caps"]["state_and_headers_bytes"] = 200
        source, transport, report = fixture(lock=limits)
        with self.assertRaises(m.HardStop):
            m.sealed_phase(transport, limits, report)
        self.assertLessEqual(transport.budget.total, 200)
        self.assertLess(len(source.calls), 5)

    def test_chunked_state_and_owner_output_phase_boundary(self):
        latest = ("GET", m.PREFIX+"state.txt")
        raw = state(SEQUENCES[-1], datetime(2021,1,1))
        chunked = f"{len(raw):X}\r\n".encode()+raw+b"\r\n0\r\n\r\n"
        source, transport, unused = fixture(
            overrides={latest:response(headers=(("Transfer-Encoding","chunked"),),body=chunked)})
        with TemporaryDirectory(dir=m.HERE) as tmp:
            path = Path(tmp)/"complete"
            with patch.object(m, "Transport", return_value=transport), redirect_stdout(StringIO()):
                self.assertEqual(m.run(path, LOCK), 0)
            report = m.json.loads((path/"aggregate.safe.json").read_bytes())
            sealed = path/"eligible-inventory.owner-only.json"
            self.assertEqual(report["owner_exact_body_candidates_sha256"], m.sha(sealed.read_bytes()))
            self.assertFalse(report["typed_revision_pairs_measured"])
            self.assertEqual(sealed.stat().st_mode&0o077, 0)
            miss = ("GET", m.name(SEQUENCES[0], ".state.txt"))
            _, stop, _ = fixture(overrides={miss:response(403)})
            bad = Path(tmp)/"permission-stop"
            with patch.object(m, "Transport", return_value=stop), redirect_stdout(StringIO()):
                self.assertEqual(m.run(bad, LOCK), 2)
            self.assertFalse((bad/sealed.name).exists())


if __name__ == "__main__":
    unittest.main()
