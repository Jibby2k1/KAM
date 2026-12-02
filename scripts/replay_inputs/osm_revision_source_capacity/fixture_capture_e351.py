"""Generated-only admission, transport, gzip and dual XML projection tests."""
from collections import Counter
from datetime import datetime, timedelta
from gzip import compress
from io import BytesIO
import json
from unittest import TestCase, main
from unittest.mock import patch

import capture_e351 as cap
import projection_e351 as proj

LOCK = cap.load_lock()
BASE = datetime(2024, 1, 1, 0, 10, 0)
CANARY = "synthetic-editor-never-retain-62157"
ROOT_OPEN = b'<?xml version="1.0" encoding="UTF-8"?><osmChange version="0.6" generator="mock">'
ROOT_CLOSE = b"</osmChange>"


def stamp(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def spot(node=7, version=2, attributes="", k="amenity", value="library", name="Caf&#233; &amp; Hall > North",
         lat="-001.0000001", lon="+045.0000000", inner="", when="2023-12-31T00:00:00Z"):
    return (f'<node id="{node}" version="{version}" timestamp="{when}" changeset="22" user="{CANARY}" uid="9998" '
            f'lat="{lat}" lon="{lon}" {attributes}>'
            f'<tag k="name" v="{name}"/><tag k="{k}" v="{value}"/>{inner}</node>').encode()


def action(which, inner):
    return b"<" + which.encode() + b">" + inner + b"</" + which.encode() + b">"


def xml(*rows):
    return ROOT_OPEN + b"".join(rows) + ROOT_CLOSE


def synthetic_archive(gz, *, sizes=None):
    win_docs, safe_docs = [], []
    if sizes is None:
        sizes = [len(gz)] * 64
    assert len(sizes) == 64
    for i, (name, role, start, end) in enumerate(cap.EXPECTED_WINDOWS):
        members = []
        window_sizes = sizes[16*i:16*(i+1)]
        for j, number in enumerate(range(start, end + 1)):
            clock = stamp(BASE + timedelta(days=i, seconds=60 * j))
            state = {"sequence": number, "timestamp": clock, "sha256": cap.digest(str(number).encode())}
            members.append({"state": state, "diff_encoded_bytes": window_sizes[j]})
        win_docs.append({"name": name, "role": role, "members": members})
        safe_docs.append({"name": name, "role": role, "registered_states": 16,
                          "valid_states": 16, "valid_diff_lengths": 16, "diff_heads_attempted": 16,
                          "size_qualified": True, "state_qualified": True, "state_exclusions": {},
                          "diff_head_exclusions": {}, "encoded_bytes": sum(window_sizes)})
    shared = {"study": "kam-e348-osm-direct-archive-metadata-v1",
              "E347_exact_passed_HEAD_sha256": LOCK["E348_head_admission_sha256"],
              "source_design_sha256": LOCK["E344_source_scope_sha256"],
              "prospective_sha256": LOCK["E344_prospective_sha256"],
              "body_requests_authorized": False, "first_public_web_time_verified": False}
    max_number = cap.EXPECTED_WINDOWS[-1][-1] + 1
    inv = {**shared, "metadata_eligibility_only": True, "publisher_authority": cap.HOST,
           "newest": {"sequence": max_number, "timestamp": stamp(BASE + timedelta(days=6)),
                      "sha256": cap.digest(b"newest mock state")}, "windows": win_docs}
    safe = {**shared, "status": "metadata_eligible", "archive_direct_route_only": True,
           "completed_upper_bound_verified": True, "state_window_gate_passes": True,
           "complete_size_window_gate_passes": True, "encoded_aggregate_size_gate_passes": True,
           "eligible_for_separate_body_protocol_review": True,
           "phase_a_counts": {"diff_head": 64, "latest_states": 1, "numbered_states": 64},
           "event_status_counts": {"200": 129},
           "parser_attestation": {"joint_state_acceptance": 65, "joint_state_rejections": 0, "states_parsed_by_both": 65},
           "body_requests": 0, "native_OSM_diff_body_reads": 0, "redirects_followed": 0,
           "rerouting_or_retries": 0, "encoded_bytes_in_size_qualified_windows": sum(sizes),
           "windows": safe_docs}
    return safe, inv


def pin_synthetic(safe, inv):
    raw_inv = cap.canonical(inv)
    safe = {**safe, "owner_only_exact_metadata_inventory_sha256": cap.digest(raw_inv)}
    raw_safe = cap.canonical(safe)
    return {**LOCK, "E348_aggregate_sha256": cap.digest(raw_safe), "E348_inventory_sha256": cap.digest(raw_inv),
             "exact_observed_encoded_bytes": safe["encoded_bytes_in_size_qualified_windows"]}, raw_safe, raw_inv


def synthetic_object(payload):
    return cap.Member("A", "commissioning", 4_100_000, stamp(BASE), cap.digest(b"mock-state"), len(payload))


def packet(gz, *, status=200, headers=None):
    if headers is None:
        headers = (("Content-Length", str(len(gz))), ("Content-Encoding", "gzip"))
    fields = b"".join((k + ": " + v + "\r\n").encode() for k, v in headers)
    return (f"HTTP/1.1 {status} Mock\r\n").encode() + fields + b"\r\n" + gz


class WatchStream(BytesIO):
    def __init__(self, raw):
        super().__init__(raw)
        self.read_sizes = []

    def read(self, size=-1):
        self.read_sizes.append(size)
        return super().read(size)

    def readinto(self, target):
        self.read_sizes.append(len(target))
        return super().readinto(target)


class MockSocket:
    def __init__(self, raw):
        self.f = WatchStream(raw)

    def makefile(self, mode):
        assert mode == "rb"
        return self.f


class Endpoint:
    def __init__(self, bodies):
        self.bodies = bodies
        self.clock = 0.0
        self.calls, self.streams = [], []

    def now(self):
        return self.clock

    def sleep(self, duration):
        self.clock += duration

    def connect(self, host, port, timeout, *, context):
        assert host == cap.HOST and port == 443 and timeout == 30
        assert context.check_hostname and context.verify_mode == cap.ssl.CERT_REQUIRED
        return Connection(self)


class Connection:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.requested = None

    def request(self, method, path, *, headers):
        assert method == "GET" and path.startswith(cap.PREFIX) and path.endswith(".osc.gz") and "?" not in path
        assert headers["Host"] == cap.HOST and headers["Accept-Encoding"] == "identity"
        assert not ({"Range", "Cookie", "Authorization"} & headers.keys())
        assert self.requested is None
        self.endpoint.calls.append((method, path, self.endpoint.clock))
        self.requested = path

    def getresponse(self):
        assert self.requested is not None
        response_bytes = self.endpoint.bodies[len(self.endpoint.calls) - 1]
        socket = MockSocket(response_bytes)
        self.endpoint.streams.append(socket.f)
        req = self.response_class(socket, method="GET")
        req.begin()
        return req

    def close(self):
        pass


class Verification(TestCase):
    def decode(self, raw, *, chunk_size=1, caps=None, budget=None):
        gz = compress(raw, mtime=0)
        result = cap.verified_object(synthetic_object(gz),
            (gz[i:i + chunk_size] for i in range(0, len(gz), chunk_size)),
            LOCK if caps is None else caps, cap.CaptureBudget() if budget is None else budget)
        rows, receipt = result
        self.assertEqual(receipt["compressed_object_sha256"], cap.digest(gz))
        self.assertEqual(receipt["decoded_bytes"], len(raw))
        self.assertNotIn(CANARY, repr(rows) + repr(receipt))
        return result

    def test_XML_equivalence_and_exact_typed_retention(self):
        body = xml(action("modify", b"<!--" + CANARY.encode() + b"-->" + spot() + spot(node=8, name="N&#10;Name")
                           + spot(node=9, lat="90.0000001") + spot(node=10, attributes='visible="false"')
                           + b'<way id="1"><nd ref="1"/><tag k="name" v="x"/></way>'
                           + b'<relation id="2"><member type="way" ref="1" role=""/></relation>'),
                   action("delete", spot(node=7, version=3)), action("create", spot(node="0")))
        a, receipt = self.decode(body)
        self.assertEqual(a, self.decode(body, chunk_size=19)[0])
        self.assertEqual(a, self.decode(body, chunk_size=cap.STREAM_CHUNK)[0])
        self.assertEqual((a[0].lat, a[0].lon, a[0].semantic_class, a[0].name),
                         (-10_000_001, 450_000_000, "library", "café & hall > north"))
        self.assertEqual(receipt["node_rows"], 6)
        self.assertEqual(receipt["projection_exclusions"], {
            "invalid_normalized_name": 1, "invalid_coordinates": 1, "not_visible": 1,
            "not_modify_action": 1, "invalid_node_identity_version_or_clock": 1})
        self.assertEqual(receipt["action_counts"], {"create": 1, "modify": 4, "delete": 1})
        self.assertFalse(a[-1].visible)

    def test_XML_entity_or_unapproved_markup_stops_both(self):
        bodies = (b'<!DOCTYPE osmChange [<!ENTITY test SYSTEM "file:///must-not-read">]>'
                  + b'<osmChange version="0.6"/>',
                  xml(action("modify", spot(name="&unregistered;"))),
                  xml(action("modify", spot()).replace(b"</node>", b"</way>")),
                  xml(action("modify", spot()) + b"stray nonmarkup content"))
        for raw in bodies:
            for implementation in (proj.ExpatProjector, proj.ReferenceProjector):
                p = implementation(lambda *_: None)
                with self.subTest(parser=implementation.__name__), self.assertRaises(proj.ProjectionStop):
                    for b in raw:
                        p.feed(bytes([b]))
                    p.feed(b"", final=True)

    def test_CRC_truncation_and_extra_gzip_never_commit(self):
        packed = compress(xml(action("modify", spot())), mtime=0)
        broken_crc = bytearray(packed)
        broken_crc[-8] ^= 1
        for raw, reason in ((bytes(broken_crc), "gzip_or_CRC_invalid"), (packed[:-3], "incomplete_gzip"),
                            (packed + packed, "gzip_extra_member"), (packed + b"x", "gzip_extra_member")):
            budget = cap.CaptureBudget()
            with self.assertRaisesRegex(cap.CaptureStop, reason):
                cap.verified_object(synthetic_object(raw), [raw], LOCK, budget)
            self.assertEqual(budget, cap.CaptureBudget())

    def test_independent_disagreement_and_caps(self):
        raw = xml(action("modify", spot()))
        with patch.object(proj, "coord_reference", lambda *_: 0):
            with self.assertRaisesRegex(cap.CaptureStop, "independent_typed_projection_disagreement"):
                self.decode(raw)
        tests = (({"node_rows_max": 0}, cap.CaptureBudget(), "registered_node_row_limit"),
                 ({"decoded_per_object_max": len(raw) - 1}, cap.CaptureBudget(), "decoded_diff_byte_budget"),
                 ({"decoded_total_max": len(raw) + 2}, cap.CaptureBudget(decoded=3), "decoded_diff_byte_budget"))
        for patch_scope, budget, reason in tests:
            with self.assertRaisesRegex(cap.CaptureStop, reason):
                self.decode(raw, caps={**LOCK, **patch_scope}, budget=budget)
        with self.assertRaisesRegex(cap.CaptureStop, "node_edit_time_beyond_companion_state"):
            self.decode(xml(action("modify", spot(when="2025-01-01T00:00:00Z"))))

    def test_multi_chunk_expansion_exact_budget_and_UTF8_split(self):
        # Same compressed read expands to multiple output chunks, including the gzip EOF split.
        body = xml(b" " * (cap.STREAM_CHUNK * 2 + 2048), action("modify", spot(name="Café")))
        with self.assertRaisesRegex(cap.CaptureStop, "decoded_diff_byte_budget"):
            self.decode(body, chunk_size=cap.STREAM_CHUNK, caps={**LOCK, "decoded_per_object_max": len(body)-1})
        a, _ = self.decode(body, chunk_size=cap.STREAM_CHUNK,
                           caps={**LOCK, "decoded_per_object_max": len(body)})
        b, _ = self.decode(body, chunk_size=1)
        self.assertEqual(a, b)
        self.assertEqual(a[0].name, "café")

    def test_e348_chain_order_and_no_redraw(self):
        gz = compress(xml(), mtime=0)
        safe, inv = synthetic_archive(gz)
        args = pin_synthetic(safe, inv)
        ok = cap.authenticate(*args, cap.AUTH)
        self.assertEqual(len(ok.members), 64)
        self.assertEqual(ok.members[0].path, cap.PREFIX + "004/100/000.osc.gz")
        with self.assertRaisesRegex(cap.CaptureStop, "exact_separate_owner_authorization_required"):
            cap.authenticate(*args, "mock missing authorization")
        with self.assertRaisesRegex(cap.CaptureStop, "admission_commitment_changed"):
            cap.authenticate(args[0], args[1], args[2] + b" ", cap.AUTH)
        inv["windows"][0]["members"][0]["state"]["sequence"] += 1
        with self.assertRaisesRegex(cap.CaptureStop, "named_state_sequence_time_or_hash_changed"):
            cap.authenticate(*pin_synthetic(safe, inv), cap.AUTH)

    def test_full_exact_transport_and_state_join(self):
        gz = compress(xml(action("modify", spot())), mtime=0)
        args = pin_synthetic(*synthetic_archive(gz))
        admitted = cap.authenticate(*args, cap.AUTH)
        mock = Endpoint([packet(gz)] * 64)
        client = cap.DirectCapture(args[0], admitted, connection=mock.connect, now=mock.now, pause=mock.sleep)
        for member in admitted.members:
            rows, recv = client.collect(member)
            self.assertEqual(recv["state_sha256"], member.state_sha256)
            self.assertEqual(recv["sequence"], member.sequence)
            self.assertEqual(len(rows), 1)
        self.assertEqual(mock.calls, [("GET", m.path, 2 * i) for i, m in enumerate(admitted.members)])
        self.assertEqual(client.census, Counter({"exact_GET_attempts": 64, "verified_diff_objects": 64, "status_200": 64}))
        with self.assertRaisesRegex(cap.CaptureStop, "duplicate_or_out_of_order_or_unregistered"):
            client.collect(admitted.members[0])

    def test_HTTP_fails_closed_before_body_and_forbids_retries(self):
        gz = compress(xml(), mtime=0)
        args = pin_synthetic(*synthetic_archive(gz))
        admitted = cap.authenticate(*args, cap.AUTH)
        invalid = [packet(gz, status=status) for status in (206, 302, 403, 429)]
        invalid.extend((packet(gz, headers=(("Content-Length", str(len(gz)-1)),)),
                        packet(gz, headers=(("Content-Length", str(len(gz))), ("Transfer-Encoding", "chunked"))),
                        packet(gz, headers=(("Content-Length", str(len(gz))), ("Content-Length", str(len(gz)))),
                        )))
        for response in invalid:
            mock = Endpoint([response])
            client = cap.DirectCapture(args[0], admitted, connection=mock.connect, now=mock.now, pause=mock.sleep)
            with self.assertRaises(cap.CaptureStop):
                client.collect(admitted.members[0])
            with self.assertRaisesRegex(cap.CaptureStop, "duplicate_or_out_of_order_or_unregistered"):
                client.collect(admitted.members[1])
            self.assertEqual(len(mock.calls), 1)
            self.assertEqual(mock.streams[0].read_sizes, [])


if __name__ == "__main__":
    main(verbosity=2)
