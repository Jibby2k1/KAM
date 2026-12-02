"""Generated-only positive, negative and transport fixtures. No files outside fixture scratch."""
from contextlib import redirect_stdout
from copy import deepcopy
from email.message import Message
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import map_e331 as m

PLAN = m.parse((m.HERE / "SOURCE_DESIGN_E331.json").read_bytes())


def generated_roster():
    roster = {}
    for role, states in m.ROLES.items():
        rows = []
        for index in range(10):
            name = f"{role} specimen {index}"
            count = 2 if index < 6 else 1
            members = [{"geoid": prefix + f"{99000 + index:05}", "state": state,
                        "registered_name": name + " Town", "lsad": "43"}
                       for state, prefix in list(states.items())[:count]]
            rows.append({"short_name": name, "primary_geoid": members[0]["geoid"],
                         "members": members})
        roster[role] = rows
    return roster


def generated_prior():
    return {"studies": {
        "E102": {"canonical_enwiki_sitelink_title_to_qid": {"irrelevant fixture": "Q9919911"}},
        "E103": {"canonical_enwiki_sitelink_title_to_qid": {"other fixture": "Q9929922"}},
        "E106": {"covers_pinned_E103_film_identity_mapping_union": True},
    }, "exact_census_geoids": [], "other_prior_exact_geoid_input_available": False,
            "timeqa_exposure": {"metadata_only_no_document_rows": True, "receipt_sha256": "a" * 64}}


def response_row(literal, qid):
    return {"code": {"type": "literal", "value": literal},
            "item": {"type": "uri", "value": "http://www.wikidata.org/entity/" + qid}}


def response_body(rows):
    return m.canonical({"head": {"vars": ["code", "item"]}, "results": {"bindings": rows}})


class Response(BytesIO):
    status = 200

    def __init__(self, url, raw, *, omit_length=False, content_type=m.JSON_RESULT, encoding=None,
                 actual_url=None, declared=None):
        super().__init__(raw)
        self.url = actual_url or url
        self.headers = Message()
        self.headers["Content-Type"] = content_type
        if not omit_length:
            self.headers["Content-Length"] = str(declared if declared is not None else len(raw))
        if encoding:
            self.headers["Content-Encoding"] = encoding

    def geturl(self):
        return self.url


class Clock:
    value = 0.0

    def now(self):
        return self.value

    def sleep(self, duration):
        self.value += duration


class FakeOpener:
    def __init__(self, clock, fail_at=None, altered=None):
        self.clock, self.fail_at, self.altered = clock, fail_at, altered or {}
        self.records = []

    def open(self, request, timeout):
        url = urlsplit(request.full_url)
        assert (url.scheme, url.netloc, url.path) == ("https", "query.wikidata.org", "/sparql")
        assert request.get_method() == "GET"
        assert request.get_header("User-agent") == PLAN["user_agent"]
        assert request.get_header("Accept-encoding") == "identity"
        assert request.get_header("Accept") == m.JSON_RESULT
        params = parse_qs(url.query, strict_parsing=True)
        assert set(params) == {"query", "format"} and params["format"] == ["json"]
        query = params["query"][0]
        assert " wikibase:NormalRank wikibase:PreferredRank " in query
        assert "p:P774" in query and "ps:P774" in query
        assert "P1082" not in query and "SERVICE" not in query and "label" not in query
        literals = query.split("VALUES ?code { ", 1)[1].split(" }", 1)[0].split()
        literals = list(map(json.loads, literals))
        assert len(literals) == 16 and len(set(literals)) == 16
        assert all(literals[i + 1] == literals[i][:2] + "-" + literals[i][2:]
                   for i in range(0, 16, 2))
        self.records.append((self.clock.now(), timeout, set(literals)))
        self.clock.value += 0.125
        if len(self.records) == self.fail_at:
            raise HTTPError(request.full_url, 429, "never exported", Message(), BytesIO(b"secret"))
        pairs = [response_row(code, "Q" + str(10000000 + int(code.replace("-", ""))))
                 for code in literals]
        return Response(request.full_url, response_body(pairs), **self.altered)


def fake_transport(plan, **kwargs):
    clock = Clock()
    opener = FakeOpener(clock, **kwargs)
    return m.Transport(plan, opener=opener, now=clock.now, pause=clock.sleep), opener


class MappingFixtures(unittest.TestCase):
    def setUp(self):
        self.roster = m.roster_view(generated_roster())
        self.batches = m.exact_batches(self.roster)
        self.rows = [(code, "Q" + str(10000000 + int(code))) for batch in self.batches for code in batch]

    def test_transport_and_exact_four_pass(self):
        transport, opener = fake_transport(PLAN)
        raw = [item for batch in self.batches for item in transport.request(batch)]
        counts, _ = m.score(self.roster, raw, set(), set(), PLAN)
        self.assertTrue(counts["potential_history_admission"])
        self.assertEqual(counts["collapsed_optional_hyphen_repeat_bindings"], 32)
        self.assertEqual([(event[0], event[1]) for event in opener.records],
                         [(0, 12), (2, 12), (4, 12), (6, 12)])
        self.assertEqual(len(set().union(*(x[2] for x in opener.records))), 64)
        with self.assertRaisesRegex(m.Stop, "unexpected_extra_wdqs_request"):
            transport.request(self.batches[0])
        self.assertEqual(len(opener.records), 4)

    def test_whole_component_cross_role_prior_missing_and_ambiguous(self):
        left = self.roster["development"]
        right = self.roster["confirmation"]
        prior_group, shared_left, missing_group, ambiguous = [g for g in left if len(g) == 2][:4]
        shared_right = next(g for g in right if len(g) == 2)
        lookup = dict(self.rows)
        altered = [(code, lookup[shared_left[0]] if code == shared_right[0] else qid)
                   for code, qid in self.rows if code != missing_group[0]]
        altered += [(ambiguous[0], "Q9910066")]
        counts, private = m.score(
            self.roster, altered, set(), {lookup[prior_group[0]]}, PLAN
        )
        self.assertFalse(counts["potential_history_admission"])
        self.assertEqual(counts["distinct_shared_qids_across_all_input_geoids"], 1)
        dev, held = (counts["roles"][role] for role in m.ROLES)
        self.assertEqual((dev["unmapped"], dev["ambiguous"], dev["unique_before_component_checks"]),
                         (1, 1, 14))
        self.assertEqual((dev["usable_unique_ids"], dev["complete_two_member_homonym_components"]),
                         (8, 2))
        self.assertEqual((held["usable_unique_ids"], held["complete_two_member_homonym_components"]),
                         (14, 5))
        self.assertEqual(dev["withheld_whole_components"], 4)
        self.assertEqual(dev["withheld_component_reasons_nonexclusive"]["components_with_prior_qid"], 1)
        protected = [code for group in (prior_group, shared_left, missing_group, ambiguous)
                     for code in group]
        self.assertTrue(all(code not in str(private["usable_components"]["development"])
                            for code in protected))

    def test_gate_boundary_and_empty(self):
        hold = [g for g in self.roster["confirmation"] if len(g) == 2][:2]
        excluded = {g[0] for g in hold}
        counts, _ = m.score(self.roster, [(c, q) for c, q in self.rows if c not in excluded],
                            set(), set(), PLAN)
        self.assertTrue(counts["potential_history_admission"])
        self.assertEqual(counts["roles"]["confirmation"]["usable_unique_ids"], 12)
        self.assertEqual(counts["roles"]["confirmation"]["complete_two_member_homonym_components"], 4)
        empty, _ = m.score(self.roster, [], set(), set(), PLAN)
        self.assertFalse(empty["potential_history_admission"])
        self.assertTrue(all(row["unmapped"] == 16 for row in empty["roles"].values()))

    def test_remote_schema_adversaries(self):
        _, allow = m.query_text(self.batches[0])
        code = self.batches[0][0]
        base = response_row(code, "Q90001")
        exact_xsd = deepcopy(base)
        exact_xsd["code"]["datatype"] = "http://www.w3.org/2001/XMLSchema#string"
        self.assertEqual(m.response_bindings(response_body([exact_xsd]), allow), [(code, "Q90001")])
        wrong_iri = deepcopy(base)
        wrong_iri["item"]["value"] = "http://example.invalid/entity/Q90001"
        extra_field = deepcopy(base)
        extra_field["private"] = extra_field["item"]
        tagged_literal = deepcopy(base)
        tagged_literal["code"]["xml:lang"] = "en"
        malformed = [
            response_body([wrong_iri]), response_body([extra_field]), response_body([tagged_literal]),
            response_body([response_row("9999999", "Q90001")]), response_body([base, base]),
            response_body([base] * 65), b'{"head":{},"head":{}}', b'{"results":NaN}',
            b'{"head":{},"results":{},"error":"not output"}', b'\xff',
        ]
        for raw in malformed:
            with self.subTest(body_index=malformed.index(raw)), self.assertRaises(m.Stop):
                m.response_bindings(raw, allow)
        self.assertEqual(m.response_bindings(response_body([]), allow), [])

    def test_transport_rejects_redirect_encoding_truncation_status_and_size(self):
        adversaries = [
            {"actual_url": "https://example.invalid/"},
            {"encoding": "gzip"},
            {"declared": PLAN["response_byte_cap"] + 1},
            {"declared": 1},
            {"content_type": "text/html"},
        ]
        self.assertIsNone(m.NoRedirect().redirect_request(None, None, 302, "", None,
                                                          "https://example.invalid/"))
        for alteration in adversaries:
            transport, opener = fake_transport(PLAN, altered=alteration)
            with self.subTest(rejected=alteration), self.assertRaises(m.Stop):
                transport.request(self.batches[0])
            self.assertEqual(len(opener.records), 1)
        transport, opener = fake_transport(PLAN, fail_at=1)
        with self.assertRaisesRegex(m.Stop, "wdqs_http_rejected_or_redirected"):
            [transport.request(batch) for batch in self.batches]
        self.assertEqual(transport.events[0]["status"], 429)
        self.assertEqual(transport.events[0]["body_bytes"], 0)
        self.assertEqual(len(opener.records), 1)

    def test_owner_inputs_authority_and_aggregate_only_run(self):
        with tempfile.TemporaryDirectory(dir=m.HERE) as tmp:
            tmp = Path(tmp)
            approved = deepcopy(PLAN)
            pins = approved["pinned_predecessors"]
            roster_path, prior_path = tmp / "roster.json", tmp / "prior.json"
            pins["E329_roster_sha256"] = m.private_write(roster_path, m.canonical(generated_roster()))
            pins["E329_prior_reservation_sha256"] = m.private_write(prior_path, m.canonical(generated_prior()))
            args = SimpleNamespace(authorization=approved["owner_authorization_value"],
                                   output=tmp / "complete", roster=roster_path, prior=prior_path)
            transport, _ = fake_transport(approved)
            printer = StringIO()
            with patch.object(m, "Transport", return_value=transport), redirect_stdout(printer):
                self.assertEqual(m.run(args, approved), 0)
            result = m.parse((args.output / "aggregate.safe.json").read_bytes())
            self.assertTrue(result["potential_history_admission"])
            self.assertEqual(result["requests"], 4)
            self.assertFalse(result["records_or_queries_exported"])
            self.assertNotIn(self.batches[0][0], str(result) + printer.getvalue())
            private = args.output / "identity-projection.owner-only.json"
            self.assertEqual(result["owner_projection_sha256"], m.digest(private.read_bytes()))
            self.assertEqual(private.stat().st_mode & 0o077, 0)
            os.chmod(roster_path, 0o644)
            args.output = tmp / "preflight-stop"
            with patch.object(m, "Transport") as never, redirect_stdout(StringIO()):
                self.assertEqual(m.run(args, approved), 2)
                never.assert_not_called()
            failed = m.parse((args.output / "aggregate.safe.json").read_bytes())
            self.assertEqual(failed["stop_code"], "owner_input_permissions_or_size_invalid")
            self.assertEqual(failed["requests"], 0)
            os.chmod(roster_path, 0o600)
            args.output = tmp / "http-stop"
            transport, _ = fake_transport(approved, fail_at=2)
            with patch.object(m, "Transport", return_value=transport), redirect_stdout(StringIO()):
                self.assertEqual(m.run(args, approved), 2)
            failed = m.parse((args.output / "aggregate.safe.json").read_bytes())
            self.assertEqual(failed["requests"], 2)
            self.assertFalse((args.output / private.name).exists())

    def test_get_rejects_transport_timeout_without_printing_url(self):
        class Offline:
            def open(self, *_args, **_kwargs):
                raise URLError("sensitive mock detail")
        clock = Clock()
        transport = m.Transport(PLAN, opener=Offline(), now=clock.now, pause=clock.sleep)
        with self.assertRaisesRegex(m.Stop, "^wdqs_transport_unavailable_or_timed_out$"):
            transport.request(self.batches[0])
        self.assertEqual(len(transport.events), 1)


if __name__ == "__main__":
    unittest.main()
