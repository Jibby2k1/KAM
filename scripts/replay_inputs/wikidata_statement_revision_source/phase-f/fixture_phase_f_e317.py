"""Synthetic ZIP, exact-role and transport budget checks with zero network IO."""

from email.message import Message
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

from phase_f_e317 import (PhaseFStop, Transport, ZIP_URL, exact_roster, formal_lines, member_bytes,
                          official_plan)


CONFIG = official_plan()
FRAME = CONFIG["frame"]
DECODE_CAP = CONFIG["caps"]["census_member_max_decoded_bytes"]


def synthetic_rows():
    result = []
    next_code = 1
    for role, states in FRAME["roles"].items():
        for i in range(14):
            name = role + " " + str(i)
            for state in (states[:2] if i < 7 else states[:1]):
                result.append((state, str(next_code).zfill(7), name + " city", "25"))
                next_code += 1
        result.append((states[0], str(next_code).zfill(7), "Ｓhared village", "47"))
        next_code += 1
        result.append((states[1], str(next_code).zfill(7), "Wrong suffix borough", "47"))
        next_code += 1
    return result


def zip_data(rows, second_name=None, encoding="utf-8-sig"):
    lines = [FRAME["required_header_in_order"], *[
        (state, code, "00000000", label, lsad, "A", "0", "0", "0", "0", "0", "0    ")
        for state, code, label, lsad in rows]]
    data = ("\r\n".join("\t".join(line) for line in lines) + "\r\n").encode(encoding)
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr(FRAME["expected_zip_member"], data)
        if second_name:
            archive.writestr(second_name, b"extra")
    return output.getvalue()


class Response(BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.status = 200
        self.url = ZIP_URL
        self.headers = Message()
        self.headers["Content-Length"] = str(len(data))


class Fixture(TestCase):
    def test_independent_parsers_and_exact_roster(self):
        rows = synthetic_rows()
        raw = zip_data(rows)
        member = member_bytes(raw, FRAME, DECODE_CAP)
        standard = formal_lines(member, FRAME, csv_parser=False)
        self.assertEqual(standard, rows)
        self.assertEqual(standard, formal_lines(member, FRAME, csv_parser=True))
        reserve = {rows[0][1]}
        a, counts, cross, prior = exact_roster(standard, FRAME, reserve)
        b, _, _, _ = exact_roster(standard[::-1], FRAME, reserve)
        self.assertEqual({r: {x["short_name"]: x for x in v} for r, v in a.items()},
                         {r: {x["short_name"]: x for x in v} for r, v in b.items()})
        self.assertEqual((cross, prior), (1, 1))
        for role, summaries in counts.items():
            self.assertEqual(summaries["admitted_rows"], 16)
            self.assertEqual(summaries["admitted_homonym_components"], 6)
            self.assertEqual(summaries["admitted_singleton_components"], 4)
            self.assertEqual(summaries["suffix_mismatch_exclusions"], 1)
            self.assertFalse(any(entry["short_name"] == "shared" for entry in a[role]))

    def test_member_scope_integrity_schema_and_roster_fail_closed(self):
        for raw, cap, why in [(b"html", DECODE_CAP, "not_a_zip"),
                              (zip_data(synthetic_rows(), second_name="wrong.txt"), DECODE_CAP, "member_roster"),
                              (zip_data(synthetic_rows()), 4, "decoded_size")]:
            with self.subTest(why=why), self.assertRaisesRegex(PhaseFStop, why):
                member_bytes(raw, FRAME, cap)
        with self.assertRaisesRegex(PhaseFStop, "strict_utf8"):
            formal_lines(b"\xff", FRAME, csv_parser=False)
        with self.assertRaisesRegex(PhaseFStop, "header_mismatch"):
            formal_lines(b"not the schema", FRAME, csv_parser=True)
        with self.assertRaisesRegex(PhaseFStop, "registered_roster_shape"):
            exact_roster(synthetic_rows()[:4], FRAME, set())

    def test_transport_exact_request_budget_and_method_scope(self):
        payload = zip_data(synthetic_rows())
        with TemporaryDirectory(dir=Path(__file__).parent) as d, patch("phase_f_e317.sleep"):
            tx = Transport(CONFIG, Path(d))
            requests = []

            def respond(request, timeout):
                self.assertEqual(request.full_url, ZIP_URL)
                self.assertEqual(timeout, 12)
                self.assertEqual(request.get_header("Accept-encoding"), "identity")
                requests.append(request.method)
                return Response(payload)

            with patch.object(tx.opener, "open", side_effect=respond):
                length = tx.fetch("HEAD")
                self.assertEqual(tx.fetch("GET", length), payload)
                self.assertEqual(tx.fetch("GET", length), payload)
                with self.assertRaisesRegex(PhaseFStop, "unregistered_request"):
                    tx.fetch("GET", length)
            self.assertEqual(requests, ["HEAD", "GET", "GET"])
            self.assertEqual([r.response_bytes for r in tx.events], [0, len(payload), len(payload)])


if __name__ == "__main__":
    main(verbosity=2)
