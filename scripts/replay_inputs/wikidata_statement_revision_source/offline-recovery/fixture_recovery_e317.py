"""Generated-only recovery controls. ZIP contents and place-like rows are synthetic."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from parse_recovery_e317 import (PhaseFStop, diagnose_zip, inspect_twice, member_bytes, official_plan)
from fixture_phase_f_e317 import synthetic_rows, zip_data
from phase_f_e317 import exact_roster, formal_lines


CONFIG = official_plan()
FRAME = CONFIG["frame"]
LIMIT = CONFIG["caps"]["census_member_max_decoded_bytes"]


class RecoveryFixtures(TestCase):
    def read(self, rows, documented=()):
        member = member_bytes(zip_data(rows), FRAME, LIMIT)
        return inspect_twice(member, FRAME, documented_noncohort_lsad=documented)

    def test_nonstate_and_nonincorporated_places_are_preserved_outside_roster(self):
        rows = synthetic_rows()
        base = exact_roster(rows, FRAME, set())[0]
        context = [
            ("DC", "1100001", "Fixture District city", "25"),
            ("PR", "7200001", "Fixture Territory CDP", "57"),
            ("GU", "6600001", "Fixture Island village", "47"),
            ("IL", "1700001", "Fixture CDP", "57"),
            ("AL", "0100001", "Fixture balance", "00"),
        ]
        result = self.read(rows + context)
        self.assertEqual(result.safe["fatal_rows"], 0)
        self.assertEqual(result.projected[-5:], tuple(context))
        counts = result.safe["structurally_wide_row_type_counts"]
        self.assertEqual(counts["outside_registered_states"][
            "registered_numeric"] + counts["outside_registered_states"]["other_two_decimal_digits"], 3)
        self.assertEqual(exact_roster(result.projected, FRAME, set())[0], base)

    def test_named_unregistered_token_needs_authority_and_never_enters_roster(self):
        source = synthetic_rows()
        generated_only_tokens = [("IL", "1700200", "Fixture out-of-target city", "A0"),
                                 ("NC", "3700200", "Fixture out-of-target village", "7")]
        wire = source + generated_only_tokens
        data = member_bytes(zip_data(wire), FRAME, LIMIT)
        with self.assertRaisesRegex(PhaseFStop, "gazetteer_identity_row_invalid"):
            formal_lines(data, FRAME, csv_parser=False)
        default = self.read(wire)
        self.assertEqual(default.safe["predicate_counts_nonexclusive"][
            "lsad_token_without_registered_noncohort_authority_v2"], 2)
        self.assertEqual(default.safe["fatal_rows"], 2)
        verified = self.read(wire, {"A0", "7"})
        self.assertEqual(verified.safe["fatal_rows"], 0)
        self.assertEqual(verified.projected[-2:], tuple(generated_only_tokens))
        self.assertEqual(verified.safe["predicate_counts_nonexclusive"]["would_fail_v1_combined_identity_flags"], 2)
        self.assertEqual(exact_roster(verified.projected, FRAME, set())[0], exact_roster(source, FRAME, set())[0])
        with self.assertRaisesRegex(PhaseFStop, "invalid_noncohort_lsad_authority"):
            self.read(wire, {"25"})

    def test_diagnostics_distinguish_nonplace_identity_shapes_and_multiple_failures(self):
        raw = [
            ("ZZ", "01", "Synthetic state rollup", "25"),
            ("ZZ", "01001", "Synthetic county rollup", "25"),
            ("ZZ", "0100100001", "Synthetic county subdivision", "25"),
            (" z", "１２３４５６７", "", ""),
            ("NC", "3700001", "Synthetic city", "25"),
            ("NC", "3700001", "Synthetic CDP repeated GEOID", "57"),
        ]
        result = self.read(raw)
        public = result.safe
        flags = public["predicate_counts_nonexclusive"]
        self.assertEqual(public["physical_data_rows"], 6)
        self.assertEqual(public["fatal_rows"], 5)
        for name in ("geoid_is_two_digit_state_shape", "geoid_is_five_digit_county_shape",
                     "geoid_is_ten_digit_county_subdivision_shape", "geoid_repeated_after_first_structurally_projectable_row",
                     "usps_not_two_uppercase_ascii_letters", "name_blank_after_registered_trailing_trim",
                     "lsad_blank_after_registered_trailing_trim"):
            self.assertEqual(flags[name], 1, name)
        self.assertEqual(flags["geoid_not_seven_ascii_digits"], 4)
        self.assertEqual(flags["would_fail_v1_combined_identity_flags"], 5)
        self.assertEqual(public["invalid_row_values_emitted"], 0)
        self.assertEqual(public["structurally_wide_row_type_counts"]["unresolved_usps_syntax"]["unresolved"], 1)

    def test_physical_delimiters_and_registered_trimming(self):
        examples = [("NC", "3700001", "Fixture ’dash–accent é\u2028part city", "25"),
                    ("DC", "1100002", "Fixture outside city  ", "25  ")]
        result = self.read(examples)
        self.assertEqual(result.safe["fatal_rows"], 0)
        self.assertEqual(result.projected[0][2], examples[0][2])
        self.assertEqual(result.projected[1][2:], ("Fixture outside city", "25"))
        raw = member_bytes(zip_data(examples), FRAME, LIMIT)
        with self.assertRaisesRegex(PhaseFStop, "gazetteer_row_field_count"):
            formal_lines(raw, FRAME, csv_parser=False)
        extra_blank_record = raw + b"\r\n"
        report = inspect_twice(extra_blank_record, FRAME).safe
        self.assertEqual(report["predicate_counts_nonexclusive"]["field_count_not_12"], 1)
        self.assertEqual(report["fatal_rows"], 1)
        with self.assertRaisesRegex(PhaseFStop, "gazetteer_header_mismatch"):
            inspect_twice(b"header\nvalue\n", FRAME)

    def test_diagnostic_wire_only_uses_unspent_get_and_frozen_source(self):
        contract = json.loads(Path(__file__).with_name("RECOVERY_CONTRACT.json").read_bytes())
        wire = contract["next_reviewed_diagnostic_wire"]
        self.assertFalse(contract["native_execution_approved"])
        self.assertEqual((wire["max_new_head_requests"], wire["max_new_get_requests"]), (0, 1))
        self.assertEqual(wire["url"], FRAME["url"])
        self.assertIsNone(wire["query"])
        self.assertFalse(wire["request_ranges"])
        self.assertFalse(wire["single_diagnostic_can_admit_roster"])
        self.assertEqual(wire["max_encoded_bytes_original"], CONFIG["caps"]["census_file_max_encoded_bytes"])
        self.assertEqual(wire["max_decoded_member_bytes_original"], LIMIT)
        self.assertEqual(wire["required_response_content_length_bytes"], 1206088)
        self.assertEqual(contract["authority"]["documented_noncohort_lsad_tokens_ready_for_native_use"], [])

    def test_offline_zip_output_is_safe_and_single_source_cannot_admit(self):
        sample = "Synthetic fixture that the report must not contain city"
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            archive = Path(directory) / "fixture.zip"
            archive.write_bytes(zip_data([("NC", "3700001", sample, "25")]))
            safe = diagnose_zip(archive, CONFIG)
        self.assertEqual(safe["native_requests_performed_by_this_program"], 0)
        self.assertEqual(safe["status"], "diagnostic_parsers_agree")
        self.assertFalse(safe["roster_admitted"])
        self.assertNotIn(sample, str(safe))
        self.assertNotIn("3700001", str(safe))


if __name__ == "__main__":
    main(verbosity=2)
