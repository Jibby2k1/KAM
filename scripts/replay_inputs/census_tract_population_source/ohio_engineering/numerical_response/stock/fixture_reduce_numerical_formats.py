"""Generated-only paired grading fixtures for the Ohio response-format diagnostic."""

from copy import deepcopy
from itertools import chain
import json
from unittest import TestCase, main

import ohio_roles
from fixture_ohio_roles import ToyCodec, invented_county, KEY
import reduce_numerical_formats as grade


VALUES = (1357, 2468, 5162)
FOIL = 7273
TERM = grade.fmt.STOP_TOKENS[0]
OLD_COUNTIES = frozenset(f"39{county:03d}" for county in range(31, 55))
TEXT = {10 + i: str(value) for i, value in enumerate((*VALUES, FOIL, 1299))}
TEXT.update({40: "1357 persons", 41: " 1357", 42: "١٣٥٧", 43: "01357", 44: "Answer:1357", 50: "135"})
TOKEN = {int(text): token for token, text in TEXT.items() if text in map(str, (*VALUES, FOIL, 1299))}


class FrozenInventedDecoder:
    @staticmethod
    def decode_numeric_suffix(words):
        return "".join(TEXT.get(token, "invented") for token in words)


def owner_role():
    tracts = tuple(chain.from_iterable(invented_county(index) for index in range(1, 25)))
    codec = ToyCodec()
    selection = ohio_roles.select_ohio(tracts, owner_key=KEY, codec=codec, candidate_limit=1, max_tokens=512)
    wire, _geometry, owner = ohio_roles.role_payload(selection, KEY, codec.option_ids)
    owner["study"] = grade.fmt.STUDY
    families = {row["family"]: row for row in owner["source_families"]}
    for row in owner["rows"]:
        assignment = grade.ASSIGNMENTS[row["assignment_index"]]
        row["numeric_population"] = families[row["family"]]["carrier_rows"][assignment[0]]["header_population"]
        row["prefill_abc_token_id"] = grade.fmt.PREFILL_OPTIONS[codec.option_ids.index(row["answer_token_id"])]
    return json.loads(json.dumps(owner)), [row["id"] for row in wire["rows"]]


def exact_records(owner):
    records = []
    for row in owner["rows"]:
        logits = [0., 0., 0.]
        logits[grade.fmt.OPTION_IDS.index(row["answer_token_id"])] = 1.
        records.append({
            "id": row["id"],
            grade.fmt.ABC: {"choice_logits": logits.copy(), "top1_token_id": row["answer_token_id"]},
            grade.fmt.PREFILL: {"choice_logits": logits.copy(), "top1_token_id": row["prefill_abc_token_id"]},
            grade.fmt.DIRECT: {"generated_token_ids": [TOKEN[row["numeric_population"]], TERM], "stop": "eos"},
        })
    return records


class FormatGrade(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orientation, cls.ids = owner_role()
        cls.exact = exact_records(cls.orientation)

    def apply_grade(self, records=None, orientation=None, *, prefill=True, old_counties=OLD_COUNTIES):
        return grade.reduce_formats(
            self.orientation if orientation is None else orientation,
            self.exact if records is None else records,
            wire_ids=self.ids, old_counties=old_counties, prefill_available=prefill,
            codec=FrozenInventedDecoder(),
        )

    def test_all_complete_and_no_identifiers_leave(self):
        result = self.apply_grade()
        self.assertEqual(result["families_per_target_position"], [6]*4)
        for mode, scores in result["by_format"].items():
            self.assertEqual(scores["complete_36_exact_families"], {"correct": 24, "total": 24})
            self.assertEqual(scores["same_target_other_carriers"]["both_exact"], {"correct": 432, "total": 432})
            self.assertEqual(scores["by_orbit"]["odd"]["exact_all_3_assignments_by_order"],
                             [{"correct": 24, "total": 24}]*6)
            if mode != grade.fmt.DIRECT:
                self.assertEqual(scores["by_expected_letter"]["B"]["strict_menu"]["total"], 288)
            else:
                self.assertEqual(scores["all_views"]["factual_value_when_different_from_displayed_target"],
                                 {"correct": 0, "total": 576})
        for estimates in result["paired_differences"].values():
            for outcome in estimates.values():
                self.assertEqual(outcome["all_views_absolute_rate_difference"],
                                 {"estimate": 0.0, "pointwise_95_interval": [0.0, 0.0]})
        safe = json.dumps(result, allow_nan=False)
        self.assertNotIn(self.ids[0], safe)
        self.assertNotIn(str(FOIL), safe)
        self.assertNotIn("generated_token_ids", safe)
        self.assertFalse(result["texas_role_authorized"])

    def test_conformity_gain_distinct_from_binding_and_factual_numeric_policy(self):
        records = deepcopy(self.exact)
        families = {row["family"]: row for row in self.orientation["source_families"]}
        for record, row in zip(records, self.orientation["rows"], strict=True):
            record[grade.fmt.ABC]["top1_token_id"] = 50
            native = families[row["family"]]["carrier_rows"][0]["header_population"]
            record[grade.fmt.DIRECT] = {"generated_token_ids": [TOKEN[native], TERM], "stop": "eos"}
        result = self.apply_grade(records=records)
        direct = result["by_format"][grade.fmt.DIRECT]
        self.assertEqual(direct["all_views"]["canonical_integer"], {"correct": 864, "total": 864})
        self.assertEqual(direct["all_views"]["complete_exact_decimal"], {"correct": 288, "total": 864})
        self.assertEqual(direct["all_views"]["factual_value_when_different_from_displayed_target"],
                         {"correct": 576, "total": 576})
        self.assertEqual(direct["assigned"]["views"]["complete_exact_decimal"], {"correct": 144, "total": 720})
        self.assertEqual(direct["complete_36_exact_families"], {"correct": 0, "total": 24})
        paired = result["paired_differences"][f"{grade.fmt.PREFILL}_minus_{grade.fmt.ABC}"]
        self.assertEqual(paired["strict_menu"]["all_views_absolute_rate_difference"]["estimate"], 0.0)
        self.assertEqual(paired["choice_token_conformity"]["all_views_absolute_rate_difference"]["estimate"], 1.0)
        self.assertEqual(paired["exact_response"]["complete_family_discordance"]["arm_only"],
                         {"correct": 24, "total": 24})

    def test_strict_prefill_tie_uses_smallest_token_identity_for_raw(self):
        index = next(i for i, row in enumerate(self.orientation["rows"]) if row["prefill_abc_token_id"] == 356)
        records = deepcopy(self.exact)
        records[index][grade.fmt.PREFILL] = {"choice_logits": [1., 0., 1.], "top1_token_id": 356}
        result = self.apply_grade(records=records)["by_format"][grade.fmt.PREFILL]["all_views"]
        self.assertEqual(result["strict_menu"]["correct"], 863)
        self.assertEqual(result["unrestricted_exact_first_token"]["correct"], 864)
        records[index][grade.fmt.PREFILL]["top1_token_id"] = 362
        with self.assertRaisesRegex(ValueError, "contradicts"):
            self.apply_grade(records=records)
        records[index][grade.fmt.PREFILL]["choice_logits"][0] = .1
        with self.assertRaisesRegex(ValueError, "promoted BF16"):
            self.apply_grade(records=records)

    def test_decimal_stop_grammar_and_unchanged_foil(self):
        records = deepcopy(self.exact)
        foil = next(row["foil_row"]["header_population"] for row in self.orientation["source_families"]
                    if row["family"] == self.orientation["rows"][0]["family"])
        conditions = [
            ([TOKEN[foil], TERM], "eos"), ([TOKEN[1299], TERM], "eos"),
            ([40, TERM], "eos"), ([41, TERM], "eos"), ([42, TERM], "eos"),
            ([43, TERM], "eos"), ([44, TERM], "eos"), ([TERM], "eos"),
            ([128000, TERM], "eos"), ([50]*10, "token_cap"),
        ]
        for index, (tokens, status) in enumerate(conditions):
            records[index][grade.fmt.DIRECT] = {"generated_token_ids": tokens, "stop": status}
        grade_summary = self.apply_grade(records=records)["by_format"][grade.fmt.DIRECT]["all_views"]
        self.assertEqual(grade_summary["complete_exact_decimal"]["correct"], 864-len(conditions))
        self.assertEqual(grade_summary["decimal_choice_counts"],
                         {"target": 854, "other_menu_count": 0, "unchanged_foil": 1,
                          "other_integer": 1, "not_canonical_integer": 8})
        self.assertEqual(grade_summary["decimal_grammar_counts"]["not_canonical_ascii_integer"], 6)
        self.assertEqual(grade_summary["native_termination"]["correct"], 863)
        records[9][grade.fmt.DIRECT]["generated_token_ids"].pop()
        with self.assertRaisesRegex(ValueError, "exact cap"):
            self.apply_grade(records=records)
        records[9][grade.fmt.DIRECT] = {"generated_token_ids": [TERM, TERM], "stop": "eos"}
        with self.assertRaisesRegex(ValueError, "terminal policy"):
            self.apply_grade(records=records)

    def test_whole_prefill_arm_closes_and_old_county_cannot_overlap(self):
        orientation, records = deepcopy(self.orientation), deepcopy(self.exact)
        for item in orientation["rows"]:
            del item["prefill_abc_token_id"]
        for item in records:
            del item[grade.fmt.PREFILL]
        closed = self.apply_grade(records=records, orientation=orientation, prefill=False)
        self.assertEqual(closed["formats_scored"], [grade.fmt.ABC, grade.fmt.DIRECT])
        self.assertEqual(len(closed["paired_differences"]), 1)
        records[0][grade.fmt.PREFILL] = self.exact[0][grade.fmt.PREFILL]
        with self.assertRaisesRegex(ValueError, "prefill arm"):
            self.apply_grade(records=records, orientation=orientation, prefill=False)
        overlap = frozenset((*sorted(OLD_COUNTIES)[1:], self.orientation["source_families"][0]["county"]))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.apply_grade(old_counties=overlap)

    def test_fail_on_decimal_owner_label_or_worker_order_change_and_fixed_bootstrap(self):
        orientation = deepcopy(self.orientation)
        orientation["rows"][0]["numeric_population"] += 1
        with self.assertRaisesRegex(ValueError, "displayed payload"):
            self.apply_grade(orientation=orientation)
        with self.assertRaisesRegex(ValueError, "view order"):
            self.apply_grade(records=list(reversed(self.exact)))
        positions = [p for p in range(4) for _ in range(6)]
        # Within each stratum every member has the same difference. All resamples agree exactly.
        self.assertEqual(grade.paired_interval([1.]*6 + [0.]*12 + [-1.]*6, positions), [0., 0.])
        with self.assertRaisesRegex(ValueError, "six counties"):
            grade.paired_interval([0.]*24, [1]+positions[1:])


if __name__ == "__main__":
    main()
