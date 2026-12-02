"""Independent generated end-to-end E352 donor, projection, grader and bootstrap checks."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from unittest import TestCase, main

import numpy as np

from offset_e352 import (
    BOOT_OBSERVATIONS, DRAWS, GROUPS, ROWS, _fit_donor, _grade_recipient, _sample_group_cube,
    _seal_recipient, canonical_bytes, commitment, fit_donor, grade_recipient, seal_recipient,
)


FORWARD, REVERSE = "quartz-to-piqa", "piqa-to-quartz"
DONOR_PIN = sha256(b"generated donor scores").hexdigest()
RECIPIENT_PIN = sha256(b"generated recipient scores").hexdigest()


def span(n, group_count):
    return [f"generated-group-{i % group_count}" for i in range(n)]


def donor_fixture(n):
    # Same generated positional shift in each of the three dot slots only.
    return [[[[c + 1., 0.], [c - 1., 0.]] for _ in range(n)]
            for c in (1., 0., 2., 0., 2., 0., 2.)]


def recipient_fixture(labels):
    return [[[[c + (1.-2*y), 0.], [c - (1.-2*y), 0.]] for y in labels]
            for c in (1., 0., 2., 0., 2., 0., 2.)]


def generated_donor(n, direction=FORWARD):
    return _fit_donor(donor_fixture(n), direction=direction, source_sha256=DONOR_PIN,
                      n=n, encoding="displayed_logits")


def literal_reader(d0, d1, b):
    native_displayed_a = max((d0 - b, 0), (0, -1))[1] == 0
    mirror_displayed_a = max((d1 - b, 0), (0, -1))[1] == 0
    return (0 if native_displayed_a else 1, 1 if mirror_displayed_a else 0,
            0 if d0 >= d1 else 1)


class EndToEnd(TestCase):
    def test_full_forward_receipts_and_preregistered_rules(self):
        labels = [i % 2 for i in range(ROWS["piqa"])]
        donor = fit_donor(donor_fixture(ROWS["quartz"]), direction=FORWARD, source_sha256=DONOR_PIN)
        self.assertEqual([row["median"] for row in donor["slot_offsets"]],
                         [[x,1] for x in (1,0,2,0,2,0,2)])
        self.assertIs(donor["donor_labels_used"], False)
        self.assertEqual(commitment({k:v for k,v in donor.items() if k != "receipt_sha256"}),
                         donor["receipt_sha256"])
        self.assertIsInstance(canonical_bytes(donor), bytes)
        recipient = seal_recipient(recipient_fixture(labels), donor, direction=FORWARD,
                                   source_sha256=RECIPIENT_PIN)
        self.assertIs(recipient.receipt["recipient_labels_used"],False)
        result = grade_recipient(recipient, labels, span(ROWS["piqa"], GROUPS["piqa"]),
                                 expected_receipt_sha256=recipient.receipt["receipt_sha256"])
        self.assertTrue(result["pooled_margin_exactly_invariant"])
        self.assertEqual(result["uncertainty"]["components"], 1801)
        self.assertEqual(result["uncertainty"]["draws"], DRAWS)
        self.assertEqual(result["decision"]["dot_both_gain"]["fixed_seed_paired_context_interval_95"], [1.,1.])
        self.assertEqual(result["decision"]["dot_both_gain"]["crossed_seed_group_sensitivity_interval_95"],[1.,1.])
        self.assertIs(result["decision"]["forward_dot_both_gain_passed"],True)
        self.assertIs(result["decision"]["forward_most_gap_accounted_for"],True)
        for k in range(7):
            reader = result["per_reader"][k]
            self.assertEqual(reader["pooled_two_forward"]["accuracy"],1.)
            self.assertEqual(reader["midpoint_two_forward"]["both"]["accuracy"],1.)
            self.assertEqual(reader["corrected"]["both"]["accuracy"],1.)
            self.assertEqual(reader["corrected"]["fair_one_view"]["accuracy"],1.)
            self.assertEqual(reader["recipient_interval_census"]["incompatible_with_any_single_constant_vs_midpoint_count"],0)
        blob = json.dumps(result, allow_nan=False)
        for s in ("generated-group-", '"native_choice"', '"label"', '"exact_gaps"', '"optimizer_offset"'):
            self.assertNotIn(s,blob)

    def test_full_reciprocal_signed_encodings_preserve_projection(self):
        n = ROWS["quartz"]
        seq = recipient_fixture([i % 2 for i in range(n)])
        donor = fit_donor(donor_fixture(ROWS["piqa"]),direction=REVERSE,source_sha256=DONOR_PIN)
        raw = seal_recipient(seq,donor,direction=REVERSE,source_sha256=RECIPIENT_PIN)
        aligned = [[(a[0]-a[1],b[1]-b[0]) for a,b in rows] for rows in seq]
        physical = [[(a,-b) for a,b in rows] for rows in aligned]
        for name,data in (("aligned_original_gaps",aligned),("displayed_gaps",physical)):
            given = seal_recipient(data,donor,direction=REVERSE,source_sha256=RECIPIENT_PIN,encoding=name)
            self.assertEqual(given.receipt,raw.receipt)
        result = grade_recipient(raw,[i%2 for i in range(n)],span(n,GROUPS["quartz"]),
                                 expected_receipt_sha256=raw.receipt["receipt_sha256"])
        self.assertEqual(result["uncertainty"]["components"],41)
        self.assertIsNone(result["decision"]["forward_dot_both_gain_passed"])
        self.assertIsNone(result["decision"]["forward_most_gap_accounted_for"])
        self.assertEqual(result["decision"]["dot_both_gain"]["point"],1.)

    def test_strict_ties_and_independent_capacity_geometry(self):
        n=5
        donated = _fit_donor([[(0.,0.)]*4 for _ in range(7)],direction=FORWARD,source_sha256=DONOR_PIN,
                             n=4,encoding="displayed_gaps")
        row = [(0.,-2.),(3.,1.),(1.,1.),(-1.,2.),(3.,1.)]
        key = [0,0,0,1,1]
        sealed = _seal_recipient([row]*7,donated,direction=FORWARD,source_sha256=RECIPIENT_PIN,
                                 n=n,donor_n=4,encoding="displayed_gaps")
        agg = _grade_recipient(sealed,key,[0,0,1,2,2],
                               expected_receipt_sha256=sealed.receipt["receipt_sha256"],
                               n=n,expected_groups=3,draws=32)
        rr=agg["per_reader"][0]
        desired=[literal_reader(a,b,0.) for a,b in row]
        self.assertEqual(rr["corrected"]["both"]["correct"],sum(a==b==y for (a,b,_),y in zip(desired,key)))
        self.assertEqual(rr["corrected"]["both"]["strict_correct"],1)
        self.assertEqual(rr["pooled_two_forward"]["correct"],4)
        self.assertEqual(rr["pooled_two_forward"]["exact_ties"],1)
        self.assertEqual(rr["midpoint_two_forward"]["both"]["correct"],3)
        interval=rr["recipient_interval_census"]
        self.assertEqual(interval["pooled_correct_covered"],2)
        self.assertEqual(interval["maximum_pooled_correct_with_any_recipient_constant_count_only"],2)
        self.assertEqual(interval["incompatible_with_any_single_constant_vs_midpoint_count"],1)
        self.assertEqual(interval["pooled_ties_with_empty_interval"],1)
        self.assertEqual(interval["upper_endpoints_inclusive_non_ties"],1)

    def test_group_draw_arithmetic_matches_independent_row_enumeration(self):
        comp=(0,0,0,1,2,2)
        groups=((0,1,2),(3,),(4,5))
        selected=np.asarray(list(product(range(3),repeat=3)),dtype=np.int64)
        values=np.arange(6*7*len(BOOT_OBSERVATIONS),dtype=np.float64).reshape(6,7,-1)
        actual=_sample_group_cube(values,np.asarray(comp),3657,len(selected),selected)
        for draw, got in zip(selected,actual,strict=True):
            indices=[i for g in draw for i in groups[g]]
            want=np.asarray([[sum(values[j,s,k] for j in indices)/len(indices)
                              for k in range(len(BOOT_OBSERVATIONS))] for s in range(7)])
            np.testing.assert_array_equal(got,want)

    def test_malformed_custody_and_geometry_fail(self):
        n=4
        donor = generated_donor(n)
        controls=recipient_fixture([0,1,0,1])
        for wrong in (deepcopy(donor),):
            wrong["slot_offsets"][0]["median"]=[0,1]
            with self.assertRaisesRegex(ValueError,"seal_or_direction"):
                _seal_recipient(controls,wrong,direction=FORWARD,source_sha256=RECIPIENT_PIN,
                                n=n,donor_n=n,encoding="displayed_logits")
        with self.assertRaisesRegex(ValueError,"seal_or_direction"):
            _seal_recipient(controls,donor,direction=REVERSE,source_sha256=RECIPIENT_PIN,
                            n=n,donor_n=n,encoding="displayed_logits")
        changed=deepcopy(controls)
        changed[0][0][1][1]=float("nan")
        with self.assertRaisesRegex(ValueError,"numeric_range"):
            _seal_recipient(changed,donor,direction=FORWARD,source_sha256=RECIPIENT_PIN,
                            n=n,donor_n=n,encoding="displayed_logits")
        sealed = _seal_recipient(controls,donor,direction=FORWARD,source_sha256=RECIPIENT_PIN,
                                 n=n,donor_n=n,encoding="displayed_logits")
        with self.assertRaisesRegex(ValueError,"pre_key_receipt"):
            _grade_recipient(sealed,[0,1,0,1],[0,0,1,1],expected_receipt_sha256=DONOR_PIN,
                             n=n,expected_groups=2,draws=16)
        for labels,groups,want in (([0,1,True,1],[0,0,1,1],"key_label"),
                                   ([0,1,0,1],[0,1,2,3],"cluster_count")):
            with self.assertRaisesRegex(ValueError,want):
                _grade_recipient(sealed,labels,groups,expected_receipt_sha256=sealed.receipt["receipt_sha256"],
                                 n=n,expected_groups=2,draws=16)
        with self.assertRaisesRegex(ValueError,"decision_projection_changed"):
            _grade_recipient(replace(sealed,exact_gaps=tuple(reversed(sealed.exact_gaps))),
                             [0,1,0,1],[0,0,1,1],expected_receipt_sha256=sealed.receipt["receipt_sha256"],
                             n=n,expected_groups=2,draws=16)


if __name__ == "__main__":
    main(verbosity=2)
