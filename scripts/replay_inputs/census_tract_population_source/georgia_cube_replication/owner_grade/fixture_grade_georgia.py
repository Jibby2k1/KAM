"""Test the whole frozen reducer with invented labels and exact effects."""

from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fixture_grade_propagation import geometry, score, synthetic_roster
import grade_georgia as custody
import reduce_cube as texas
import reduce_georgia as grade
import reduce_propagation as reader
import verify_georgia as verify
import verify_propagation as blind


def generated(counties_with_stock_error=0):
    source, labels = synthetic_roster()
    cases = tuple(replace(case, prefix_start=103, readout=104,
                          late_sites={"answer_prefix_colon": 104, "last_menu_token": 97},
                          views={key: [0]*105 for key in case.views}) for case in source)
    shards = blind.split_cases(cases)
    records = {}
    failed = {case.id for case in cases[:counties_with_stock_error]}
    for index, cases_in_shard in shards.items():
        supported, _ = blind.support(cases_in_shard)
        rows = []
        for case in cases_in_shard:
            stock = {view: score(labels[view][3], 8.) for view in case.views}
            if case.id in failed:
                identity = min(stock)
                stock[identity] = score((labels[identity][3]+1) % 3, 8.)
            edges = []
            for edge in sorted((edge for edge in case.edges if edge.kind == "target_swap"), key=lambda edge: edge.id):
                hosts = {}
                for side, host, donor in zip(reader.HOSTS, (edge.left, edge.right), (edge.right, edge.left), strict=True):
                    home, away = labels[host][3], labels[donor][3]
                    widths = verify.widths(case)
                    start, stop = case.row_spans[case.target_row]
                    early = geometry(stop-start, 1.) | {"outside_exact": True, "issued_exact": True}
                    corners = {}
                    for key in texas.CORNERS:
                        a, p, b = map(int, key)
                        margin = -8 + 16*a + 2*p*b - 4*a*p*b
                        corners[key] = stock[host] if key == "000" else score(away if margin > 0 else home, abs(margin))
                    hosts[side] = {
                        reader.TARGET: {"early_geometry": early, "cube": {"corners": corners,
                            "late_geometry": {name: geometry(width, 1.) for name, width in widths.items()},
                            "zero_region_exact": dict.fromkeys(texas.REGIONS, False)}},
                        reader.GENERIC: {"early_geometry": early, "cube": {
                            "corners": dict.fromkeys(texas.CORNERS, stock[host]),
                            "late_geometry": {name: geometry(width, 0.) for name, width in widths.items()},
                            "zero_region_exact": dict.fromkeys(texas.REGIONS, True)}},
                    }
                edges.append({"id": edge.id, "hosts": hosts})
            rows.append({"id": case.id, "stock": [{"id": key, "score": stock[key]} for key in sorted(stock)],
                         "edges": edges, "support": case.id in supported,
                         "forward_count": 1224 + 8*(case.id in supported)})
        records[index] = rows
    return cases, shards, records, labels


class GeorgiaGradeTests(unittest.TestCase):
    def summarize(self, generated_rows):
        cases, shards, tapes, labels = generated_rows
        data = {}
        for index in verify.SHARDS:
            records, fidelity = verify.verify_records(shards[index], tapes[index])
            self.assertEqual([fidelity[key] for key in verify.ZERO_KEYS], [576]*3)
            data.update(records)
        return grade.summarize(cases, data, labels)

    def test_joint_signs_and_unconditional_denominator(self):
        rows = generated()
        result = self.summarize(rows)
        self.assertTrue(result["competence"]["passed"])
        self.assertEqual(set(result["decision"]["joint"].values()), {"replicated"})
        self.assertEqual(list(result["primary"]), list(texas.PRIMARY))
        for key, expected in (("k_target", -4.), ("k_target_minus_generic", -4.),
                              ("j_pb_a0_target", 2.), ("j_pb_a1_target", -2.)):
            self.assertEqual(result["primary"][key]["simultaneous_ci95"], [expected, expected])
        self.assertEqual(result["all_edges"][reader.TARGET]["joint_stock_to_donor"], texas.count(864, 864))
        self.assertEqual(result["all_edges"][reader.GENERIC]["joint_stock_to_donor"], texas.count(0, 864))
        self.assertNotIn(rows[0][0].id, json.dumps(result, allow_nan=False))

    def test_failed_stock_gate_keeps_every_county(self):
        result = self.summarize(generated(counties_with_stock_error=5))
        self.assertEqual(result["stock"]["full_joint_counties"], 19)
        self.assertEqual(result["target_pairs"], 864)
        self.assertEqual(set(result["decision"]["joint"].values()), {"descriptive_competence_gate_missed"})

    def test_zero_dose_and_stock_controls_are_checked(self):
        _, shards, tapes, _ = generated()
        for corner in ("000", "111"):
            rows = deepcopy(tapes[0])
            generic = rows[0]["edges"][0]["hosts"]["left"][reader.GENERIC]["cube"]
            generic["corners"][corner] = score(0, 24.)
            with self.assertRaisesRegex(ValueError, "scalar parity|region failed"):
                verify.verify_records(shards[0], rows)


    def test_missing_shard_cannot_open_orientation(self):
        cases, _, _, labels = generated()
        jobs = {index: (str(123+index), "a"*64) for index in verify.SHARDS}
        with (patch.object(custody, "admit_stage", return_value=None),
              patch.object(custody.typed.worker, "load_native", return_value=None),
              patch.object(custody, "admit_source", return_value=(cases, list(labels))),
              patch.object(custody.sealed, "selected_workers", return_value=jobs),
              patch.object(custody.sealed, "check_slurm"),
              patch.object(custody, "admit_shard", side_effect=[({}, {}), ({}, {}), ValueError("missing shard")]),
              patch.object(custody, "owner_labels") as orientation):
            with self.assertRaisesRegex(ValueError, "missing shard"):
                custody.run(SimpleNamespace(native_helper=None))
            orientation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
