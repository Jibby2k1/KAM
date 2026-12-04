"""Run only synthetic represented-direction fixtures."""

import json
import math
import unittest

import torch

from cross_checkpoint_directions import AGES, ARMS, BANDS, BANKS, HOSTS, SEEDS, summarize_seed


HIDDEN = 3


def _matrix(row):
    return torch.tensor([row, row], dtype=torch.bfloat16)


def generated():
    rows = []
    for ordinal in range(16):
        tables = {arm: {} for arm in ARMS}
        for arm in ARMS:
            for age in AGES:
                tables[arm][age] = {bank: {} for bank in BANKS}
                for bank in BANKS:
                    for host in HOSTS:
                        sign = 1 if host == "removed" else -1
                        scale = (1 if arm == ARMS[0] else 2) * (1 if age == 64 else 2)
                        stock = _matrix([8, 0, 0])
                        x = _matrix([0, 0, sign * scale])
                        if bank == "W":
                            u = _matrix([sign * scale * (-1 if age == 256 and arm == ARMS[1] else 1), 0, 0])
                        else:
                            u = _matrix([0, sign * scale, 0])
                        tables[arm][age][bank][host] = {"stock": stock, "x": stock + x, "u": stock + u}
        rows.append({"id": f"{ordinal + 1:064x}", "width": 3072 if ordinal < 8 else 6144, "banks": tables})
    return rows


def _score(rows):
    return summarize_seed(rows, SEEDS[0], hidden=HIDDEN)


class TestGeometry(unittest.TestCase):
    def test_same_angle_separate_scale_and_both_hosts(self):
        rows = generated()
        result = _score(rows)
        for width in BANDS:
            report = result["by_width"][width]
            early = report["architecture"]["64:W:u"]
            summary = early["article_host_mean"]
            self.assertEqual(early["articles"], 8)
            self.assertEqual(early["all_registered_cosines_at_least_reference"], 8)
            self.assertAlmostEqual(summary["cosine"]["mean"], 1.0)
            self.assertAlmostEqual(summary["right_over_left_norm"]["mean"], 2.0)
            self.assertAlmostEqual(summary["log_right_over_left_norm"]["mean"], math.log(2))
            self.assertAlmostEqual(summary["left_rms_over_stock"]["mean"], 1 / 8)
            self.assertAlmostEqual(summary["right_rms_over_stock"]["mean"], 2 / 8)
            self.assertAlmostEqual(report["common_stock_rms_l2"]["mean"], 8.0)
            late = report["architecture"]["256:W:u"]
            self.assertEqual(late["all_registered_cosines_at_least_reference"], 0)
            self.assertAlmostEqual(late["article_host_mean"]["cosine"]["mean"], -1.0)
            self.assertAlmostEqual(report["age_drift"]["top4-silu:W:u"]["article_host_mean"]["cosine"]["mean"], -1.0)
            self.assertAlmostEqual(report["opposite_host"]["top4-silu:256:W:u"]["article_host_mean"]["cosine"]["mean"], 1.0)
            self.assertAlmostEqual(report["component"]["top4-linear:64:W"]["article_host_mean"]["cosine"]["mean"], 0.0)
            self.assertAlmostEqual(report["witness_control"]["top4-silu:64:u"]["article_host_mean"]["cosine"]["mean"], 0.0)
        encoded = json.dumps(result, allow_nan=False)
        self.assertFalse(any(row["id"] in encoded for row in rows))

    def test_zero_ray_kept_and_same_band_count(self):
        rows = generated()
        changed = rows[0]["banks"]["top4-silu"][64]["W"]["sham"]
        changed["u"] = changed["stock"].clone()
        early = _score(rows)["by_width"][BANDS[0]]["architecture"]["64:W:u"]
        self.assertEqual(early["articles"], 8)
        self.assertEqual(early["all_registered_cosines_defined"], 7)
        self.assertEqual(early["all_registered_cosines_at_least_reference"], 7)
        self.assertEqual(early["by_host"]["sham"]["right_zero"], 1)
        self.assertEqual(early["article_host_mean"]["cosine"]["defined"], 7)
        self.assertEqual(early["article_host_mean"]["right_rms_over_stock"]["defined"], 8)

    def test_opposed_hosts_must_both_pass(self):
        rows = generated()
        host = rows[0]["banks"]["top4-silu"][64]["W"]["sham"]
        host["u"] = host["stock"] - (host["u"] - host["stock"])
        early = _score(rows)["by_width"][BANDS[0]]["architecture"]["64:W:u"]
        self.assertEqual(early["all_registered_cosines_at_least_reference"], 7)
        self.assertAlmostEqual(early["article_host_mean"]["cosine"]["mean"], 7 / 8)

    def test_wrong_geometry_and_missing_articles(self):
        for variant in ("shape", "not_bf16", "nan", "repeated", "wrong_band", "short"):
            with self.subTest(variant):
                rows = generated()
                value = rows[0]["banks"][ARMS[0]][64]["W"]["removed"]
                if variant == "shape":
                    value["u"] = value["u"][:1]
                elif variant == "not_bf16":
                    value["u"] = value["u"].double()
                elif variant == "nan":
                    value["u"][0, 0] = float("nan")
                elif variant == "repeated":
                    rows[0]["id"] = rows[1]["id"]
                elif variant == "wrong_band":
                    rows[0]["width"] = 4097
                elif variant == "short":
                    rows.pop()
                with self.assertRaises(ValueError):
                    _score(rows)

    def test_represented_addition_differs_from_unobserved_real_edit(self):
        rows = generated()
        host = rows[0]["banks"][ARMS[1]][64]["W"]["sham"]
        source = host["stock"].double()
        tiny = torch.tensor([[1 / 1024, 0, 0], [1 / 1024, 0, 0]], dtype=torch.float64)
        self.assertGreater(float(torch.linalg.vector_norm(tiny)), 0.0)
        host["u"] = (source + tiny).to(torch.bfloat16)
        self.assertTrue(torch.equal(host["u"], host["stock"]))
        early = _score(rows)["by_width"][BANDS[0]]["architecture"]["64:W:u"]
        self.assertEqual(early["by_host"]["sham"]["right_zero"], 1)
        self.assertEqual(early["all_registered_cosines_defined"], 7)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
