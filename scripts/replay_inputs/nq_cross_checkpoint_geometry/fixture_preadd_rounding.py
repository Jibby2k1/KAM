"""Exercise cast, addition, direction loss and hard guards on invented rows."""

import json
import math
import unittest

import torch

from cross_checkpoint_directions import AGES, ARMS, BANDS, BANKS, HOSTS, SEEDS
from preadd_rounding import summarize_rounding


def tensor(values, dtype=torch.bfloat16):
    return torch.tensor([values, values], dtype=dtype)


def cell(first, second):
    raw, represented = dict(zip(HOSTS, (first, second), strict=True)), {}
    for host, donor in (HOSTS, HOSTS[::-1]):
        x, u = raw[host]["x"], raw[host]["u"].to(torch.bfloat16)
        represented[host] = {"stock": x + u, "x": raw[donor]["x"] + u,
                             "u": x + raw[donor]["u"].to(torch.bfloat16)}
    return raw, represented


def generated():
    records = []
    for ordinal in range(16):
        row = {"id": f"{ordinal + 1:064x}", "width": 3072 if ordinal < 8 else 6144,
               "preadd": {arm: {age: {} for age in AGES} for arm in ARMS},
               "banks": {arm: {age: {} for age in AGES} for arm in ARMS}}
        for arm in ARMS:
            for age in AGES:
                w = cell({"x": tensor((0, 64)), "u": tensor((0, 0))},
                         {"x": tensor((2, 64)), "u": tensor((1 / 8, 1 / 8))})
                c = cell({"x": tensor((16, 16)), "u": tensor((1, 1), torch.float32)},
                         {"x": tensor((17, 16)), "u": tensor((1 + 1 / 256, 1 + 1 / 64), torch.float32)})
                for bank, (raw, outgoing) in zip(BANKS, (w, c), strict=True):
                    row["preadd"][arm][age][bank] = raw
                    row["banks"][arm][age][bank] = outgoing
        records.append(row)
    return records


def score(records):
    return summarize_rounding(records, SEEDS[0], hidden=2)


class TestPreaddRounding(unittest.TestCase):
    def test_only_addition_rotates_witness_write(self):
        rows = generated()
        receipt = score(rows)
        self.assertTrue(receipt["stock_and_crossed_outgoing_words_replayed_exactly"])
        encoded = json.dumps(receipt, allow_nan=False)
        self.assertFalse(any(record["id"] in encoded for record in rows))
        for band in BANDS:
            directions = receipt["by_width"][band]["directions"]
            entry = directions["top4-linear:64:W:u"]
            raw_cast = entry["raw_to_cast"]
            self.assertEqual(raw_cast["articles_both_cosines_at_least_reference"], 8)
            self.assertAlmostEqual(raw_cast["cosine"]["article_host_mean"]["mean"], 1.0)
            self.assertEqual(raw_cast["absolute_error_rms_l2"]["article_host_mean"]["mean"], 0.0)
            cast_out = entry["cast_to_outgoing"]
            self.assertAlmostEqual(cast_out["cosine"]["article_host_mean"]["mean"], 1 / math.sqrt(2))
            self.assertAlmostEqual(cast_out["target_over_source_norm"]["article_host_mean"]["mean"], 1 / math.sqrt(2))
            self.assertAlmostEqual(cast_out["absolute_error_rms_l2"]["article_host_mean"]["mean"], 1 / 8)
            self.assertEqual(cast_out["articles_both_cosines_at_least_reference"], 0)
            self.assertEqual(entry["zero_directions"]["outgoing"]["articles_with_either_host_zero"], 0)
            incoming = directions["top4-linear:64:W:x"]["raw_to_cast"]
            self.assertEqual(incoming["absolute_error_rms_l2"]["article_host_mean"]["mean"], 0.0)

    def test_float32_cast_rotates_then_addition_erases(self):
        width = score(generated())["by_width"][BANDS[0]]
        self.assertEqual(width["up_dtype_article_counts"]["top4-linear:64:C"]["torch.float32"], 8)
        entry = width["directions"]["top4-linear:64:C:u"]
        self.assertAlmostEqual(entry["raw_to_cast"]["cosine"]["article_host_mean"]["mean"], 4 / math.sqrt(17))
        self.assertAlmostEqual(entry["raw_to_cast"]["absolute_error_rms_l2"]["article_host_mean"]["mean"], 1 / 256)
        self.assertEqual(entry["cast_to_outgoing"]["cosine"]["article_host_mean"]["defined"], 0)
        self.assertEqual(entry["cast_to_outgoing"]["target_over_source_norm"]["article_host_mean"]["mean"], 0.0)
        self.assertEqual(entry["cast_to_outgoing"]["relative_vector_error"]["article_host_mean"]["mean"], 1.0)
        self.assertEqual(entry["zero_directions"]["outgoing"]["articles_with_either_host_zero"], 8)

    def test_one_erased_host_does_not_count_as_two(self):
        rows = generated()
        raw, outgoing = cell({"x": tensor((0, 0)), "u": tensor((0, 0), torch.float16)},
                             {"x": tensor((64, 64)), "u": tensor((1 / 8, 1 / 8), torch.float16)})
        rows[0]["preadd"][ARMS[1]][256]["W"] = raw
        rows[0]["banks"][ARMS[1]][256]["W"] = outgoing
        group = score(rows)["by_width"][BANDS[0]]
        entry = group["directions"]["top4-silu:256:W:u"]
        self.assertEqual(group["up_dtype_article_counts"]["top4-silu:256:W"]["torch.float16"], 1)
        self.assertEqual(entry["zero_directions"]["outgoing"]["by_host"], {"removed": 0, "sham": 1})
        self.assertEqual(entry["cast_to_outgoing"]["cosine"]["article_host_mean"]["defined"], 7)
        self.assertEqual(entry["cast_to_outgoing"]["cosine"]["by_host"]["removed"]["defined"], 8)

    def test_zero_raw_preserves_denominator(self):
        rows = generated()
        raw, outgoing = cell({"x": tensor((0, 0)), "u": tensor((1, 0), torch.float32)},
                             {"x": tensor((1, 1)), "u": tensor((1, 0), torch.float32)})
        rows[0]["preadd"][ARMS[1]][256]["W"] = raw
        rows[0]["banks"][ARMS[1]][256]["W"] = outgoing
        entry = score(rows)["by_width"][BANDS[0]]["directions"]["top4-silu:256:W:u"]
        self.assertEqual(entry["articles"], 8)
        self.assertEqual(entry["zero_directions"]["raw"]["articles_with_either_host_zero"], 1)
        self.assertEqual(entry["raw_to_outgoing"]["target_over_source_norm"]["article_host_mean"]["defined"], 7)
        self.assertEqual(entry["raw_to_outgoing"]["absolute_error_rms_l2"]["article_host_mean"]["defined"], 8)

    def test_fail_closed_on_geometry_or_words(self):
        for issue in ("wrong-x", "wrong-u", "wrong-words", "signed-zero", "nonfinite", "shape", "drop"):
            with self.subTest(issue):
                rows = generated()
                own = rows[0]["preadd"][ARMS[0]][64]["W"]["removed"]
                outgoing = rows[0]["banks"][ARMS[0]][64]["W"]["removed"]
                if issue == "wrong-x":
                    own["x"] = own["x"].float()
                elif issue == "wrong-u":
                    own["u"] = own["u"].double()
                elif issue == "wrong-words":
                    outgoing["u"][0, 0] += 1
                elif issue == "signed-zero":
                    outgoing["stock"][0, 0] = -0.0
                elif issue == "nonfinite":
                    own["u"][0, 0] = float("nan")
                elif issue == "shape":
                    own["u"] = own["u"][:1]
                elif issue == "drop":
                    rows.pop()
                with self.assertRaises(ValueError):
                    score(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
