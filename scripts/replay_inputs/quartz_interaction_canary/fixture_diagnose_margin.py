"""Verify the exact Walsh algebra and owner reduction on invented margins."""

from argparse import Namespace
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import diagnose_margin as diagnostic
import fixture_grade_canary as fixture
import grade_canary as grader


def expansion(c, r, s, t):
    return tuple(Fraction(c + r * a + s * b - t * a * b) for a, b in diagnostic.SIGNS)


def check_walsh():
    distribution = (-4, -1, 0, 1, 4)
    for c in distribution:
        for r in distribution:
            for s in distribution:
                for t in distribution:
                    margins = expansion(c, r, s, t)
                    fit = diagnostic.walsh(margins)
                    assert (fit.c, fit.r, fit.s, fit.t) == (c, r, s, t)
                    gold_scores = [x * y for x, y in zip(margins, diagnostic.GOLD, strict=True)]
                    assert fit.slack == min(gold_scores)
                    assert all(diagnostic.decode(margins)) == (fit.slack > 0)
    assert diagnostic.represented_float32(0.25) == Fraction(1, 4)
    assert diagnostic.represented_float32(-0.) == diagnostic.represented_float32(0.) == 0
    assert diagnostic.represented_float32(2. ** -149) == Fraction(1, 2 ** 149)
    fixture.assert_reject(lambda: diagnostic.represented_float32(.1), "represented binary32")

    controls = [expansion(5, 0, 0, 2), expansion(0, 3, 0, 2), expansion(3, 2, 2, -1),
                expansion(2, 0, 0, 2), expansion(0, 0, 0, 0)]
    report, known, fits = diagnostic.order_analysis(controls)
    assert [sum(scores) for scores in known] == [2, 2, 2, 2, 0]
    assert report["threshold_equality_families"] == 2 and report["positive_t_families"] == 3
    assert [fit.slack for fit in fits] == [-3, -1, -8, 0, 0]
    assert report["observed"] == {"views": 8, "families": 0, "ties": 7, "view_denominator": 20, "family_denominator": 5}
    c_only, all_main = report["forensic_subtract_c"], report["forensic_subtract_c_r_s"]
    assert c_only["view_changes"] == {"gains": 5, "losses": 2, "net": 3}
    assert c_only["family_changes"] == {"gains": 2, "losses": 0, "net": 2}
    assert all_main["view_changes"] == {"gains": 6, "losses": 2, "net": 4}
    assert all_main["family_changes"] == {"gains": 3, "losses": 0, "net": 3}


def check_replay():
    wire, raw, key, provenance = fixture.build(grader.MODEL_PIN)
    first = expansion(5, 0, 0, 2)
    other = expansion(-5, 0, 0, 2)
    known = {row["id"]: (row["rule_index"], row["scenario_index"]) for row in key["rows"]}
    for row in raw["records"]:
        index = grader.CORNERS.index(known[row["id"]])
        row["margins"]["full"] = [float(first[index]), -float(other[index])]

    with TemporaryDirectory(prefix="kam-quartz-margin-generated-") as directory:
        root = Path(directory)
        package = Path(__file__).resolve().parent
        args = Namespace(wire=root / "wire.private.json", raw=root / "raw.private.json", owner_key=root / "key.private.json",
                         original_grade=root / "old-grade.safe.json", protocol=package / "PROSPECT.md",
                         diagnostic_protocol=package / "MARGIN_DIAGNOSTIC_PROSPECT.md")
        for name, data in (("wire", wire), ("raw", raw), ("owner_key", key)):
            pin = fixture.write(getattr(args, name), fixture.encode(data))
            setattr(args, f"{name}_sha256", pin)
            provenance[f"{name}_sha256"] = pin
        published = grader.grade(wire, raw, key, provenance)
        args.original_grade_sha256 = fixture.write(args.original_grade, fixture.encode(published))
        receipt = diagnostic.analyze_paths(args)
        assert receipt["frozen_canary_decision"] == "canary_miss"
        full = receipt["geometry"]["full"]
        assert (full["ordinary"]["observed"]["views"], full["aligned_reversed"]["observed"]["views"]) == (48, 48)
        assert full["ordinary"]["observed"]["families"] == 0 and full["aligned_reversed"]["observed"]["families"] == 0
        assert full["aligned_average"]["observed"]["families"] == 24
        assert full["aligned_average"]["geometry"]["t"]["mean"] == 2.
        assert receipt["original_grade_parity"]["full"]["exact_joint_both_order_parity"]
        for arm in ("rule_only", "scenario_only"):
            for result in receipt["geometry"][arm].values():
                assert result["geometry"]["t"]["mean"] == 0.
        output = fixture.encode(receipt).decode()
        assert not any(row["id"] in output or row["family"] in output for row in key["rows"])

        bad = deepcopy(published)
        bad["scores"]["full"]["ordinary"]["correct"] += 1
        fixture.assert_reject(lambda: diagnostic.diagnose(wire, raw, key, bad, provenance), "count differs")
        args.raw_sha256 = "0" * 64
        with patch.object(grader, "sealed_object", wraps=grader.sealed_object) as loader:
            fixture.assert_reject(lambda: diagnostic.analyze_paths(args), "commitment mismatch")
            loader.assert_not_called()


if __name__ == "__main__":
    check_walsh()
    check_replay()
    print("Generated 625 exact Walsh patterns and sealed original-grade parity and gain/loss checks passed")
