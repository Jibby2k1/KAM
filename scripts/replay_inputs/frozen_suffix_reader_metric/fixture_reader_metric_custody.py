"""Invented owner custody and canonical score replay for the reader metric."""

from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

from fixture_reader_metric import fixture_records
import reader_metric_custody as custody
import reader_metric_statistics as stats


def rejects(function, reason, kind=ValueError):
    try:
        function()
    except kind as exc:
        assert reason in str(exc), exc
    else:
        raise AssertionError("unexpected custody admission")


def mode(path):
    return stat.S_IMODE(path.lstat().st_mode)


def authority():
    return {seed: {"stage_sha256": "a" * 64, "protocol_sha256": "b" * 64, "seed": seed,
                   "prior_job_ids": ["531001", "532001"], "prior_receipt_sha256": "c" * 64,
                   "checkpoints": {"top4-silu": {64: "d" * 64, 256: "e" * 64}}} for seed in stats.SEEDS}


def rows_for(roster, *, close_high=False):
    raw = []
    for i, article in enumerate(roster):
        high = i not in ((0, 1, 2) if close_high else (0,))
        low = i not in (1, 2)
        raw.append({**article, "admission": {"high": high, "low": low}, "targets": {"high": .5, "low": .25},
                    "geometry": {"old_ages": {64: (.25, .5), 256: (.5, 1.)}, "count": 4},
                    "word_commitments": {"stock": "1" * 64, "old_ages": {64: "f" * 64, 256: "2" * 64}},
                    "reason_codes": {"high": () if high else ("angle_mismatch",), "low": () if low else ("midpoint_drift",)}})
    return raw


def receipt_work(root, metadata, roster, *, close_high=False):
    raw = rows_for(roster, close_high=close_high)
    receipts = [custody.write_physical(root, seed=seed, job_id=str(61000 + i), metadata=metadata[seed], roster=roster, rows=raw)
                for i, seed in enumerate(stats.SEEDS)]
    seal = custody.seal_physical(root, job_id="62000", roster=roster, metadata_by_seed=metadata,
                                 receipts=(asdict(working) for working in receipts))
    return raw, receipts, seal


def scope_checks():
    by_dose = {"high": {bank: {host: {"width_weighted_mean_projection": .125, "fits": 1, "undefined": 0}
                               for host in stats.HOSTS} for bank in stats.BANKS}}
    return {"native_replay_exact": True, "shadow_fp32_backend": "SDPBackend.MATH", "descriptive_up_space": by_dose}


def main():
    roster = [{"id": f"{i + 1:064x}", "width": 3072 if i < 8 else 6144} for i in range(16)]
    metadata = authority()
    with TemporaryDirectory() as named:
        root = Path(named)
        root.chmod(0o2700)
        assert mode(root) in (0o700, 0o2700)  # APFS can clear directory setgid.
        rows, arrivals, seal = receipt_work(root, metadata, roster)
        assert seal.safe_path.name == "physical-grade-62000.safe.json"
        assert mode(seal.safe_path) == mode(root / "physical-roster-62000.private.json") == 0o600
        first = stats.SEEDS[0]
        physical_tape = root / f"physical-{first}" / "geometry.private.json"
        assert mode(physical_tape) == 0o600 and mode(physical_tape.parent) in (0o700, 0o2700)

        def open_for_score(seed=first, **changes):
            args = {"seal_job_id": "62000", "seal_sha256": seal.safe_sha256, "roster": roster,
                    "seed": seed, "metadata": metadata[seed]}
            return custody.read_for_score(root, **(args | changes))

        locked = open_for_score()
        assert locked.admission["passed"] == {"high": True, "low": False}
        raw_numeric = rows[0]["geometry"]["old_ages"]
        literal_json = json.dumps(raw_numeric, sort_keys=True)
        assert literal_json.index('"64"') < literal_json.index('"256"')
        assert custody.canonical_json(raw_numeric) == custody.canonical_json(json.loads(literal_json))
        assert custody.canonical_json(raw_numeric).index(b'"256"') < custody.canonical_json(raw_numeric).index(b'"64"')
        rejects(lambda: custody.canonical_json({64: 0., "64": 0.}), "ambiguous normalized")
        typed_first = custody.physical_row(article=rows[0]["id"], **{key: value for key, value in rows[0].items() if key != "id"})
        assert typed_first == locked.physical_rows[0]
        rejects(lambda: open_for_score(metadata=metadata[first] | {"prior_job_ids": ["777"]}), "authorize that tape")
        rejects(lambda: open_for_score(seal_sha256="0" * 64), "exact digest")
        rejects(lambda: open_for_score(roster=list(reversed(roster))), "physical seal or lineage")
        physical_tape.chmod(0o640)
        rejects(open_for_score, "0600")
        physical_tape.chmod(0o600)
        changed = deepcopy(rows)
        changed[2]["word_commitments"]["stock"] = "3" * 64
        rejects(lambda: custody.verify_physical_replay(locked, changed), "differ")
        changed = deepcopy(rows)
        changed[0]["geometry"]["actual_angular_samples"] = [[1., .5], [.3, .4]]
        rejects(lambda: custody.verify_physical_replay(locked, changed), "invalid physical scalar row")
        rejects(lambda: custody.write_physical(root, seed=first, job_id="66000", metadata=metadata[first],
                                                 roster=roster, rows=rows), "File exists", FileExistsError)

        score_inputs = fixture_records(roster, locked.admission)
        scores = []
        for i, seed in enumerate(stats.SEEDS):
            replay = custody.verify_physical_replay(open_for_score(seed), rows)
            assert replay.canonical_physical_sha256 == sha256(custody.canonical_json(rows)).hexdigest()
            scores.append(custody.write_scores(root, job_id=str(63000 + i), replay=replay, rows=score_inputs[seed], checks=scope_checks()))
        fake_replay = custody.verify_physical_replay(locked, rows)
        rejects(lambda: custody.write_scores(root, job_id="61001", replay=fake_replay, rows=score_inputs[first]), "job, replay")
        locked.admission["counts_by_width"]["high"]["2k-4k"] = 9
        rejects(lambda: custody.verify_physical_replay(locked, rows), "admission changed")

        def grade(job, **changes):
            args = {"job_id": job, "seal_job_id": "62000", "seal_sha256": seal.safe_sha256,
                    "roster": roster, "metadata_by_seed": metadata, "receipts": scores}
            return custody.grade_scores(root, **(args | changes))

        rejects(lambda: grade("64000", receipts=[replace(scores[0], job_id=arrivals[0].job_id), *scores[1:]]), "exact matched fit job roster")
        rejects(lambda: grade("64000", receipts=[replace(scores[0], tape_sha256="4" * 64), *scores[1:]]), "authorize that tape")
        rejects(lambda: grade("64000", release_checks=("native_replay_exact",)), "prespecified aggregate")
        output = grade("64000")
        assert mode(output) == 0o600
        decoded = json.loads(output.read_bytes())
        assert decoded["analysis"]["decision"]["first_order_account_passed"] and "fit_descriptive_checks" not in decoded
        assert all(item["id"].encode() not in output.read_bytes() for item in roster)
        alternate = grade("64001", release_checks=("descriptive_up_space",))
        extra = json.loads(alternate.read_bytes())
        assert extra["analysis"] == decoded["analysis"]
        assert extra["fit_descriptive_checks"][str(first)] == {"descriptive_up_space": scope_checks()["descriptive_up_space"]}
        bad_scope = scope_checks()
        bad_scope["descriptive_up_space"]["high"]["W"]["removed"][roster[0]["id"]] = 1.
        rejects(lambda: custody._descriptive_checks(bad_scope, open_for_score().admission), "named scalar aggregates")
        rejects(lambda: grade("64000"), "File exists", FileExistsError)

    with TemporaryDirectory() as named:
        root = Path(named)
        _, _, seal = receipt_work(root, metadata, roster, close_high=True)
        assert json.loads(seal.safe_path.read_bytes())["capacity"]["passed"]["high"] is False
        rejects(lambda: custody.read_for_score(root, seal_job_id="62000", seal_sha256=seal.safe_sha256,
                                                roster=roster, seed=stats.SEEDS[0], metadata=metadata[stats.SEEDS[0]]),
                "authorizes no scoring")
    print("invented owner custody and canonical replay fixtures passed")


if __name__ == "__main__":
    main()
