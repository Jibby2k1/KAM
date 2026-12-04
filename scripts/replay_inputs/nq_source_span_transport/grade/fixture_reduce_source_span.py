"""Generated checks for pairing, registered decisions, archive admission, and scalar data custody."""

from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import native_contract as native
from fixture_source_span import seals
import reduce_source_span as grade
import run_source_span as worker
import span_statistics as stats


def fails(function, message):
    try:
        function()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"expected guard: {message}")


def manufactured(body, mode):
    if mode == "weak":
        return .015, .010, .021
    if mode == "equal":
        return .41, .41, .82
    return .36 + body, .13 - body, .43 + .3 * body


def score(mean, n):
    return {"mean": float(mean), "first": float(mean), "summed": float(n * mean)}


def build_rows(cases, seed, mode):
    index = stats.FITS.index(seed)
    rows, originals = [], []
    for i, case in enumerate(cases):
        n = len(case.row["target"])
        base = -2. - .02 * i - .025 * index
        stock_response = .3 + .002 * i + .01 * index
        stock = {"removed": score(base, n), "sham": score(base + stock_response, n)}
        arms = {cut: {} for cut in stats.CUTS}
        post16 = manufactured(.012 * index + (i - 25.5) / 450., mode)
        for cut in stats.CUTS:
            for h, host in enumerate(stats.HOSTS):
                orientation = (1. if h == 0 else -1.)
                amounts = (.2, -.03, stock_response) if cut == "embedding" else post16
                arms[cut][host] = {}
                for a, group in enumerate(stats.GROUPS):
                    mean = stock[host]["mean"] + orientation * amounts[a]
                    if cut == "embedding" and group == "union":
                        mean = stock[stats.HOSTS[1 - h]]["mean"]
                    geometry = {
                        "row_count": 10 if group == "union" else 5, "changed_rows": (3, 4, 7)[a],
                        "frobenius": (3., 4., 5.)[a], "radial_cosine": float((-.2, .5)[h]),
                    }
                    arms[cut][host][group] = {"score": score(mean, n), "geometry": geometry}
        rows.append({"id": case.row["id"], "stock": stock, "cuts": arms})
        originals.append(deepcopy(stock))
    return rows, originals


def estimates_fixture(cases):
    original, tapes, headers = {}, {}, {}
    for seed in stats.FITS:
        header = {"seed": seed, "study": worker.TAPE}
        rows, archive = build_rows(cases, seed, "strong")
        headers[seed], tapes[seed], original[seed] = header, {**header, "rows": rows}, archive
    stock, edit, geometry = grade.materialize_scores(tapes, headers, original, cases)
    result = stats.analyze(stock, edit)
    assert result["decision"]["source_transport_passed"] and result["decision"]["stock_gate_passed"]
    assert not result["decision"]["union_practically_equivalent_to_zero"]
    assert result["bootstrap"]["seed"] == 901257
    estimates = result["primary"]["estimates"]
    assert np.isclose(estimates["W"]["mean"], .372) and np.isclose(estimates["W_minus_C"]["mean"], .254)
    assert np.isclose(estimates["union"]["mean"], .4336)
    assert len({(vec["simultaneous_ci95"][1] - vec["simultaneous_ci95"][0]).hex()
                for vec in estimates.values()}) <= 2
    radius = result["primary"]["simultaneous_radius"]
    for vec in estimates.values():
        assert np.allclose(vec["simultaneous_ci95"], np.array([vec["mean"] - radius, vec["mean"] + radius]))
    measures = result["measures"]["mean"]["cuts"]
    assert all(abs(measures["embedding"]["groups"]["union"][name]["mean"] - .361) < 1e-12
               for name in ("acquisition", "loss", "signed_transport"))
    assert abs(measures["post_block16"]["groups"]["W"]["drift"]["mean"]) < 1e-12
    assert np.isclose(measures["post_block16"]["union_minus_W_minus_C"]["mean"], .4336 - .372 - .118)
    assert grade.summarize_geometry(geometry)["cuts"]["embedding"]["removed"]["C"]["frobenius"]["mean"] == 4.
    assert all(case.row["id"] not in native.canon(result).decode() for case in cases)

    for mode, equivalent in (("weak", True), ("equal", False)):
        shifted_tapes = {seed: {**headers[seed], "rows": build_rows(cases, seed, mode)[0]} for seed in stats.FITS}
        a, b, _ = grade.materialize_scores(shifted_tapes, headers, original, cases)
        verdict = stats.analyze(a, b)["decision"]
        assert not verdict["source_transport_passed"] and verdict["union_practically_equivalent_to_zero"] == equivalent

    # Exactly one fit contradicts specificity despite a positive pooled lower limit.
    one_fit = deepcopy(edit)
    post, c_index = 1, 1
    one_fit["mean"][:, 0, post, 0, c_index] += .5
    one_fit["mean"][:, 0, post, 1, c_index] -= .5
    verdict = stats.analyze(stock, one_fit)["decision"]
    assert verdict["primary_sign_checks"]["W_minus_C"]["simultaneous_lower_positive"]
    assert not verdict["primary_sign_checks"]["W_minus_C"]["positive_in_all_three_fits"]
    assert not verdict["source_transport_passed"]

    world = worker.HOSTS[0]
    wrong = deepcopy(tapes)
    wrong[stats.FITS[0]]["rows"].reverse()
    fails(lambda: grade.materialize_scores(wrong, headers, original, cases), "article order")
    wrong = deepcopy(tapes)
    row = wrong[stats.FITS[0]]["rows"][0]
    row["cuts"]["embedding"][world]["union"]["score"] = score(-3., 2)
    fails(lambda: grade.materialize_scores(wrong, headers, original, cases), "opposite stock")
    wrong = deepcopy(tapes)
    wrong[stats.FITS[0]]["rows"][0]["cuts"]["post_block16"][world]["union"]["geometry"]["frobenius"] = 7.
    fails(lambda: grade.materialize_scores(wrong, headers, original, cases), "do not form the union")
    wrong = deepcopy(tapes)
    wrong[stats.FITS[0]]["rows"][0]["stock"][world]["summed"] -= 1.
    fails(lambda: grade.materialize_scores(wrong, headers, original, cases), "fixed answer")
    wrong = deepcopy(tapes)
    wrong[stats.FITS[0]]["rows"][0]["stock"][world] = score(-3., 2)
    fails(lambda: grade.materialize_scores(wrong, headers, original, cases), "original sealed archive")


def receipt_fixture(cases):
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    with TemporaryDirectory() as directory:
        root = Path(directory)
        os.chmod(root, 0o700)
        bases = {name: "a" * 64 for name in grade.TAPE_IDENTITY if name.endswith("_sha256")}
        past, refs, jobs = {}, [], []
        for ordinal, seed in enumerate(stats.FITS):
            label = str(seed)
            past[label] = {"execution_sha256": "1" * 64, "native_rows_sha256": "2" * 64,
                           "checkpoints_sha256": {worker.ARM: {str(worker.AGE): "3" * 64}}}
            jobs += [str(ordinal * 4 + 1), str(ordinal * 4 + 2)]
            canary_job, score_job = str(ordinal * 4 + 3), str(ordinal * 4 + 4)
            canary_path, score_path = (root / f"{prefix}-{seed}" for prefix in ("span-canary", "span"))
            meta = {**bases, "study": worker.STUDY, "seed": seed, "arm": worker.ARM, "age": worker.AGE,
                    "stock_execution_sha256": "1" * 64, "stock_native_rows_sha256": "2" * 64,
                    "checkpoint_sha256": "3" * 64}
            worker.publish(canary_path, {**meta, "phase": "canary", "job_id": canary_job, "canary_sha256": None},
                           worker.extremes(cases), len(cases), None)
            c_pin = digest(canary_path / "execution.safe.json")
            records = build_rows(cases, seed, "strong")[0]
            worker.publish(score_path, {**meta, "phase": "span", "job_id": score_job, "canary_sha256": c_pin},
                           range(len(cases)), len(cases), records)
            refs.append((label, digest(score_path / "execution.safe.json"), score_job, c_pin, canary_job))

        loaded, headers, signed = grade.load_worker_archives(root, refs, cases, bases, past, jobs)
        assert len(loaded) == len(headers) == len(signed) == 3
        fails(lambda: grade.load_worker_archives(root, [refs[0], refs[0], refs[2]], cases, bases, past, jobs),
              "cover each registered fit once")
        failed = [(*refs[0][:3], "f" * 64, refs[0][4]), *refs[1:]]
        fails(lambda: grade.load_worker_archives(root, failed, cases, bases, past, jobs), "SHA-256 commitment")
        bad = root / f"span-{stats.FITS[2]}" / "span-scores.private.json"
        bad.write_bytes(bad.read_bytes() + b" ")
        fails(lambda: grade.load_worker_archives(root, refs, cases, bases, past, jobs), "SHA-256 commitment")


def run():
    wire, caps, receipt, pin = seals()
    cases = worker.admit_ranges(caps, receipt, wire, pin)
    estimates_fixture(cases)
    receipt_fixture(cases)
    print("Generated three-fit archive admission, pairing, score identities, effect gates and outcome-only reductions passed.")


if __name__ == "__main__":
    os.umask(0o077)
    run()
