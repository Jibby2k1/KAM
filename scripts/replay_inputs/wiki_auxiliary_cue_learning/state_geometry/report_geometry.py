"""Verify frozen state-geometry receipts and summarize original and hybrid losses."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np

from report import SEEDS, cluster


def summarize(source):
    rows = [json.loads(gzip.decompress((source / f"{seed}.safe.json.gz").read_bytes())) for seed in SEEDS]
    assert [int(k) for k in SEEDS] == [r["seed"] for r in rows]
    assert all(r["role"] == rows[0]["role"] and r["lags"] == rows[0]["lags"] for r in rows)
    assert all(set(r["cells"]) == set(rows[0]["cells"]) for r in rows)
    assert rows[0]["role"]["items"] == 996 and rows[0]["role"]["groups"] == 128
    rng = np.random.default_rng(431517)
    draw = rng.integers(0, 128, (10000, 128))
    output = {"lags": rows[0]["lags"], "cells": {}}
    for cell in rows[0]["cells"]:
        performance = {}
        for age in ("256", "1024", "4096"):
            replay = [r["cells"][cell][age] for r in rows]
            baseline = replay[0]["loss"]
            targets = baseline["targets"]
            assert len(targets) == 128
            assert all(r["loss"]["targets"] == targets and r["loss"]["words"] == baseline["words"] for r in replay)
            path = {}
            for view in ("cue", "sham"):
                path[view] = {}
                for vector in replay[0]["geometry"][view]:
                    entries = [r["geometry"][view][vector] for r in replay]
                    counts = np.asarray([e["count"] for e in entries])
                    assert (counts == counts[0]).all() and counts[0, -1] == 996 and (counts[0] > 0).all()
                    estimate = np.asarray([e["sum_relative_l2"] for e in entries]) / counts
                    path[view][vector] = {"count": counts[0].tolist(), "by_seed": estimate.tolist(),
                                          "mean": estimate.mean(0).tolist()}
            measures = {}
            for readout, n in (("sum_per_article", targets), ("first_byte_sum_per_article", baseline["words"])):
                def v(name):
                    return np.asarray([r["loss"][readout][name] for r in replay])
                def attributed(view):
                    c, r, f, a = (v("clean"), v(f"{view}_raw"), v(f"{view}_front"), v(view))
                    raw = .5 * ((r - c) + (a - f))
                    front = .5 * ((f - c) + (a - r))
                    np.testing.assert_allclose(raw + front, a - c, atol=1e-12, rtol=1e-12)
                    near = a - v(f"{view}_near")
                    late = a - v(f"{view}_later")
                    if cell.startswith("local6/"):
                        np.testing.assert_array_equal(late, np.zeros_like(late))
                    return {"raw": raw, "front": front, "near_restore": near, "late_restore": late,
                            "total": a - c, "front_restored": a - r, "front_only": f - c,
                            "interaction": a - r - f + c}
                cue, sham = (attributed(view) for view in ("cue", "sham"))
                measures[readout] = {name: cluster(cue[name] - sham[name], n, draw) for name in cue}
            performance[age] = {"geometry": path, "causal_cue_excess": measures}
        output["cells"][cell] = performance
    return output


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(summarize(args.source), sort_keys=True, allow_nan=False) + "\n")
