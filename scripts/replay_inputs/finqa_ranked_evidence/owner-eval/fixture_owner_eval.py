"""Generated positive, wrong, tie and malformed tests for the owner readout."""
import json
from pathlib import Path
import tempfile

import numpy as np

import evaluate_finqa as e


def stop(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("invalid generated readout was accepted")


def main():
    lex = e.lexical_scores("WHY rates increased?", ["rates increased", "rates declined", "rates increased"])
    assert lex[0] == lex[2] > lex[1]
    wrote, pointer = e.ordered_candidate_scores([{
        "ordinal": 0, "question": "cash 105", "candidates": [
            {"ordinal": 0, "kind": "text", "text": "cash 99"},
            {"ordinal": 1, "kind": "table", "author_text": "cash 105"}]}])
    assert wrote[0, 1] > wrote[0, 0] and pointer.tolist() == [0, 2]
    scores = np.asarray([
        [4,3,2,1,0, 4,3,2,1,0, 0,1,2,3],
        [4,3,0,1,2, 4,1,0,3,2, 0,1,2,3],
        [4,3,0,1,2, 4,3,0,3,2, 0,1,2,3],
    ], dtype=np.float32)
    indptr = np.array([0, 5, 10, 14], dtype=np.int64)
    ranks = e.rank_rows(scores, indptr)
    assert ranks[2, 5:10].tolist() == [0, 1, 3, 4, 2]
    labels = [{0, 1}, {0, 3}, {0, 1, 2, 3}]
    out = e.row_metrics(indptr, ranks, labels)
    assert np.array_equal(out["complete@3"][:, 2], np.zeros(3))
    assert np.array_equal(out["recall@3"][:, 2], np.full(3, .75))
    assert np.array_equal(out["complete@5"], np.ones((3, 3)))
    paired = e.twin_metrics(scores, indptr, labels, [(0, 1)], out["complete@3"])
    assert paired["twin_strict_and_complete@3"][:, 0].tolist() == [0, 1, 0]
    stop(e.row_metrics, indptr, ranks, [{5}, {3}, {1}])
    stop(e.twin_metrics, scores, indptr, labels, [(0, 2)], out["complete@3"])
    stop(e.twin_metrics, scores, indptr, [{0, 1}, {0, 1}, {0}], [(0, 1)], out["complete@3"])
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "r.npz"
        np.savez(p, scores=scores, candidate_indptr=indptr, ranked_ordinals=ranks)
        assert np.array_equal(e.load_ranking(p, 3, np.float32, 3, 14)[2], ranks)
        np.savez(p, scores=scores, candidate_indptr=indptr, ranked_ordinals=np.flip(ranks, axis=1))
        stop(e.load_ranking, p, 3, np.float32, 3, 14)
    bootstrap = e.ClusterBootstrap([0, 0, 1, 1, 1])
    unit = bootstrap.interval(np.full((5, 5), .25))
    assert unit["point_pp"] == 25. and unit["fixed_seed_report_cluster95_pp"] == [25., 25.]
    assert unit["crossed_report_seed_cluster95_pp"] == [25., 25.]
    print(json.dumps({"study":"generated-owner-readout-fixture","passed":True,"native_inputs":False,
                      "invalid_cases":4,"all_vs_all_twin_and_tie":True,"budget_infeasible_in_denominator":True}))


if __name__ == "__main__":
    main()
