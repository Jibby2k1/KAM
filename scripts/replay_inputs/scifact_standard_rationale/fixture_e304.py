"""Generated boundary controls for the native metric and blind selectors."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from score_e304 import canonical, check_authors, count_one, metrics, rank_sentences, s2orc_components


def fixture(publisher):
    docs = [
        {"doc_id": 1, "title": "A", "abstract": ["common", "amber marker", "rare elsewhere", "settled"]},
        {"doc_id": 2, "title": "B", "abstract": ["common", "unrelated"]},
        {"doc_id": 3, "title": "C", "abstract": ["common", "spare", "other"]},
    ]
    claims = [
        {"id": 1, "claim": "The amber marker", "cited_doc_ids": [1, 2], "evidence": {
            "1": [{"sentences": [0, 1], "label": "SUPPORT"}, {"sentences": [3], "label": "SUPPORT"}],
            "2": [{"sentences": [0], "label": "CONTRADICT"}]}},
        {"id": 2, "claim": "A near match", "cited_doc_ids": [1], "evidence": {
            "1": [{"sentences": [0, 1], "label": "SUPPORT"}]}},
        {"id": 3, "claim": "A missed case", "cited_doc_ids": [2], "evidence": {
            "2": [{"sentences": [1], "label": "SUPPORT"}]}},
        {"id": 4, "claim": "No evidence", "cited_doc_ids": [3], "evidence": {}},
    ]
    predictions = [
        {"id": 1, "evidence": {"1": {"label": "SUPPORT", "sentences": [0, 2, 3]},
                                "2": {"label": "SUPPORT", "sentences": [0]}}},
        {"id": 2, "evidence": {"1": {"label": "SUPPORT", "sentences": [0]}}},
        {"id": 3, "evidence": {}},
        {"id": 4, "evidence": {"3": {"label": "SUPPORT", "sentences": [2]}}},
    ]
    found = np.sum([count_one(g, p) for g, p in zip(claims, predictions, strict=True)], axis=0)
    assert found.tolist() == [4, 4, 2, 1, 6, 7, 2, 1]
    assert s2orc_components(claims).tolist() == [0, 0, 0, 1]
    rank, _ = rank_sentences({d["doc_id"]: d for d in docs}, {1: claims[0]["claim"]}, {1: [1, 2]})
    assert rank["first_three"]["1"]["1"] == [0, 1, 2]
    assert rank["bm25_three"]["1"]["1"] == [1, 0, 2]
    assert rank["bm25_three"]["1"]["2"] == [0, 1]
    Gold, Predicted, verify = check_authors(publisher)
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for name, rows in (("corpus", docs), ("gold", claims), ("predict", predictions)):
            (scratch / name).write_bytes(b"".join(map(canonical, rows)))
        native = verify(Predicted(Gold(scratch / "corpus", scratch / "gold"), scratch / "predict")).to_dict()
    ours = metrics(found)
    delta = max(abs(v - native[row][score]) for row, entry in ours.items() for score, v in entry.items())
    assert delta <= 1e-12
    return {"generated_counts": found.tolist(), "complete_alternative_set": True, "incomplete_pair_uncounted": True,
            "wrong_label_sentence_selection_retained": True, "authored_metric_parity": True,
            "matched_ranking": rank, "native_rows_loaded": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--publisher", type=Path, required=True)
    print(json.dumps(fixture(parser.parse_args().publisher), sort_keys=True))
