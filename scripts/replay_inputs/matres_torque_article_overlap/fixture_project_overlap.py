"""Generated checks of selective JSON, Git framing, and document-identity bounds."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import project_overlap as p


def stops(function):
    try:
        function()
    except p.Stop:
        return
    raise AssertionError("Expected exact source admission to stop")


def check_selective_projection():
    raw = b'''{
      "opaque one": {"passage": "generated passage", "dummy": [{"events":{"passageID":"NO"}}],
                    "events": {"passageID": "news_AP_20130322_sentid_2", "answer": {"text":"A"}},
                    "question_answer_pairs": {"question": {"events": {"passageID":"NO"}}}},
      "opaque two": {"events":{"label":"before","passageID":"news_AP_20130322_sentid_03"}},
      "opaque three": {"events":{"passageID":"news_NYT_20130321_SARKOZY_sentid_5"}}
    }'''
    decoded = []
    loads = json.loads

    def checked(value):
        decoded.append(value)
        return loads(value)

    with patch.object(p.json, "loads", side_effect=checked):
        ids = p.passage_ids(raw)
    assert len(ids) == len(decoded) == 3 and all(b"sentid" in value for value in decoded)
    assert p.torque_articles(ids, 3, 2) == {"ap_20130322", "nyt_20130321_sarcozy"}
    stops(lambda: p.passage_ids(raw.replace(b"sentid_03", b"sentid_2")))
    stops(lambda: p.passage_ids(raw.replace(b'"label":"before"', b'"passageID":"duplicate"')))
    stops(lambda: p.passage_ids(raw.replace(b'"opaque two"', b'"opaque one"')))
    stops(lambda: p.passage_ids(raw[:-1]))
    stops(lambda: p.passage_ids(raw.replace(b"\"events\":{\"passageID\":\"news_NYT", b"\"other\":{\"passageID\":\"news_NYT")))
    stops(lambda: p.torque_articles({"first_CNN_a_sentid_1", "second_cnn_A_sentid_1"}, 2, 2))
    stops(lambda: p.torque_articles({"first_nyt_20130321_sarkozy_sentid_1", "second_nyt_20130321_sarcozy_sentid_1"}, 2, 2))
    stops(lambda: p.torque_articles({"first_A_B_unregistered_1"}, 1, 1))
    stops(lambda: p.torque_articles({"first_A/x_sentid_1"}, 1, 1))


def check_metadata_and_bound():
    blob = p.git_sha(b"blob", b"X")
    tree = p.git_sha(b"tree", b"100644 q.tml\0" + bytes.fromhex(blob))
    root_bytes = b"100644 a.txt\0" + bytes.fromhex(blob) + b"40000 a\0" + bytes.fromhex(tree)
    root = p.git_sha(b"tree", root_bytes)
    metadata = {"sha": root, "truncated": False, "tree": [
        {"path": "a", "mode": "040000", "type": "tree", "sha": tree},
        {"path": "a/q.tml", "mode": "100644", "type": "blob", "sha": blob},
        {"path": "a.txt", "mode": "100644", "type": "blob", "sha": blob},
    ]}
    parsed = p.verify_tree(json.dumps(metadata).encode(), root)
    assert p.direct_stems(parsed, "a", ".tml") == {"q"}
    metadata["sha"] = "c" * 40
    stops(lambda: p.verify_tree(json.dumps(metadata).encode(), root))
    assert p.verify_tree(json.dumps(metadata).encode(), root, reported_sha="c" * 40) == parsed
    metadata["tree"][1]["mode"] = "100755"
    stops(lambda: p.verify_tree(json.dumps(metadata).encode(), root, reported_sha="c" * 40))
    platinum = set(range(20))
    assert p.assessment(set(range(12)), platinum)["upper_bound_platinum_articles_after_identity_reservation"] == 8
    assert p.assessment(set(range(12)), platinum)["source_decision"] == "requires_separate_case_and_text_qualification"
    assert p.assessment(set(range(13)), platinum)["source_decision"] == "close_below_eight_clean_articles"
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "fixture"
        file.write_bytes(b"payload")
        assert p.pinned(file, sha256(b"payload").hexdigest(), 7) == b"payload"
        stops(lambda: p.pinned(file, "0" * 64, 7))
        stops(lambda: p.pinned(file, sha256(b"payload").hexdigest(), 8))


if __name__ == "__main__":
    check_selective_projection()
    check_metadata_and_bound()
    print("Generated selective parsing, normalization, Git SHA, and clean-article boundary checks passed.")
