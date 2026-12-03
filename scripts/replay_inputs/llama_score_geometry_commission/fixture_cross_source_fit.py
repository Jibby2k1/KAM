"""Check source parsing, full evidence retention, and two-way leakage barriers."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json

from qualify_cross_source_fit import Exposure, checked, locked_rows, pin, receipt, whole_row


def generated():
    return {"id": "a" * 32, "type": "compositional", "question": "Which satellite and canyon?", "answer": "Rima",
            "context": [["Alpha", ["A bridge sentence.", "Extra full paragraph sentence."]],
                        ["Beta", ["The answer is Rima."]],
                        ["Gamma", ["Satellite surveys cover the canyon."]],
                        ["Delta", ["Herons fly high."]],
                        ["Epsilon", ["A trench runs north."]],
                        ["Zeta", ["Data are current."]]],
            "supporting_facts": [["Alpha", 0], ["Beta", 0]]}


def shifted(base):
    row = {**base, "question": "Which dinosaur and ferns?", "id": "b" * 32}
    row["paragraphs"] = [{**para, "title": "X" + para["title"], "paragraph_text": "X " + para["paragraph_text"]}
                         for para in base["paragraphs"]]
    return row


def test():
    source = generated()
    natural = whole_row(source, validate=True)
    assert sum(para["is_supporting"] for para in natural["paragraphs"]) == 2
    assert "Extra full paragraph sentence." in natural["paragraphs"][0]["paragraph_text"]
    assert len(natural["paragraphs"]) == len(source["context"])
    encoded = {**source, "context": json.dumps(source["context"]),
               "supporting_facts": json.dumps(source["supporting_facts"])}
    assert whole_row(encoded, validate=True) == natural
    missing = {**source, "supporting_facts": [["Alpha", 2], ["Beta", 0]]}
    assert whole_row(missing, validate=True) is None
    only_foils_changed = {**source, "question": "Where were orchids gathered?"}
    assert whole_row(only_foils_changed, validate=True) is None

    exposure = Exposure()
    exposure.register(natural)
    assert exposure.rejection(shifted(natural)) is None
    assert exposure.rejection({**natural, "id": "e" * 32}) == "reserved_question"
    candidate = shifted(natural)
    candidate["paragraphs"][0]["title"] = "  GAMMA  "
    assert exposure.rejection(candidate) == "reserved_support_document"
    candidate = shifted(natural)
    candidate["paragraphs"][3]["paragraph_text"] = natural["paragraphs"][1]["paragraph_text"].upper()
    assert exposure.rejection(candidate) == "contains_prior_role_support"
    candidate = shifted(natural)
    candidate["paragraphs"][3]["title"] = natural["paragraphs"][3]["title"]
    assert exposure.rejection(candidate) is None

    with TemporaryDirectory() as tmp:
        lock = Path(tmp) / "locked.json"
        lock.write_text(json.dumps({"rows": [natural]}))
        locked = Exposure()
        locked_rows(lock, pin(lock), 1, locked)
        assert locked.rejection(natural) == "reserved_id"
        try:
            checked(lock, "0" * 64)
        except ValueError:
            pass
        else:
            raise AssertionError("wrong source commitment was accepted")
        receipt(lock, locked)
        assert natural["id"] in locked.ids
    print("Cross-source fixture passed")


if __name__ == "__main__":
    test()
