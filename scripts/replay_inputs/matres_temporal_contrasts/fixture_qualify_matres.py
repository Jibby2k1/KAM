"""Generated author-frame, event-orientation, source-history and trio checks."""

import csv
from io import StringIO
from unittest.mock import patch

import qualify_matres as q


def html(value):
    return "<p><span style='color:red;'>" + value + "</span></p>"


def record(doc, label, reason, first, second):
    return (f'<SENTENCE UNITID="1" DOCID="{doc}" SOURCE="E1" TARGET="E2" SOURCESENTID="0" TARGETSENTID="0" '
            f'LABEL="{label}" SENTDIFF="0" PERTURB="{reason}">{first}///verb///VB///E1 '
            f'well///well///RB///M {second}///verb///VB///E2 </SENTENCE>')


def encoded(*rows):
    return ("<DATA>\n" + "\n".join(rows) + "\n</DATA>\n").encode()


def fixture():
    base = html("Alice <strong>started</strong> after Bob <strong>finished</strong>.")
    order = html("After Bob <strong>finished</strong>, Alice <strong>started</strong>.")
    reversal = html("Alice <strong>started</strong> before Bob <strong>finished</strong>.")
    originals = q.decode_tape(encoded(record("testdoc", "AFTER", "", "started", "finished")), 1)
    literal = encoded(record("testdoc", "AFTER", "", "started", "finished")).replace(b"well///", b">///", 1)
    assert q.decode_tape(literal, 1) == originals
    try:
        q.decode_tape(literal.replace(b">///", b"<nested>///", 1), 1)
    except q.Stop:
        pass
    else:
        raise AssertionError("Unexpected nested markup accepted as a word")
    edits = q.decode_tape(encoded(record("testdoc", "BEFORE", "appearance order", "finished", "started"),
                                  record("testdoc", "BEFORE", "indicator", "started", "finished")), 2)
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["", "_unit_id", "bodygraph", "docid", "decision", "modified bodygraph", "new decision", "reason"])
    writer.writerow([0, 1, base, "testdoc", "after", order, "before", "appearance order"])
    writer.writerow([1, 1, base, "testdoc", "after", reversal, "before", "indicator"])
    groups = q.aligned_source(stream.getvalue().encode(), originals, edits)
    report = q.audit(groups, originals, set(), [])
    assert report["eligible_groups"] == report["eligible_articles"] == 1
    assert report["source_decision"] == "close_below_exploratory_capacity_floor"
    assert report["aligned_and_eligible_edit_counts"] == {
        "cue_reversal": 1, "only_cue_aligned": 1, "only_order_aligned": 1, "preserving_reorder": 1,
    }
    excluded = q.audit(groups, originals, {"testdoc"}, [])
    assert excluded["eligible_articles"] == 0 and excluded["article_reservation_counts_nonexclusive"] == {"torque_article_id": 1}
    assert q.mirror("BEFORE") == ("A", "B") and q.mirror("AFTER") == ("B", "A")
    assert q.blocks_swap(q.words("Alice started after Bob finished."), q.words("After Bob finished, Alice started."))
    assert not q.blocks_swap(q.words("Alice started after Bob finished."), q.words("After Bob arrived, Alice started."))
    assert q.tags("appearance order, tense, indicator") == ("order", "cue", "tense")
    missing = q.decode_tape(encoded(record("testdoc", "BEFORE", "appearance order", "finished", "started"),
                                    record("testdoc", "BEFORE", "nan", "started", "finished")), 2)
    untagged_csv = stream.getvalue().replace(",indicator\r\n", ",\r\n").encode()
    untagged = q.aligned_source(untagged_csv, originals, missing)
    assert q.audit(untagged, originals, set(), [])["eligible_groups"] == 0
    return originals, groups


def fixture_history():
    raw = b'{"p":{"passage":"A fact.","events":{"answer":"HIDE","passageID":"d_AP_1_sentid_1"},"question_answer_pairs":{"HIDE":"HIDE"}}}'
    prior_reader = q.prior.read_id
    prior_articles = q.prior.torque_articles
    with patch.object(q.prior, "torque_articles", side_effect=lambda iterable: prior_articles(iterable, 1, 1)):
        # Audit that the selected historical paths are the only projection channels.
        with patch.object(q.prior, "read_id", wraps=prior_reader) as ids:
            documents, passages = q.torque_history(raw)
    assert documents == {"ap_1"} and passages == ["A fact."] and ids.call_count == 1
    paragraph = "One two three four five six seven eight nine."
    a = q.Visible((paragraph, "Thoughtful reader."), ())
    b = q.Visible(("Unrelated sentence.", paragraph), ())
    excluded = q.historical_quarantine({"doc1": [a], "doc2": [b]}, set(), [paragraph])
    assert all({"platinum_cross_article_duplicate", "torque_exact_segment", "torque_full_passage_text"} == flags
               for flags in excluded.values())


if __name__ == "__main__":
    fixture()
    fixture_history()
    print("Generated author frame, anchor orientation, cue, history, and mirrored-choice checks passed.")
