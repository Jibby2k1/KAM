"""Generated pairing, transitive reservations, and whole-word echo checks."""

from source_census import (
    Row, SourceError, analyze, correspondence, echo_check, edit_pattern, owner_labels,
    projected_rows, sole_label, wire,
)


def raises_source_error(function):
    try:
        function()
    except SourceError:
        return
    raise AssertionError("Expected source admission failure")


def fixture_blob(id_and_labels):
    return wire({"version": "unit test", "data": [{"title": "generated", "paragraphs": [
        {"background": "A valid context.", "situation": "Two options are visible.", "qas": [
            {"question": "Which aligns?", "id": idx, "answers": [{"text": a} for a in labels]}
        ]} for idx, labels in id_and_labels
    ]}]})


def check_payload():
    raw = fixture_blob([("A", ["first", "FIRST"]), ("B", ["second"])])
    shape, rows = projected_rows(raw, "original")
    assert shape == ((1, 1),) and all(not hasattr(row, "answers") for row in rows)
    labels = owner_labels(raw, rows)
    assert sole_label(labels["A"]) == "first"
    assert sole_label(["first", "first!"]) is None
    raises_source_error(lambda: projected_rows(fixture_blob([("A", ["x"]), ("A", ["y"])]), "edit"))
    raises_source_error(lambda: owner_labels(raw, list(reversed(rows))))


def check_lane_and_reuse():
    long = "All seven diligent house mice completed their visit before Thursday."
    pairs = [
        (Row("original", "1", "Where should we start?", "Different background.", "Cat leads Dog."),
         Row("edit", "1", "Where should we start?", "Different background.", "Cat follows Dog.")),
        (Row("original", "2", "Which pet runs first?", "Evidence reads differently!", long + " Cat trails Dog."),
         Row("edit", "2", "Which pet runs first?", "Evidence reads differently!", long + " Cat leads Dog.")),
        (Row("original", "3", "Which one faces north?", "Source three.", "Cat faces Dog."),
         Row("edit", "changed-3", "Which one faces north?", "Source three.", "Dog faces Cat.")),
        (Row("original", "4", "Which one faces north?", "Source three.", "Cat faces down and Dog faces left."),
         Row("edit", "changed-4", "Which one faces north?", "Source three.", "Cat faces up and Dog faces right.")),
        (Row("original", "5", "Which enters last?", "Rule version one.", "Cat follows Dog through the side door."),
         Row("edit", "5", "Which enters last?", "Rule version two.", "Cat follows Dog through the side door.")),
        (Row("original", "6", "Question six!", "BACKGROUND\tSIX.!", "One place."),
         Row("edit", "6", "Question six?", "  background six.! ", "One place.")),
    ]
    original, edit = map(list, zip(*pairs))
    # First pair links to reservation through the edited world and pair 2 through a long shared sentence.
    reserve = [Row("train", "1", "Old train item?", "Stock archive only.", "Cat follows Dog."),
               Row("dev", "test", "Old dev item?", "New preface." + " " + long, "Only prior evidence.")]
    labels = ({row.id: ("Cat",) for row in original}, {row.id: ("Dog",) for row in edit})
    result = analyze(reserve, original, edit, lambda: labels, {})
    assert result["source_only_decision"] == "close_primary_below_component_floor"
    assert result["changed_field_patterns"]["question"] == 1
    assert len(result["changed_field_patterns"]) == 8
    situation = result["lanes"]["situation"]
    assert situation["ambiguous_pair_identity"] == 2 and situation["after_reservations"] == 0
    assert situation["reserved_pair_train"] == 1 and situation["reserved_pair_dev"] == 1
    assert result["lanes"]["background"]["eligible"] == 1
    assert sum(result["lanes"]["background"]["eligible_components_by_role"].values()) == 1
    assert correspondence([pairs[2][0]], [pairs[2]], "situation") == {0: "unique_fixed_fields"}
    assert edit_pattern(*pairs[-1]) == "question"
    assert echo_check(*pairs[2], "cat", "dog") == "order_changes_across_worlds"
    assert echo_check(*pairs[0], "cat", "dog") == "eligible"
    assert echo_check(*pairs[0], "ca", "dog") == "not_unique_whole_word_echoes_in_both_worlds"


if __name__ == "__main__":
    check_payload()
    check_lane_and_reuse()
    print("Generated hierarchy, source-component, identity, label, and echo fixtures passed.")
