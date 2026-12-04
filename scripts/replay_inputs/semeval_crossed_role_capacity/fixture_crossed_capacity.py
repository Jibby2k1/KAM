"""Generated census checks with no publisher archive reads."""

from crossed_capacity import (
    CensusError, independent_match_bound, independent_near, infer_branch, join_test,
    match_family, prior, project_row, summarize_rows,
)


def throws(function):
    try:
        function()
    except CensusError:
        return
    raise AssertionError("Expected source audit to stop")


def tagged(number, passage):
    return f'{number}\t"{passage}"\n'.encode()


def example(split, idx, name_left, gap, name_right, context, annotation):
    words = f"<e1>{name_left}</e1> {gap} <e2>{name_right}</e2> {context}."
    return project_row(split, idx, words, annotation)


def check_join():
    left = tagged(61, "<e1>smoke</e1> came from <e2>fire</e2>.")
    right = tagged(62, "A <e1>gear</e1> is in the <e2>box</e2>.")
    clean = left + right
    key = b"61\tCause-Effect\n62\tOther\n"
    typed = left + b"Cause-Effect(e2,e1)\nComment:\n\n" + right + b"Other\nComment: unit fixture\n\n"
    ids = range(61, 63)
    _, roles = join_test(clean, key, typed, ids)
    assert roles == {61: ("Cause-Effect", prior.B), 62: ("Other", "")}
    throws(lambda: join_test(clean.replace(b"smoke", b"mist"), key, typed, ids))
    throws(lambda: join_test(clean, key.replace(b"Cause-Effect", b"Component-Whole"), typed, ids))
    throws(lambda: join_test(clean, key, typed.replace(b"62\t", b"63\t"), ids))
    throws(lambda: join_test(clean, key, typed.replace(b"(e2,e1)", b"(e1,e1)"), ids))


def check_closure():
    a, b = prior.A, prior.B
    cause, part, other = "Cause-Effect", "Component-Whole", "Other"
    rows = [
        example("train", 5, "molerat", "encountered", "burrow", "outside in the reserve", (other, "")),
        # Test Other joins the two splits via a chain of shared marked nominals.
        example("test", 5, "burrow", "under", "leaf", "out of sight", (other, "")),
        example("test", 6, "leaf", "damaged", "roof", "on a windy afternoon", (cause, a)),
        # A non-target relation disqualifies this held-only component.
        example("test", 7, "gecko", "entered", "barn", "before evening", ("Entity-Destination", a)),
        example("test", 8, "barn", "caused", "noise", "nearing interruption", (cause, b)),
        # Even when the family is unchanged, opposite annotations exclude the component.
        example("test", 9, "switch", "triggered", "bell", "at noon", (cause, a)),
        example("test", 10, "voltage", "behind", "switch", "during demonstration", (cause, b)),
        example("test", 11, "wind", "scattered", "pollen", "through empty streets", (cause, a)),
        example("test", 12, "ripples", "followed", "oars", "across the lagoon tonight", (cause, b)),
        example("test", 13, "fork", "joins", "bicycle", "near steering", (part, a)),
        example("test", 14, "kettle", "has", "lid", "with curved ends", (part, b)),
    ]
    result = summarize_rows(rows, {5})
    assert result["train_test_connected_held_rows"] == 2
    assert result["families"][cause]["attrition"] == {
        "connected_to_train": {"rows_by_direction": {a: 1, b: 0}, "components": 1},
        "held_mixed_relation": {"rows_by_direction": {a: 0, b: 1}, "components": 1},
        "held_mixed_annotation_direction": {"rows_by_direction": {a: 1, b: 1}, "components": 1},
        "eligible": {"rows_by_direction": {a: 1, b: 1}, "components": 2},
    }
    assert all(value["exact_maximum_pairs"] == 1 for value in result["families"].values())
    assert result["branch"] == "close_source_below_12_per_type"
    assert result["witness_sha256"] == summarize_rows(rows, {5})["witness_sha256"]
    throws(lambda: summarize_rows(rows, {51}))


def check_independent_algorithms():
    masked = [tuple("a a b c c d e f f g h".split()), tuple("a a b c c d e f f g h i".split()), tuple("q r s t v".split())]
    assert independent_near(masked) == set(prior.similar_pairs(masked)) == {(0, 1)}
    candidate = [
        example("test", 16, "birch", "leads", "peel", "in sunlight", ("Cause-Effect", prior.A)),
        example("test", 17, "pale", "under", "dawn", "at twilight", ("Cause-Effect", prior.B)),
        example("test", 18, "robot", "clings", "cable", "during a rehearsal", ("Cause-Effect", prior.B)),
    ]
    groups = {row.id: [row] for row in candidate}
    pairs, choices, witness = match_family(groups)
    assert len(pairs) == 1 and independent_match_bound(groups, witness) == (1, choices) == (1, 2)
    throws(lambda: independent_match_bound(groups, set()))
    assert independent_match_bound({}, set()) == (0, 0)
    assert infer_branch({"A": 13, "B": 150}) == "source_annotation_feasibility_only"
    assert infer_branch({"A": 24, "B": 150}) == "exploratory_ceiling_pending_review"
    assert infer_branch({"A": 192, "B": 96}) == "confirmatory_size_possible_pending_semantic_review"


if __name__ == "__main__":
    check_join()
    check_closure()
    check_independent_algorithms()
    print("Generated path, bridge, direction, geometry and upper-bound fixtures passed.")
