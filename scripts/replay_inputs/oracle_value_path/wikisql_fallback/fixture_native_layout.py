"""Exercise the 8K assembly on a generated table and its sealed single-cell edits."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sqlite3

from native_layout import BLOCK, GOLD_START, WIDTH, layout_case
from qualify import TOKENIZER, diff, qualification, require_pin, w


def check(tokenizer):
    names = "Alpha Bravo Charlie Delta Echo Foxtrot Golf Hotel India Juliett Kilo Lima".split()
    rows = tuple((f"Station {word}", str(300 + i), "Passenger count") for i, word in enumerate(names))
    table = w.Table("table_layout_fixture", "9002", "Generated station data", ("Station", "Riders", "Unit"),
                    ("text", "real", "text"), rows)
    roles_with_left_and_right_shams = set()
    for target in (0, len(rows) - 1):
        program = w.Program(1, ((0, 0, f"station {names[target].lower()}"),))
        question = f"How many riders used Station {names[target]}?"
        with sqlite3.connect(":memory:") as db:
            candidate = qualification(db, tokenizer, table, question, program, target, "layout fixture", Counter(), bytes(32))
        assert candidate is not None
        source_wire, source_key, _ = candidate
        wire, key, _ = layout_case(source_wire, source_key, tokenizer, (198, 271))
        assert key["query_rows"] == [WIDTH - 1]
        assert key["gold_span"][0] == GOLD_START and key["gold_blocks"] == [GOLD_START // BLOCK]
        assert key["sham_blocks"][0] != key["gold_blocks"][0]
        roles_with_left_and_right_shams.add(key["sham_span"][0] > key["gold_span"][0])
        labels = {world["role"]: i for i, world in enumerate(key["worlds"])}
        views = wire["views"]
        assert views["native_short"] == [world["presentations"] for world in source_wire["worlds"]]
        for view in ("native_8k", "gold_8k"):
            assert all(len(ids) == WIDTH for pair in views[view] for ids in pair)
            assert diff(views[view][labels["factual"]][0], views[view][labels["changed"]][0]) == tuple(key["gold_span"])
        assert diff(views["native_8k"][labels["factual"]][0],
                    views["native_8k"][labels["sham"]][0]) == tuple(key["sham_span"])
        assert views["gold_8k"][labels["factual"]] == views["gold_8k"][labels["sham"]]
        assert views["gold_short"][labels["factual"]] == views["gold_short"][labels["sham"]]
        assert all(block not in key["evidence_blocks"] for block in key["foil_blocks"])
    assert roles_with_left_and_right_shams == {False, True}
    print("Generated native layout fixture passed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    from tokenizers import Tokenizer

    require_pin(args.tokenizer, TOKENIZER)
    check(Tokenizer.from_file(str(args.tokenizer)))
