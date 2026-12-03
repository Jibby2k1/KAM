"""Generated semantic, custody, and native tokenizer checks for the source qualifier."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sqlite3

from qualify import TOKENIZER, diff, qualification, require_pin, verify_world, w
from reservations import Inventory


def check(tokenizer):
    rows = tuple((f"Station {word}", str(300 + i), "Passenger count")
                 for i, word in enumerate("Alpha Bravo Charlie Delta Echo Foxtrot Golf Hotel India Juliett Kilo Lima".split()))
    table = w.Table("table_fixture", "9001", "Synthetic source page", ("Station", "Riders", "Unit"),
                    ("text", "real", "text"), rows)
    program = w.Program(1, ((0, 0, "station alpha"),))
    untouched_sentence = "How many riders used Station Alpha?"
    with sqlite3.connect(":memory:") as db:
        assert verify_world(db, table, program, 0, "300")
        assert not verify_world(db, table, program, 0, "305")
        candidate = qualification(db, tokenizer, table, untouched_sentence, program, 0, "fixture", Counter(), bytes(32))
    assert candidate is not None
    wire, key, diagnostics = candidate
    assert set(wire) == {"id", "worlds"} and wire["id"] == key["id"]
    option_labels = {entry["role"]: entry["expected"] for entry in key["worlds"]}
    assert option_labels["factual"] == option_labels["sham"] == option_labels["changed"][::-1]
    world = {decoded["role"]: payload["presentations"] for decoded, payload in zip(key["worlds"], wire["worlds"], strict=True)}
    spans = [diff(world["factual"][0], world[name][0]) for name in ("changed", "sham")]
    assert len({len(ids) for prompts in world.values() for ids in prompts}) == 1
    assert spans == [tuple(key["factual_changed_token_span"]), tuple(key["factual_sham_token_span"])]
    assert spans[0][1] - spans[0][0] == spans[1][1] - spans[1][0] == diagnostics["edit_token_count"]

    raw_grid = [list(table.header), *map(list, rows)]
    archive = Inventory()
    archive.inspect({"table_id": "table_fixture", "article_title": "Synthetic_source page"})
    archive.bank(raw_grid)
    aliases = table.aliases() + [("id", table.table_id)]
    assert archive.overlap(aliases) == {"id", "page-title", "ordered-bank", "row-permuted-bank"}
    archive = Inventory()
    archive.bank(raw_grid[:1] + raw_grid[:0:-1])
    assert archive.overlap(aliases) == {"row-permuted-bank"}
    assert diff([1, 2, 3, 4], [1, 9, 3, 8]) is None
    assert diff([1, 2], [1, 5, 2]) is None
    print("Generated WikiSQL source fixture passed")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("tokenizer", type=Path)
    args = cli.parse_args()
    from tokenizers import Tokenizer

    require_pin(args.tokenizer, TOKENIZER)
    check(Tokenizer.from_file(str(args.tokenizer)))
