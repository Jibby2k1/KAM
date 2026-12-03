"""Exercise the frozen WikiSQL pre-option boundary on generated inputs."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys

from preoption_boundary import ALIGNED_VIEW, NATIVE_VIEW, verify_preoption_row


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wikisql_fallback"))
from qualify import TOKENIZER, encode_prompt, prompt, require_pin  # noqa: E402


ROLES = ("sham", "factual", "changed")
TABLE = ('Table columns: ["Station", "Colour"]\nRow 1: ["Alpha", "Red"]\n'
         'Row 2: ["Beta", "Blue"]\nRow 3: ["Gamma", "White"]')


def _generated(tokenizer, question, exact_mirrors=True):
    tables = {"factual": TABLE, "changed": TABLE.replace('"Red"', '"Tan"'),
              "sham": TABLE.replace('"Blue"', '"Gold"')}
    options = (("Red", "Tan"), ("Tan", "Red" if exact_mirrors else "Tan"))
    source = {role: [encode_prompt(tokenizer, prompt(tables[role], question, order)) for order in options]
              for role in ROLES}
    text = prompt(TABLE, question, options[0])
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    cut = next(i for i, (start, _) in enumerate(offsets, start=1) if start == text.index("Question: "))
    separator = tokenizer.encode("\n\n\n   \n", add_special_tokens=False).ids
    assert len(separator) > 1
    aligned = {role: [ids[:cut] + separator + ids[cut:] for ids in source[role]] for role in ROLES}

    def geometry(worlds, start, token_shift):
        reference = worlds["factual"][0]
        metrics = {"question_start": start, "width": len(reference), "inserted_tokens": token_shift}
        for role, field in (("changed", "gold_span"), ("sham", "sham_span")):
            assert len(reference) == len(worlds[role][0])
            edits = [i for i, (a, b) in enumerate(zip(reference, worlds[role][0])) if a != b]
            assert edits == list(range(edits[0], edits[-1] + 1))
            metrics[field] = [edits[0], edits[-1] + 1]
        return metrics

    wire = {"id": "generated-only", "views": {NATIVE_VIEW: [source[role] for role in ROLES],
                                              ALIGNED_VIEW: [aligned[role] for role in ROLES]}}
    key = {"id": wire["id"], "worlds": [{"role": role} for role in ROLES],
           "geometries": {NATIVE_VIEW: geometry(source, cut, 0),
                          ALIGNED_VIEW: geometry(aligned, cut + len(separator), len(separator))}}
    return wire, key, source["factual"][0], len(separator)


def _must_reject(tokenizer, wire, key, explanation):
    try:
        verify_preoption_row(wire, key, tokenizer)
    except ValueError as error:
        assert explanation in str(error), str(error)
    else:
        raise AssertionError("malformed generated geometry was accepted")


def check(tokenizer):
    wire, key, factual, shift = _generated(tokenizer, "Which station is queried?")
    row = verify_preoption_row(wire, key, tokenizer) - shift
    assert tokenizer.decode(factual[1:row + 1]).endswith("Which station is queried")
    assert tokenizer.decode(factual[1:row + 2]).endswith("Which station is queried?\n")

    wire, key, factual, shift = _generated(tokenizer, "Which station is 𐍈")
    row = verify_preoption_row(wire, key, tokenizer) - shift
    assert tokenizer.decode(factual[1:row + 1]).endswith("Which station is 𐍈")
    assert tokenizer.decode(factual[1:row]).endswith("\ufffd")
    assert tokenizer.decode(factual[1:row + 2]).endswith("Which station is 𐍈\n")

    drifted_wire = deepcopy(wire)
    changed = drifted_wire["views"][ALIGNED_VIEW][ROLES.index("changed")]
    for mirror in changed:
        mirror[1] = mirror[2]
    _must_reject(tokenizer, drifted_wire, key, "exact registered table edit")

    drifted_wire = deepcopy(wire)
    for world in drifted_wire["views"][ALIGNED_VIEW]:
        world[1][row + shift] = world[1][row + shift - 1]
    _must_reject(tokenizer, drifted_wire, key, "aligned question or choice tokens changed")

    drifted_key = deepcopy(key)
    drifted_key["geometries"][ALIGNED_VIEW]["inserted_tokens"] += 1
    _must_reject(tokenizer, wire, drifted_key, "registered insertions")

    drifted_wire, drifted_key, _, _ = _generated(tokenizer, "Which station is queried?", exact_mirrors=False)
    _must_reject(tokenizer, drifted_wire, drifted_key, "exact mirrored option order")

    print("Generated WikiSQL pre-option boundary fixture passed")


if __name__ == "__main__":
    from tokenizers import Tokenizer

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    require_pin(args.tokenizer, TOKENIZER)
    check(Tokenizer.from_file(str(args.tokenizer)))
