"""Build the sealed WikiSQL Flash competence and native 8K intervention layouts."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path

from qualify import STUDY as QUALIFICATION_STUDY, TOKENIZER, diff, file_sha, require_pin, write
from verify import verify

STUDY = "kam-wikisql-native-value-path-8k-v1"
SOURCE_RECEIPT = "e255ca50814db61da33f654bdbd0872dd9acfdbf7455f7e1efefa0991933492b"
WIDTH = 8192
BLOCK = 64
GOLD_START = 4096
QUESTION = "\nQuestion: "
HEADER = "Table columns: "
INSTRUCTION = "Use the table to answer the question. Choose A or B."
ROLES = ("factual", "changed", "sham")
VIEW_NAMES = ("gold_short", "gold_8k", "native_8k", "native_short")


@dataclass(frozen=True)
class Surface:
    text: str
    header: tuple
    rows: tuple
    table_start: int
    first_row: int
    question: int
    gold_row: tuple
    sham_row: tuple


def require(condition, description):
    if not condition:
        raise ValueError(description)


def owner_mode(path, mode):
    require(not path.is_symlink() and path.stat().st_mode & 0o777 == mode,
            "Unexpected owner path mode")


def extract(ids, key, order, tokenizer):
    require(ids and ids[0] == tokenizer.token_to_id("<|begin_of_text|>"), "Unexpected source BOS")
    text = tokenizer.decode(ids[1:], skip_special_tokens=False)
    rebuilt = tokenizer.encode(text, add_special_tokens=False)
    require(rebuilt.ids == ids[1:], "Pinned input tokens do not round-trip")
    offsets = {start: i + 1 for i, (start, stop) in enumerate(rebuilt.offsets) if stop > start}
    require(text.count(QUESTION) == 1, "Expected one frozen question boundary")
    question_char = text.index(QUESTION) + 1
    options = key["answer_options"] if order == 0 else key["answer_options"][::-1]
    wanted = f"Question: {key['question']}\nA. {options[0]}\nB. {options[1]}\nAnswer:"
    require(text[question_char:] == wanted, "Frozen question or mirrored option bytes changed")
    table_lines = text[:question_char].splitlines(keepends=True)
    require(len(table_lines) >= 5 and table_lines[0] == INSTRUCTION + "\n"
            and table_lines[1].startswith(HEADER), "Unexpected full-table serialization")
    header = tuple(json.loads(table_lines[1].removeprefix(HEADER)))
    rows, positions = [], []
    cursor = sum(map(len, table_lines[:2]))
    for index, line in enumerate(table_lines[2:], 1):
        name = f"Row {index}: "
        require(line.startswith(name), "Preserved row ordinals did not replay")
        row = tuple(json.loads(line.removeprefix(name)))
        require(len(row) == len(header), "Native table is not rectangular")
        positions.append((offsets[cursor], offsets[cursor + len(line)]))
        cursor += len(line)
        rows.append(row)
    require(cursor == question_char, "Table must end at the frozen question boundary")
    return Surface(text, header, tuple(rows), offsets[len(table_lines[0])], positions[0][0],
                   offsets[question_char], positions[key["target"][0]], positions[key["sham"][0]])


def only_cell(before, after, target):
    if len(before) != len(after):
        return False
    edited = [(i, j) for i, (a, b) in enumerate(zip(before, after, strict=True))
              for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    return edited == [tuple(target)]


def contains_edit(span, edit):
    return span[0] <= edit[0] < edit[1] <= span[1]


def fill(start, stop, filler):
    require(0 <= start <= stop, "The registered 8K layout cannot hold all source tokens at their locked positions")
    return [filler[index % len(filler)] for index in range(start, stop)]


def pad(ids, surface, prefix, between, gap, filler):
    require(0 < between <= surface.question and prefix >= 0 and gap >= 0, "Invalid whitespace insertion span")
    before_gap = [ids[0], *fill(1, 1 + prefix, filler), *ids[1:between]]
    body = before_gap + fill(len(before_gap), len(before_gap) + gap, filler) + ids[between:surface.question]
    suffix = ids[surface.question:]
    assert body[0] == ids[0]
    return body + fill(len(body), WIDTH - len(suffix), filler) + suffix


def compact(ids, surface, tokenizer):
    parts = (ids[:surface.first_row], ids[surface.gold_row[0]:surface.gold_row[1]], ids[surface.question:])
    result = [piece for part in parts for piece in part]
    question = len(parts[0]) + len(parts[1])
    expected = "".join(tokenizer.decode(part[1:] if i == 0 else part, skip_special_tokens=False)
                       for i, part in enumerate(parts))
    require(tokenizer.decode(result[1:], skip_special_tokens=False) == expected,
            "Compact source chunks changed under token reconstruction")
    require(tokenizer.encode(expected, add_special_tokens=False).ids == result[1:],
            "Compact source chunks are not a canonical standalone tokenizer rendering")
    return result, question


def span_blocks(span):
    return set(range(span[0] // BLOCK, (span[1] - 1) // BLOCK + 1))


def layout_case(wire, key, tokenizer, filler):
    require(wire.keys() == {"id", "worlds"} and wire["id"] == key["id"] and len(wire["worlds"]) == 3
            and len(key["worlds"]) == 3, "Unexpected frozen case mapping")
    labels = {world["role"]: world["expected"] for world in key["worlds"]}
    require(set(labels) == set(ROLES) and labels["factual"] == labels["sham"] == labels["changed"][::-1]
            and sorted(labels["factual"]) == [0, 1], "Unexpected frozen labels")
    raw = {label["role"]: sample["presentations"]
           for sample, label in zip(wire["worlds"], key["worlds"], strict=True)}
    require(all(len(pair) == 2 for pair in raw.values()), "Unexpected mirror cardinality")
    surfaces = {role: [extract(ids, key, mirror, tokenizer) for mirror, ids in enumerate(raw[role])]
                for role in ROLES}
    factual = surfaces["factual"][0]
    gold = tuple(key["factual_changed_token_span"])
    sham = tuple(key["factual_sham_token_span"])
    require(contains_edit(factual.gold_row, gold) and contains_edit(factual.sham_row, sham)
            and gold[1] - gold[0] == sham[1] - sham[0] and gold[0] != sham[0], "Frozen edit spans leave their named rows")
    for role in ROLES:
        for mirror, surface in enumerate(surfaces[role]):
            require(surface.header == factual.header and surface.gold_row == factual.gold_row
                    and surface.sham_row == factual.sham_row and surface.question == factual.question
                    and surface.first_row == factual.first_row and surface.table_start == factual.table_start
                    and len(raw[role][mirror]) == len(raw["factual"][0]), "Frozen raw table geometry changed")
            require(raw[role][mirror][surface.question:] == raw["factual"][mirror][factual.question:],
                    "Question and options tokens must stay unchanged across worlds")
            require(diff(raw["factual"][mirror], raw[role][mirror]) == {"factual": None, "changed": gold, "sham": sham}[role],
                    "Unexpected changed tokens in the source")
        require(surfaces[role][0].rows == surfaces[role][1].rows, "Mirroring changed the native table")
    require(only_cell(factual.rows, surfaces["changed"][0].rows, key["target"])
            and only_cell(factual.rows, surfaces["sham"][0].rows, key["sham"]), "More than one frozen cell changed")
    target_row, target_column = key["target"]
    for role in ROLES:
        require(surfaces[role][0].rows[target_row][target_column] == key["answer_options"][labels[role][0]],
                "Compact selected cell and sealed answer label disagree")

    # Insert the smallest inter-row whitespace gap making the two edit starts a whole number of blocks apart.
    gap = (-abs(gold[0] - sham[0])) % BLOCK
    between = max(factual.gold_row[0], factual.sham_row[0])
    require(min(gold[1], sham[1]) <= between <= max(gold[0], sham[0]), "The alignment gap would split a source row")
    prefix = GOLD_START - gold[0] - (gap if gold[0] >= between else 0)

    def shifted(raw_span):
        start, stop = raw_span
        return (start + prefix + (gap if start >= between else 0),
                stop + prefix + (gap if stop - 1 >= between else 0))

    gold_span, sham_span = shifted(gold), shifted(sham)
    gold_blocks, sham_blocks = span_blocks(gold_span), span_blocks(sham_span)
    optional = set(range(1, WIDTH // BLOCK - 2))
    require(gold_span[0] == GOLD_START and len(gold_blocks) == len(sham_blocks) == 1
            and gold_blocks.isdisjoint(sham_blocks) and (gold_blocks | sham_blocks) <= optional,
            "Edits must lie in distinct optional single blocks")

    layouts = {view: {} for view in VIEW_NAMES}
    for role in ROLES:
        for view in VIEW_NAMES:
            layouts[view][role] = []
        for mirror, ids in enumerate(raw[role]):
            surface = surfaces[role][mirror]
            native = pad(ids, surface, prefix, between, gap, filler)
            short_gold, short_question = compact(ids, surface, tokenizer)
            short_target_start = surface.first_row + gold[0] - surface.gold_row[0]
            compact_surface = Surface("", (), (), 0, 0, short_question, (), ())
            padded_gold = pad(short_gold, compact_surface, GOLD_START - short_target_start, short_question, 0, filler)
            for view, tokens in zip(VIEW_NAMES, (short_gold, padded_gold, native, ids), strict=True):
                layouts[view][role].append(tokens)
            suffix = ids[surface.question:]
            require(all(tokens[-len(suffix):] == suffix for tokens in (short_gold, padded_gold, native)),
                    "A context layout changed the original question or choice tokens")
            require(len(native) == len(padded_gold) == WIDTH, "The 8K wire must have an exact physical width")
            # Remove only the three inserted whitespace spans and reconstruct the entire original input.
            raw_split = between + prefix
            raw_end = surface.question + prefix + gap
            restored = [native[0], *native[1 + prefix:raw_split], *native[raw_split + gap:raw_end], *native[-len(suffix):]]
            require(restored == ids, "The original complete-table wire is not an exact subsequence")
    for mirror in range(2):
        for role, expected in (("changed", gold_span), ("sham", sham_span)):
            require(diff(layouts["native_8k"]["factual"][mirror], layouts["native_8k"][role][mirror]) == expected,
                    "8K native input has unexpected changed tokens")
        for view in ("gold_8k", "gold_short"):
            require(layouts[view]["factual"][mirror] == layouts[view]["sham"][mirror],
                    "Removing the nonselected sham row must leave the compact gold input bitwise unchanged")
        require(diff(layouts["gold_8k"]["factual"][mirror], layouts["gold_8k"]["changed"][mirror]) == gold_span,
                "The compact and native 8K gold edits are not co-located")
        for role in ROLES:
            require(layouts["gold_8k"][role][mirror][gold_span[0]:gold_span[1]]
                    == layouts["native_8k"][role][mirror][gold_span[0]:gold_span[1]],
                    "Compact and native gold edit token identities differ")

    table_span = shifted((factual.table_start, factual.question))
    evidence_blocks = span_blocks(shifted((factual.table_start, factual.first_row))) | span_blocks(shifted(factual.gold_row))
    question_start = WIDTH - len(raw["factual"][0][factual.question:])
    quiz = span_blocks((question_start, WIDTH))
    available = optional - evidence_blocks - quiz
    sham_preferred = (sham_blocks & available)
    full_table = span_blocks(table_span)
    table_foils = (available & full_table) - sham_preferred
    filler_foils = available - full_table - sham_preferred

    def by_distance(block):
        return (abs(block - GOLD_START // BLOCK), block)

    foils = sorted(sham_preferred) + sorted(table_foils, key=by_distance) + sorted(filler_foils, key=by_distance)
    require(len(set(foils)) == len(foils) >= 8 and gold_blocks.isdisjoint(foils), "A controlled causal foil pool is unavailable")
    output = {"id": wire["id"], "views": {view: [layouts[view][world["role"]] for world in key["worlds"]]
                                          for view in VIEW_NAMES}}
    layout_key = {"id": key["id"], "family": key["family"], "worlds": key["worlds"],
                  "gold_span": list(gold_span), "sham_span": list(sham_span), "gold_blocks": sorted(gold_blocks),
                  "sham_blocks": sorted(sham_blocks), "foil_blocks": foils, "evidence_blocks": sorted(evidence_blocks),
                  "query_rows": [WIDTH - 1], "question_start": question_start, "native_eligible": True}
    diagnostics = {"gold_short_tokens": len(layouts["gold_short"]["factual"][0]),
                   "native_short_tokens": len(raw["factual"][0]), "evidence_blocks": len(evidence_blocks),
                   "sham_is_candidate_foil": bool(sham_preferred), "table_foil_count": len(table_foils),
                   "foil_count": len(foils), "sham_block": next(iter(sham_blocks)), "prefix_filler": prefix,
                   "inter_row_filler": gap, "native_question_start": question_start}
    return output, layout_key, diagnostics


def load_input(root):
    owner_mode(root, 0o700)
    receipt = root / "qualification.safe.json"
    owner_mode(receipt, 0o600)
    require_pin(receipt, SOURCE_RECEIPT)
    verify(receipt)
    safe = json.loads(receipt.read_bytes())
    results = []
    for lane in ("wire", "key"):
        path = root / f"held.{lane}.private.json"
        owner_mode(path, 0o600)
        require_pin(path, safe["private_commitments"]["held"][lane + "_sha256"])
        item = json.loads(path.read_bytes())
        require(item["study"] == QUALIFICATION_STUDY and len(item["rows"]) == 48, "Wrong held source coverage")
        results.append(item["rows"])
    require(len({row["id"] for row in results[0]}) == len({row["family"] for row in results[1]}) == 48,
            "Held cases or families repeat")
    return safe, *results


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "out", "tokenizer"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    owner_mode(args.out, 0o700)
    require(not any(args.out.iterdir()), "The production layout directory must begin empty")
    from tokenizers import Tokenizer

    require_pin(args.tokenizer, TOKENIZER)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    require(tokenizer.encode("\n", add_special_tokens=False).ids == [198]
            and tokenizer.encode("\n\n", add_special_tokens=False).ids == [271], "Expected pinned ordinary formatting tokens")
    # Deterministic visible whitespace at absolute positions. It adds no content or answer labels.
    filler = (198, 271, 271, 198, 271)
    source, wire, keys = load_input(args.source)
    output, layout_keys, diagnostics = zip(*(layout_case(case, key, tokenizer, filler)
                                               for case, key in zip(wire, keys, strict=True)), strict=True)
    current = source["private_commitments"]["held"]
    wire_hash = write(args.out / "layout.wire.private.json", {"study": STUDY, "width": WIDTH, "rows": output})
    key_hash = write(args.out / "layout.key.private.json", {"study": STUDY, "width": WIDTH, "rows": layout_keys})
    manifest = {"study": STUDY, "source_only": True, "model_evaluated": False, "width": WIDTH, "block_size": BLOCK,
                "held_groups": len(output), "native_eligible_groups": sum(row["native_eligible"] for row in layout_keys),
                "worlds": 3, "mirrors": 2, "views": list(VIEW_NAMES), "gold_cell_first_token": GOLD_START,
                "source_receipt_sha256": SOURCE_RECEIPT, "source_wire_sha256": current["wire_sha256"],
                "source_key_sha256": current["key_sha256"], "input_held_wire_sha256": current["wire_sha256"],
                "input_held_key_sha256": current["key_sha256"], "tokenizer_sha256": TOKENIZER,
                "layout_source_sha256": file_sha(Path(__file__)), "wire_sha256": wire_hash, "key_sha256": key_hash,
                "gold_sham_factual_bitwise_identical": True, "native_short_exact_frozen_tokens": True,
                "filler": {"policy": "ordinary whitespace tokens at fixed absolute positions, with no extra prose",
                           "cycle": list(filler)},
                "native_evidence_block_count_histogram": dict(Counter(row["evidence_blocks"] for row in diagnostics)),
                "native_sham_block_is_eligible_foil": sum(row["sham_is_candidate_foil"] for row in diagnostics),
                "summary_ranges": {field: [min(row[field] for row in diagnostics), max(row[field] for row in diagnostics)]
                                   for field in ("gold_short_tokens", "native_short_tokens", "prefix_filler", "inter_row_filler",
                                                 "native_question_start", "sham_block", "foil_count", "table_foil_count")}}
    safe_hash = write(args.out / "layout.safe.json", manifest)
    print(json.dumps({"study": STUDY, "held_groups": len(output), "native_eligible_groups": manifest["native_eligible_groups"],
                      "safe_sha256": safe_hash}, sort_keys=True))


if __name__ == "__main__":
    main()
