"""Seal the same 48 WikiSQL cases at their shortest admissible native-route layout."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path

from native_layout import BLOCK, SOURCE_RECEIPT, extract, load_input, owner_mode, require, span_blocks
from qualify import TOKENIZER, diff, file_sha, require_pin, write

STUDY = "kam-wikisql-native-value-path-short-v1"
PARENT_LAYOUT = "330302bfe31b4440b899a164d93667ed5e874f9eadfde1ce8f83f8f360ff306a"
BUDGET = 8
MIN_FOILS = 5
ALIGNMENT_LIMIT = 2 * BLOCK
VIEWS = ("native_short", "aligned_short")
NEUTRAL_TEXT = (
    "Blank space separates sections.",
    "This paragraph is an editorial separator.",
    "Page margins belong to the presentation.",
    "Line breaks can clarify the visual layout.",
    "Spacing can help a reader scan written material.",
    "The width of a display affects how lines wrap.",
    "Editorial formatting can differ across versions of a page.",
    "A consistent visual layout can make long passages easier to read.",
    "A blank line does not alter the meaning of the surrounding text.",
)


@dataclass(frozen=True)
class Gaps:
    before_table: int
    between_rows: int
    before_question: int

    @property
    def added(self):
        return self.before_table + self.between_rows + self.before_question

    @property
    def priority(self):
        return self.added, self.before_table + self.between_rows, self.before_table


ZERO = Gaps(0, 0, 0)


def shifted(span, surface, middle, gaps):
    lo, hi = span
    require(surface.table_start <= lo < hi <= surface.question, "Non-table source span")
    return (lo + gaps.before_table + (gaps.between_rows if lo >= middle else 0),
            hi + gaps.before_table + (gaps.between_rows if hi - 1 >= middle else 0))


def case_geometry(raw_width, surface, gold, sham, middle, gaps):
    width = raw_width + gaps.added
    current = (width - 1) // BLOCK
    optional = set(range(1, current - 1))
    gold_span = shifted(gold, surface, middle, gaps)
    sham_span = shifted(sham, surface, middle, gaps)
    gold_blocks, sham_blocks = span_blocks(gold_span), span_blocks(sham_span)
    header = shifted((surface.table_start, surface.first_row), surface, middle, gaps)
    evidence = span_blocks(header) | span_blocks(shifted(surface.gold_row, surface, middle, gaps))
    question_start = surface.question + gaps.added
    question_blocks = span_blocks((question_start, width))
    foil = optional - evidence - question_blocks
    sham_first = foil & sham_blocks
    original_table = span_blocks(shifted((surface.table_start, middle), surface, middle, gaps)) | span_blocks(
        shifted((middle, surface.question), surface, middle, gaps))
    copied_table_foils = foil & original_table - sham_first
    other_foils = foil - original_table - sham_first
    g0 = gold_span[0] // BLOCK

    def near(block):
        return abs(block - g0), block

    ordered_foils = sorted(sham_first) + sorted(copied_table_foils, key=near) + sorted(other_foils, key=near)
    gold_optional = len(gold_blocks) == 1 and gold_blocks <= optional
    sham_optional = len(sham_blocks) == 1 and sham_blocks <= optional and gold_blocks.isdisjoint(sham_blocks)
    eligible = current + 1 > BUDGET and gold_optional and sham_optional and len(foil) >= MIN_FOILS
    return {"width": width, "causal_blocks": current + 1, "gold_span": list(gold_span), "sham_span": list(sham_span),
            "query_rows": [width - 1], "question_start": question_start, "gold_blocks": sorted(gold_blocks),
            "sham_blocks": sorted(sham_blocks), "evidence_blocks": sorted(evidence), "foil_blocks": ordered_foils,
            "gold_optional_single": gold_optional, "sham_optional_distinct_single": sham_optional,
            "source_sham_is_clean_foil": bool(sham_first) and sham_blocks <= foil, "native_eligible": eligible,
            "inserted_tokens": gaps.added, "insertion_lengths": [gaps.before_table, gaps.between_rows, gaps.before_question]}


def candidate_tail(raw_width, surface, gold, sham, middle, prefix, inter_row):
    """Find the earliest terminal-query block satisfying all source-only conditions."""
    start = Gaps(prefix, inter_row, 0)
    gold_blocks = span_blocks(shifted(gold, surface, middle, start))
    sham_blocks = span_blocks(shifted(sham, surface, middle, start))
    if len(gold_blocks) != 1 or len(sham_blocks) != 1 or 0 in gold_blocks | sham_blocks or gold_blocks == sham_blocks:
        return None
    width = raw_width + prefix + inter_row
    current = max(BUDGET, (width - 1) // BLOCK, max(gold_blocks | sham_blocks) + 2)
    evidence = span_blocks(shifted((surface.table_start, surface.first_row), surface, middle, start)) | span_blocks(
        shifted(surface.gold_row, surface, middle, start))
    # An at-most-one-block final suffix never intersects the optional older block pool.
    while len(set(range(1, current - 1)) - evidence) < MIN_FOILS:
        current += 1
    return Gaps(prefix, inter_row, max(0, current * BLOCK + 1 - width))


def aligned_gaps(raw_width, surface, gold, sham, middle):
    require(0 < raw_width - surface.question <= BLOCK, "Suffix exceeds declared one-block search geometry")
    if case_geometry(raw_width, surface, gold, sham, middle, ZERO)["native_eligible"]:
        return ZERO
    best = None
    for prefix in range(ALIGNMENT_LIMIT):
        if best is not None and prefix > best.added:
            break
        for between in range(ALIGNMENT_LIMIT):
            if best is not None and prefix + between > best.added:
                break
            proposed = candidate_tail(raw_width, surface, gold, sham, middle, prefix, between)
            if proposed is not None and (best is None or proposed.priority < best.priority):
                best = proposed
    require(best is not None, "Registered bounded alignment has no source solution")
    require(case_geometry(raw_width, surface, gold, sham, middle, best)["native_eligible"],
            "Candidate alignment is not eligible")
    return best


def filler_atoms(tokenizer):
    newline = tokenizer.encode("\n", add_special_tokens=False).ids
    require(newline == [198], "Expected same ordinary newline token as the parent layout")
    atoms = tuple(tuple(tokenizer.encode("\n\n" + text + "\n\n", add_special_tokens=False).ids)
                  for text in NEUTRAL_TEXT)
    require(all(atom and all(0 <= token < 128000 for token in atom) for atom in atoms), "Neutral separator contains a special token")
    return atoms


def filler(length, atoms):
    neutral = []
    for _ in range(length):
        remaining = length - len(neutral)
        options = [atom for atom in atoms if len(atom) <= remaining]
        if not options:
            return neutral + [198] * remaining
        wanted = options[len(neutral) % len(options)]
        neutral.extend(wanted)
    return neutral


def render(ids, cuts, insertions):
    pieces = []
    previous = 0
    for cut, separator in zip(cuts, insertions, strict=True):
        require(previous < cut < len(ids), "Invalid native insertion cut")
        pieces.extend((ids[previous:cut], separator))
        previous = cut
    pieces.append(ids[previous:])
    output = [token for piece in pieces for token in piece]
    recovered, cursor = [], 0
    for source_chunk, inserted_chunk in zip(pieces[::2], pieces[1::2]):
        recovered.extend(output[cursor:cursor + len(source_chunk)])
        cursor += len(source_chunk) + len(inserted_chunk)
    recovered.extend(output[cursor:])
    require(recovered == ids, "Removing the registered separators did not restore source tokens")
    return output


def case_layout(wire, key, parent, tokenizer, atoms):
    require(wire["id"] == key["id"] == parent["id"], "Registered case identities changed")
    raw = [world["presentations"] for world in wire["worlds"]]
    require(parent["views"]["native_short"] == raw and len(raw) == len(key["worlds"]) == 3,
            "Pristine inputs differ from the scored native-short layout")
    roles = {world["role"]: index for index, world in enumerate(key["worlds"])}
    require(set(roles) == {"factual", "changed", "sham"}, "Wrong frozen world set")
    factual = raw[roles["factual"]]
    surface = extract(factual[0], key, 0, tokenizer)
    gold, sham = tuple(key["factual_changed_token_span"]), tuple(key["factual_sham_token_span"])
    middle = max(surface.gold_row[0], surface.sham_row[0])
    require(surface.table_start < middle < surface.question and min(gold[1], sham[1]) <= middle <= max(gold[0], sham[0]),
            "Registered middle boundary crosses one of the source edits")
    pristine = case_geometry(len(factual[0]), surface, gold, sham, middle, ZERO)
    changes = aligned_gaps(len(factual[0]), surface, gold, sham, middle)
    geometry = case_geometry(len(factual[0]), surface, gold, sham, middle, changes)
    cuts = (surface.table_start, middle, surface.question)
    insertions = tuple(filler(n, atoms) for n in geometry["insertion_lengths"])
    require(tuple(map(len, insertions)) == tuple(geometry["insertion_lengths"]), "Short separator count drifted")
    aligned = [[render(ids, cuts, insertions) for ids in mirror_pair] for mirror_pair in raw]
    aligned_factual = aligned[roles["factual"]]
    for role, edit in (("changed", "gold_span"), ("sham", "sham_span")):
        require(all(diff(a, b) == tuple(geometry[edit]) for a, b in zip(aligned_factual, aligned[roles[role]], strict=True)),
                "Additional tokens changed between the counterfactual worlds")
    for pair, past in zip(aligned, raw, strict=True):
        for current, previous in zip(pair, past, strict=True):
            suffix = previous[surface.question:]
            require(len(current) == geometry["width"] and current[geometry["question_start"]:] == suffix,
                    "The frozen question or mirrored choices changed")
    view_wire = {"id": wire["id"], "views": {"native_short": raw, "aligned_short": aligned}}
    view_key = {"id": key["id"], "family": key["family"], "worlds": key["worlds"],
                "geometries": {"native_short": pristine, "aligned_short": geometry}}
    return view_wire, view_key


def summary(keys, view):
    rows = [row["geometries"][view] for row in keys]
    profile = {name: [min(row[name] for row in rows), max(row[name] for row in rows)]
               for name in ("width", "causal_blocks", "inserted_tokens")}
    profile["foil_count"] = [min(len(row["foil_blocks"]) for row in rows), max(len(row["foil_blocks"]) for row in rows)]
    profile["added_token_total"] = sum(row["inserted_tokens"] for row in rows)
    profile["cases_with_zero_added_tokens"] = sum(row["inserted_tokens"] == 0 for row in rows)
    profile["cases_with_at_least_minimum_foils"] = sum(len(row["foil_blocks"]) >= MIN_FOILS for row in rows)
    profile["max_gap_at_each_boundary"] = [max(row["insertion_lengths"][i] for row in rows) for i in range(3)]
    profile["gold_edit_in_optional_single_block"] = sum(row["gold_optional_single"] for row in rows)
    profile["source_sham_in_distinct_optional_single_block"] = sum(row["sham_optional_distinct_single"] for row in rows)
    profile["source_sham_is_clean_foil"] = sum(row["source_sham_is_clean_foil"] for row in rows)
    profile["eligible"] = sum(row["native_eligible"] for row in rows)
    profile["evidence_block_count_histogram"] = dict(Counter(len(row["evidence_blocks"]) for row in rows))
    return profile


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "parent-layout", "out", "tokenizer"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    owner_mode(args.out, 0o700)
    owner_mode(args.parent_layout, 0o700)
    require(not any(args.out.iterdir()), "The production layout directory must begin empty")
    from tokenizers import Tokenizer

    require_pin(args.tokenizer, TOKENIZER)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    atoms = filler_atoms(tokenizer)
    safe, source_rows, owner_keys = load_input(args.source)
    source_held = safe["private_commitments"]["held"]
    parent_receipt = args.parent_layout / "layout.safe.json"
    owner_mode(parent_receipt, 0o600)
    require_pin(parent_receipt, PARENT_LAYOUT)
    parent = json.loads(parent_receipt.read_bytes())
    require(parent["source_wire_sha256"] == source_held["wire_sha256"] and parent["source_key_sha256"] == source_held["key_sha256"],
            "The competence layout and source qualification are from different cohorts")
    parent_wire = args.parent_layout / "layout.wire.private.json"
    owner_mode(parent_wire, 0o600)
    require_pin(parent_wire, parent["wire_sha256"])
    pristine = json.loads(parent_wire.read_bytes())["rows"]
    layouts, keys = zip(*(case_layout(wire_row, owner_row, parent_row, tokenizer, atoms)
                         for wire_row, owner_row, parent_row in zip(source_rows, owner_keys, pristine, strict=True)), strict=True)
    profile = {view: summary(keys, view) for view in VIEWS}
    require(len(layouts) == profile["aligned_short"]["eligible"] == 48, "Not all original cases are eligible after alignment")
    wire_digest = write(args.out / "short.wire.private.json", {"study": STUDY, "rows": layouts})
    key_digest = write(args.out / "short.key.private.json", {"study": STUDY, "rows": keys})
    receipt = {"study": STUDY, "source_only": True, "model_evaluated": False, "views": list(VIEWS),
               "held_groups": len(layouts), "native_short_eligible_groups": profile["native_short"]["eligible"],
               "aligned_short_eligible_groups": profile["aligned_short"]["eligible"],
               "native_eligible_groups": profile["aligned_short"]["eligible"], "widths_by_case": True,
               "block_size": BLOCK, "native_block_budget": BUDGET, "minimum_clean_foil_blocks": MIN_FOILS,
               "source_receipt_sha256": SOURCE_RECEIPT, "source_wire_sha256": source_held["wire_sha256"],
               "source_key_sha256": source_held["key_sha256"], "parent_layout_sha256": PARENT_LAYOUT,
               "parent_wire_sha256": parent["wire_sha256"], "parent_key_sha256": parent["key_sha256"],
               "tokenizer_sha256": TOKENIZER, "layout_source_sha256": file_sha(Path(__file__)),
               "wire_sha256": wire_digest, "key_sha256": key_digest, "summary": profile,
               "pristine_tokens_exact_parent": True, "remove_only_separators_reconstructs_pristine": True,
               "filler_policy": "ordinary fixed editorial separators with at most one short residual newline run per cut",
               "alignment_policy": "minimum additions over 0–127 prefix/inter-row tokens and earliest feasible tail; ties move evidence as little as possible"}
    receipt_hash = write(args.out / "short.safe.json", receipt)
    print(json.dumps({"study": STUDY, "safe_sha256": receipt_hash, "summary": profile}, sort_keys=True))


if __name__ == "__main__":
    main()
