"""Seal a six-foil reserve on the already frozen compact WikiSQL layout."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

from native_layout import BLOCK, SOURCE_RECEIPT, extract, load_input, owner_mode, require
from qualify import TOKENIZER, diff, file_sha, require_pin, write
from short_layout import (
    BUDGET, PARENT_LAYOUT, STUDY, VIEWS, Gaps, case_geometry, filler, filler_atoms, summary,
)

COMPACT_PARENT = "f370e756bc389df60ae5d130dc6465a348362f00f56828d46c16f60fd8901c0c"
VARIANT = "strict-six-foil-reserve-v1"
MIN_CAUSAL_BLOCKS = 10
MIN_FOILS = 6


def read(path, expected):
    owner_mode(path, 0o600)
    require_pin(path, expected)
    return json.loads(path.read_bytes())


def strict(geometry):
    return (geometry["causal_blocks"] >= MIN_CAUSAL_BLOCKS and len(geometry["foil_blocks"]) >= MIN_FOILS
            and geometry["gold_optional_single"] and geometry["sham_optional_distinct_single"])


def mark(geometry):
    return geometry | {"native_eligible": strict(geometry)}


def extra_tail(width, geometry):
    """Minimum pre-question addition at fixed earlier token and block positions."""
    require(0 < width - geometry["question_start"] <= BLOCK,
            "Frozen question suffix can collide with the optional block pool")
    if strict(geometry):
        return 0
    require(geometry["native_eligible"], "The earlier compact layout lost its original eligibility")
    current = (width - 1) // BLOCK
    evidence = set(geometry["evidence_blocks"])
    require(set(range(1, current - 1)) - evidence == set(geometry["foil_blocks"]),
            "The frozen suffix or foil pool does not follow the short-layout geometry")
    current = max(current, MIN_CAUSAL_BLOCKS - 1)
    while len(set(range(1, current - 1)) - evidence) < MIN_FOILS:
        current += 1
    return current * BLOCK + 1 - width


def case_variant(raw_wire, raw_key, prior_wire, prior_key, tokenizer, atoms):
    require(raw_wire["id"] == raw_key["id"] == prior_wire["id"] == prior_key["id"]
            and raw_key["family"] == prior_key["family"] and raw_key["worlds"] == prior_key["worlds"],
            "Owner source IDs, families, or blind world order differ from the sealed compact parent")
    raw = [view["presentations"] for view in raw_wire["worlds"]]
    require(raw == prior_wire["views"]["native_short"], "The compact parent altered the pristine token wire")
    roles = {world["role"]: i for i, world in enumerate(raw_key["worlds"])}
    factual = raw[roles["factual"]][0]
    surface = extract(factual, raw_key, 0, tokenizer)
    gold = tuple(raw_key["factual_changed_token_span"])
    sham = tuple(raw_key["factual_sham_token_span"])
    middle = max(surface.gold_row[0], surface.sham_row[0])
    geometry = prior_key["geometries"]["aligned_short"]
    width = geometry["width"]
    prior_gaps = Gaps(*geometry["insertion_lengths"])
    rebuilt = case_geometry(len(factual), surface, gold, sham, middle, prior_gaps)
    require(rebuilt == geometry, "The original compact route geometry did not replay")
    old_short = prior_wire["views"]["aligned_short"]
    require(all(len(ids) == width for pair in old_short for ids in pair), "The original aligned prompt width changed")
    offset = geometry["question_start"]
    addition = extra_tail(width, geometry)
    require(addition >= 0, "Strict layout cannot remove a sealed source token")
    separated = filler(addition, atoms)
    require(len(separated) == addition, "The actual neutral separator has the wrong width")
    revised = [[ids[:offset] + separated + ids[offset:] for ids in pair] for pair in old_short] if addition else old_short
    final_gaps = Gaps(prior_gaps.before_table, prior_gaps.between_rows, prior_gaps.before_question + addition)
    adjusted = case_geometry(len(factual), surface, gold, sham, middle, final_gaps)
    require(strict(adjusted) and adjusted["width"] == width + addition and adjusted["question_start"] == offset + addition,
            "Strict geometry disagrees with the revised sequence")
    for field in ("gold_span", "sham_span", "gold_blocks", "sham_blocks", "evidence_blocks"):
        require(adjusted[field] == geometry[field], "Appending the separator changed original evidence geometry")
    for old_pair, new_pair in zip(old_short, revised, strict=True):
        for before, after in zip(old_pair, new_pair, strict=True):
            require(after[:offset] + after[offset + addition:] == before,
                    "Removing the strict-only separator did not restore sealed tokens")
    if addition:
        smaller = Gaps(final_gaps.before_table, final_gaps.between_rows, final_gaps.before_question - 1)
        require(not strict(case_geometry(len(factual), surface, gold, sham, middle, smaller)),
                "The pre-question separator was longer than necessary")
    for which, span in (("changed", "gold_span"), ("sham", "sham_span")):
        require(all(diff(a, b) == tuple(adjusted[span]) for a, b in
                    zip(revised[roles["factual"]], revised[roles[which]], strict=True)),
                "The answer-changing or sham span shifted across worlds")
    native_key = mark(prior_key["geometries"]["native_short"])
    strict_wire = prior_wire | {"views": prior_wire["views"] | {"aligned_short": revised}}
    strict_key = prior_key | {"geometries": {"native_short": native_key, "aligned_short": mark(adjusted)}}
    # One of six foil blocks is omitted by every legal stock shortlist with at most five optional positions.
    # After adding the gold block, four non-gold optional reads remain and at least one must be clean.
    optional = set(range(1, adjusted["causal_blocks"] - 2))
    nonfoil = optional.difference(adjusted["gold_blocks"], adjusted["foil_blocks"])
    retained_foil_guaranteed = len(nonfoil) < BUDGET - 3 - len(adjusted["gold_blocks"])
    return strict_wire, strict_key, addition, retained_foil_guaranteed


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "parent-layout", "compact-layout", "out", "tokenizer"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    for folder in (args.out, args.parent_layout, args.compact_layout):
        owner_mode(folder, 0o700)
    require(not any(args.out.iterdir()), "Fresh owner-only output directory required")
    from tokenizers import Tokenizer

    require_pin(args.tokenizer, TOKENIZER)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    atoms = filler_atoms(tokenizer)
    parent = read(args.parent_layout / "layout.safe.json", PARENT_LAYOUT)
    compact = read(args.compact_layout / "short.safe.json", COMPACT_PARENT)
    require(compact["parent_layout_sha256"] == PARENT_LAYOUT and compact["parent_wire_sha256"] == parent["wire_sha256"]
            and compact["parent_key_sha256"] == parent["key_sha256"], "The original 8K source provenance changed")
    source_safe, source_wire, source_key = load_input(args.source)
    source = source_safe["private_commitments"]["held"]
    require(compact["source_receipt_sha256"] == SOURCE_RECEIPT and compact["source_wire_sha256"] == source["wire_sha256"]
            and compact["source_key_sha256"] == source["key_sha256"], "The original frozen role changed")
    wire = read(args.compact_layout / "short.wire.private.json", compact["wire_sha256"])
    key = read(args.compact_layout / "short.key.private.json", compact["key_sha256"])
    require(compact["study"] == wire["study"] == key["study"] == STUDY, "Unexpected compact protocol")
    revised_wire, revised_key, added, retained = zip(*(case_variant(a, b, c, d, tokenizer, atoms)
                                                      for a, b, c, d in zip(source_wire, source_key, wire["rows"],
                                                                            key["rows"], strict=True)), strict=True)
    profile = {view: summary(revised_key, view) for view in VIEWS}
    require(len(revised_wire) == profile["aligned_short"]["eligible"] == 48, "The strict role lost source cases")
    receipt = compact | {"layout_variant": VARIANT, "compact_parent_manifest_sha256": COMPACT_PARENT,
                         "compact_parent_wire_sha256": compact["wire_sha256"], "compact_parent_key_sha256": compact["key_sha256"],
                         "wire_sha256": write(args.out / "short.wire.private.json", {"study": STUDY, "rows": revised_wire}),
                         "key_sha256": write(args.out / "short.key.private.json", {"study": STUDY, "rows": revised_key}),
                         "layout_source_sha256": file_sha(Path(__file__)), "summary": profile,
                         "aligned_short_eligible_groups": profile["aligned_short"]["eligible"],
                         "native_eligible_groups": profile["aligned_short"]["eligible"],
                         "native_short_eligible_groups": profile["native_short"]["eligible"],
                         "minimum_causal_blocks": MIN_CAUSAL_BLOCKS, "minimum_clean_foil_blocks": MIN_FOILS,
                         "all_cases_have_structurally_omitted_foil": True,
                         "guaranteed_clean_foil_retained_after_gold_groups": sum(retained),
                         "strict_incremental_token_range": [min(added), max(added)], "strict_incremental_token_total": sum(added),
                         "strict_exactly_reused_aligned_groups": sum(increment == 0 for increment in added),
                         "alignment_policy": "minimum additional separator immediately before the frozen question; table tokens and edit offsets stay fixed"}
    safe_hash = write(args.out / "short.safe.json", receipt)
    print(json.dumps({"study": STUDY, "layout_variant": VARIANT, "safe_sha256": safe_hash,
                      "eligible": profile["aligned_short"]["eligible"], "summary": profile["aligned_short"],
                      "added_relative_to_short": sorted(set(added)), "exact_reuse": receipt["strict_exactly_reused_aligned_groups"],
                      "guaranteed_retained_foil": sum(retained)}, sort_keys=True))


if __name__ == "__main__":
    main()
