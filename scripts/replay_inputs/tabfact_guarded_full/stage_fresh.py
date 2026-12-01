"""Generate the held E162 panel with the pinned E155 order and source."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from unicodedata import normalize

from common import digest, encode_panel, private_roster, read, write
from profile_work import table_work, SOURCE_SEAL
from transformers import AutoTokenizer


def identity(grid):
    return tuple(tuple(" ".join(normalize("NFKC", cell).casefold().split()) for cell in row)
                 for row in grid)


def payload(part):
    _, shared, row_batches = part
    return {"table_prefix": shared,
            "suffix_batches": [[row[len(shared):] for row in group] for group in row_batches]}


def prepare(source, prior, tokenizer_root, out):
    assert digest(source / "source-seal.json") == SOURCE_SEAL
    seal = read(source / "source-seal.json")
    assert not (source / "gold.json").exists() and not seal["labels_in_inference_wire"]
    for name, wanted in seal["tokenizer_sha256"].items():
        assert digest(tokenizer_root / name) == wanted
    old = read(prior / "geometry-aggregate.json")
    for phase, wanted in old["blinded_gpu_replay_sha256"].items():
        assert digest(prior / f"private-{phase}-inputs.json") == wanted
    plan = read(source / "protocol.json")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True)
    encoded = encode_panel(source, tokenizer, seal, plan)
    tables, claims = private_roster(source, seal)
    by_table = defaultdict(list)
    for key, case in claims.items():
        by_table[case["table"]].append(key)
    rows = {key: table_work([encoded[case] for case in sorted(cases)])
            for key, cases in by_table.items()}
    eligible = [key for key, (counts, prefix, _) in rows.items()
                if counts["claims"] >= 4 and len(prefix) >= 64]
    ordered = sorted(eligible, key=lambda k: sha256(f"tabfact-shared-table-e155:{k}".encode()).digest())
    assert len(ordered) == old["eligible_tables"]
    for part, keys in (("commissioning", ordered[:16]), ("held", ordered[16:64])):
        assert [payload(rows[key]) for key in keys] == read(prior / f"private-{part}-inputs.json")
    reserved = {identity(tables[key]["grid"]) for key in ordered[:64]}
    fresh = []
    for key in ordered[64:]:
        signature = identity(tables[key]["grid"])
        if signature in reserved:
            continue
        reserved.add(signature)
        fresh.append(key)
        if len(fresh) == 48:
            break
    assert len(fresh) == 48
    out.mkdir(mode=0o700)
    fresh_path = out / "private-new-held-inputs.json"
    write(fresh_path, [payload(rows[key]) for key in fresh])
    widths = [len(rows[key][1]) for key in fresh]
    write(out / "geometry-receipt.json", {
        "prior_geometry_sha256": digest(prior / "geometry-aggregate.json"),
        "previous_panel_exactly_reconstructed": True, "source_seal_sha256": SOURCE_SEAL,
        "eligible": len(ordered), "previous_tables_reserved": 64,
        "new_held_tables": len(fresh), "new_held_exact_grid_aliases_to_previous": 0,
        "new_held_exact_grid_aliases_within": 0,
        "views": sum(rows[key][0]["views"] for key in fresh),
        "b4": sum(rows[key][0]["b4_batches"] for key in fresh),
        "b2": sum(rows[key][0]["b2_batches"] for key in fresh),
        "prefix_width_min_median_max": [min(widths), median(widths), max(widths)],
        "held_wire_sha256": digest(fresh_path),
        "no_labels_or_model_outputs_opened": True,
        "protocol_sha256": digest(Path(__file__).with_name("PROTOCOL.md")),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for argument in ("source", "prior", "tokenizer", "out"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.prior, args.tokenizer, args.out)
