from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json

E405 = "f3a226f263a1c20c572a95b1d001d6cc81eb8f2f25a847342b261a12460df823"
PINS = (
    "ffdfde65e443519b74c87efd72cf3c57cb410262bebd6182e907b431fb060f66",
    "d73cf668942ab7b35eb52478def65981097eda38903662f6c0b9682ce3b0edb6",
    "0df1d4cca1d95f1fef93e8795862a0f6e6ac824f93feea416430428801abbc9c",
    "0b7a8c4e59e7469c9b38116a6f1b3e65d52ede8bd359d3b9fe22f3f2dbc695c0",
    "620c0e7e5d789e8bfe0c7c83c67bedc71393962b7ae2d06b44a79045d5abf04a",
    "8ffdf5aef921c81fd9e09ac1374d3e3dad88ec132cc103b0bb7fe20fca0c49ec",
    "9d760e5ee1d42562e63d15f361fbd3c5089a78f0a5a973242f2eecc0faafa308",
)


def amount(families):
    result = Counter({"visible": 0, "padded": 0})
    for (_, visible), (full, short) in families.items():
        if visible:
            assert short == 0
            result["visible"] += (full + 7) // 8
        else:
            result["padded"] += max((full + short + 7) // 8, (full + 6) // 7)
    return result


def requests(bins, groups):
    families = {}
    for mode, indices in groups:
        for idx in indices:
            width, row, visible = bins[idx, mode]
            counts = families.setdefault((width, visible), [0, 0])
            counts[int(len(row["tokens"]) < width)] += 1
    return amount(families)


def sum_groups(bins, groups):
    return sum((requests(bins, [group]) for group in groups), Counter())


def run(root, out):
    import sys
    e384 = root/"kam_e384_dream_staged_20261202_v1"
    sys.path.insert(0, str(e384/"stage-v1"))
    import run_e384 as old
    e405 = root/"kam_e405_dream_mask_family_20261202_v1"
    old.ensure_stage(e384/"stage-v1", "E384_STAGE.sha256",
                     "651c0844223a40017d018e9a534ee7ee50874f57265d1a75d5a7af41c3ab28f9")
    here = old.ensure_stage(e405/"stage-v1", "E405_STAGE.sha256", E405)
    physical = old.checked_import(here, "run_e405")
    e361 = root/"kam_e361_dream_dialogue_20261202_v1"
    source = old.ensure_stage(e361/"compute-stage-v1", "E361_COMPUTE.sha256", old.E361_MANIFEST)
    common = old.checked_import(source, "common_e361")
    policy_source = old.ensure_stage(e384/"e371-reference-source-v1", "E371_STAGE.sha256", old.E371)
    policy = old.checked_import(policy_source, "policy_e371")
    fitted, _ = common.read_doc(e384/"policy-constants-v1.json", 8192, physical.E384_POLICY)
    blind = e361/"blind-letters-v1"
    receipt, _ = common.read_doc(blind/"reader-receipt.json", 65536, old.E361_LETTERS)
    seal, _ = common.read_doc(e361/"qualification-letters-v1.safe.json", 65536, old.E361_QUAL)
    assert seal["gold_accessed"] is False and seal["reader_receipt_sha256"] == old.E361_LETTERS
    wire, _ = common.read_doc(blind/"blind-wire.json", common.MAX_WIRE, receipt["blind_wire_sha256"])
    common.validate_wire(wire, receipt, "letters")
    bins = physical.plan(common, wire)
    assert len(bins) == 6 * old.QUESTIONS
    assert tuple(policy.VIEW_ORDER) == old.LAYOUTS
    results = []
    for slot, pin in enumerate(PINS):
        terminal, _ = common.read_doc(e405/"result-v1"/f"slot-{slot}.safe.json", 65536, pin)
        record = seal["readers"][slot]
        assert terminal["all_prespecified_fidelity_checks_pass"] and terminal["slot"] == slot
        assert terminal["original_predictions_sha256"] == record["predictions_sha256"]
        assert fitted["reader_names"][slot] == record["model_key"]
        archive, _ = common.read_doc(e361/"results-letters-v1"/f"run-{slot:02d}"/"predictions.json",
                                     32*1024*1024, record["predictions_sha256"])
        rows = {(row["ordinal"], row["mode"]): old.alignment(row["mode"], row["logits"])
                for row in archive["rows"]}
        assert rows.keys() == bins.keys() and len(archive["rows"]) == len(bins)
        beta, radius = Fraction(fitted["betas"][slot]), Fraction(fitted["radius"])
        counts = Counter()
        for index, low in enumerate(range(0, old.QUESTIONS, old.WINDOW)):
            ids = range(low, min(low+old.WINDOW, old.QUESTIONS))
            all_views = [(mode, ids) for mode in old.LAYOUTS]
            stops = {i: policy.act(lambda j: tuple(map(Fraction, rows[i, old.LAYOUTS[j]])),
                                   beta, radius)[1] for i in ids}
            staged = [(mode, [i for i in ids if stops[i] > j]) for j, mode in enumerate(old.LAYOUTS)]
            current = terminal["clock_windows"][index]
            assert current["ordinal_window"] == index
            for name, groups, merge in (("six", all_views, 6), ("staged", staged, 3)):
                separate = sum_groups(bins, groups)
                merged = requests(bins, groups[:merge]) + sum_groups(bins, groups[merge:])
                old_mask = current[name]["masked_forwards"]
                old_visible = current[name]["all_visible_forwards"]
                assert separate["padded"] == old_mask and separate["visible"] == old_visible
                assert all(merged[family] <= separate[family] for family in ("padded","visible"))
                for family in ("padded","visible"):
                    counts[f"{name}_separate_{family}"] += separate[family]
                    counts[f"{name}_pooled_{family}"] += merged[family]
        results.append({"reader_slot": slot, "E405_terminal_sha256": pin, "counts": dict(counts)})
    report = {"study":"kam-e413-dream-family-layout-pooling-census-v1",
              "questions": old.QUESTIONS, "windows": 8, "readers": results,
              "verified_exact_original_per_window_family_counts": 7*8*2*2,
              "native_answer_key_accessed": False, "per_item_record_exported": False,
              "hardware_timed": False}
    data = (json.dumps(report, sort_keys=True, separators=(",",":"))+"\n").encode()
    with out.open("xb") as handle:
        handle.write(data)
    print(old.digest(data))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    run(args.root,args.output)
