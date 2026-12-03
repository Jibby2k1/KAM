"""Run the archived 8K diagnostic. Per-question results stay on HiPerGator."""

import argparse
import json
import os
from pathlib import Path

import torch

from audit_kam_natural_data import stable
from eval_kam_pretrained import next_logits
from kam_adapter_preservation import SEEDS, digest
from kam_backbone_block_attention import BLOCK
from kam_direct_route_supervision import RUNS, load_updated
from kam_query_window_flash import WindowAttention

from intervention import OracleValueAttention, RouteIneligible
from reduce_results import ARMS, summarize

PROTOCOL = "kam-oracle-address-value-path-v1"
WIDTH = 8192
LAYER = 24
SOURCE_MANIFEST = "15e22f477e2fac807aa65dabf3f7dfae7dc6323e6da02d5a68a82e3263812c08"
POSITION_SHA = "53d38a3a3982933ef61d095b17031f1edde5023ead7639f03019b1b406b0249a"


def read(path):
    return json.loads(path.read_text())


def write(path, result):
    with path.open("x") as file:
        json.dump(result, file, allow_nan=False, sort_keys=True, separators=(",", ":"))
        file.write("\n")


def source_panel(work, pilot):
    folder = work / "direct-route-position"
    source_manifest = folder / "manifest.json"
    path = folder / f"position-{WIDTH}.json"
    if digest(source_manifest) != SOURCE_MANIFEST or digest(path) != POSITION_SHA:
        raise ValueError("the archived position control does not match the registered source")
    fixture = read(source_manifest)["fixture"][str(WIDTH)]
    rows = read(path)["shifted"]
    fixed = fixture["questions"]
    if fixture["sha256"] != POSITION_SHA or len(fixed) != 128 or len(rows) != 256:
        raise ValueError("the full 128-question archived shifted panel is required")
    pairs = {}
    for case, left, right in zip(fixed, rows[::2], rows[1::2], strict=True):
        if (case["id"] != left["id"] or case["id"] != right["id"] or
                (left["expected"], right["expected"]) != (0, 1) or
                len(left["ids"]) != WIDTH or len(right["ids"]) != WIDTH):
            raise ValueError("the archived A/B orders do not replay")
        if case["id"] in pairs:
            raise ValueError("duplicate question in the archived panel")
        pairs[case["id"]] = (case, left["ids"], right["ids"])
    panel = sorted(pairs.values(), key=lambda item: stable(PROTOCOL + item[0]["id"]))
    return panel[:8] if pilot else panel


def background_blocks(earlier):
    # The whole earlier excerpt has at most 256 text tokens plus its short tag.
    # Stay at least six blocks away and exclude the last 16 blocks with the
    # question and endpoint passages. The fixture fills the remainder with
    # unrelated corpus material.
    total = WIDTH // BLOCK
    return tuple(range(1, min(earlier) - 5)) + tuple(range(max(earlier) + 6, total - 16))


def retrieval_reference(work, name, adapter):
    path = work / f"position-eval-{name}.json"
    saved = read(path)
    positions = saved["positions"]
    if saved["adapter_sha256"] != adapter or positions["fixture_sha256"] != SOURCE_MANIFEST:
        raise ValueError("the archived endpoint adapter or outcome fixture changed")
    reference = positions["outcomes"][str(WIDTH)]
    return {mode: {(row["id"], row["expected"]): row["margin"]
                   for row in reference[mode]["shifted"]["retrieval"]}
            for mode in ("protected", "flash")}


def next_margin(logits):
    if tuple(logits.shape) != (2, 2) or not torch.isfinite(logits).all():
        raise ValueError("expected two finite choice logits in both orders")
    difference = logits[:, 1] - logits[:, 0]
    return (-float(difference[0]), float(difference[1]))


def score_case(model, stack, proj, item, reference):
    case, left, right = item
    earlier = case["bridge_blocks"]["shifted"]
    if not earlier or any(not 0 < block < WIDTH // BLOCK - 2 for block in earlier):
        raise ValueError("registered bridge block is outside the valid optional range")
    gold = (min(earlier),)
    foil = background_blocks(earlier)
    tokens = torch.tensor((left, right), device="cuda", dtype=torch.long)
    hook = OracleValueAttention(model, layer=LAYER, query_rows=(WIDTH - 1,),
                                gold_blocks=[gold, gold], foil_blocks=[foil, foil],
                                value_blocks=[gold, gold])

    def forward(ids, positions):
        return next_logits(model, stack, ids, torch.ones_like(ids, dtype=torch.bool), projection=proj)[0]

    logits, audits = {}, {}
    with hook.installed():
        for mode in ARMS:
            logits[mode] = hook.run(mode, tokens, forward=forward)
            if hook.last_audit is not None:
                audits[mode] = hook.last_audit
        for mode, base in (("value_self_oracle", "oracle"),
                           ("value_self_sham_same_route", "oracle"), ("value_self_sham", "sham")):
            replay = hook.run(mode, tokens, forward=forward)
            if not torch.equal(replay, logits[base]) or not hook.last_audit["value_self_exact"]:
                raise ValueError("same-slot self transplant changed terminal bits")

    margins = {mode: next_margin(row) for mode, row in logits.items()}
    for baseline in ("protected", "flash"):
        if margins[baseline] != (-reference[baseline][case["id"], 0], reference[baseline][case["id"], 1]):
            raise ValueError("a baseline did not reproduce the archived pair margins exactly")
    if not all(audit["unselected_query_rows_exact"] for audit in audits.values()):
        raise ValueError("an intervention changed an unregistered query row")
    return {"id": case["id"], "family": case["family"], "linked": bool(case["anchored_foil"]),
            "margins": margins, "audits": audits}


@torch.inference_mode()
def run(args):
    if args.out.stat().st_mode & 0o077:
        raise ValueError("refusing to write in a nonprivate directory")
    index = RUNS.index((args.seed, "endpoint"))
    name, _, adapter, model, stack, proj, _ = load_updated(
        args.root, args.source, args.work, index, WindowAttention, position_train=True)
    source = source_panel(args.work, args.pilot)
    reference = retrieval_reference(args.work, name, adapter)
    records, unavailable = [], []
    for index, item in enumerate(source):
        try:
            records.append(score_case(model, stack, proj, item, reference))
        except RouteIneligible:
            unavailable.append(item[0]["id"])
        if (index + 1) % 16 == 0:
            print(f"{index + 1} evaluated", flush=True)
    version = "pilot" if args.pilot else "held"
    if args.pilot and not records:
        raise ValueError("canary did not admit any strict intervention cases")
    tape = {"protocol": PROTOCOL, "seed": args.seed, "cohort": version, "input_sha256": POSITION_SHA,
            "model": "meta-llama/Meta-Llama-3-8B-Instruct", "adapter_sha256": adapter,
            "layer": LAYER, "planned": len(source), "records": records, "unavailable": unavailable,
            "job_id": os.environ.get("SLURM_JOB_ID")}
    write(args.out / f"{version}-{args.seed}.private.json", tape)
    if args.pilot:
        write(args.out / f"pilot-{args.seed}.safe.json", summarize([tape], diagnostic=True))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("root", "source", "work", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--pilot", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
