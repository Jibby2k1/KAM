"""Score the sealed WikiSQL wire under the frozen full Flash backbone."""

import argparse
import os
from pathlib import Path

import torch

from eval_kam_pretrained import next_logits
from kam_direct_route_supervision import RUNS, load_updated
from kam_query_window_flash import WindowAttention

from native_metrics import (COMPACT_PROTOCOL, COMPACT_VIEW, HELD, PROTOCOL, SEEDS, VIEWS, digest,
                            owner_read, read, write_fresh)


ADAPTER = {
    731201: "b77731adf8af396e224e9ea54d04a17210d9cc9e9ad22ffdf431ff255db5ff16",
    731211: "769708984aa8ae1254383f9980c2abf12c7553ef0752cadb27d6025da8d5f091",
    731221: "9304721ba330aa5b91d65abdede8da76bd63080a8f922c2acf7b95fb1acae984",
}


def score_world(model, stack, projection, presentations):
    tokens = torch.tensor(presentations, device="cuda", dtype=torch.long)
    if tokens.ndim != 2 or tokens.shape[0] != 2 or tokens.shape[1] < 3:
        raise ValueError("expected two same-length mirrored presentations")
    mask = torch.ones_like(tokens, dtype=torch.bool)
    logits = next_logits(model, stack, tokens, mask, projection=projection)[0]
    if logits.shape != (2, 2) or logits.dtype != torch.float32 or not bool(torch.isfinite(logits).all()):
        raise ValueError("expected finite selected-token logits")
    return (logits[:, 1] - logits[:, 0]).tolist()


@torch.inference_mode()
def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    layout = "short" if args.compact else "layout"
    manifest = args.stage / f"{layout}.safe.json"
    wire = args.stage / f"{layout}.wire.private.json"
    if read(manifest)["wire_sha256"] != digest(wire):
        raise ValueError("sealed model wire lost its source commitment")
    rows = owner_read(wire)["rows"]
    if len(rows) != HELD or len({row["id"] for row in rows}) != HELD:
        raise ValueError("expected all frozen held inputs exactly once")
    index = RUNS.index((args.seed, "endpoint"))
    _, _, adapter, model, stack, projection, attention = load_updated(
        args.root, args.source, args.work, index, WindowAttention, position_train=True)
    if adapter != ADAPTER[args.seed]:
        raise ValueError("frozen receiver does not match the previous study")

    records, native = [], {}
    scheduled = (COMPACT_VIEW,) if args.compact else VIEWS
    required = {"native_short", COMPACT_VIEW} if args.compact else set(VIEWS)
    native_view = COMPACT_VIEW if args.compact else "native_8k"
    attention.mode = "flash"
    with attention.installed():
        for count, row in enumerate(rows, 1):
            views = row["views"]
            if set(views) != required or any(len(view) != 3 for view in views.values()):
                raise ValueError("a blinded source scene lost a view")
            results = {}
            for view in scheduled:
                worlds = views[view]
                if view.endswith("8k") and any(len(ids) != 8192 for world in worlds for ids in world):
                    raise ValueError("the native comparison requires the sealed 8192-token width")
                if args.compact and len({len(ids) for world in worlds for ids in world}) != 1:
                    raise ValueError("all compact worlds must have the same width within a case")
                results[view] = [score_world(model, stack, projection, world) for world in worlds]
            native[row["id"]] = results[native_view]
            records.append({"id": row["id"], "views": results})
            if count % 12 == 0:
                print(f"{count} held scenes scored", flush=True)

    phase = "short_competence" if args.compact else "competence"
    reference = "native_short_margins" if args.compact else "native_8k_margins"
    write_fresh(args.stage / f"{phase}-{args.seed}.private.json",
                {"protocol": COMPACT_PROTOCOL if args.compact else PROTOCOL, "seed": args.seed,
                 "layout_manifest_sha256": digest(manifest),
                 "adapter_sha256": adapter, "job_id": os.environ.get("SLURM_JOB_ID"),
                 "records": records, reference: native})


if __name__ == "__main__":
    main()
