"""Apply only sealed E428 checkpoints to the exact label-blind FinQA dev carrier."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from e424_features import NATIVE, bundle
from e424_io import Stop, encode, fresh_owner, need, write_new
from e424_model import REGISTERED, TRUE, Panel, Ranker, score_panel, stable_ranks, torch_policy
from e428_driver import PROSPECT_SHA, STUDY, _SELECTED, arm_roster, encode_rank, runtime, verify_driver
from fit_e428 import read_fit


def save_rank(path, seal_pin, seal, dev, states, cfg, device, driver_pin):
    need(seal["status"] == _SELECTED and seal["driver_sha256"] == driver_pin,
         "e428-selection-not-admitted")
    need(dev.scope.role == "official-development" and dev.supports is None and dev.groups is None
         and dev.pins["owner_label_receipt_sha256"] is None, "e428-nonblind-dev-carrier")
    need(runtime(device) == seal["runtime"], "e428-blind-runtime-parity")
    arms = arm_roster(cfg)
    need(set(states) == set(arms), "e428-blind-selected-roster")
    torch_policy()
    panel = Panel(dev, device)
    scores, ranks = [], []
    for arm, seed in arms:
        model = Ranker(TRUE, seed, cfg, device, arrays=states[arm, seed])
        logits = score_panel(model, panel, cfg.batch)
        scores.append(logits)
        ranks.append(stable_ranks(logits, dev.offsets))
    archive = encode_rank({"scores": np.stack(scores), "candidate_indptr": dev.offsets,
                           "ranked_ordinals": np.stack(ranks)})
    fresh_owner(path)
    rank_pin = write_new(path / "ranking.private.npz", archive)
    parents = {key: val for key, val in dev.pins.items() if key != "owner_label_receipt_sha256"}
    binding = {"study": STUDY, "role": dev.scope.role, "protocol_sha256": PROSPECT_SHA,
               "driver_sha256": driver_pin, "selection_sha256": seal_pin,
               "parent_selection_sha256": seal["parent_selection_sha256"], **parents,
               "rows": dev.scope.questions, "candidates": int(dev.offsets[-1]),
               "arms": [{"arm": arm, "seed": seed} for arm, seed in arms],
               "ranking_sha256": rank_pin, "native_gold_opened": False}
    return write_new(path / "rank.safe.json", encode(binding))


def main(args):
    verify_driver(args.driver_sha256)
    dev_scope = NATIVE["official-development"]
    selection, selected = read_fit(args.selection_dir, args.selection_sha256, args.driver_sha256,
                                   REGISTERED, NATIVE["fit"], NATIVE["tuning"])
    # Authenticate all selected state bytes and chosen runtime before touching any held artifact.
    need(runtime(args.device) == selection["runtime"], "e428-blind-runtime-parity")
    dev = bundle(args.dev_bundle, dev_scope, args.dev_token_receipt_sha256, args.dev_encoding_sha256)
    print(save_rank(args.output, args.selection_sha256, selection, dev, selected,
                    REGISTERED, args.device, args.driver_sha256))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for flag in ("selection-dir", "dev-bundle", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("driver-sha256", "selection-sha256", "dev-token-receipt-sha256", "dev-encoding-sha256"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    try:
        main(parser.parse_args())
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        raise SystemExit("e428-rank-input-runtime-or-custody") from None
