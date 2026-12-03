"""Offline E665 project, score and grade entrypoint."""

import argparse
import json
import os
from pathlib import Path

from source_e665 import Stop, selected_stage, project


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage-sha256", required=True)
    stages = cli.add_subparsers(dest="phase", required=True)
    prepare = stages.add_parser("project")
    prepare.add_argument("--owner-dev", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    rank = stages.add_parser("score")
    rank.add_argument("--worker", type=Path, required=True)
    rank.add_argument("--blind-sha256", required=True)
    rank.add_argument("--assets", type=Path, required=True)
    rank.add_argument("--output", type=Path, required=True)
    readout = stages.add_parser("grade")
    readout.add_argument("--worker", type=Path, required=True)
    readout.add_argument("--blind-sha256", required=True)
    readout.add_argument("--scores", type=Path, required=True)
    readout.add_argument("--score-sha256", required=True)
    readout.add_argument("--owner-key", type=Path, required=True)
    readout.add_argument("--owner-key-sha256", required=True)
    readout.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        lock = selected_stage(args.stage_sha256)
        if args.phase == "project":
            result = project(args.owner_dev, args.stage_sha256, lock, args.output)
        elif args.phase == "score":
            from rank_e665 import rank as score
            result = score(args.worker, args.blind_sha256, args.stage_sha256, lock,
                           args.assets, args.output)
        else:
            from grade_e665 import grade
            result = grade(args.worker, args.blind_sha256, args.scores, args.score_sha256,
                           args.owner_key, args.owner_key_sha256, args.stage_sha256, lock, args.output)
    except Stop as stop:
        print(json.dumps({"status": "owner-phase-stop", "phase": args.phase, "reason": str(stop)}))
        return 2
    except (KeyError, IndexError, ValueError, TypeError, OSError, OverflowError):
        print(json.dumps({"status": "owner-phase-stop", "phase": args.phase, "reason": "artifact-shape-or-io"}))
        return 2
    print(json.dumps(result, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
