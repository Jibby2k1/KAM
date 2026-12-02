"""Train matched E424 rankers using FinQA train-internal roles and write a selection seal."""

from argparse import ArgumentParser
from pathlib import Path

from e424_features import NATIVE, bundle
from e424_io import Stop
from e424_model import REGISTERED
from e424_stage import cli_device, save_selection, verify_stage


def args_for_roles(parser):
    for role in ("fit", "tuning"):
        parser.add_argument("--" + role + "-bundle", type=Path, required=True)
        for artifact in ("token-receipt", "encoding", "label-receipt"):
            parser.add_argument(f"--{role}-{artifact}-sha256", required=True)


def load_roles(args):
    panels = []
    for role in ("fit", "tuning"):
        panels.append(bundle(getattr(args, f"{role}_bundle"), NATIVE[role],
                             getattr(args, f"{role}_token_receipt_sha256"),
                             getattr(args, f"{role}_encoding_sha256"),
                             getattr(args, f"{role}_label_receipt_sha256")))
    return panels


def main(args):
    verify_stage(args.stage_sha256)
    cli_device(args.device)
    fit, tuning = load_roles(args)
    print(save_selection(args.output, fit, tuning, REGISTERED, args.device, args.stage_sha256))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    args_for_roles(parser)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    try:
        main(parser.parse_args())
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError):
        raise SystemExit("e424-fit-input-or-custody") from None
