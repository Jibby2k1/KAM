"""Check a closed E424 selection seal and score its models on the blind dev inventory."""

from argparse import ArgumentParser
from pathlib import Path

from e424_features import NATIVE, bundle
from e424_io import Stop
from e424_model import REGISTERED
from e424_stage import cli_device, save_rank, verify_selection, verify_stage


def main(args):
    verify_stage(args.stage_sha256)
    cli_device(args.device)
    _, states = verify_selection(args.selection_dir, args.selection_sha256, REGISTERED,
                                 args.stage_sha256, NATIVE["fit"], NATIVE["tuning"])
    dev = bundle(args.dev_bundle, NATIVE["official-development"],
                 args.dev_token_receipt_sha256, args.dev_encoding_sha256)
    print(save_rank(args.output, args.selection_sha256, dev, states, REGISTERED,
                    args.device, args.stage_sha256))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("selection-dir", "dev-bundle", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    for option in ("stage-sha256", "selection-sha256", "dev-token-receipt-sha256", "dev-encoding-sha256"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    try:
        main(parser.parse_args())
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError):
        raise SystemExit("e424-rank-input-or-custody") from None
