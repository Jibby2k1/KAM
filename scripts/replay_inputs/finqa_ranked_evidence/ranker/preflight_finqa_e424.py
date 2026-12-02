"""Check E424 fit/tuning bundle joins without training or any development access."""

from argparse import ArgumentParser

from e424_io import Stop, encode, need
from e424_stage import STUDY, verify_stage
from fit_finqa_e424 import args_for_roles, load_roles


def main(args):
    verify_stage(args.stage_sha256)
    fit, tuning = load_roles(args)
    need(not set(fit.groups).intersection(tuning.groups), "e424-overlapping-fit-tuning-components")
    report = {"study": STUDY, "stage_sha256": args.stage_sha256, "native_dev_opened": False,
              "roles": [{"role": partly.scope.role, "questions": partly.scope.questions,
                         "components": len(set(partly.groups)), "candidates": int(partly.offsets[-1]),
                         "pins": partly.pins} for partly in (fit, tuning)]}
    print(encode(report).decode("ascii"), end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    args_for_roles(parser)
    parser.add_argument("--stage-sha256", required=True)
    try:
        main(parser.parse_args())
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError):
        raise SystemExit("e424-preflight-custody") from None
