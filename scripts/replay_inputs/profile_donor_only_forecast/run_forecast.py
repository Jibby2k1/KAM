"""Issue separately authenticated donor forecasts or grade the preserved recipient plane."""

from argparse import ArgumentParser
from pathlib import Path

from donor_forecast import forecast, score_forecasts
import profile_authority as authority


SAFE_RESULT = "donor-geometry-forecast.safe.json"


def issue(args, stage):
    inputs = authority.prepare_forecast_inputs(stage, args.hotpot, args.twowiki)
    predictions = forecast(inputs.donor, inputs.donor_strata, inputs.recipient_192)
    prediction_sha, lock_sha = authority.seal_predictions(
        stage, inputs, predictions.values, predictions.technical, job_id=args.job,
        output=args.output / "predictions.private.npz", lock_output=args.output / "prediction-lock.private.json",
    )
    print(f"prediction_sha256={prediction_sha}")
    print(f"forecast_lock_sha256={lock_sha}")


def grade(args, stage):
    inputs = authority.prepare_grade_inputs(
        stage, args.twowiki, predictions=Path(args.predictions[0]), predictions_sha256=args.predictions[1],
        forecast_lock=Path(args.lock[0]), forecast_lock_sha256=args.lock[1], prediction_job=args.prediction_job,
        grade_job=args.job, prediction_accounting=Path(args.accounting[0]), prediction_accounting_sha256=args.accounting[1],
    )
    result = score_forecasts(inputs.predictions, inputs.recipient_256, recipient_folds=inputs.recipient_folds,
                             technical=inputs.technical)
    result.update({
        "study": "kam-profile-donor-forecast-v1",
        "protocol_sha256": stage.protocol_sha256,
        "stage_manifest_sha256": stage.manifest_sha256,
        "forecast_job": args.prediction_job,
        "grade_job": args.job,
        "forecast_lock_sha256": args.lock[1],
        "predictions_sha256": args.predictions[1],
        "recipient_alignment_sha256": inputs.recipient_alignment_sha256,
        "technical": inputs.technical,
        "model_inference_run": False,
        "model_answer_arrays_opened": False,
    })
    result_sha = authority._write_once(args.output / SAFE_RESULT, authority._json(result))
    print(f"safe_result_sha256={result_sha}")


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    forecast_parser = modes.add_parser("forecast")
    grade_parser = modes.add_parser("grade")
    for sub in (forecast_parser, grade_parser):
        sub.add_argument("--stage", required=True, type=Path)
        sub.add_argument("--stage-manifest-sha256", required=True)
        sub.add_argument("--protocol-sha256", required=True)
        sub.add_argument("--twowiki", required=True, type=Path)
        sub.add_argument("--job", required=True)
        sub.add_argument("--output", required=True, type=Path)
    forecast_parser.add_argument("--hotpot", required=True, type=Path)
    forecast_parser.set_defaults(operation=issue, phase="forecast")
    grade_parser.add_argument("--prediction-job", required=True)
    grade_parser.add_argument("--predictions", nargs=2, metavar=("FILE", "SHA256"), required=True)
    grade_parser.add_argument("--lock", nargs=2, metavar=("FILE", "SHA256"), required=True)
    grade_parser.add_argument("--accounting", nargs=2, metavar=("FILE", "SHA256"), required=True)
    grade_parser.set_defaults(operation=grade, phase="grade")
    args = parser.parse_args()
    stage = authority.verify_stage(args.stage, args.stage_manifest_sha256, args.protocol_sha256)
    authority.require(authority.JOB.fullmatch(args.job) and args.output.parent.resolve() == stage.root.resolve()
                      and args.output.name == f"{args.phase}-{args.job}", "separate exact job release directory required")
    args.operation(args, stage)


if __name__ == "__main__":
    main()
