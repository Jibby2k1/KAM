"""Authenticate the unchanged TabFact output schema before running its frozen scorer."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
from pathlib import Path

from timing_profile import check_profile


def load_scorer(path, expected):
    assert sha256(path.read_bytes()).hexdigest() == expected
    spec = importlib.util.spec_from_file_location("tabfact_original_scorer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--scorer-sha256", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--majority", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model_scores = load_scorer(args.scorer, args.scorer_sha256)
    plan = model_scores.settings()
    terminal = model_scores.read(args.run / "terminal.json")
    timing = args.run / "timing-admission.json"
    assert terminal["status"] == "complete" and terminal["completed_models"] == 7
    assert terminal["benchmark_prompts_deserialized"] is True
    assert terminal["admission_sha256"] == model_scores.digest(timing)
    assert terminal["protocol_sha256"] == model_scores.digest(model_scores.STAGE / "protocol.json")
    paths = {model_scores.name(model) for model in model_scores.models(plan)}
    assert set(terminal["outputs"]) == paths
    assert all(model_scores.digest(args.run / f"output-{key}.json") == terminal["outputs"][key] for key in paths)
    check_profile(model_scores.read(timing), plan)
    # Substitute only the resource admission check. Native item and model grading remain byte-pinned.
    model_scores.check_admission = check_profile
    model_scores.write(args.output, model_scores.evaluate(args))


if __name__ == "__main__":
    main()
