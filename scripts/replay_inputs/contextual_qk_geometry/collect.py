"""Build a compact aggregate of the sealed contextual-QK experiment."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def average(cells):
    fields = ("accuracy", "nll", "oracle_kl", "oracle_gain_from_uniform")
    return {field: mean(c[field] for c in cells) for field in fields if field in cells[0]}


def collect(work, protocol, session):
    config = read(protocol)
    fit = config["fit"]
    summary = read(work / "final-test" / "decision.json")
    sealed = read(work / "final-test" / "fit-admission.json")
    manifest = read(work / "manifest.json")
    if digest(protocol) != manifest["protocol_sha256"]:
        raise ValueError("Aggregate protocol differs")
    derived = {}
    for arm, design in config["arms"].items():
        raw, finals = [], []
        for seed in fit["seeds"]:
            path = work / "fits" / f"{arm}-{seed}" / "fit-receipt.json"
            result = read(work / "final-test" / f"{arm}-{seed}.json")
            if digest(path) != sealed[f"{arm}-{seed}"] or result["fit_receipt_sha256"] != digest(path):
                raise ValueError("Final inputs differ from their fit seals")
            raw.append(read(path))
            finals.append(result["test"])
        dev = {
            str(age): {
                width: {task: average([r["trace"][str(age)]["dev"][width][task] for r in raw])
                        for task in finals[0][width]}
                for width in finals[0]
            }
            for age in fit["checkpoints"]
        }
        test = {
            width: {task: average([r[width][task] for r in finals]) for task in finals[0][width]}
            for width in finals[0]
        }
        steps = str(fit["steps"])
        derived[arm] = {"stratum": design["stratum"], "final_dev": dev[steps], "dev_checkpoints": dev,
                        "final_test": test, "dynamics_wall_seconds": [r["trace"][steps]["fit_wall_seconds"] for r in raw],
                        "dynamics_process_cpu_seconds": [r["trace"][steps]["fit_process_cpu_seconds"] for r in raw],
                        "dev_and_io_seconds": [r["dev_io_seconds"] for r in raw],
                        "final_memory_gate_logits": [r["trace"][steps]["gate_logits"] for r in raw]}
    launch = read(session / "start.json")
    finish = read(session / "finish.json")
    return {"manifest_sha256": digest(work / "manifest.json"),
            "fit_admission_sha256": digest(work / "final-test" / "fit-admission.json"),
            "registered_association_decisions": summary, "arms": derived,
            "seed_count": len(fit["seeds"]), "number_of_steps": fit["steps"],
            "train_examples_per_arm_seed": fit["steps"] * fit["batch"],
            "timing_context": {"max_workers": launch["cpu_workers"],
                "concurrent_natural_model_gpu_work": launch["concurrent_natural_model_gpu_work"],
                "load_start": launch["host_load"], "load_end": finish["last_host_load"],
                "duration_seconds": max(r["end_epoch_seconds"] for r in finish["runs"]) - launch["start_epoch_seconds"],
                "median_fit_wall_seconds_by_arm": {a: median(r["dynamics_wall_seconds"]) for a, r in derived.items()},
                "median_fit_process_cpu_seconds_by_arm": {a: median(r["dynamics_process_cpu_seconds"]) for a, r in derived.items()}},
            "fidelity": manifest["admission"], "cross_split_exact_input_duplicates": manifest["cross_split_exact_input_duplicates"]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = collect(args.work, Path(__file__).with_name("protocol.json"), args.session)
    with args.output.open("x") as file:
        json.dump(result, file, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    main()
