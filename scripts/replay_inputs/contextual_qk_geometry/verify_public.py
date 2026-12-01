"""Verify aggregate-only contextual Q/K evidence and all pinned receipt relationships."""
from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent
RECEIPTS = BASE / "receipts"
CONTENT = ("runner.py", "run_wave.py", "collect.py", "protocol.json", "execution-lock.json",
           "README.md", "replay.py", "verify_public.py",
           *(f"receipts/{name}" for name in ("manifest.json", "cpu-cost-fixture.json", "decision.json",
             "fit-admission.json", "checkpoint-attestation.json", "aggregate.json", "wave-start.json",
             "wave-finish.json")))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def require(credential, message):
    if not credential:
        raise ValueError(message)


def verify_files():
    lock = read(BASE / "publication-manifest.json")
    require(lock == {"version": 1, "sha256": {name: digest(BASE / name) for name in CONTENT}},
            "Publication file hashes differ")


def main():
    verify_files()
    execution, protocol = (read(BASE / n) for n in ("execution-lock.json", "protocol.json"))
    manifest, estimate, decision, admitted, checkpoint, aggregate, start, finish = (
        read(RECEIPTS / n) for n in ("manifest.json", "cpu-cost-fixture.json", "decision.json",
             "fit-admission.json", "checkpoint-attestation.json", "aggregate.json", "wave-start.json", "wave-finish.json"))
    require(execution["runner_sha256"] == digest(BASE / "runner.py"), "Executed source differs")
    require(execution["protocol_sha256"] == manifest["protocol_sha256"] == digest(BASE / "protocol.json"),
            "Protocol lock differs")
    require(manifest["execution_lock_sha256"] == digest(BASE / "execution-lock.json"), "Source lock differs")
    m_hash, a_hash = (digest(RECEIPTS / n) for n in ("manifest.json", "fit-admission.json"))
    require(checkpoint["archive_manifest_sha256"] == checkpoint["independent_data_replay_manifest_sha256"]
            == aggregate["manifest_sha256"] == estimate["manifest_sha256"] == m_hash
            and checkpoint["independent_data_replay_all_arrays_byte_equal"] is True, "Array seal differs")
    require(checkpoint["fit_admission_sha256"] == aggregate["fit_admission_sha256"] == a_hash,
            "Fit admission digest differs")
    require(aggregate["registered_association_decisions"] == decision, "Decision content differs")
    require(all(count == 0 for rows in manifest["cross_split_exact_input_duplicates"].values()
                for count in rows.values()), "Generated exact duplicate check differs")

    seeds = protocol["fit"]["seeds"]
    ages = set(map(str, protocol["fit"]["checkpoints"]))
    arms = protocol["arms"]
    identities = {f"{arm}-{seed}" for arm in arms for seed in seeds}
    require(set(admitted) == set(checkpoint["fits"]) == identities, "Fit matrix differs")
    for seed in seeds:
        initializations = {}
        for arm, design in arms.items():
            name = f"{arm}-{seed}"
            fit = checkpoint["fits"][name]
            require(fit["fit_sha256"] == admitted[name] and fit["fit_test_opened"] is False,
                    "Fit is detached from sealed evaluation")
            require(set(fit["checkpoint_sha256"]) == ages and len(fit["per_episode_final_sha256"]) == 64,
                    "Checkpoint matrix differs")
            require(fit["training_array_sha256"] == manifest["arrays"][f"train-{seed}.npz"]["sha256"],
                    "Matched training array differs")
            st = design["stratum"]
            require(initializations.setdefault(st, fit["initialization_sha256"]) == fit["initialization_sha256"],
                    "Paired initialization differs")
    require(len(finish["runs"]) == len(identities)
            and all(x["returncode"] == 0 for x in finish["runs"]) and start["cpu_workers"] == 3,
            "Fit wave differs")
    require(manifest["admission"]["identical_input_bank_route_layers"] == 2
            and all(x == 0 for x in manifest["admission"]["fp64_prefix_errors"].values()), "Fidelity gate differs")

    primary = protocol["primary"]
    for arm, control in primary["contrasts"]:
        reported = decision["primary"][f"{arm}-{control}"]
        by_seed = [x-y for x, y in zip(decision["association_width80_accuracy_by_seed"][arm],
                   decision["association_width80_accuracy_by_seed"][control], strict=True)]
        require(by_seed == reported["per_seed"] and isclose(mean(by_seed), reported["delta"]),
                "Paired accuracy arithmetic differs")
        n_positive = sum(delta > 0 for delta in by_seed)
        require(reported["positive_seeds"] == n_positive, "Paired seed signs differ")
        passes = (reported["delta"] >= primary["minimum_delta"] and reported["paired_95pct"][0] > 0 and
                  n_positive >= primary["minimum_positive_seeds"])
        require(reported["passes"] is passes and not passes, "Promotion decision differs")

    agreement = checkpoint["association80_matched_bank_free_correctness"]
    require(all(x["evaluated_flags"] == len(seeds) * protocol["panels"]["count_per_task"] and
                x["different_correctness_flags"] == 0 for x in agreement.values()),
            "Cross-stratum correctness diagnostic differs")
    print("Verified 21 fits, 105 checkpoint hashes, seven generated-array locks, and both registered misses.")


if __name__ == "__main__":
    main()
