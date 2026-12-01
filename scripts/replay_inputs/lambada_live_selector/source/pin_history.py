"""Extract source-only identities from published PG-19 and sealed E164 metadata."""
from argparse import ArgumentParser
from hashlib import sha256
import ast
import gzip
import json
from pathlib import Path

SEEDS = (731201, 731211, 731221)
ARMS = ("soft-linear", "top4-linear")
STEP = 1024
N_PARAMS = 2_170_880


def hash_bytes(b):
    return sha256(b).hexdigest()


def hash_file(path):
    return hash_bytes(path.read_bytes())


def require(test, reason):
    if not test:
        raise ValueError(reason)


def ast_equal(old, new, declarations):
    def get(path):
        return {
            n.name: ast.dump(n, include_attributes=False)
            for n in ast.parse(path.read_text()).body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef))
            and n.name in declarations
        }
    nodes = get(old)
    return set(nodes) == set(declarations) and nodes == get(new)


def freeze(repo, e164, previous, dest):
    res = repo / "results" / "general_benchmarks_evidence_loss"
    archive_path = res / "live-scale-final-outcomes.json.gz"
    summary_path = res / "live-scale-final-summary.json"
    archive = json.loads(gzip.decompress(archive_path.read_bytes()))
    summary = json.loads(summary_path.read_bytes())
    raws = summary["raw_sha256"]
    require(set(raws) == set(archive), "published archive names change")
    require(all(hash_bytes(archive[k].encode()) == v for k, v in raws.items()), "archive source receipt changed")
    archive = {k: json.loads(v) for k, v in archive.items()}
    selection = archive["scale-validation-selection"]
    common = archive["scale-input-lock"]
    common_sha = raws["scale-input-lock"]
    selection_sha = raws["scale-validation-selection"]
    require(selection["manifest_sha256"] == common_sha and selection["selected_common_step"] == STEP,
            "Checkpoint selection differs")
    cfg = json.loads((e164/"plan.json").read_bytes())
    source = json.loads((e164/"source-receipt.json").read_bytes())
    pinned_source = source["stack_tokenizer_file_pins"]["tokenizer.json"]
    require(common["tokenizer_sha256"] == pinned_source, "Historical PG-19 and LAMBADA tokenizer differ")
    fit_source_sha = "8150b4d0b9b4ccac25e89b18bc649d0464acdeb5e3afb93a16510bd3a807ca9c"
    replay_source_sha = "41e4387a505856b837cda9c3e32f9d0b06d1b041a03fcea8ccfdce5559f04f74"
    require(selection["source_sha256"] == replay_source_sha, "unknown corrected validation source")
    runtime = cfg["runtime"]
    saved = {}
    for seed in SEEDS:
        same_train_identity = []
        for arm in ARMS:
            key = f"{seed}-{arm}"
            fitkey, devkey, testkey = (f"scale-{subset}-{key}" for subset in ("fit", "validation", "test"))
            fit, valid, test = (archive[name] for name in (fitkey, devkey, testkey))
            identity = fit["identity"]
            expected = {"protocol": "kam-live-linear-scale-v1", "manifest_sha256": common_sha,
                        "source_sha256": fit_source_sha, "seed": seed, "arm": arm,
                        "layers": [7,15,23,31], "adapted_parameters": N_PARAMS, "width": 2048,
                        "batch": 2, "peak_lr": 2e-5, "kl": .5, "gpu": runtime["gpu"]}
            require(all(identity[k] == v for k,v in expected.items()), "selector fit provenance mismatch")
            require(fit["scored_train_tokens"] == 4_194_304 and fit["history"][-1]["step"] == STEP,
                    "Unexpected continuation geometry")
            require(identity["initial_checkpoint"] == common["checkpoint_pins"][key], "step-64 provenance mismatch")
            require(test["selection_sha256"] == selection_sha and
                    selection["validation_sha256"][devkey] == raws[devkey],
                    "selected policy validation or held receipt differs")
            for track in (test, valid):
                require(track["fit_sha256"] == raws[fitkey] and track["manifest_sha256"] == common_sha and
                        track["source_sha256"] == replay_source_sha and track["arm"] == arm and track["seed"] == seed,
                        "historical score isn't from same matched trained fit")
            snap = {
                k:test["results"][str(STEP)][k] for k in ("checkpoint_sha256","state_sha256")
            }
            require(snap == {k:valid["results"][str(STEP)][k] for k in snap} and
                    snap["checkpoint_sha256"] == fit["history"][-1]["checkpoint_sha256"],
                    "historical checkpoint content was not reproduced")
            same_train_identity.append({k:identity[k] for k in ("exposure_sha256","matches_prior_exposure",
                                           "layers","adapted_parameters","width","batch","peak_lr","kl","torch","cuda")})
            saved[key] = {"checkpoint": f"scale-adapter-{key}-1024.pt", **snap,
                          "fit_identity": identity, "training_sha256": raws[fitkey],
                          "validation_sha256": raws[devkey], "test_sha256": raws[testkey]}
        require(same_train_identity[0] == same_train_identity[1], "hard and soft exposure diverged")
    base_tag = "0-untouched-pretrained"
    orig_seal = json.loads((previous/"score-seal.json").read_bytes())
    term = json.loads((previous/"terminal.json").read_bytes())
    require(orig_seal["runtime"] == runtime and orig_seal["native_wire_sha256"] == source["held_wire_sha256"] and
            orig_seal["source_receipt_sha256"] == hash_file(e164/"source-receipt.json") and
            orig_seal["plan_sha256"] == hash_file(e164/"plan.json") and
            term["score_seal_sha256"] == hash_file(previous/"score-seal.json") and term["status"] == "sealed-complete",
            "LAMBADA predecessor receipts changed")
    old_reader = e164/"kam_pretrained_adapters.py"
    new_reader = dest/"kam_pretrained_adapters.py"
    require(ast_equal(old_reader,new_reader,{"AdapterStack","load_model","mixed_precision"}),
            "E164 unhooked reader cannot be reused")
    require(hash_file(e164/"kam_adapter_preservation.py") == hash_file(dest/"kam_adapter_preservation.py"),
            "Base model registry changed")
    value = {"study": "kam-e170-lambada-live-selector-v1", "historical_outcome_archive_sha256": hash_file(archive_path),
             "historical_summary_sha256": hash_file(summary_path), "selected_checkpoint": STEP,
             "scale_input_lock_sha256": common_sha, "scale_selection_sha256": selection_sha,
             "pg19_training_archive_relative_path": "kam_live_selector_scale_nov30_v1/pg19",
             "checkpoints": saved, "untouched_e164_reuse": {
                 "historical_job": 53731697, "tag": base_tag, "score_seal_sha256": hash_file(previous/"score-seal.json"),
                 "terminal_sha256": hash_file(previous/"terminal.json"),
                 "timing_admission_sha256": orig_seal["timing_admission_sha256"],
                 "raw_untouched_sha256": orig_seal["raw_score_sha256"][base_tag],
                 "source_receipt_sha256": orig_seal["source_receipt_sha256"],
                 "prior_plan_sha256": orig_seal["plan_sha256"],
                 "geometry_source_sha256": hash_file(e164/"geometry.py"),
                 "common_source_sha256": hash_file(e164/"common.py"),
                 "legacy_base_loader_declarations_ast_identical": True,
                 "legacy_base_registry_sha256": hash_file(e164/"kam_adapter_preservation.py"),
                 "historical_mode_same_exact_scoring": ["full","local"],
             }}
    (dest/"selector-pins.json").write_text(json.dumps(value, indent=2, sort_keys=True)+"\n")
    print(hash_file(dest/"selector-pins.json"))


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    for argument in ("repo", "e164", "previous", "dest"):
        p.add_argument("--"+argument,type=Path,required=True)
    a = p.parse_args()
    freeze(a.repo,a.e164,a.previous,a.dest)
