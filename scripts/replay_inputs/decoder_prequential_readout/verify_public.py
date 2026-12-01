"""Verify the exact E163 study and reproduced source-scope decision."""
from hashlib import sha256
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
ALLOWED = {
    "PROTOCOL.md", "design.json", "experiment.py", "run.py", "README.md", "replay.py", "verify_public.py",
    "receipts/design-lock.json", "receipts/development-summary.json", "receipts/held-outcome.json",
    "receipts/independent-readback.json",
}
ORIGINAL = {
    "receipts/design-lock.json": "cf6e07d53582ebf51557624f3f2b775a0d3c7d60cda4bd279318e4e5a6c0b9e3",
    "receipts/held-outcome.json": "7644987a0ab6dda9bf337c54647925db9345ec906a3705b1481f557c57b4e842",
    "receipts/independent-readback.json": "499e01ef477b6dd5c309e9291cb7892f05498ccabaca6016e485394f9ab1ea59",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def load(path):
    return json.loads((ROOT / path).read_bytes())


def main():
    paths = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() or p.is_symlink()}
    require(paths == ALLOWED | {"SHA256SUMS"}, "unexpected package contents")
    require(all(not (ROOT / p).is_symlink() for p in paths), "unexpected package symlink")
    manifest = {}
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        pin, sep, name = row.partition("  ")
        require(sep and name in ALLOWED and name not in manifest, "checksum path mismatch")
        manifest[name] = pin
    require(set(manifest) == ALLOWED and all(digest(p) == sha for p, sha in manifest.items()),
            "package checksum mismatch")
    require(all(digest(p) == sha for p, sha in ORIGINAL.items()), "original checked source receipt mismatch")
    dev = load("receipts/development-summary.json")
    design = load("receipts/design-lock.json")
    result = load("receipts/held-outcome.json")
    proof = load("receipts/independent-readback.json")
    require("dev_episode_identities" not in dev and dev["episode_hashes_count"] == 96, "development identity leak or coverage mismatch")
    require(design["seal_before_development_or_held_generation"] and not dev["held_generated"],
            "split custody does not match the protocol")
    require(dev["source_commitments_sha256"] == design["commitments_sha256"]
            and all(digest(p) == sha for p, sha in design["commitments_sha256"].items()), "evaluator code seal mismatch")
    require(result["development_selection_sha256"] == proof["original_development_selection_sha256"]
            == dev["private_original_selection_sha256"], "held outcome source choice differs")
    require(proof["original_held_receipt_sha256"] == digest("receipts/held-outcome.json")
            and proof["all_non_clock_evaluated_fields_exact"] and proof["separate_held_process"],
            "independent held readback differs")
    require(dev["selected_shared_update"]["rate"] == 0.5 and dev["selected_shared_update"]["decay"] == 0.96
            and result["shared_update"] == dev["selected_shared_update"], "update settings differ")
    require(dev["fixtures"]["exact_bayes_enumeration_max_abs_probability_error"] <= 1e-12
            and dev["fixtures"]["same_shape_future_and_padding_perturbation_exact"]
            and dev["fixtures"]["predict_before_label_update_verified"], "causal or Bayes fixture missed")
    held, decision = result["held_episodes"], result["decision"]
    require({k: v["cohort"]["episodes"] for k, v in held.items()} == {"main": 192, "noise": 128, "late": 128},
            "held panels differ")
    require(not decision["passed"] and not proof["mechanistic_gate_passed"] and result["frozen_weights_preserved"],
            "source decision or checkpoint state differs")
    for key, min_delta in (("main", 0.044), ("noise", 0.038), ("late", 0.045)):
        primary = held[key]["contrasts"]["K1-route-online minus K1-dense-online"]["early_post_switch_expected_nll"]
        require(primary["delta"] >= min_delta and primary["ci95"][0] > 0 and primary["favorable_seeds"] == 0,
                "within-K1 direction differs from checked receipt")
    print("E163 package verified. The within-K1 route feature missed the preregistered promotion gate.")


if __name__ == "__main__":
    main()
