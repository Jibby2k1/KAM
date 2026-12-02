"""Recheck E176 count-only source receipts and optionally rerun generated CPU fixtures."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
QUAL = ROOT / "qualification"
REUSE = ROOT / "validation-reuse"
RUNNER = ROOT / "runner-fixture"
STRICT = QUAL / "anchor-cpu-audit-53738637.json"
EXTENSION = REUSE / "actual-dev-validation-audit-53739773.json"
EXPECTED_OVERLAPS = {"old_code_development×code-validation": 1,
                     "old_wiki_development×wiki-validation": 10}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def execute(script, *arguments, search=()):
    env = os.environ.copy()
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}.items():
        env[key] = value
    added = [str(p) for p in search]
    existing = env.get("PYTHONPATH")
    if existing:
        added.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(added)
    subprocess.run([sys.executable, "-B", str(script), *map(str,arguments)], cwd=ROOT, env=env, check=True)


def verify_receipts(output):
    provenance = read(ROOT / "provenance.json")
    for name, pin in provenance["artifact_pins"].items():
        require(digest(ROOT/name) == pin, "Unexpected committed artifact " + name)
    strict, extension = read(STRICT), read(EXTENSION)
    require(strict["all_513_token_overlaps_found_by_panel_and_tape"] == EXPECTED_OVERLAPS
            and strict["anchor_tape_audit_passed"] is False
            and strict["old_anchor_document_family_audit_passed"] is True
            and strict["models_or_outcomes_opened"] is False
            and strict["raw_identifiers_or_tokens_exported"] is False,
            "Original strict source decision mismatches")
    require(sum(strict["prospective_rows_checked"].values()) == 464
            and len(strict["historical_tape_token_counts"]) == 9,
            "Original registered source denominator differs")
    require(extension["permitted_original_validation_development_matches"] == EXPECTED_OVERLAPS
            and extension["other_prospective_historical_token_overlap_count"] == 0
            and extension["original_held_document_family_guard_passed"] is True
            and extension["no_model_outcomes_or_weights_read"] is True
            and extension["raw_document_positions_or_rows_exported"] is False,
            "Scoped validation reuse differs")
    require(extension["strict_original_audit_sha256"] == digest(STRICT)
            and extension["preadmission_data_seal_sha256"] == digest(QUAL/"data-seal.json")
            and extension["original_anchor_manifest_sha256"] == strict["anchor_token_manifest_sha256"],
            "Source receipt chain differs")
    guards = strict["old_native_archive_document_verification"]
    require(guards["archive_document_counts"]["code-validation"] == 297
            and guards["code_validation_docs_without_exact_repository_resolution"] == 0
            and not guards["family_or_normalized_collisions"], "Original held-family guard differs")
    archives = extension["exact_archive_scope_and_document_bindings"]
    for domain, exact in (("wiki",10),("code",1)):
        result = archives[domain]
        require(result["complete_tape_tokens"] == strict["historical_tape_token_counts"][domain+"-validation"] == 80_000
                and result["same_exact_source_matches"] == exact and result["tape_reproduced_bitwise"] is True,
                "Complete bitwise validation tape check differs")
    execute(REUSE/"finalize_reuse.py", "--original-source", QUAL/"data-seal.json",
            "--original-audit", STRICT, "--extension", EXTENSION, "--extension-sha", digest(EXTENSION),
            "--output", output)
    require(output.read_bytes() == (ROOT/"admitted-data-seal.json").read_bytes(),
            "Final source seal did not reproduce byte for byte")
    require(read(output)["panels"] == read(QUAL/"data-seal.json")["panels"], "Source panel commitment changed")
    for name, pin in read(RUNNER/"audit-receipt.json")["source_sha256"].items():
        require(digest(RUNNER/name) == pin, "Numerical fixture source mismatch " + name)


def generated(scratch):
    execute(QUAL/"anchor_checker_fixture.py")
    fixture = REUSE/"reuse_fixture.py"
    old = 'Path("/private/tmp/kam-dec01/native_matched_acquisition_e176/anchor-cpu-audit-53738637.json")'
    text = fixture.read_text()
    require(text.count(old) == 1, "Generated reuse fixture source path hook changed")
    localized = scratch/"reuse_fixture.py"
    localized.write_text(text.replace(old, f"Path({str(STRICT)!r})"))
    reuse_replay = scratch/"generated-fixture.json"
    execute(localized, "--out", reuse_replay, search=[REUSE])
    require(reuse_replay.read_bytes() == (REUSE/"generated-fixture.json").read_bytes(),
            "Generated strict-and-reuse fixtures did not reproduce")
    src = RUNNER/"source_repo"
    execute(RUNNER/"fixture.py", search=[RUNNER, src/"scripts", src])
    cloned_audit = scratch/"audit.py"
    copyfile(RUNNER/"audit.py", cloned_audit)
    execute(cloned_audit, search=[RUNNER, src/"scripts", src])
    actual, expected = read(scratch/"audit-receipt.json"), read(RUNNER/"audit-receipt.json")
    require(set(actual) == set(expected), "Independent numerical fixture schema changed")
    for key, value in expected.items():
        if key == "independent_group_draw_bootstrap_matches":
            for name, interval in value.items():
                require(all(abs(a-b) <= 1e-12 for a,b in zip(actual[key][name], interval,strict=True)),
                        "Independent generated crossed draw interval changed " + name)
        else:
            require(actual[key] == value, "Independent generated runner check changed " + key)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--generated", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="e176-qualification-verify-") as name:
        scratch = Path(name)
        verify_receipts(scratch/"admitted-data-seal.json")
        if args.generated:
            generated(scratch)
    print("E176 immutable source stop, scoped reuse, and admission commitments verified.")
