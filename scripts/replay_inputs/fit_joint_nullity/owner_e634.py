"""Verify the original E615/E620 fit ancestry and release width-derived null certificates only."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import os
from pathlib import Path
import sys
from time import monotonic

from capacity_e634 import certificate


HERE = Path(__file__).resolve().parent
E620_STAGE = "ddae0fd17e509a4dbd144f2c61b47ccd5a58b151cbb5eb6857e73db9cb3c2f67"
E620_SAFE = "e02fff96999a3cc278a33206a81f9fdea13564da0e034b2c01b75306f4d36966"
PROSPECT = "0dbbf9716e061f345cf5b02d27c49ad3d62c112867133d0f406336a484b75a93"
FILES = {"PROSPECTIVE_E634.md", "README.md", "capacity_e634.py", "fixture_e634.py",
         "owner_e634.py", "GENERATED.safe.json"}


def need(value, reason):
    if not value:
        raise ValueError("e634-" + reason)


def manifest(root, name, pin):
    data = (root / name).read_bytes()
    need(0 < len(data) < 20000 and sha256(data).hexdigest() == pin, "manifest")
    paths = {}
    for line in data.decode("ascii").splitlines():
        digest, name = line.split("  ")
        path = root / name
        need(path.parent == root and name not in paths and path.resolve(strict=True) == path
             and path.stat().st_size < 2 * 1024**2 and sha256(path.read_bytes()).hexdigest() == digest,
             "manifest-member")
        paths[name] = digest
    return paths


def run(args):
    started = monotonic()
    files = manifest(HERE, "E634_STAGE.sha256", args.stage_sha256)
    need(set(files) == FILES and files["PROSPECTIVE_E634.md"] == PROSPECT, "exact-study")
    need(args.e620_source.resolve(strict=True) == args.e620_source, "fixed-e620-source")
    parent_files = manifest(args.e620_source, "E620_STAGE.sha256", E620_STAGE)
    need("owner_e620.py" in parent_files and "fit-admission.safe.json" not in parent_files, "pure-parent-source")
    sys.path.insert(0, str(args.e620_source))
    e620 = import_module("owner_e620")
    need(Path(e620.__file__).resolve() == args.e620_source / "owner_e620.py", "exact-parent-module")
    old = e620.verified_e615(args.e615_source)
    core, owner = old.bind_e495(args.e495_source)
    safe = core.document(args.e620_safe, E620_SAFE, owner=False)
    reference = safe["reference"]
    need(safe["stage_sha256"] == E620_STAGE and safe["status"] == "all_matched_fit_arms_certified"
         and safe["tune_or_held_payload_opened"] is False, "exact-admitted-reference")
    need(reference["full_original_dimensions_certified"] == 384 and
         reference["query_chart_gram_eigen_bounds"][0] > 0 and
         reference["contrast_chart_gram_eigen_bounds"][0] > 0, "full-marginal-dimensions")
    aggregate, fit, proof = e620.authenticate(args, core, owner, old)
    _, _, _, _, query, banks = e620.numeric_source(args, core, owner, old, fit, proof, aggregate)
    need(query.shape == (470, 384) and len(banks) == 235, "exact-registered-fit-query-layout")
    result = certificate(tuple(map(len, banks)), 384, 384)
    need(result["complete_bank_rows"] == 11794 and result["endpoint_occurrences"] == 470,
         "exact-original-reference-count")
    peak = e620.t.rss()
    need(peak < 4 * 1024**3 and monotonic() - started <= 450, "bounded-census")
    output = core.path(args.output)
    need(not output.exists() and output.parent.stat().st_mode & 0o077 == 0 and
         output.parent.stat().st_uid == os.geteuid(), "fresh-private-output")
    return core.release(output, {}, "joint-nullity.safe.json", {
        "study": "kam-e634-fit-joint-nullity-v1", "status": "geometry-count-verified",
        "stage_sha256": args.stage_sha256, "protocol_sha256": PROSPECT,
        "e620_fit_admission_sha256": E620_SAFE, "e615_reference_sha256": e620.E615_AGG,
        "labels_tune_held_model_or_fitted_matrices_opened": False,
        "source_vectors_width_sequence_or_scores_emitted": False,
        "certified_both_marginal_ranks": [384, 384],
        "peak_rss_bytes": peak, "wall_seconds": monotonic() - started, **result})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256", required=True)
    for key in ("e620-source", "e620-safe", "e615-source", "e615-aggregate", "e495-source",
                "e495-proof", "e495-fit", "parents", "e450-handoff", "fit-tokens", "fit-features", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    try:
        print(run(parser.parse_args()))
    except (OSError, ValueError, AttributeError, KeyError, RuntimeError, ImportError, TypeError):
        raise SystemExit("e634-exact-source-or-geometry-stop") from None
