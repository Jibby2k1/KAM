"""Authenticate the verified recurrence and owner-derived profiles, releasing aggregate strain."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import sys
from tempfile import NamedTemporaryFile
from types import ModuleType

import metric_strain as analysis


PROTOCOL_SHA256 = "d9b0eef80d7f6b41d4beb950d92e76f91e05d02421054af59e0a7e184f1e95c3"
RECURRENCE_SHA256 = "a50b129c0f4f40aa7c33f4563252bf356097aab5946b9f18e856d39c28ae61e7"
RECURRENCE_PROTOCOL_SHA256 = "229ff22c82840689b22a8d552b53852974cc5f54ef60f933a079f71b13ef9d87"
PROJECTION_SHA256 = "3a36024797933a0dd75af52d33fc86f2ba26d4517b427ea3be5d1a0235536e31"
PROJECTOR_STAGE_SHA256 = "15bf5820e4aeeea8fcb59b7240a5ccf466fe6b700da1b23bf280af1dc73822c8"
RECURRENCE_STUDY = "kam-hotpot-archived-top4-neighbor-recurrence-numerics-v1"
MODULES = ("native_contract", "tag_hotpot_evidence", "qualify_evidence_token_masks", "reduce_development_geometry",
           "roster_projection", "project_native_profiles")
require = analysis.require


def signed(path, digest):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "expected a sealed ordinary authority file")
        payload = stream.read()
    require(sha256(payload).hexdigest() == digest, "independently pinned authority bytes differ")
    return payload


def prior_recurrence(path):
    value = json.loads(signed(path, RECURRENCE_SHA256))
    expected = {
        "study": RECURRENCE_STUDY, "scope": "archived_hotpotqa_development", "protocol_sha256": RECURRENCE_PROTOCOL_SHA256,
        "projection_receipt_sha256": PROJECTION_SHA256, "families": analysis.FAMILIES,
        "cohort_families": dict(zip(analysis.COHORTS, analysis.COHORT_SIZES, strict=True)),
        "coordinates_per_family": analysis.DIMENSIONS, "fit_seeds": list(analysis.SEEDS), "arms": list(analysis.ARMS),
        "ages": list(analysis.AGES), "native_outcomes_opened": False, "individual_family_values_exported": False,
        "new_inference_run": False,
    }
    require(type(value) is dict and all(type(value.get(key)) is type(item) and value[key] == item for key, item in expected.items()),
            "canonical recurrence links or role roster changed")


def projector(stage):
    """Execute the exact archived loader dependency closure from authenticated source bytes."""
    manifest = signed(stage / "SOURCE.sha256", PROJECTOR_STAGE_SHA256)
    pins = {filename: pin for pin, filename in (line.split("  ") for line in manifest.decode("ascii").splitlines())}
    sources = {name: (stage / f"{name}.py", signed(stage / f"{name}.py", pins[f"{name}.py"])) for name in MODULES}
    known_before = {name: sys.modules.get(name) for name in MODULES}
    loaded = {}
    try:
        for name, (path, raw) in sources.items():
            module = ModuleType(name)
            module.__file__ = str(path)
            sys.modules[name] = module
            exec(compile(raw, str(path), "exec"), module.__dict__)
            loaded[name] = module
    finally:
        for name in MODULES:
            if known_before[name] is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = known_before[name]
    return loaded["project_native_profiles"]


def reduce(projection_dir, recurrence_path, protocol_path):
    signed(protocol_path, PROTOCOL_SHA256)
    prior_recurrence(recurrence_path)
    loader = projector(projection_dir.parent)
    profiles, strata = loader.load_projection(projection_dir, PROJECTION_SHA256)
    result = analysis.analyze(profiles, strata, seeds=loader.SEEDS, arms=loader.ARMS, ages=loader.AGES)
    return {**result, "scope": "archived_hotpotqa_development_secondary_post_recurrence",
            "protocol_sha256": PROTOCOL_SHA256, "prior_recurrence_safe_sha256": RECURRENCE_SHA256,
            "prior_recurrence_protocol_sha256": RECURRENCE_PROTOCOL_SHA256,
            "owner_projection_safe_sha256": PROJECTION_SHA256, "owner_projection_stage_sha256": PROJECTOR_STAGE_SHA256,
            "native_outcomes_opened": False, "raw_score_tapes_opened": False, "family_profiles_exported": False,
            "pairwise_distances_exported": False, "family_identifiers_exported": False, "new_inference_run": False,
            "independent_articles_established": False}


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("projection", "recurrence", "protocol", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    args = cli.parse_args()
    output_directory = args.out.parent.resolve()
    require(not output_directory.is_relative_to(args.projection.parent.resolve()),
            "release directory must be separate from the archived projection stage")
    info = args.out.parent.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "an owner-only ordinary release directory is required")
    require(not os.path.lexists(args.out), "do not overwrite an existing aggregate")
    result = reduce(args.projection, args.recurrence, args.protocol)
    payload = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with NamedTemporaryFile(prefix=".metric-strain-", dir=args.out.parent) as draft:
        draft.write(payload)
        draft.flush()
        os.fsync(draft.fileno())
        os.link(draft.name, args.out)
    print(f"{sha256(payload).hexdigest()}  {args.out.name}", flush=True)


if __name__ == "__main__":
    main()
