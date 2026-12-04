"""Synthetic role and parity replay using the real archived public source modules."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import owner_profiles as owner


def write(path, value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def authority_setup(repo, target):
    root = repo / "scripts/replay_inputs"
    hot = root / "hotpot_neighbor_recurrence"
    wiki = root / "twowiki_neighbor_replication"
    files = {
        "hotpot-strain.md": hot / "metric_strain/PROSPECT.md",
        "twowiki-strain.md": wiki / "metric_strain/PROTOCOL.md",
        "hotpot-recurrence.safe.json": hot / "recurrence.safe.json",
        "twowiki-recurrence.safe.json": wiki / "recurrence.safe.json",
        "metric_strain.py": hot / "metric_strain/metric_strain.py",
        "grade_metric_strain.py": hot / "metric_strain/grade_metric_strain.py",
        "grade_twowiki_strain.py": wiki / "metric_strain/grade_twowiki_strain.py",
    }
    target.mkdir(mode=0o700)
    for name, original in files.items():
        copyfile(original, target / name)


def archive_setup(source, target):
    target.mkdir(mode=0o700)
    copyfile(source / "SOURCE.sha256", target / "SOURCE.sha256")
    for item in source.glob("*.py"):
        copyfile(item, target / item.name)
    return target / "projection-fixture"


def invented(rng, count, linked):
    strata = np.r_[np.zeros(linked, dtype=np.uint8), np.ones(count - linked, dtype=np.uint8)]
    rng.shuffle(strata)
    profiles = rng.uniform(.2, .79, size=(3, 2, 4, count, 32))
    return profiles, strata


def expect_value_error(call, why):
    try:
        call()
    except ValueError:
        return
    raise AssertionError(why)


def run(repo, hot_source, wiki_source):
    with TemporaryDirectory(prefix="kam-h0-generated-") as temporary:
        temp = Path(temporary)
        authority = temp / "authority"
        authority_setup(repo, authority)
        hot_dir = archive_setup(hot_source, temp / "generated-hotpot-source")
        wiki_dir = archive_setup(wiki_source, temp / "generated-twowiki-source")
        rng = np.random.default_rng(901293)
        hot, hstrata = invented(rng, 138, 68)
        wiki, wstrata = invented(rng, 167, 19)
        paths = [authority / "metric_strain.py", authority / "grade_metric_strain.py",
                 wiki_dir.parent / "native_contract.py", wiki_dir.parent / "project_twowiki_profiles.py",
                 authority / "grade_twowiki_strain.py"]
        with owner.exact_modules(tuple(owner.signed_source(path) for path in paths)) as modules:
            base = modules["metric_strain"]
            old_hot = modules["grade_metric_strain"]
            old_wiki = modules["grade_twowiki_strain"]
            hot_archive = old_hot.projector(hot_dir.parent)
            hot_pin = hot_archive.save_projection(hot_dir, {}, hot, hstrata)
            projector = old_wiki.projection
            meta = {**projector.public_metadata(owner.WIKI_PROJECTION_PROTOCOL),
                    "maximum_absolute_archived_mean_auc_error": 0.0}
            wiki_pin = projector.save_projection(wiki_dir, meta, wiki, wstrata)
            hot_result = base.analyze(hot, hstrata, seeds=base.SEEDS, arms=base.ARMS, ages=base.AGES)
            wiki_result = old_wiki.analyze(wiki, wstrata)

        rec = authority / "twowiki-recurrence.safe.json"
        public = json.loads(rec.read_bytes())
        public["projection_receipt_sha256"] = wiki_pin
        wiki_recurrence_pin = write(rec, public)
        hot_result.update(owner_projection_safe_sha256=hot_pin, owner_projection_stage_sha256=owner.HOT_STAGE,
                          prior_recurrence_safe_sha256=owner.HOT_RECURRENCE, protocol_sha256=owner.HOT_PROTOCOL)
        wiki_result.update(projection_receipt_sha256=wiki_pin, prior_recurrence_sha256=wiki_recurrence_pin,
                            protocol_sha256=owner.WIKI_PROTOCOL)
        hot_strain_pin = write(authority / "hotpot-strain.safe.json", hot_result)
        wiki_strain_pin = write(authority / "twowiki-strain.safe.json", wiki_result)
        pins = dict(HOT_PROJECTION=hot_pin, WIKI_PROJECTION=wiki_pin, HOT_STRAIN=hot_strain_pin,
                    WIKI_STRAIN=wiki_strain_pin, WIKI_RECURRENCE=wiki_recurrence_pin)
        with patch.multiple(owner, **pins):
            panels = owner.load_frozen_profiles(hot_dir, wiki_dir, authority)
            assert np.array_equal(panels["hotpot"].profiles, hot)
            assert np.array_equal(panels["twowiki"].profiles, wiki[..., wstrata == 1, :])
            assert panels["hotpot"].safe_scope()["fold_sizes"] == [69, 69]
            assert panels["twowiki"].safe_scope()["fold_sizes"] == [74, 74]
            for name, panel in panels.items():
                arr = hot_result if name == "hotpot" else wiki_result
                for fold in range(2):
                    old, new, scale, err = owner.held_geometry(panel, 2, 1, 2, fold)
                    archived = arr["by_fit"]["731221"]["arms"]["top4-silu"]["192-256"]["folds"][fold]
                    assert scale == archived["scale_fitted_on_opposite_fold"]
                    assert err == archived["held_max_pair_residual_absolute"]
                    assert panel.per_fold_held_strain[2, 1, 2, fold] == archived["held_strain"]
                    assert np.array_equal(old, old.T) and np.array_equal(new, new.T)
                    assert not panel.profiles.flags.writeable and not panel.scales.flags.writeable
            hot_result["by_fit"]["731221"]["arms"]["top4-silu"]["192-256"]["folds"][1]["held_strain"] += .001
            edited_pin = write(authority / "hotpot-strain.safe.json", hot_result)
            with patch.object(owner, "HOT_STRAIN", edited_pin):
                expect_value_error(lambda: owner.load_frozen_profiles(hot_dir, wiki_dir, authority),
                                   "a signed but numerically false old strain aggregate was admitted")
            with patch.object(owner, "HOT_STRAIN", edited_pin):
                payload = authority / "twowiki-strain.md"
                payload.write_text("changed")
                expect_value_error(lambda: owner.load_frozen_profiles(hot_dir, wiki_dir, authority),
                                   "a changed public protocol was admitted")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("repo", "hotpot-source", "twowiki-source"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    options = parser.parse_args()
    run(options.repo, options.hotpot_source, options.twowiki_source)
    print("Invented two-projection replay, signed authorities, old fold parity, and mutation tests passed.")
