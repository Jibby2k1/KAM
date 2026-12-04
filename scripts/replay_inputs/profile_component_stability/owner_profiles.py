"""Read once from the frozen profile projections and replay their old strain authority."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isclose, isfinite
import os
from pathlib import Path
import stat
import sys
from types import ModuleType

import numpy as np


HOT_STAGE = "15bf5820e4aeeea8fcb59b7240a5ccf466fe6b700da1b23bf280af1dc73822c8"
WIKI_STAGE = "da9182b112e81753b03dc9fea4868de5c9f19129ee4c1acd2abf94acc7e89913"
HOT_PROJECTION = "3a36024797933a0dd75af52d33fc86f2ba26d4517b427ea3be5d1a0235536e31"
WIKI_PROJECTION = "05e0cfbc34dd32225f3860732e3a630ad7d4025ce219e0f250e24ce8fec858ea"
HOT_RECURRENCE = "a50b129c0f4f40aa7c33f4563252bf356097aab5946b9f18e856d39c28ae61e7"
WIKI_RECURRENCE = "d87b6495e8148a0f437cfd19e53ad02037be58f69717d077b8e28f38e870b606"
HOT_STRAIN = "88f10e4c1e1446f29d4e8ccd5dac081020cfc53de68d2537dc5d23f5eeba5232"
WIKI_STRAIN = "c8e1ecd71b9d043992711e30e22c34d68a73b781c5edb11a2282f6f3b294d752"
HOT_PROTOCOL = "d9b0eef80d7f6b41d4beb950d92e76f91e05d02421054af59e0a7e184f1e95c3"
WIKI_PROTOCOL = "33d14e643f9d33a478f35a8fa7bfdaa71e04bd04de051c4b042a708c5e24f874"
WIKI_PROJECTION_PROTOCOL = "1bafe747ce5b9e3c989477d66efeac97442f5fb1aed3006ebef982a23dd3ce8c"
CODE_PINS = {
    "metric_strain": "9443a1c16e159175181a0be371ccc2b38ccda3d8b71d7079e6e6b65b97ff4cf2",
    "grade_metric_strain": "31f168b8b3dfb5afef5b44f4436a554e291bf3be47624922bfe8dcb3ebec7f2a",
    "grade_twowiki_strain": "de4389196ca0294da2409cb527c764b03f2f96a6a96a6aa9eb714f784c6eadb4",
    "native_contract": "70b68f0eaa5ea20df3fb9c67154b4a080a1963a9f3c70ad855d8298d937507e9",
    "project_twowiki_profiles": "c4a70913800119a21ecfd8957f7eca281ad553e73d321688c6ab86b3185f1c0f",
}
REL_TOLERANCE = 5e-14
ABS_TOLERANCE = 5e-15


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def signed(path, expected):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        require(stat.S_ISREG(os.fstat(source.fileno()).st_mode), "expected an ordinary sealed authority file")
        data = source.read()
    require(sha256(data).hexdigest() == expected, f"authority SHA-256 differs for {Path(path).name}")
    return data


def signed_source(path):
    return path, signed(path, CODE_PINS[path.stem])


@contextmanager
def exact_modules(sources):
    """Import the pinned source code while preserving any of the caller's modules."""
    missing = object()
    originals = {path.stem: sys.modules.get(path.stem, missing) for path, _ in sources}
    modules = {}
    try:
        for path, data in sources:
            name = path.stem
            module = ModuleType(name)
            module.__file__ = str(path)
            sys.modules[name] = module
            exec(compile(data, str(path), "exec"), module.__dict__)
            modules[name] = module
        yield modules
    finally:
        for name, value in originals.items():
            if value is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def _parity(observed, expected, field):
    require(type(observed) is type(expected), f"old strain type differs at {field}")
    if isinstance(observed, dict):
        require(observed.keys() == expected.keys(), f"old strain schema differs at {field}")
        for key, value in observed.items():
            _parity(value, expected[key], f"{field}.{key}")
    elif isinstance(observed, list):
        require(len(observed) == len(expected), f"old strain list length differs at {field}")
        for i, (value, prior) in enumerate(zip(observed, expected, strict=True)):
            _parity(value, prior, f"{field}.{i}")
    elif isinstance(observed, float):
        require(isfinite(observed) and isfinite(expected)
                and isclose(observed, expected, rel_tol=REL_TOLERANCE, abs_tol=ABS_TOLERANCE),
                f"old strain aggregate differs at {field}")
    else:
        require(observed == expected, f"old strain value differs at {field}")


def _check_old_aggregate(recomputed, sealed):
    require(recomputed.keys() <= sealed.keys(), "published strain aggregate is incomplete")
    _parity(recomputed, {key: sealed[key] for key in recomputed}, "public strain receipt")


@dataclass(frozen=True)
class FrozenProfiles:
    scope: str
    profiles: np.ndarray = field(repr=False)
    strata: np.ndarray = field(repr=False)
    folds: tuple[np.ndarray, np.ndarray] = field(repr=False)
    scales: np.ndarray = field(repr=False)
    held_max_pair_errors: np.ndarray = field(repr=False)
    whole_motion_rms: np.ndarray = field(repr=False)
    pooled_held_strain: np.ndarray = field(repr=False)
    per_fold_held_strain: np.ndarray = field(repr=False)
    seeds: tuple[int, ...]
    arms: tuple[str, ...]
    ages: tuple[int, ...]
    projection_sha256: str
    prior_strain_sha256: str

    def safe_scope(self):
        counts = [len(fold) for fold in self.folds]
        return {"scope": self.scope, "families": self.profiles.shape[3], "coordinates_per_family": self.profiles.shape[4],
                "fold_sizes": counts, "fit_seeds": list(self.seeds), "arms": list(self.arms), "ages": list(self.ages),
                "owner_projection_safe_sha256": self.projection_sha256, "prior_strain_safe_sha256": self.prior_strain_sha256,
                "old_strain_aggregate_replayed": True}


def _freeze_panel(base, scope, profiles, strata, folds, prior, projection_pin, strain_pin):
    dimensions = (len(base.SEEDS), len(base.ARMS), len(base.TRANSITIONS), 2)
    scales, errors, strain = (np.empty(dimensions) for _ in range(3))
    motion, pooled = (np.empty(dimensions[:-1]) for _ in range(2))
    for seed_index, seed in enumerate(base.SEEDS):
        for arm_index, arm in enumerate(base.ARMS):
            recorded = prior["by_fit"][str(seed)]["arms"][arm]
            for time_index, transition in enumerate(base.TRANSITIONS):
                row = recorded[transition]
                motion[seed_index, arm_index, time_index] = row["motion"]["rms"]
                pooled[seed_index, arm_index, time_index] = row["pooled_held_strain"]
                for fold_idx, item in enumerate(row["folds"]):
                    require(item["held_fold"] == fold_idx and item["scale_fit_fold"] == 1 - fold_idx
                            and item["held_families"] == len(folds[fold_idx])
                            and item["scale_fit_families"] == len(folds[1 - fold_idx]),
                            "the archived opposite-fold scale alignment differs")
                    scales[seed_index, arm_index, time_index, fold_idx] = item["scale_fitted_on_opposite_fold"]
                    errors[seed_index, arm_index, time_index, fold_idx] = item["held_max_pair_residual_absolute"]
                    strain[seed_index, arm_index, time_index, fold_idx] = item["held_strain"]
    require(np.isfinite(scales).all() and np.all(scales > 0)
            and np.isfinite(errors).all() and np.all(errors >= 0), "old scales and error bounds must be usable")
    require(np.array_equal(np.sort(np.concatenate(folds)), np.arange(profiles.shape[3])),
            "the two old folds must cover each primary family exactly once")
    for array in (profiles, strata, *folds, scales, errors, motion, pooled, strain):
        array.setflags(write=False)
    return FrozenProfiles(scope, profiles, strata, folds, scales, errors, motion, pooled, strain,
                          base.SEEDS, base.ARMS, base.AGES, projection_pin, strain_pin)


def load_frozen_profiles(hotpot_projection: Path, twowiki_projection: Path, authority: Path):
    """Authenticate source, recurrence and prior strain, then load only two profile cubes."""
    hot_past = json.loads(signed(authority / "hotpot-strain.safe.json", HOT_STRAIN))
    wiki_past = json.loads(signed(authority / "twowiki-strain.safe.json", WIKI_STRAIN))
    signed(authority / "hotpot-strain.md", HOT_PROTOCOL)
    signed(authority / "twowiki-strain.md", WIKI_PROTOCOL)
    signed(hotpot_projection.parent / "SOURCE.sha256", HOT_STAGE)
    signed(twowiki_projection.parent / "SOURCE.sha256", WIKI_STAGE)

    wiki_recurrence = json.loads(signed(authority / "twowiki-recurrence.safe.json", WIKI_RECURRENCE))
    require(wiki_recurrence["projection_receipt_sha256"] == WIKI_PROJECTION
            and wiki_recurrence["protocol_sha256"] == WIKI_PROJECTION_PROTOCOL
            and wiki_recurrence["cohorts"]["unlinked"]["decision"]["status"] == "shared-stabilization-replicated",
            "the old independently frozen unlinked recurrence is required")
    require(hot_past["owner_projection_safe_sha256"] == HOT_PROJECTION
            and hot_past["owner_projection_stage_sha256"] == HOT_STAGE
            and hot_past["prior_recurrence_safe_sha256"] == HOT_RECURRENCE
            and hot_past["protocol_sha256"] == HOT_PROTOCOL
            and wiki_past["projection_receipt_sha256"] == WIKI_PROJECTION
            and wiki_past["prior_recurrence_sha256"] == WIKI_RECURRENCE
            and wiki_past["protocol_sha256"] == WIKI_PROTOCOL, "prior strain provenance differs")

    sources = tuple(signed_source(authority / f"{name}.py") for name in ("metric_strain", "grade_metric_strain"))
    wiki_sources = tuple(signed_source(twowiki_projection.parent / f"{name}.py")
                         for name in ("native_contract", "project_twowiki_profiles"))
    sources += wiki_sources + (signed_source(authority / "grade_twowiki_strain.py"),)
    with exact_modules(sources) as modules:
        base = modules["metric_strain"]
        hot_grade = modules["grade_metric_strain"]
        wiki_grade = modules["grade_twowiki_strain"]
        # Resolve the exact old projector dependency closure before opening its owner NPZ.
        hot_grade.prior_recurrence(authority / "hotpot-recurrence.safe.json")
        hot_loader = hot_grade.projector(hotpot_projection.parent)
        hot, hot_strata = hot_loader.load_projection(hotpot_projection, HOT_PROJECTION)
        archive_wiki, wiki_strata = wiki_grade.projection.load_projection(
            twowiki_projection, WIKI_PROJECTION, protocol_sha256=WIKI_PROJECTION_PROTOCOL,
        )
        _check_old_aggregate(base.analyze(hot, hot_strata, seeds=hot_loader.SEEDS, arms=hot_loader.ARMS,
                                          ages=hot_loader.AGES), hot_past)
        _check_old_aggregate(wiki_grade.analyze(archive_wiki, wiki_strata), wiki_past)

        unlinked = np.flatnonzero(wiki_strata == 1)
        rng = np.random.Generator(np.random.PCG64(wiki_grade.FOLD_SEED))
        wiki_folds = tuple(np.sort(fold) for fold in np.split(rng.permutation(wiki_grade.FAMILIES), 2))
        return {
            "hotpot": _freeze_panel(base, "archived_hotpotqa_development_68_linked_70_unlinked", hot, hot_strata,
                                    base.fixed_folds(hot_strata), hot_past, HOT_PROJECTION, HOT_STRAIN),
            "twowiki": _freeze_panel(base, "fixed_independent_2wiki_unlinked", archive_wiki[..., unlinked, :],
                                     wiki_strata[unlinked], wiki_folds, wiki_past, WIKI_PROJECTION, WIKI_STRAIN),
        }


def held_geometry(panel, fit_index, arm_index, transition_index, held_fold):
    """Assemble a single aligned pair of held distance matrices, for in-memory use."""
    held = panel.folds[held_fold]
    upper = np.triu_indices(len(held), k=1)

    def distance_matrix(profile):
        # Same operation order as the archived metric_strain.pair_distances.
        edges = np.sqrt(np.square(profile[upper[0]] - profile[upper[1]]).mean(axis=1))
        matrix = np.zeros((len(held), len(held)), dtype=np.float64)
        matrix[upper] = matrix[(upper[1], upper[0])] = edges
        return matrix

    earlier = distance_matrix(panel.profiles[fit_index, arm_index, transition_index, held])
    later = distance_matrix(panel.profiles[fit_index, arm_index, transition_index + 1, held])
    cell = (fit_index, arm_index, transition_index, held_fold)
    scale, prior_max = float(panel.scales[cell]), float(panel.held_max_pair_errors[cell])
    current_max = float(np.max(np.abs(later[upper] - scale * earlier[upper])))
    require(isclose(current_max, prior_max, rel_tol=REL_TOLERANCE, abs_tol=ABS_TOLERANCE),
            "represented held pair error differs from the archived opposite-fold value")
    return earlier, later, scale, prior_max
