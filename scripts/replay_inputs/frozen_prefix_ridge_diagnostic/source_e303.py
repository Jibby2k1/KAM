"""Authenticate E290 and enforce exact supervised-row and whole-episode custody."""

from pathlib import Path

import numpy as np

import run_e290 as e290
from adaptive_readout import COEFFICIENT_PRIOR, FEATURES, LEVELS, ROLE_PARAMETERS
from evaluate_e290 import completed, competence

HERE = Path(__file__).resolve().parent
LOCK = HERE / "LOCK_E303.json"
LOCK_PIN = "e051cbb0e4419afdf3e28e93513b4c963455b979efaed77e18418baeba9675a9"
CANARY = HERE / "inherited-cuda-canary.json"
DEVELOPMENT = HERE / "inherited-development-seal.json"
STUDY = "kam-e303-generated-held-closed-prefix-ridge-diagnostic-v1"
ALPHABET_SIZE = 16 * LEVELS**FEATURES
EXACT_ROLE_SETTINGS = {
    "calibration": {"seed": 303101, "domain": "e303-generated-calibration"},
    "assessment": {"seed": 303127, "domain": "e303-generated-assessment"},
}


def authority():
    need, read, digest = e290.need, e290.read, e290.digest
    need(digest(LOCK) == LOCK_PIN, "E303 lock changed")
    lock = read(LOCK)
    parents = {"E290_STAGE.sha256": "e290_manifest_sha256", "PROSPECTIVE_E303.md": "prospective_sha256",
               CANARY.name: "e290_l4_canary_sha256", DEVELOPMENT.name: "e290_failed_development_sha256"}
    for path, key in parents.items():
        need(digest(HERE / path) == lock[key], "digest differs for " + path)
    for line in (HERE / "E290_STAGE.sha256").read_text().splitlines():
        pin, name = line.split(maxsplit=1)
        need(digest(HERE / name) == pin, "inherited E290 source differs for " + name)
    p = e290.plan(lock["e290_lock_sha256"])
    known = e290.use_canary(p, CANARY, lock["e290_l4_canary_sha256"])
    d = read(DEVELOPMENT)
    need(d["study"] == p["study"] and d["lock_sha256"] == e290.LOCK_PIN
         and d["canary_sha256"] == lock["e290_l4_canary_sha256"]
         and d["held_roles_opened"] is False and d["complete_fits"] == 20
         and d["fixed_terminal_updates"] == p["fit_updates"]
         and d["analytic_normalizer"] == e290.normalizer()
         and d["analysis_source_sha256"] == digest(HERE / "evaluate_e290.py")
         and d["competence"]["passed"] is False and d["competence"]["passing_same_paired_seed_count"] == 0
         and set(d["competence"]["by_seed"]) == set(map(str, p["paired_seeds"]))
         and all(k["K4_gain"] < 0 and k["dot_gain"] < 0 for k in d["competence"]["by_seed"].values()),
         "E303 requires the exact held-closed E290 failure")
    need(lock["study"] == STUDY and lock["fresh_roles"] == EXACT_ROLE_SETTINGS
         and len({v["seed"] for v in lock["fresh_roles"].values()}) == 2
         and {v["seed"] for v in lock["fresh_roles"].values()}.isdisjoint(
             {*p["paired_seeds"], p["development_seed"], p["held_seed"], p["generated_canary_seed"]})
         and lock["episodes_per_role"] == 384 and p["episode_length"] == 24 and p["batch_episodes"] == 12
         and ROLE_PARAMETERS["validation"] == ROLE_PARAMETERS["fit"] == ROLE_PARAMETERS["generated_fixture"] == (.5, .25)
         and COEFFICIENT_PRIOR == (.70, -.40, .30, -.25)
         and lock["ridge_grid"] == ["0.03125", "0.0625", "0.125", "0.25", "0.5", "1", "2", "4", "16", "inf"]
         and lock["base_lambda"] == "0.25" and lock["bootstrap"] == {"draws": 8192, "seed": 303151}
         and lock["limits"]["peak_cuda_reserved_bytes"] == p["runtime"]["max_cuda_allocator_bytes"],
         "frozen E303 law, sample or diagnostic choices changed")
    return lock, p, known, d


def authenticated_fits(lock, p, development, work):
    rows, pins, _ = completed(p, work, CANARY, lock["e290_l4_canary_sha256"])
    e290.need(pins == development["terminal_pins"] and competence(p, rows) == development["competence"],
              "fitted terminal scope differs from sealed development")
    for seed, arm in e290.cases(p):
        row = rows[seed, arm]["terminal"]
        measured = development["per_fit_receipts"][f"{seed}-{arm}"]
        e290.need(row["development_curve"] == measured["development_curve"] and row["clocks"] == measured["clocks"]
                  and row["exact_logical_predictions"] == measured["exact_fit_predictions"]
                  and row["application_wall_s"] == measured["elapsed_wall_s"], "terminal history moved after development")
    return rows, pins


def bare_row_codes(x):
    a = np.asarray(x.detach().cpu(), dtype=np.int64).reshape(-1, 9)
    e290.need(np.all((0 <= a[:, :4]) & (a[:, :4] < 2))
              and np.all((2 <= a[:, 4:8]) & (a[:, 4:8] < 2 + LEVELS))
              and np.all(a[:, 8] == 2 + LEVELS), "unexpected E290 input alphabet")
    sign = a[:, :4] @ np.array([8, 4, 2, 1], dtype=np.int64)
    values = (a[:, 4:8] - 2) @ np.array([LEVELS**3, LEVELS**2, LEVELS, 1], dtype=np.int64)
    return sign * LEVELS**FEATURES + values


def full_row_codes(raw, y):
    word = np.asarray(y.detach().cpu(), dtype="<f4", order="C").reshape(-1).view("<u4")
    e290.need(len(raw) == len(word), "row and target exposure differ")
    return (raw.astype(np.uint64) << np.uint64(32)) | word.astype(np.uint64)


class PreviousRoles:
    """Keep wire identities local and export only counts and SHA commitments."""

    def __init__(self):
        self.supervised = np.empty(0, dtype=np.uint64)
        self.episodes = set()
        self.naked_seen = np.zeros(ALPHABET_SIZE, dtype=np.bool_)
        self.audit = {}
        self.total_rows = 0

    def admit(self, name, x, y, pin, *, new):
        raw = bare_row_codes(x)
        full = full_row_codes(raw, y)
        unique = np.unique(full)
        eps = e290.episode_ids(x)
        row_overlap = len(np.intersect1d(self.supervised, unique, assume_unique=True))
        episode_overlap = len(eps & self.episodes)
        bare_repeat = int(np.count_nonzero(self.naked_seen[raw]))
        e290.need(name not in self.audit and episode_overlap == 0, "unexpected prior exact episode overlap")
        if new:
            e290.need(row_overlap == 0 and len(unique) == len(full),
                      "fresh role has a repeated complete supervised row")
        self.audit[name] = {"wire_commitment": pin, "observations": len(full), "unique_complete_rows_within_role": len(unique),
                            "complete_row_overlap_with_prior_roles": row_overlap, "episode_overlap_with_prior_roles": episode_overlap,
                            "bare_input_rows_repeated_from_prior_roles": bare_repeat, "unique_bare_inputs_in_role": len(np.unique(raw))}
        self.supervised = np.union1d(self.supervised, unique)
        self.episodes.update(eps)
        self.naked_seen[raw] = True
        self.total_rows += len(full)
        return self.audit[name]

    def aggregate(self):
        return {"roles": self.audit.copy(), "distinct_complete_supervised_rows": len(self.supervised),
                "observations": self.total_rows, "distinct_input_episodes": len(self.episodes),
                "bare_input_alphabet_covered": int(self.naked_seen.sum()), "bare_alphabet_size": ALPHABET_SIZE,
                "complete_supervised_row_identity": "exact nine token values and target FP32 bits",
                "episode_identity": "exact ordered 24-row visible input wire"}


def known_prior(p, canary):
    previous = PreviousRoles()
    r = p["runtime"]
    entries = [
        ("E290-canary", p["generated_canary_seed"], "generated_fixture",
         (r["generated_warm_updates"] + r["generated_timed_updates"]) * p["batch_episodes"], canary["canary_tape"]),
        ("E290-development", p["development_seed"], "validation", p["development_episodes"], canary["source_receipt"]["development"]),
    ]
    entries += [(f"E290-fit-{seed}", seed, "fit", p["fit_updates"] * p["batch_episodes"],
                 canary["source_receipt"]["fit_by_seed"][str(seed)]) for seed in p["paired_seeds"]]
    for name, seed, role, count, expected in entries:
        x, y, _, pin = e290.source(p, seed, role, count)
        e290.need(pin == expected, "known generation does not replay pinned credentials")
        previous.admit(name, x, y, pin, new=False)
    expected_episodes = canary["source_receipt"]["all_fit_and_development_episode_ids_unique"] + canary["canary_tape"]["episodes"]
    e290.need(len(previous.episodes) == expected_episodes and previous.naked_seen.all(),
              "prior domain accounting or declared bare alphabet exhaustion changed")
    return previous


def new_source(lock, p, previous, name, *, calibration_seal=None):
    e290.need(name in EXACT_ROLE_SETTINGS and name not in previous.audit, "unregistered diagnostic domain")
    if name == "calibration":
        e290.need(calibration_seal is None and "assessment" not in previous.audit, "calibration must open first")
    else:
        e290.need("calibration" in previous.audit and calibration_seal is not None, "assessment requires sealed calibration")
        path, pin = calibration_seal
        e290.need(e290.digest(path) == pin, "calibration terminal digest changed")
        cut = e290.read(path)
        e290.need(cut["study"] == STUDY and cut["lock_sha256"] == LOCK_PIN
                  and cut["calibration_tape"] == previous.audit["calibration"]["wire_commitment"]
                  and cut["assessment_constructed"] is False and cut["weights_updated"] is False
                  and set(cut["selected_lambdas"]) == {"T1", "K4", "teacher", "raw"}
                  and all(v in lock["ridge_grid"] for v in cut["selected_lambdas"].values()),
                  "assessment release lacks fixed calibration selections")
    control = lock["fresh_roles"][name]
    domain = control["domain"]
    e290.need(domain not in ROLE_PARAMETERS, "overlapping generator role")
    ROLE_PARAMETERS[domain] = ROLE_PARAMETERS["validation"]
    try:
        x, y, teacher, pin = e290.source(p, control["seed"], domain, lock["episodes_per_role"])
    finally:
        del ROLE_PARAMETERS[domain]
    previous.admit(name, x, y, pin, new=True)
    return x, y, teacher, pin
