"""Admit only the predeclared follow-up states after a verified fresh source result."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

from component_statistics import BANDS, SEEDS, STATES, require


FRESH_PROTOCOL = "c9386aba4adb9624bb73463c9a2fef30c5b73341438530c6db5af6502d943b98"
PROSPECT = "a90fc36bef51b5dccfc6394166e95cd0a56637ff4f7671357b8f91addf31f1aa"
FRESH_STUDY = "kam-nq-fresh-source-span-confirmation-result-v1"
STUDY = "kam-nq-source-bank-component-branch-v1"
PIN = re.compile(r"[0-9a-f]{64}")
ARCHITECTURE = ("late_silu_minus_linear_specificity", "specificity_learning_interaction")


def read_exact(path, pin):
    require(type(pin) is str and PIN.fullmatch(pin), "independent SHA-256 is required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "ordinary sealed artifact required")
        result = stream.read()
    require(sha256(result).hexdigest() == pin, "sealed artifact bytes differ")
    return result


def admit(result):
    require(result["study"] == FRESH_STUDY and result["protocol_sha256"] == FRESH_PROTOCOL
            and result["role_scope"] == "provisional_known_overlap_only"
            and result["model_state_roster"] == {"seeds": list(SEEDS), "arms": ["top4-linear", "top4-silu"], "ages": [64, 256]}
            and result["first_passing_prefix"] in (6, 12, 24)
            and result["embedding_union_full_words_exact"] is True
            and result["engineering_and_confirmation_ids_disjoint"] is True
            and result["geometry_filter_used"] is result["source_rows_or_individual_outcomes_exported"] is False,
            "the sealed fresh native result or exact replay controls differ")
    for role, count in (("engineering", 8), ("confirmation", 48)):
        details = result["source_roles"][role]
        require(details["articles"] == 2 * count and details["articles_by_width"] == dict.fromkeys(BANDS, count)
                and result[f"{role}_replay_article_state_pairs"] == 2 * count * 12
                and result["embedding_union_likelihood_checks"][role] == 2 * count * 12 * 2,
                "the complete fixed two-band source roles are required")
    for key in ("source_receipt_sha256", "engineering_roster_sha256", "fit_authority_sha256"):
        require(type(result[key]) is str and PIN.fullmatch(result[key]), "a required lineage pin is missing")
    roles = result["materialization_sha256_by_role"]
    require(set(roles) == {"engineering", "confirmation"} and len(set(roles.values())) == 2
            and all(type(pin) is str and PIN.fullmatch(pin) for pin in roles.values()), "source roles must stay sealed")
    decision = result["decision"]
    requested = decision["architecture_contrasts"]
    require(set(requested) == set(ARCHITECTURE)
            and all(type(requested[key]["gain_supported"]) is bool for key in ARCHITECTURE),
            "both prespecified architecture comparisons must be recorded")
    require(decision["source_transport_replicated"] is True and decision["focal_stock_gate_passed"] is True
            and decision["focal_witness_robust_positive"] is True and decision["focal_specificity_robust_positive"] is True,
            "the prospective source-bank trial closes when fresh focal transport fails")
    late, learning = (requested[key]["gain_supported"] for key in ARCHITECTURE)
    return "both_ages" if learning else "late" if late else "focal"


def seal(prospect_path, outcome_path, outcome_pin):
    read_exact(prospect_path, PROSPECT)
    record = json.loads(read_exact(outcome_path, outcome_pin))
    branch = admit(record)
    return {"study": STUDY, "conditional_intervention_only": True, "component_prospect_sha256": PROSPECT,
            "fresh_predecessor_protocol_sha256": FRESH_PROTOCOL, "fresh_predecessor_result_sha256": outcome_pin,
            "selected_branch": branch, "fit_seeds": list(SEEDS), "geometry_model_states": STATES[branch],
            "source_receipt_sha256": record["source_receipt_sha256"],
            "materialization_sha256_by_role": record["materialization_sha256_by_role"],
            "previous_engineering_roster_sha256": record["engineering_roster_sha256"],
            "fit_authority_sha256": record["fit_authority_sha256"],
            "new_role_or_checkpoint_selection_performed": False, "component_outcomes_opened": False}


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("prospect", "fresh-result", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--fresh-result-sha256", required=True)
    args = cli.parse_args()
    info = args.out.parent.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0,
            "new ordinary owner-only output directory required")
    record = seal(args.prospect, args.fresh_result, args.fresh_result_sha256)
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    print(sha256(raw).hexdigest(), args.out.name)


if __name__ == "__main__":
    main()
