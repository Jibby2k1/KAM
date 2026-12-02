"""Report bare-stem connected-component sensitivity without the author answers."""
from argparse import ArgumentParser, Namespace
from pathlib import Path

from run_e371 import decode_role, get, MODELS, put, source_receipt


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("projection", "reference", "actions", "primary", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    original = get(args.projection / "source.safe.json",
                   "76ad8d5344fa8ea994af67678f6625700f0254790e5d2ea928026bc1173f048f")
    parent = args.projection / "owner-private"
    groups = get(parent / "grouping.owner.json", original["owner_grouping_sha256"])
    split = get(parent / "parity-roles.owner.json", original["owner_parity_roles_sha256"])
    primary = get(args.primary, "c95fca65437e62bcc7336c86d9e9fb259e0bc83bc9dbf6b92f9bc3f2dd32e619")
    sealed = get(args.actions, primary["actions_sha256"])
    reference = Namespace(source_roles=args.reference, source_roles_sha256=primary["source_roles_sha256"])
    held_groups, target = decode_role(reference, source_receipt(reference), "assessment")
    assert len(groups["bare_stem"]) == 881 and len(held_groups) == 701
    assert len(sealed["actions"]) == len(target)
    by_role = {ordinal: role for role, bundles in split["roles"].items() for members in bundles for ordinal in members}
    held = set(target)
    assert {i for i, role in by_role.items() if role == "assessment"} == held
    outcomes = {item["ordinal"]: [guess != row["exact_six_winner"]
                                 for (guess, _), row in zip(item["decisions"], target[item["ordinal"]], strict=True)]
                for item in sealed["actions"]}
    assert sum(map(sum, outcomes.values())) == primary["row_reader_mismatch_count"]
    crossed, disjoint, mixed = 0, [], []
    for members in groups["bare_stem"]:
        roles = {by_role[i] for i in members}
        crossed += int(len(roles) > 1)
        if roles == {"assessment"}:
            disjoint.append(members)
        elif "assessment" in roles:
            mixed.append([i for i in members if i in held])
    assert crossed == split["component_cross_role_stem_sensitivity_count"]

    def subset(components):
        events = sum(any(any(outcomes[i]) for i in indices) for indices in components)
        return {"groups": len(components), "questions": sum(map(len, components)), "groups_with_mismatch": events,
                "reader_decisions": len(MODELS)*sum(map(len, components)),
                "reader_mismatches": sum(sum(outcomes[i]) for indices in components for i in indices)}

    print(put(args.output, {
        "study": "kam-e371-bare-stem-dependence-sensitivity-v1",
        "reuses_original_actions_and_thresholds": True, "bare_stem_components": len(groups["bare_stem"]),
        "cross_role_bare_stem_components": crossed,
        "maximum_assessment_if_new_split_retained_original_fit_calibration_counts":
            split["assessment_capacity_under_bare_stem_sensitivity"],
        "disjoint_assessment_subset_descriptive": subset(disjoint),
        "assessment_subset_with_fit_or_calibration_overlap_descriptive": subset(mixed),
        "primary_pass_recomputed_on_new_split": False, "author_key_accessed": False, "no_per_row_exports": True,
    }))


if __name__ == "__main__":
    main()
