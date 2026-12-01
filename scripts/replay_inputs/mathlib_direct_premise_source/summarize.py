"""Check source ordering and count same-file exact premise/control capacity."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import median
from subprocess import run

ROOT = Path(__file__).resolve().parent
PLAN = 'e785710da3b807a1fd39a1f2f808af6ea0445c91c9ba0c3b8929a5c72f2fc90e'


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def path_for(entry, suffix):
    return Path(entry["module"].replace(".", "/") + suffix)


def check_cache(repo, plan, spec):
    for entry in spec:
        assert pin(repo / path_for(entry, ".lean")) == entry["source_sha256"]
        for ending in ("olean", "ilean"):
            item = repo / '.lake/build/lib/lean' / path_for(entry, f".{ending}")
            assert pin(item) == entry[f"{ending}_sha256"]
    assert pin(repo / "LICENSE") == plan["mathlib_license_sha256"]
    commit = run(["git", "rev-parse", "HEAD"], cwd=repo, text=True, capture_output=True, check=True).stdout.strip()
    assert commit == plan["mathlib_commit"]


def read_rows(capture):
    raw = capture.read_text().splitlines()
    assert raw[0] == "CANARY 3" and all(line.startswith("ROW ") for line in raw[1:])
    records = [json.loads(line[4:]) for line in raw[1:]]
    assert len({record['name'] for record in records}) == len(records)
    for record in records:
        for key in ("exactProofTheorems", "exactTypeTheorems"):
            items = [ref[0] for ref in record[key]]
            assert sorted(set(items)) == items
    return records


def location_projection(repo, entry):
    pub = repo / '.lake/build/lib/lean'
    index = load(pub / path_for(entry, ".ilean"))
    assert index["module"] == entry["module"] and index["version"] == 4
    source = (repo / path_for(entry, ".lean")).read_text().splitlines()
    positions = {}
    for raw, row in index["references"].items():
        name = json.loads(raw).get('c')
        if not name or name["m"] != entry["module"] or row["definition"] is None:
            continue
        a, a_utf16, b, b_utf16 = row["definition"]
        assert 0 <= a <= b < len(source)
        if a != b:
            continue
        selected = source[a].encode("utf-16-le")[2 * a_utf16:2 * b_utf16].decode("utf-16-le")
        qualified = name["n"]
        token = selected.strip()
        # Compiler range and textual identifier must agree, with optional root qualification.
        if token == qualified or qualified.endswith("." + token):
            assert token and name["n"] not in positions
            positions[name["n"]] = (a + 1, b + 1)
    return positions


def compatible(witness, control):
    a, b = witness["expressionNodes"], control["expressionNodes"]
    return witness["head"] == control["head"] and abs(witness["leadingBinders"] - control["leadingBinders"]) <= 1 and (
        3 * b >= 2 * a and 2 * b <= 3 * a)


def eligible_cases(records, positions):
    by_name = {item["name"]: item for item in records}
    assert all(name in positions for name in by_name)
    rows = sorted(records, key=lambda r: (positions[r["name"]][0], r["name"]))
    stats = Counter()
    candidates = []
    role_pairs = []
    used_direct = set()
    all_native_direct = set()
    for target in rows:
        t = target["name"]
        type_ref = {name for name, _ in target["exactTypeTheorems"]}
        raw_proof = {name for name, _ in target["exactProofTheorems"]}
        proof = raw_proof - type_ref
        used_direct.update(proof)
        all_native_direct.update(raw_proof)
        before = [r for r in rows if positions[r["name"]][1] < positions[t][0]]
        witness = [r for r in before if r["name"] in proof]
        stats["positive_only_exact_direct_reference_occurrences"] += len(proof)
        stats["proof_references_excluded_for_target_type_occurrence"] += len(raw_proof & type_ref)
        stats["same_module_namespace_earlier_direct_witness_edges"] += len(witness)
        stats["targets_with_earlier_direct_witness"] += bool(witness)
        stats["targets_that_have_at_least_one_exact_direct_proof_theorem"] += bool(raw_proof)
        stats["all_same_module_namespace_earlier_candidates"] += len(before)
        every_control = [r for r in before if r["name"] not in (raw_proof | type_ref)]
        pairs = []
        for prim in witness:
            possible = [negative["name"] for negative in every_control if compatible(prim, negative)]
            if len(possible) >= 3:
                pairs.append((prim["name"], tuple(possible)))
                role_pairs.append((t, prim["name"], len(possible)))
        if pairs:
            stats["targets_with_witness_and_three_structural_controls"] += 1
            candidates.append((t, pairs))
    # Prefer targets with few witness options and scarce controls. The realized
    # construction certifies a lower bound, with no optimum implied.
    candidates.sort(key=lambda x: (len(x[1]), min(len(y[1]) for y in x[1]), positions[x[0]][0], x[0]))
    used_roles, banks = set(), []
    for t, pairs in candidates:
        if t in used_roles:
            continue
        ordered = sorted(pairs, key=lambda x: (len(x[1]), positions[x[0]][0], x[0]))
        for primer, possible in ordered:
            if primer in used_roles:
                continue
            available = [name for name in possible if name not in used_roles]
            if len(available) >= 3:
                controls = available[:3]
                ids = [t, primer, *controls]
                assert len(set(ids)) == len(ids) == 5
                assert set(ids).isdisjoint(used_roles)
                used_roles.update(ids)
                banks.append((t, primer, tuple(controls)))
                break
    # Independently rejoin every selected row to the compiler identities and
    # verify the final roles without reading proof statements or any model.
    for t, premise, shams in banks:
        row = by_name[t]
        proof = {name for name, _ in row["exactProofTheorems"]}
        type_ref = {name for name, _ in row["exactTypeTheorems"]}
        assert premise in proof and premise not in type_ref
        assert all(positions[x][1] < positions[t][0] for x in (premise, *shams))
        assert all(x not in proofs_or_types for x in shams for proofs_or_types in (proof | type_ref,))
        assert all(compatible(by_name[premise], by_name[x]) for x in shams)
    stats["candidate_target_witness_edges_with_three_structural_controls"] = len(role_pairs)
    stats["maximum_disjoint_bank_count_simple_declaration_upper_bound"] = len(records) // 5
    stats["realized_no_declaration_reuse_disjoint_banks"] = len(banks)
    stats["unique_earlier_positive_theorems_with_qualified_controls"] = len({p for _, p, _ in role_pairs})
    stats["matched_control_count_per_eligible_witness_min"] = min((n for _, _, n in role_pairs), default=0)
    stats["matched_control_count_per_eligible_witness_median"] = median([n for _, _, n in role_pairs]) if role_pairs else 0
    stats["matched_control_count_per_eligible_witness_max"] = max((n for _, _, n in role_pairs), default=0)
    return dict(stats), banks, used_direct, all_native_direct


def audit(repo, capture, elapsed_seconds, out):
    protocol = ROOT / 'protocol.json'
    assert pin(protocol) == PLAN
    p = load(protocol)
    check_cache(repo, p, p['modules'])
    rows = read_rows(capture)
    by_module = defaultdict(list)
    for row in rows:
        by_module[row["origin"]].append(row)
    assert set(by_module) == {row["module"] for row in p["modules"]}
    family_stats = {}
    members = {}
    all_dep = {}
    for spec in p["modules"]:
        module = spec["module"]
        family = spec["family"]
        exported = by_module[module]
        lines = location_projection(repo, spec)
        assert all(row["name"].startswith(spec["namespace"] + ".") for row in exported)
        candidates = [row for row in exported if row["name"] in lines and "sorryAx" not in row["axioms"]]
        stats, banks, direct, all_proofs = eligible_cases(candidates, lines)
        members[family] = {row["name"] for row in candidates}
        all_dep[family] = all_proofs
        family_stats[family] = {
            "source_namespace": spec["namespace"], "module": module,
            "source_qualification_role": spec["role"], "exact_exported_public_theorem_count": len(exported),
            "compiler_and_source_verified_named_declarations": len(candidates),
            "excluded_for_absence_of_supported_source_range": sum(row["name"] not in lines for row in exported),
            "excluded_for_sorry_ax": sum("sorryAx" in row["axioms"] for row in exported),
            "observed_transitive_axiom_categories": sorted({axiom for row in candidates for axiom in row["axioms"]}),
            "distinct_proof_only_direct_dependencies": len(direct),
            "all_eligible_theorem_level_counts": stats,
            "selected_banks_private_commitment": sha256(json.dumps(banks, separators=(',', ':')).encode()).hexdigest(),
            "source_floor_passed": stats.get("targets_with_witness_and_three_structural_controls", 0) >= 8
                and stats["realized_no_declaration_reuse_disjoint_banks"] >= 3,
        }
    dependencies = {}
    for first, second in combinations(members, 2):
        overlap = members[first] & members[second]
        forward = len(all_dep[first] & members[second])
        backward = len(all_dep[second] & members[first])
        assert not overlap
        dependencies[f"{first}/{second}"] = {
            "shared_home_declaration_ids": len(overlap),
            "first_family_proof_names_referencing_second_family": forward,
            "second_family_proof_names_referencing_first_family": backward,
            "shared_exact_direct_theorem_references_from_proof_terms": len(all_dep[first] & all_dep[second]),
        }
    result = {
        "protocol": p["protocol"], "protocol_sha256": PLAN, "mathlib_commit": p["mathlib_commit"],
        "lean_commit": p["lean_commit"], "cache_license": p["mathlib_license"],
        "projection_extractor_sha256": pin(ROOT / 'Extract.lean'), "counting_program_sha256": pin(Path(__file__)),
        "private_exact_reference_projection_sha256": pin(capture),
        "total_public_theorem_rows_checked_by_independent_expr_traversal": len(rows),
        "generated_canary_checks_passed": 3, "source_families": family_stats, "cross_family_dependency_audit": dependencies,
        "all_three_families_passed_source_floor": all(s["source_floor_passed"] for s in family_stats.values()),
        "standalone_full_lean_extractor_wall_seconds": elapsed_seconds,
        "statement_or_proof_text_exported": 0, "kam_own_proofs_used": 0, "model_or_dev_test_scores_produced": 0,
    }
    with out.open("x", encoding="utf-8") as file:
        json.dump(result, file, sort_keys=True, indent=2)
        file.write("\n")
    print("Verified typed source origin and counted direct witness/control capacity.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    cfg = parser.parse_args()
    audit(cfg.repo, cfg.projection, cfg.seconds, cfg.out)
