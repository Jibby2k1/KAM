"""Verify the count-only Mathlib source and separate exact-packing receipts."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULT = REPO / 'results/general_benchmarks_evidence_loss/ld13-mathlib-direct-premise-source-preflight.json'
RESULT_PIN = 'b2c8be86c0b3a04e7519cc0c5595d01802e088738f79f5ee9488febf52a68c1a'
DIAGNOSTIC_PIN = 'b7ecc113f1ca5e7523f5ee6df6494b33aa9136d561ff6af7e3192a13bb4c1c78'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def verify():
    assert digest(RESULT) == RESULT_PIN
    assert digest(HERE / 'exact-powersets-aggregate.json') == DIAGNOSTIC_PIN
    protocol = load(HERE / 'protocol.json')
    audit = load(RESULT)
    exact = load(HERE / 'exact-powersets-aggregate.json')
    assert audit['protocol_sha256'] == digest(HERE / 'protocol.json')
    assert audit['projection_extractor_sha256'] == digest(HERE / 'Extract.lean')
    assert audit['counting_program_sha256'] == digest(HERE / 'summarize.py')
    assert exact['analyzer_sha256'] == digest(HERE / 'audit_powersets_packing.py')
    assert audit['private_exact_reference_projection_sha256'] == exact['private_exact_reference_projection_sha256']
    assert exact['original_source_aggregate_sha256'] == RESULT_PIN
    assert audit['mathlib_commit'] == protocol['mathlib_commit']
    assert audit['lean_commit'] == protocol['lean_commit']
    assert audit['cache_license'] == protocol['mathlib_license'] == 'Apache-2.0'
    assert audit['generated_canary_checks_passed'] == 3
    assert audit['kam_own_proofs_used'] == audit['statement_or_proof_text_exported'] == 0
    assert audit['model_or_dev_test_scores_produced'] == exact['theorem_role_ids_or_text_exported'] == 0
    total, ordered = 0, 0
    expected = {'list-rotations': (56, 9), 'binomial-coefficients': (30, 7), 'finite-set-powersets': (11, 2)}
    for family in protocol['modules']:
        label = family['family']
        row = audit['source_families'][label]
        stats = row['all_eligible_theorem_level_counts']
        n = stats['targets_with_witness_and_three_structural_controls']
        k = stats['realized_no_declaration_reuse_disjoint_banks']
        assert (n, k) == expected[label]
        assert row['source_floor_passed'] == (n >= 8 and k >= 3)
        assert row['module'] == family['module'] and row['source_namespace'] == family['namespace']
        assert 5 * k <= row['compiler_and_source_verified_named_declarations']
        assert row['excluded_for_sorry_ax'] == 0
        total += row['exact_exported_public_theorem_count']
        ordered += row['compiler_and_source_verified_named_declarations']
    assert total == audit['total_public_theorem_rows_checked_by_independent_expr_traversal'] == 196
    assert ordered == 183
    assert not audit['all_three_families_passed_source_floor'] and not exact['powerset_parent_gate_passed']
    assert exact['registered_greedy_banks'] == 2 < exact['exact_maximum_no_declaration_reuse_banks'] == 3
    rows = audit['cross_family_dependency_audit'].values()
    assert sorted(e['shared_exact_direct_theorem_references_from_proof_terms'] for e in rows) == [12, 22, 24]
    assert all(e['shared_home_declaration_ids'] == 0 for e in rows)
    assert sum(e['first_family_proof_names_referencing_second_family'] + e['second_family_proof_names_referencing_first_family'] for e in rows) == 1
    print('Verified the frozen scope, all three family counts, and the separate exact-packing result.')


if __name__ == '__main__':
    verify()
