"""Exactly pack statement-only Mathlib premise banks from sealed projection metadata."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from math import floor
from pathlib import Path
from time import perf_counter
from warnings import catch_warnings, filterwarnings
import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from capture import HERE, PLAN, digest, setup


@dataclass(frozen=True)
class Edge:
    target: str
    witness: str
    controls: tuple[str, ...]


def verify_banks(edges, deps, quota, certified, shared):
    by_edge = {(edge.target, edge.witness): set(edge.controls) for edge in edges}
    consumed, used_proof_deps = set(), set()
    for target, witness, shams in certified:
        roles = {target, witness, *shams}
        assert len(roles) == quota + 1 and len(shams) == quota - 1
        assert not consumed & roles
        assert set(shams) <= by_edge[target, witness]
        consumed.update(roles)
        if shared:
            assert not used_proof_deps & deps[target]
            used_proof_deps.update(deps[target])


def exact_pack(choices, deps, quota, shared, limit):
    edges = [edge for edge in choices if len(edge.controls) >= quota - 1]
    if not edges:
        return {'qualified_targets': 0, 'witness_edges': 0, 'control_options': 0, 'variable_count': 0,
                'exact_capacity': 0, 'feasible_capacity': 0, 'integer_upper_bound': 0,
                'solver_status': 'exact-no-eligible-edge', 'elapsed_solver_seconds': 0.0,
                'role_bank_commitment': sha256(b'[]').hexdigest()}, []
    role_use = defaultdict(list)
    dependency_use = defaultdict(list)
    control_variables = []
    next_var = len(edges)
    for j, row in enumerate(edges):
        role_use[row.target].append(j)
        role_use[row.witness].append(j)
        for dep in sorted(deps[row.target]) if shared else ():
            dependency_use[dep].append(j)
        flags = []
        for ctrl in row.controls:
            flags.append(next_var)
            role_use[ctrl].append(next_var)
            next_var += 1
        control_variables.append(flags)
    # Require exactly quota-1 controls when selecting the target/witness edge.
    # Limit every theorem ID to one target, witness, or control role.
    rr, cc, coefficient, lower, upper = [], [], [], [], []

    def add(columns, values, low, high):
        rr.extend([len(lower)] * len(columns))
        cc.extend(columns)
        coefficient.extend(values)
        lower.append(low)
        upper.append(high)

    for j, flags in enumerate(control_variables):
        add([j, *flags], [1 - quota, *([1] * len(flags))], 0, 0)
    for name in sorted(role_use):
        values = role_use[name]
        add(values, [1] * len(values), -np.inf, 1)
    for name in sorted(dependency_use):
        values = dependency_use[name]
        if len(values) > 1:
            add(values, [1] * len(values), -np.inf, 1)
    matrix = coo_array((coefficient, (rr, cc)), shape=(len(lower), next_var), dtype=np.float64).tocsc()
    cost = np.zeros(next_var, dtype=np.float64)
    cost[:len(edges)] = -1
    opts = {'mip_rel_gap': 0.0, 'time_limit': limit, 'threads': 1}
    start = perf_counter()
    with catch_warnings():
        # SciPy forwards backend options which HiGHS understands directly.
        filterwarnings('ignore', message=r'Unrecognized options detected: .*', category=RuntimeWarning)
        answer = milp(cost, integrality=np.ones(next_var, dtype=np.int8), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, lower, upper), options=opts)
    secs = perf_counter() - start
    assert answer.status in (0, 1), str(answer.message)
    raw = np.zeros(next_var) if answer.x is None else answer.x
    flags = raw > .5
    assert np.max(np.abs(raw - flags.astype(float))) < 1e-6
    picked = [(edge.target, edge.witness, tuple(ctrl for ctrl, index in zip(edge.controls, control_variables[j], strict=True)
                                               if flags[index]))
              for j, edge in enumerate(edges) if flags[j]]
    assert not any(flags[i] for j, variables in enumerate(control_variables) if not flags[j] for i in variables)
    verify_banks(edges, deps, quota, picked, shared)
    value = len(picked)
    if answer.fun is not None:
        assert abs(answer.fun + value) < 1e-6
    role_bound = len(role_use) // (quota + 1)
    dual = getattr(answer, 'mip_dual_bound', None)
    upper_bound = min(role_bound, floor(-dual + 1e-6)) if dual is not None and np.isfinite(dual) else role_bound
    assert upper_bound >= value
    if answer.status == 0:
        assert value == upper_bound
    return {
        'qualified_targets': len({row.target for row in edges}), 'witness_edges': len(edges),
        'control_options': sum(len(row.controls) for row in edges), 'variable_count': next_var,
        'feasible_capacity': value, 'integer_upper_bound': upper_bound,
        'exact_capacity': value if value == upper_bound else None,
        'solver_status': 'optimum-integer-certified' if value == upper_bound else 'time-limited-bounds-only',
        'elapsed_solver_seconds': secs,
        'role_bank_commitment': sha256(json.dumps(picked, separators=(',',':')).encode()).hexdigest(),
    }, picked


def generated_exhaustive_fixture(limit):
    edges = [
        Edge('t0', 'p0', ('c0','c1','c2')),
        Edge('t1', 'p1', ('c0','c1','c3','c4')),
        Edge('t2', 'p1', ('c5','c6')),
        Edge('t3', 'p3', ('c7','c8')),
    ]
    dep = {'t0': {'shared'}, 't1': {'shared'}, 't2': {'private'}, 't3': {'other'}}
    for quota in (3, 4):
        legal = [(row.target, frozenset((row.target, row.witness, *shams))) for row in edges
                 for shams in combinations(row.controls, quota - 1)]
        for shared in (False, True):
            exact = 0
            for n in range(1, len(edges) + 1):
                for batch in combinations(legal, n):
                    no_roles = len(set.union(*(set(items) for _, items in batch))) == n * (quota + 1)
                    proof = [name for target, _ in batch for name in dep[target]]
                    if no_roles and (not shared or len(set(proof)) == len(proof)):
                        exact = n
            summary, _ = exact_pack(edges, dep, quota, shared, limit)
            assert summary['exact_capacity'] == exact
    return 4


def location_projection(repo, entry):
    """Use the declaration-location prefix in both Lean 4.23 LSP encodings."""
    relative = Path(entry['module'].replace('.', '/'))
    index = json.loads((repo / '.lake/build/lib/lean' / relative.with_suffix('.ilean')).read_bytes())
    assert index['module'] == entry['module'] and index['version'] == 4
    lines = (repo / relative.with_suffix('.lean')).read_text().splitlines()
    positions = {}
    for raw, row in index['references'].items():
        name = json.loads(raw).get('c')
        position = row['definition']
        if not name or name['m'] != entry['module'] or position is None:
            continue
        # Lean 4.23 locationToList appends optional parent-declaration metadata.
        assert len(position) in (4, 13)
        start_line, start_char, end_line, end_char = position[:4]
        assert all(isinstance(x, int) for x in (start_line, start_char, end_line, end_char))
        assert 0 <= start_line <= end_line < len(lines)
        if start_line != end_line:
            continue
        definition = lines[start_line].encode('utf-16-le')[2*start_char:2*end_char].decode('utf-16-le').strip()
        qualified = name['n']
        if definition and (definition == qualified or qualified.endswith('.' + definition)):
            assert qualified not in positions
            positions[qualified] = (start_line+1, end_line+1)
    return positions


def candidate_graphs(rows, positions, older, home):
    filtered = [r for r in rows if r['name'] in positions and 'sorryAx' not in r['axioms']]
    filtered.sort(key=lambda r: (positions[r['name']][0], r['name']))
    by_name = {r['name']: r for r in filtered}
    deps, theorem_links = {}, {}
    tally = Counter()
    edges = []
    all_refs = set()
    all_modules = set()
    for record in filtered:
        name = record['name']
        proof_refs = {n for n, _ in record['exactProofTheorems']}
        statement_refs = {n for n, _ in record['exactTypeTheorems']}
        all_refs.update(proof_refs)
        all_modules.update((n, mod) for n, mod in record['exactProofTheorems'])
        theorem_links[name] = {(n, mod) for n, mod in record['exactProofTheorems']}
        deps[name] = {n for n, mod in theorem_links[name] if mod.startswith('Mathlib.')}
        direct = proof_refs - statement_refs
        previous = [r for r in filtered if positions[r['name']][1] < positions[name][0]]
        witnesses = [r for r in previous if r['name'] in direct]
        shams = [r for r in previous if r['name'] not in (proof_refs | statement_refs)]
        tally['targets_with_eligible_earlier_direct_reference'] += bool(witnesses)
        tally['earlier_direct_edges'] += len(witnesses)
        tally['raw_proof_theorem_occurrences'] += len(proof_refs)
        tally['proof_theorem_occurrences_removed_due_to_target_statement'] += len(proof_refs & statement_refs)
        for witness in witnesses:
            compatible = tuple(r['name'] for r in shams if older.compatible(witness, r))
            edges.append(Edge(name, witness['name'], compatible))
    for edge in edges:
        # Rejoin graph edge to exact compiled source independently of role packing.
        target = by_name[edge.target]
        assert {n for n, origin in target['exactProofTheorems'] if origin == home} >= {edge.witness}
        assert positions[edge.witness][1] < positions[edge.target][0]
        refs = {n for n, _ in target['exactProofTheorems'] + target['exactTypeTheorems']}
        for name in edge.controls:
            assert name not in refs and positions[name][1] < positions[edge.target][0]
    return filtered, deps, theorem_links, all_refs, all_modules, dict(tally), edges


def audit(repo, parent, capture_dir, out):
    p, older = setup(repo, parent)
    assert scipy.__version__ == p['solver']['scipy_version']
    try_limit = p['solver']['wall_seconds_per_fixed_cell']
    fixtures = generated_exhaustive_fixture(try_limit)
    cap_file = capture_dir / 'capture-receipt.json'
    cap = json.loads(cap_file.read_bytes())
    projection = capture_dir / 'private-proof-projection.jsonl'
    assert cap['protocol_sha256'] == PLAN and cap['exact_private_projection_sha256'] == digest(projection)
    assert cap['capture_script_sha256'] == digest(HERE / 'capture.py')
    raw = older.read_rows(projection)
    assert len(raw) == cap['proof_row_count_total']
    families = {}
    family_out = {}
    total_slots = []
    total_deps = {}
    primary = p['primary_candidate_quota_including_one_positive']
    bigger = p['separate_candidate_quota_sensitivity']
    for spec in p['modules']:
        module = spec['module']
        family = spec['family']
        values = [row for row in raw if row['origin'] == module]
        assert all(row['name'].startswith(spec['namespace'] + '.') for row in values)
        ranges = location_projection(repo, spec)
        if family == 'matrix-determinants':
            assert ranges == older.location_projection(repo, spec)
        valid, dep, links, all_refs, proof_modules, counts, edges = candidate_graphs(values, ranges, older, module)
        print(f'{family} source qualified; solving fixed candidate quotas.', flush=True)
        base, _ = exact_pack(edges, dep, primary, False, try_limit)
        no_share, _ = exact_pack(edges, dep, primary, True, try_limit)
        large, _ = exact_pack(edges, dep, bigger, False, try_limit)
        home = {r['name'] for r in valid}
        families[family] = (home, links, all_refs, proof_modules)
        total_slots.extend(edges)
        assert not total_deps.keys() & dep.keys()
        total_deps.update(dep)
        base_floor = base['exact_capacity'] is not None and base['exact_capacity'] >= 3
        family_out[family] = {
            'origin_module': module, 'namespace': spec['namespace'], 'public_exported_theorems': len(values),
            'ordered_no_sorry_declarations': len(valid), 'source_range_missing_or_unverified': sum(r['name'] not in ranges for r in values),
            'sorry_axiom_exclusions': sum('sorryAx' in r['axioms'] for r in values),
            'mention_dependency_counts': counts,
            'all_qualified_prior_family_proof_references': len({n for n, mod in proof_modules if mod in p['prior_home_module_exclusions']}),
            'quota_8': base, 'quota_8_dependency_unique': no_share, 'quota_16': large,
            'at_least_three_exact_quota_8_banks': base_floor,
        }
    print('Solving the all-family strict dependency sensitivity.', flush=True)
    joint, _ = exact_pack(total_slots, total_deps, primary, True, try_limit)
    overlap = {}
    for f, g in combinations(families, 2):
        home_a, links_a, refs_a, mod_a = families[f]
        home_b, links_b, refs_b, mod_b = families[g]
        assert not home_a & home_b
        overlap[f + '/' + g] = {
            'a_directly_references_number_of_b_home_declarations': len(refs_a & home_b),
            'b_directly_references_number_of_a_home_declarations': len(refs_b & home_a),
            'a_target_count_with_b_home_proof_reference': sum(any(n in home_b for n, _ in refs) for refs in links_a.values()),
            'b_target_count_with_a_home_proof_reference': sum(any(n in home_a for n, _ in refs) for refs in links_b.values()),
            'shared_direct_proof_theorem_identities_any_origin': len(refs_a & refs_b),
            'shared_direct_proof_theorem_identities_mathematical_library_only': len({n for n, mod in mod_a & mod_b if mod.startswith('Mathlib.')}),
        }
    all_exact = all(x['quota_8']['exact_capacity'] is not None for x in family_out.values())
    total_exact = sum(x['quota_8']['exact_capacity'] for x in family_out.values()) if all_exact else None
    aggregate = {
        'protocol':p['protocol'],'protocol_sha256':PLAN,'mathlib_commit':p['mathlib_commit'],
        'scipy_version': scipy.__version__, 'assemble_source_sha256': digest(Path(__file__)),
        'capture_receipt_sha256':digest(cap_file),'capture':cap,'generated_optimizer_matches_exhaustive_cases': fixtures,
        'source_family_capacity':family_out, 'cross_family_dependency_counts':overlap,
        'joint_quota_8_dependency_unique':joint,'total_ordinary_exact_quota_8_banks':total_exact,
        'primary_source_floor_passed': all_exact and total_exact >= 12 and all(s['at_least_three_exact_quota_8_banks'] for s in family_out.values()),
        'target_statements_or_proof_terms_exported':0,'model_scores_or_eval_cases_constructed':0,'prior_module_rows_used':0,
    }
    with out.open('x',encoding='utf-8') as f:
        json.dump(aggregate,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
    print('Count-only exact assembly report completed.')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('repo','parent','capture-dir','out'):
        cli.add_argument('--'+flag, type=Path,required=True)
    args = cli.parse_args()
    audit(args.repo.resolve(), args.parent.resolve(), args.capture_dir.resolve(), args.out.resolve())
