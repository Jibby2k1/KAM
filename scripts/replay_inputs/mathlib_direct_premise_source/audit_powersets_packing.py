"""Post-gate exact signed bank-packing census for the small powerset lane."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

from summarize import ROOT, PLAN, pin, read_rows, check_cache, load, location_projection


def audit(repo, projection, result, out):
    plan = load(ROOT / 'protocol.json')
    assert pin(ROOT / 'protocol.json') == PLAN
    check_cache(repo, plan, plan['modules'])
    base = load(result)
    assert base['private_exact_reference_projection_sha256'] == pin(projection)
    assert not base['all_three_families_passed_source_floor']
    spec, = [item for item in plan['modules'] if item['family'] == 'finite-set-powersets']
    order = location_projection(repo, spec)
    rows = {row['name']: row for row in read_rows(projection)
            if row['origin'] == spec['module'] and row['name'] in order and "sorryAx" not in row["axioms"]}
    ids = {name: i for i, name in enumerate(rows)}
    assert len(rows) == 35
    choices = {}
    edge_count = 0
    for t, target in rows.items():
        proof = {edge[0] for edge in target['exactProofTheorems']}
        statement = {edge[0] for edge in target['exactTypeTheorems']}
        early = {x for x in rows if order[x][1] < order[t][0]}
        choices[t] = set()
        for p in sorted(early & (proof - statement)):
            before = rows[p]
            controls = []
            for candidate in sorted(early - (proof | statement)):
                c = rows[candidate]
                multiplicity = c['expressionNodes'] / before['expressionNodes']
                if c['head'] == before['head'] and abs(c['leadingBinders'] - before['leadingBinders']) <= 1 and 2/3 <= multiplicity <= 1.5:
                    controls.append(candidate)
            if len(controls) >= 3:
                edge_count += 1
                for shams in combinations(controls, 3):
                    choices[t].add(sum(1 << ids[x] for x in (t, p, *shams)))
    choices = [sorted(options) for options in choices.values() if options]
    cells = sorted(choices, key=len)
    assert len(cells) == 11 and edge_count == 12
    tried = 0

    @lru_cache(None)
    def solve(i, occupied):
        nonlocal tried
        tried += 1
        if tried > 1_000_000:
            raise RuntimeError('exact packing predeclared state bound exceeded')
        if i == len(cells):
            return 0
        best = solve(i + 1, occupied)
        for mask in cells[i]:
            if occupied & mask == 0:
                best = max(best, 1 + solve(i + 1, occupied | mask))
        return best

    started = perf_counter()
    capacity = solve(0, 0)
    greedy = base['source_families'][spec['family']]['all_eligible_theorem_level_counts']['realized_no_declaration_reuse_disjoint_banks']
    assert capacity >= greedy
    evidence = {
        'scope':'separate post-gate exact finite packing diagnostic without changing the fixed greedy decision',
        'original_source_aggregate_sha256':pin(result), 'private_exact_reference_projection_sha256':pin(projection),
        'analyzer_sha256':pin(Path(__file__)), 'powerset_parent_gate_passed':False, 'known_qualified_targets':len(cells),
        'target_bank_options_after_deduplicating_role_id_sets':sum(map(len, cells)),
        'exact_maximum_no_declaration_reuse_banks':capacity, 'registered_greedy_banks':greedy,
        'memoized_states_checked':tried, 'solver_seconds':perf_counter()-started,
        'theorem_role_ids_or_text_exported':0
    }
    with out.open('x',encoding='utf-8') as f:
        json.dump(evidence,f,indent=2,sort_keys=True)
        f.write('\n')
    print('Exact powerset packing capacity recorded.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('repo','projection','result','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    cfg = parser.parse_args()
    audit(cfg.repo, cfg.projection, cfg.result, cfg.out)
