"""Dry materialization of statement-only rows and a separate sealed proof sidecar."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
from subprocess import run
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
PIN = '2adb800f22f1615bd4b2b47b593c675f2b1c563113b90cdfe943dfd2060d3caf'
SALT = 'kam-mathlib-visible-v1'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def salted(*values):
    return sha256('\0'.join(values).encode('utf-8')).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def put(path, data):
    with path.open('x', encoding='utf-8') as file:
        json.dump(data, file, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        file.write('\n')


def assemble_limited(repo, parent, mathlib_exact, raw, scheme):
    sys.path.insert(0, str(mathlib_exact))
    import capture
    import assemble
    assert digest(mathlib_exact / 'protocol.json') == scheme['pinned_parent_protocol_sha256']
    previous, older = capture.setup(repo, parent)
    old_aggregate = read(raw.parent.parent / 'aggregate.json')
    assert digest(raw.parent.parent / 'aggregate.json') == scheme['source_pilot_aggregate_sha256']
    assert not old_aggregate['primary_source_floor_passed']
    assert digest(raw) == scheme['pinned_epoch_proof_projection_sha256']
    origin = {r['module']: r for r in previous['modules']}
    projection = older.read_rows(raw)
    choices, deps, modules = [], {}, {}
    for item in scheme['modules']:
        name = item['module']
        positions = assemble.location_projection(repo, origin[name])
        rows = [row for row in projection if row['origin'] == name]
        valid, tags, _, _, _, _, potential = assemble.candidate_graphs(rows, positions, older, name)
        choices.extend(potential)
        assert not (deps.keys() & tags.keys())
        deps.update(tags)
        modules.update({r['name']: name for r in valid})
    stats, banks = assemble.exact_pack(choices, deps, scheme['candidate_quota'], True, previous['solver']['wall_seconds_per_fixed_cell'])
    assert stats['exact_capacity'] == scheme['expected_exact_joint_capacity']
    counts = Counter(modules[t] for t, _, _ in banks)
    assert counts == {rule['module']: rule['expected_banks'] for rule in scheme['modules']}
    for t, w, controls in banks:
        assert all(modules[d] == modules[t] for d in (w, *controls))
    used = set()
    for t, w, controls in banks:
        assert not used.intersection((t, w, *controls))
        used.update((t, w, *controls))
    assert len(used) == len(banks) * (scheme['candidate_quota'] + 1)
    return stats, banks, sorted(used)


def render(repo, toolchain, private, ids, ordinal):
    program = HERE / 'RenderTypes.lean'
    env = {**os.environ, 'KAM_STATEMENT_ONLY_IDS': str(ids)}
    out = private / f'render-private-{ordinal}.jsonl'
    start = perf_counter()
    with out.open('x', encoding='utf-8') as file:
        run([toolchain / 'lake', 'env', toolchain / 'lean', program], cwd=repo, env=env, stdout=file, check=True)
    lines = out.read_text().splitlines()
    assert lines[0] == 'TYPE_CANARY 2' and all(x.startswith('TYPE ') for x in lines[1:])
    values = dict(json.loads(row[5:]) for row in lines[1:])
    assert len(values) == len(lines) - 1
    return out, values, perf_counter() - start


def build(repo, toolchain, parent, mathlib_exact, raw, private):
    p = HERE / 'protocol.json'
    assert digest(p) == PIN
    scheme = read(p)
    private.mkdir(mode=0o700)
    stats, banks, ids = assemble_limited(repo, parent, mathlib_exact, raw, scheme)
    names = private / 'role-private-ids.json'
    put(names, ids)
    first, statement, t1 = render(repo, toolchain, private, names, 1)
    second, replay, t2 = render(repo, toolchain, private, names, 2)
    assert digest(first) == digest(second) and statement == replay
    assert set(ids) == set(statement)
    lengths = [len(x.encode('utf-8')) for x in statement.values()]
    assert min(lengths) > 0 and max(lengths) <= 65536
    assert all(json.dumps(name, ensure_ascii=False) not in value for name, value in statement.items())
    checked_inputs, scorer, unseen_ids = [], [], set()
    positions = Counter()
    bank_collisions = 0
    visible_cross_candidate_mentions = 0
    dep_order = sorted(banks, key=lambda b: salted(SALT, 'target', b[0]))
    for index, bank in enumerate(dep_order):
        target, witness, shams = bank
        ordered = sorted(shams, key=lambda c: salted(SALT, 'sham', target, c))
        slot = index % scheme['candidate_quota']
        ordered.insert(slot, witness)
        anonymous = salted(SALT, 'id', target)
        assert anonymous not in unseen_ids
        unseen_ids.add(anonymous)
        positions[slot] += 1
        y = statement[target]
        x = [statement[role] for role in ordered]
        assert len(x) == 8 and all(isinstance(row, str) for row in x)
        assert all(json.dumps(item, ensure_ascii=False) not in y for item in ordered)
        labels = [json.dumps(role, ensure_ascii=False) for role in ordered]
        bank_collisions += len(set([y, *x])) != 9
        visible_cross_candidate_mentions += sum(any(label in option for idx, label in enumerate(labels) if idx != i)
                                                 for i, option in enumerate(x))
        checked_inputs.append({'id': anonymous, 'query': y, 'candidates': x})
        scorer.append({'id': anonymous, 'target':target,'permitted_candidates_in_order':ordered,
                       'exact_checked_witness_slot':slot, 'proof_use_label_not_applicability':True})
    assert len(checked_inputs) == 19 and all(set(row) == {'id', 'query', 'candidates'} for row in checked_inputs)
    assert max(positions.values()) - min(positions.values()) <= 1 and len(positions) == 8
    visible_file = private / 'reader-statement-only-private.json'
    sidecar = private / 'scorer-sidecar-private.json'
    put(visible_file, checked_inputs)
    put(sidecar, scorer)
    assert {row['id'] for row in checked_inputs} == {row['id'] for row in scorer}
    result = {
        'protocol':scheme['protocol'], 'protocol_sha256':PIN, 'source_pilot_gate_remains_failed':True,
        'renderer_sha256': digest(HERE / 'RenderTypes.lean'), 'materializer_sha256': digest(Path(__file__)),
        'source_aggregate_sha256':scheme['source_pilot_aggregate_sha256'],
        'source_proof_projection_sha256':digest(raw), 'two_file_exact_strict_selection':stats,
        'origins_and_counts':scheme['modules'], 'reader_only_visible_field_allowlist':['id','query','candidates'],
        'inputs_rows':len(checked_inputs), 'statement_declaration_ids':len(ids),
        'unique_global_canonical_statements':len(set(statement.values())),
        'same_bank_statement_collisions':bank_collisions,
        'visible_candidate_statements_with_cross_candidate_mentions':visible_cross_candidate_mentions,
        'statement_utf8_byte_range':[min(lengths),max(lengths)], 'positive_slot_count_range':[min(positions.values()),max(positions.values())],
        'visible_reader_bytes':visible_file.stat().st_size, 'visible_reader_commitment':digest(visible_file),
        'private_scorer_sidecar_commitment':digest(sidecar), 'renderer_output_commitment':digest(first),
        'generated_state_free_canary_checks':2,'fresh_renderer_process_exact_match':True,'renderer_wall_seconds':[t1,t2],
        'statement_data_publication_rows':0,'semantic_applicability_or_reader_scores_run':0,
        'scope':'two-source qualification-only dry materialization, no fit/development/test use',
    }
    put(private / 'aggregate.json', result)
    print('Private statement-only inputs and scorer sidecar verified; aggregate available.')


if __name__ == '__main__':
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for item in ('repo','toolchain-bin','parent','exact','source-projection','work'):
        parser.add_argument('--'+item, required=True, type=Path)
    args = parser.parse_args()
    build(args.repo.resolve(), args.toolchain_bin.resolve(), args.parent.resolve(), args.exact.resolve(),
          args.source_projection.resolve(), args.work.resolve())
