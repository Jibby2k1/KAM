"""Project only the exact E461 original-training assessment into separate blind and owner files."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
import hmac
from pathlib import Path

import common_e466 as contract

io, need = contract.io, contract.need

MEMBERSHIP_FIELDS = {'component', 'role', 'members'}
SCHEDULE_FIELDS = {'component', 'inventory', 'twin', 'endpoints', 'candidate_width', 'support_union_size',
                   'endpoint_support_widths', 'canonical_position_match', 'any_strict_pair_position_match'}


@dataclass(frozen=True)
class AssessmentTwin:
    schedule: dict
    sentences: tuple
    questions: tuple
    supports: tuple


def ordered_jsonl(raw):
    need(raw.endswith(b'\n') and b'\r' not in raw and b'\n\n' not in raw, 'e466-ledger-line-envelope')
    rows = [io.strict_json(line) for line in raw[:-1].split(b'\n')]
    need(all(type(row) is dict and io.pin(row.get('component')) for row in rows), 'e466-ledger-component-id')
    handles = [row['component'] for row in rows]
    need(handles == sorted(set(handles)), 'e466-ledger-order-or-component-duplicate')
    return rows


def e461_receipt(receipt):
    expected = {'study': 'kam-e461-owner-pure-train-membership-v1',
                'stage_sha256': contract.E461_STAGE, 'archive_sha256': contract.ARCHIVE,
                'source_graph_sha256': contract.GRAPH, 'source_capacity_sha256': contract.CAPACITY,
                'e450_train_handoff_sha256': contract.E450_HANDOFF, 'source_scope_counts': contract.ROLE_COUNTS,
                'assessment_source_geometry': contract.GEOMETRY, 'pure_train_components': sum(contract.ROLE_COUNTS.values()),
                'pure_train_document_count': contract.PURE_DOCUMENTS, 'exact_historical_full_role_graph': True,
                'exact_train_e450_roles': True, 'archived_val_test_truth_values_decoded': 0, 'model_score_reads': 0}
    need(type(receipt) is dict and all(type(receipt.get(k)) is type(v) and receipt.get(k) == v for k, v in expected.items())
         and all(io.pin(receipt.get(key)) for key in ('pure_train_member_ledger_sha256', 'assessment_twin_ledger_sha256')),
         'e466-locked-e461-receipt-scope')


def validate_ledgers(members, schedule, counts, geometry, documents):
    need(all(type(row) is dict and set(row) == MEMBERSHIP_FIELDS and io.pin(row['component'])
             and type(row['role']) is str and row['role'] in counts and type(row['members']) is list
             and row['members'] and all(io.pin(x) for x in row['members'])
             and row['members'] == sorted(set(row['members'])) for row in members), 'e466-membership-schema')
    roles = {row['component']: row['role'] for row in members}
    doc_ids = [item for row in members for item in row['members']]
    need(dict(Counter(roles.values())) == counts and len(roles) == len(members)
         and len(doc_ids) == len(set(doc_ids)) == documents, 'e466-membership-census')
    endpoint_ids, twin_ids, inventory_ids, assessment_components = [], [], [], []
    observed = Counter()
    for row in schedule:
        need(type(row) is dict and set(row) == SCHEDULE_FIELDS
             and all(io.pin(row[k]) for k in ('component', 'inventory', 'twin'))
             and roles.get(row['component']) == 'unused-strict', 'e466-schedule-schema-or-role')
        need(type(row['endpoints']) is list and len(row['endpoints']) == 2
             and all(io.pin(x) for x in row['endpoints']), 'e466-schedule-endpoint-roster')
        n, u, widths = row['candidate_width'], row['support_union_size'], row['endpoint_support_widths']
        a, b = row['canonical_position_match'], row['any_strict_pair_position_match']
        need(type(n) is type(u) is int and 6 <= n and 2 <= u <= n - 2
             and type(widths) is list and len(widths) == 2 and all(type(v) is int for v in widths)
             and 1 <= min(widths) <= max(widths) < u <= sum(widths) and max(widths) >= 2
             and type(a) is type(b) is bool and (not a or b), 'e466-schedule-coordinate-geometry')
        endpoint_ids.extend(row['endpoints'])
        twin_ids.append(row['twin'])
        inventory_ids.append(row['inventory'])
        assessment_components.append(row['component'])
        observed['canonical_position_matches'] += a
        observed['any_strict_pair_position_matches'] += b
        observed['union_fits_at_5'] += u <= 5
        observed['both_endpoint_supports_fit_at_5'] += max(widths) <= 5
    need(all(len(values) == len(set(values)) for values in (endpoint_ids, twin_ids, inventory_ids, assessment_components))
         and set(assessment_components) == {key for key, role in roles.items() if role == 'unused-strict'}
         and dict(observed) == geometry, 'e466-schedule-coverage-or-geometry-census')


def member_handles(source, docs, group, nonce):
    return sorted(source.safe_handle(nonce, 'entry', [d.role, d.entry, source.digest(d.context)])
                  for d in (docs[i] for i in group))


def join_membership(source, docs, induced, members, nonce):
    covered, candidates = set(), {}
    need(all(d.role == 'train' for d in docs) and len({d.entry for d in docs}) == len(docs), 'e466-train-only-roster')
    for group in induced:
        need(group and len(group) == len(set(group)) and all(type(i) is int and 0 <= i < len(docs) for i in group)
             and covered.isdisjoint(group), 'e466-induced-train-full-partition')
        covered.update(group)
        key = source.gate.old.private_id(nonce, 'component', source.gate.component_key(docs, group))
        need(key not in candidates, 'e466-induced-component-hmac-duplicate')
        candidates[key] = group
    need(len(covered) == len(docs), 'e466-induced-train-full-partition')
    for row in members:
        group = candidates.get(row['component'])
        need(group is not None and member_handles(source, docs, group, nonce) == row['members'],
             'e466-locked-member-does-not-match-source-component')
    return candidates


def checked_sentences(context, coordinates, sentences):
    need(type(context) is str and type(coordinates) is tuple and type(sentences) is tuple and len(coordinates) == len(sentences),
         'e466-canonical-inventory-grid')
    previous = 0
    for item, sentence in zip(coordinates, sentences, strict=True):
        need(type(item) is tuple and len(item) == 2 and all(type(v) is int for v in item), 'e466-canonical-coordinate-type')
        start, width = item
        need(previous <= start and width > 0 and start + width <= len(context) and type(sentence) is str
             and bool(sentence.strip()) and sentence == context[start:start + width], 'e466-canonical-coordinate-or-sentence')
        previous = start + width


def recover_twin(source, docs, group, originals, nonce, locked):
    inventories = defaultdict(list)
    for i in group:
        doc = docs[i]
        if doc.coordinates is None:
            continue
        checked_sentences(doc.context, doc.coordinates, doc.sentences)
        inv = (doc.context, doc.coordinates, doc.sentences)
        for pos, (q, word) in enumerate(zip(doc.q, originals[(doc.role, doc.entry)], strict=True)):
            need(type(word) is str and source.gate.normalized_article(word) == q.normalized,
                 'e466-original-question-wording-alignment')
            inventories[inv].append((q, word, doc.entry, pos))
    any_match, choices = False, []
    for inventory, rows in inventories.items():
        identity, _, exact, matchable, alternate, _ = source.gate.one_inventory(*inventory, rows)
        any_match |= alternate
        if exact is not None:
            choices.append((exact, identity, matchable, inventory, rows))
    need(bool(choices), 'e466-scheduled-pair-absent-from-original-inventory')
    exact, identity, matchable, inventory, rows = min(choices, key=lambda choice: (choice[0], choice[1]))
    selected = source.gate.old.exact_winner('train', inventory, rows)
    need(selected is not None and selected[0] == exact and len(selected[1]) == 2, 'e466-e450-pair-priority-did-not-replay')
    endpoints = selected[1]
    sentences = inventory[2]
    words = tuple(row[1] for row in endpoints)
    x, y = (row[0].gold for row in endpoints)
    need(all(type(values) is frozenset and all(type(i) is int and 0 <= i < len(sentences) for i in values)
             for values in (x, y)), 'e466-support-outside-canonical-inventory')
    need(endpoints[0][0].source_id != endpoints[1][0].source_id and endpoints[0][0].normalized != endpoints[1][0].normalized
         and len(sentences) >= 6 and len(sentences) - len(x | y) >= 2 and max(len(x), len(y)) >= 2
         and x - y and y - x and len(x | y) == exact[1]
         and {source.gate.normalized_article(sentences[i]) for i in x-y}.isdisjoint(
             source.gate.normalized_article(sentences[i]) for i in y-x)
         and source.gate.matchable(len(sentences), x, y) == matchable, 'e466-strict-original-support-replay')
    comp = locked['component']
    actual = {'component': comp, 'inventory': source.safe_handle(nonce, 'inventory', [comp, identity]),
              'twin': source.safe_handle(nonce, 'twin', [comp, exact[0]]),
              'endpoints': [source.safe_handle(nonce, 'endpoint', [comp, identity, q.source_id, entry, pos])
                            for q, _, entry, pos in endpoints],
              'candidate_width': len(sentences), 'support_union_size': len(x | y),
              'endpoint_support_widths': [len(x), len(y)], 'canonical_position_match': matchable,
              'any_strict_pair_position_match': any_match}
    need(actual == locked, 'e466-exact-e461-schedule-did-not-replay')
    return AssessmentTwin(actual, sentences, words, (sorted(x), sorted(y)))


def output_products(twins, nonce):
    entries = []
    for twin in twins:
        for j, handle in enumerate(twin.schedule['endpoints']):
            blind_id = hmac.digest(nonce, io.encode([contract.STUDY, 'endpoint-rendering', handle]), 'sha256').hex()
            entries.append((blind_id, twin, j, handle))
    entries.sort(key=lambda entry: entry[0])
    ids = [entry[0] for entry in entries]
    need(len(ids) == len(set(ids)) == 2 * len(twins), 'e466-blind-row-id-collision')
    blind, support, ordinals = [], [], {}
    for i, (blind_id, twin, side, endpoint) in enumerate(entries):
        blind.append({'document': blind_id, 'sentences': twin.sentences, 'questions': [twin.questions[side]]})
        support.append({'ordinal': i, 'component': twin.schedule['component'], 'support_ordinals': twin.supports[side]})
        ordinals[endpoint] = i
    twin_join, strata = [], []
    for twin in twins:
        s = twin.schedule
        pair = [ordinals[endpoint] for endpoint in s['endpoints']]
        twin_join.append({'inventory': s['inventory'], 'twin': s['twin'], 'component': s['component'],
                          'question_ordinals': pair, 'candidate_width': s['candidate_width']})
        strata.append({'component': s['component'], 'question_ordinals': pair, 'union_cardinality': s['support_union_size'],
                       'individual_support_cardinalities': s['endpoint_support_widths'],
                       'canonical_position_match': s['canonical_position_match'],
                       'any_strict_pair_position_match': s['any_strict_pair_position_match']})
    expected = sorted(i for pair in twin_join for i in pair['question_ordinals'])
    need(len(ordinals) == len(blind) and expected == list(range(len(blind))), 'e466-key-does-not-cover-exact-blind-rows')
    role = contract.ROLE
    wire = io.encode({'study': contract.STUDY, 'role': role, 'documents': blind})
    labels = b''.join(io.encode(row) for row in support)
    key = io.encode({'study': contract.LABEL_STUDY, 'role': role, 'blind_sha256': contract.pin(wire),
                     'labels_sha256': contract.pin(labels), 'twins': twin_join})
    details = io.encode({'study': contract.LABEL_STUDY, 'role': role, 'held_twin_key_sha256': contract.pin(key),
                         'strata': strata})
    shapes = {'documents': len(blind), 'questions': len(blind), 'twins': len(twin_join), 'components': len(twin_join),
              'candidate_instances': sum(len(row['sentences']) for row in blind),
              'candidate_width_min': min(len(row['sentences']) for row in blind),
              'candidate_width_max': max(len(row['sentences']) for row in blind),
              'blind_sha256': contract.pin(wire)}
    owner = io.encode({'study': contract.LABEL_STUDY, 'role': role, 'blind_input_sha256': contract.pin(wire),
                       'labels_sha256': contract.pin(labels), 'questions': len(blind), 'components': len(twin_join)})
    files = {'blind/reader.private.json': wire, 'owner-private/role-labels.private.jsonl': labels,
             'owner-private/role-twins.private.json': key, 'owner-private/role-strata.private.json': details,
             'owner-private/owner-labels.safe.json': owner}
    need(len(wire) <= contract.MAX_BLIND, 'e466-blind-artifact-size-bound')
    return files, shapes, {'support_receipt_sha256': contract.pin(owner), 'labels_sha256': contract.pin(labels),
                           'held_twin_key_sha256': contract.pin(key), 'held_twin_strata_sha256': contract.pin(details)}


def materialize(args):
    contract.stage(args.stage_sha256)
    source = contract.replay_parent(args.parents)
    receipt = io.strict_json(io.read(args.e461_receipt, contract.E461_PROJECTION, 128 * 1024, private=True))
    e461_receipt(receipt)
    membership = ordered_jsonl(io.read(args.e461_membership, receipt['pure_train_member_ledger_sha256'],
                                       2 * 1024**2, private=True))
    schedule = ordered_jsonl(io.read(args.e461_schedule, receipt['assessment_twin_ledger_sha256'],
                                     2 * 1024**2, private=True))
    validate_ledgers(membership, schedule, contract.ROLE_COUNTS, contract.GEOMETRY, contract.PURE_DOCUMENTS)
    handoff = io.strict_json(io.read(args.e450_handoff, contract.E450_HANDOFF, 128 * 1024, private=True))
    need(handoff['study'] == source.gate.old.STUDY and handoff['stage_sha256'] == contract.E450_STAGE
         and handoff['source_sha256'] == contract.ARCHIVE and handoff['source_graph_sha256'] == contract.GRAPH
         and handoff['source_capacity_sha256'] == contract.CAPACITY, 'e466-e450-nonce-provenance')
    nonce = io.read(args.e450_nonce, handoff['owner_nonce_sha256'], 32, private=True)
    need(len(nonce) == 32, 'e466-e450-nonce-width')
    docs, induced, originals, _, pure = source.gate.train_source(args.archive, args.e448_graph, args.e448_capacity)
    need(pure == len(membership), 'e466-historical-pure-train-census')
    lookups = join_membership(source, docs, induced, membership, nonce)
    twins = [recover_twin(source, docs, lookups[row['component']], originals, nonce, row) for row in schedule]
    files, shape, owner = output_products(twins, nonce)
    need(shape['documents'] == shape['questions'] == 2 * contract.COUNT
         and shape['twins'] == shape['components'] == contract.COUNT, 'e466-output-denominator')
    safe = io.encode({'study': contract.STUDY, 'protocol_sha256': contract.PROTOCOL, 'stage_sha256': args.stage_sha256,
                      'role': contract.ROLE, 'literal_source_role': '_train', 'archive_sha256': contract.ARCHIVE,
                      'e448_source_graph_sha256': contract.GRAPH, 'source_capacity_sha256': contract.CAPACITY,
                      'e450_handoff_sha256': contract.E450_HANDOFF, 'e461_projection_sha256': contract.E461_PROJECTION,
                      'membership_ledger_sha256': receipt['pure_train_member_ledger_sha256'],
                      'assessment_schedule_sha256': receipt['assessment_twin_ledger_sha256'],
                      'reserved_source_component_counts': contract.ROLE_COUNTS,
                      'assessment_source_geometry': contract.GEOMETRY, 'shape': shape, 'owner_key_pins': owner,
                      'archived_val_test_truth_values_decoded': 0, 'prior_fit_tune_sidecars_opened': False,
                      'explicit_twin_group_in_blind_wire': False, 'owner_keys_transfer_authorized': False,
                      'predictions_or_checkpoint_opened': False})
    files['materialization.safe.json'] = safe
    source.gate.old.engine.write_tree(args.output, files)
    return contract.pin(safe)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--stage-sha256', required=True)
    for flag in ('parents', 'archive', 'e448-graph', 'e448-capacity', 'e450-handoff', 'e450-nonce',
                 'e461-receipt', 'e461-membership', 'e461-schedule', 'output'):
        cli.add_argument('--' + flag, type=Path, required=True)
    args = cli.parse_args()
    try:
        print(materialize(args))
    except io.Stop as error:
        # Inherited JSON errors do not provide source values. Stop codes in this module are fixed.
        message = str(error)
        raise SystemExit(message if message.startswith('e466-') else 'E466 source replay stopped.') from None
    except Exception as error:
        raise SystemExit(f'E466 source replay stopped ({type(error).__name__}).') from None


if __name__ == '__main__':
    main()
