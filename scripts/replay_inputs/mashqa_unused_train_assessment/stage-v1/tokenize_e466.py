"""Build E419-compatible numeric tokens from only the blinded E466 one-question rows."""
from argparse import ArgumentParser
from pathlib import Path

import common_e466 as contract

io, need = contract.io, contract.need
BLIND_FIELDS = {'study', 'role', 'documents'}
ROW_FIELDS = {'document', 'questions', 'sentences'}


def authentic_source_receipt(raw, stage_sha):
    value = io.strict_json(raw)
    fixed = {'study': contract.STUDY, 'protocol_sha256': contract.PROTOCOL, 'stage_sha256': stage_sha,
             'role': contract.ROLE, 'literal_source_role': '_train', 'archive_sha256': contract.ARCHIVE,
             'e448_source_graph_sha256': contract.GRAPH, 'source_capacity_sha256': contract.CAPACITY,
             'e450_handoff_sha256': contract.E450_HANDOFF, 'e461_projection_sha256': contract.E461_PROJECTION,
             'reserved_source_component_counts': contract.ROLE_COUNTS, 'explicit_twin_group_in_blind_wire': False,
             'owner_keys_transfer_authorized': False, 'predictions_or_checkpoint_opened': False}
    need(type(value) is dict and all(type(value.get(k)) is type(v) and value.get(k) == v for k, v in fixed.items()),
         'e466-token-source-receipt-provenance')
    shape = value['shape']
    need(type(shape) is dict and set(shape) == {'documents', 'questions', 'twins', 'components', 'candidate_instances',
              'candidate_width_min', 'candidate_width_max', 'blind_sha256'}
         and shape['documents'] == shape['questions'] == 2 * contract.COUNT
         and shape['twins'] == shape['components'] == contract.COUNT
         and io.pin(shape['blind_sha256']), 'e466-token-source-receipt-geometry')
    return shape


def exact_blind(raw, shape):
    value = io.strict_json(raw)
    need(type(value) is dict and set(value) == BLIND_FIELDS and value['study'] == contract.STUDY
         and value['role'] == contract.ROLE and type(value['documents']) is list
         and len(value['documents']) == shape['documents'] == shape['questions'], 'e466-blind-outer-role-or-schema')
    rows = value['documents']
    for row in rows:
        need(type(row) is dict and set(row) == ROW_FIELDS and io.pin(row['document'])
             and type(row['questions']) is list and len(row['questions']) == 1
             and type(row['sentences']) is list and len(row['sentences']) >= 6
             and all(type(x) is str and x.strip() for x in row['questions'] + row['sentences']),
             'e466-blind-one-question-exact-field-boundary')
    ids = [row['document'] for row in rows]
    sizes = [len(row['sentences']) for row in rows]
    need(ids == sorted(set(ids)) and min(sizes) == shape['candidate_width_min'] and max(sizes) == shape['candidate_width_max']
         and sum(sizes) == shape['candidate_instances'], 'e466-blind-original-width-or-opaque-row-order')
    return value


def arrays(engine, t, raw, shape):
    blind = exact_blind(raw, shape)
    return engine.token_arrays(t, {**blind, 'study': engine.STUDY}, contract.ROLE, shape)


def build(args):
    contract.stage(args.stage_sha256)
    engine = contract.engine()
    safe = io.read(args.materialization, args.materialization_sha256, 128 * 1024, private=True)
    shape = authentic_source_receipt(safe, args.stage_sha256)
    raw = io.read(args.blind, shape['blind_sha256'], contract.MAX_BLIND, private=True)
    numeric, note = arrays(engine, engine.tokenizer(args.tokenizer), raw, shape)
    body = engine.packed_tokens(numeric)
    receipt = io.encode({'study': contract.STUDY, 'protocol_sha256': contract.PROTOCOL, 'stage_sha256': args.stage_sha256,
                         'role': contract.ROLE, 'source_safe_sha256': args.materialization_sha256,
                         'blind_input_sha256': shape['blind_sha256'], 'source_capacity_sha256': contract.CAPACITY,
                         'e461_projection_sha256': contract.E461_PROJECTION, 'tokens_sha256': contract.pin(body),
                         'encoder_revision': engine.E5_REVISION, 'tokenizer_sha256': engine.E5_TOKENIZER,
                         'long_input_policy_sha256': engine.E5_POLICY, 'source_archive_opened_by_token_process': False,
                         'owner_keys_opened_by_token_process': False, **note})
    engine.write_tree(args.output, {'tokens.private.npz': body, 'token-receipt.safe.json': receipt})
    return contract.pin(receipt)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--stage-sha256', required=True)
    cli.add_argument('--materialization-sha256', required=True)
    for flag in ('materialization', 'blind', 'tokenizer', 'output'):
        cli.add_argument('--' + flag, type=Path, required=True)
    args = cli.parse_args()
    try:
        print(build(args))
    except io.Stop as error:
        reason = str(error)
        raise SystemExit(reason if reason.startswith('e466-') else 'E466 token replay stopped.') from None
    except Exception as error:
        raise SystemExit(f'E466 token replay stopped ({type(error).__name__}).') from None


if __name__ == '__main__':
    main()
