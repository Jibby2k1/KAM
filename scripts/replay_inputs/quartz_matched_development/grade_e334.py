"""Verify all seven QuaRTz reader seals before opening ordinary development gold."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import struct

import numpy as np

import common_e334 as contract
from grade_metrics_e334 import aggregate
import verify_source_order_e334 as source_order


ORDER_PIN = 'bce0e22570050ca8c04231c3fd4e53166ce581ef85056953d81450a320dea1a4'
NATIVE_ORDER = '3fc3fc8887edf712e6a4d3d843f8922ea28a3f3ca1501c48e0ed35489a789943'
PARENT_COMMIT = 'f9960003c1657b6aedc9788b1e3b600c96d944c39d594b495f95d040abaf842c'
BINDING = {'study', 'protocol_sha256', 'reader_receipt_sha256', 'model_key', 'slot'}
TERMINAL = BINDING | {'status', 'responses', 'predictions_sha256', 'admission_sha256', 'gold_accessed'}
ADMISSION = BINDING | {'go', 'setup_s', 'projected_s', 'memory', 'native_wire_opened_before_admission', 'per_width'}
PREDICTIONS = BINDING | {
    'status', 'blind_wire_sha256', 'candidate_token_ids', 'checkpoint_registry_sha256', 'adapter_sha256',
    'model_fingerprints_sha256', 'admission_sha256', 'application_s', 'memory', 'width_timing', 'rows'
}
DOC = {
    'study', 'protocol_sha256', 'source', 'rows', 'views', 'conditions', 'layouts', 'candidate_token_ids',
    'tokenizer_files', 'reviewed_rendering_sha256', 'blind_wire_sha256', 'width_census'
}
ROW_TOTAL = contract.ROWS * len(contract.CONDITIONS) * len(contract.LAYOUTS)
CHECKPOINT_KEYS = ('0-untouched-pretrained', *(f'{s}-lower_lr_kl05-{arm}' for s in (731201, 731211, 731221)
                                           for arm in ('kam', 'dot')))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strict_int(value, limit):
    return type(value) is int and 0 <= value <= limit


def read_bound(path, pin, cap):
    raw = contract.private_read(path, cap, pin)
    doc = contract.decode(raw)
    require(contract.canonical(doc) == raw, 'decoded canonical JSON did not replay')
    return doc


def read_terminal(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as handle:
        raw = handle.read(6001)
    require(0 < len(raw) <= 6000, 'terminal exceeded declared cap')
    pin = sha256(raw).hexdigest()
    return read_bound(path, pin, 6000), pin


def source_authority():
    return {**contract.SOURCE_AUTHORITY, 'native_author_order_sha256': NATIVE_ORDER,
            'independent_source_order_review_sha256': ORDER_PIN}


def verify_renderer(receipt):
    require(contract.keys(receipt, DOC) and receipt['study'] == contract.STUDY and
            receipt['protocol_sha256'] == contract.PROTOCOL_PIN and receipt['source'] == source_authority() and
            type(receipt['rows']) is int and receipt['rows'] == contract.ROWS and
            type(receipt['views']) is int and receipt['views'] == ROW_TOTAL and
            receipt['conditions'] == list(contract.CONDITIONS) and receipt['layouts'] == list(contract.LAYOUTS) and
            receipt['tokenizer_files'] == contract.TOKENIZER_FILES and
            all(contract.ishash(receipt[k]) for k in ('reviewed_rendering_sha256', 'blind_wire_sha256')),
            'render/source receipt differs')
    pair = receipt['candidate_token_ids']
    require(type(pair) is list and len(pair) == 2 and pair[0] != pair[1] and
            all(strict_int(i, 128255) for i in pair), 'invalid distinct candidate token registry')
    counts = Counter()
    roster = [(condition, layout) for condition in contract.CONDITIONS for layout in contract.LAYOUTS]
    census = receipt['width_census']
    require(type(census) is list and len(census) == len(roster), 'missing view in width census')
    for view, key in zip(census, roster, strict=True):
        require(contract.keys(view, ('condition', 'layout', 'bins')) and (view['condition'], view['layout']) == key and
                type(view['bins']) is list and len(view['bins']) == len(contract.WIDTHS), 'misordered width census')
        view_total = 0
        for bin_entry, width in zip(view['bins'], contract.WIDTHS, strict=True):
            require(contract.keys(bin_entry, ('width', 'real_rows', 'batches', 'fillers')) and
                    type(bin_entry['width']) is int and bin_entry['width'] == width and
                    all(strict_int(bin_entry[name], contract.ROWS) for name in ('real_rows', 'batches', 'fillers')),
                    'invalid width bin')
            size = bin_entry['real_rows']
            batches = (size + contract.BATCH - 1) // contract.BATCH
            require(bin_entry['batches'] == batches and bin_entry['fillers'] == batches * contract.BATCH - size,
                    'width filler or timing denominator differs')
            view_total += size
            if batches:
                counts[width] += batches
        require(view_total == contract.ROWS, 'width census did not cover complete views')
    return dict(sorted(counts.items()))


def validate_admission(data, binding, counts):
    require(contract.keys(data, ADMISSION) and all(data[k] == v for k, v in binding.items()) and
            data['go'] is True and data['native_wire_opened_before_admission'] is False and
            contract.memory_ok(data['memory']) and contract.positive(data['setup_s']) and
            contract.positive(data['projected_s']) and data['projected_s'] <= contract.MAX_PROJECTION and
            type(data['per_width']) is list and len(data['per_width']) == len(counts),
            'invalid generated physical admission envelope')
    total = 0.
    for trial, (width, batches) in zip(data['per_width'], counts.items(), strict=True):
        require(contract.keys(trial, ('width', 'expected_batches', 'seconds', 'generated_checks',
                                      'reference_max_candidate_delta')) and
                type(trial['width']) is int and trial['width'] == width and
                type(trial['expected_batches']) is int and trial['expected_batches'] == batches,
                'generated trial width or count changed')
        sampled = trial['seconds']
        delta = trial['reference_max_candidate_delta']
        checks = trial['generated_checks']
        require(type(sampled) is list and len(sampled) == 2 and all(contract.positive(v) for v in sampled)
                and type(delta) in (int, float) and 0 <= delta <= .125 and
                contract.keys(checks, contract.CHECKS) and all(x is True for x in checks.values()),
                'generated numerical admission changed')
        total += (batches + 1) * max(sampled)
    strict = data['setup_s'] + contract.PROJECTION_SLACK * total + contract.CLOSEOUT
    require(isclose(strict, data['projected_s'], rel_tol=1e-12, abs_tol=1e-10),
            'generated projection does not replay')


def bf16_wire_value(value):
    if type(value) not in (int, float) or not -3.3895313893e38 <= value <= 3.3895313893e38:
        return False
    bits = struct.pack('>f', value)
    return bits[2:] == b'\0\0' and struct.unpack('>f', bits)[0] == value


def validate_predictions(data, binding, receipt, counts, expected, admission_pin):
    require(contract.keys(data, PREDICTIONS) and all(data[k] == v for k, v in binding.items())
            and data['status'] == 'complete' and data['blind_wire_sha256'] == receipt['blind_wire_sha256']
            and data['candidate_token_ids'] == receipt['candidate_token_ids']
            and data['checkpoint_registry_sha256'] == contract.CHECKPOINT_REGISTRY_PIN
            and data['adapter_sha256'] == expected['adapter_sha256']
            and data['model_fingerprints_sha256'] == sha256(expected['model_fingerprints'].encode()).hexdigest()
            and data['admission_sha256'] == admission_pin and
            contract.positive(data['application_s']) and data['application_s'] <= contract.MAX_APPLICATION
            and contract.memory_ok(data['memory']), 'reader result identity or envelope differs')
    clocks = data['width_timing']
    require(type(clocks) is list and len(clocks) == len(counts), 'reader source clock roster differs')
    clocks_total = 0.
    for row, (width, batches) in zip(clocks, counts.items(), strict=True):
        require(contract.keys(row, ('width', 'seconds', 'first_native_batch_repeat_exact')) and
                type(row['width']) is int and row['width'] == width and
                type(row['seconds']) is list and len(row['seconds']) == batches and
                all(contract.positive(t) for t in row['seconds']) and row['first_native_batch_repeat_exact'] is True,
                'reader source timing or repeat gate differs')
        clocks_total += sum(row['seconds'])
    require(clocks_total <= data['application_s'], 'synchronized source clocks exceed application clock')
    rows = data['rows']
    require(type(rows) is list and len(rows) == ROW_TOTAL, 'reader response cardinality differs')
    values = []
    for row, key in zip(rows, contract.coordinates(), strict=True):
        require(contract.keys(row, ('ordinal', 'condition', 'layout', 'logits')) and
                type(row['ordinal']) is int and (row['ordinal'], row['condition'], row['layout']) == key and
                type(row['logits']) is list and len(row['logits']) == 2 and
                all(bf16_wire_value(value) for value in row['logits']), 'misordered or invalid BF16 candidate values')
        values.append(row['logits'])
    view_array = np.asarray(values, dtype=np.float64).reshape(contract.ROWS, len(contract.CONDITIONS),
                                                               len(contract.LAYOUTS), 2)
    return view_array, {'application_s': data['application_s'], 'synchronized_batch_seconds': clocks_total,
                        'memory': data['memory'], 'physical_batch_counts': counts}


def sealed_readers(results, receipt_path, receipt_pin, registry):
    receipt = read_bound(receipt_path, receipt_pin, 16000)
    counts = verify_renderer(receipt)
    require(set(registry) == set(CHECKPOINT_KEYS), 'pinned checkpoint registry roster differs')
    arrays, operational = [], []
    for slot, key in enumerate(CHECKPOINT_KEYS):
        folder = results / f'run-{slot:02d}'
        require(folder.is_dir() and not folder.is_symlink() and folder.resolve().parent == results.resolve(),
                'reader output slot not isolated')
        binding = {'study': contract.STUDY, 'protocol_sha256': contract.PROTOCOL_PIN,
                   'reader_receipt_sha256': receipt_pin, 'model_key': key, 'slot': slot}
        terminal, terminal_pin = read_terminal(folder / 'terminal.json')
        require(contract.keys(terminal, TERMINAL) and all(terminal[k] == v for k, v in binding.items()) and
                type(terminal['slot']) is int and terminal['status'] == 'complete' and terminal['gold_accessed'] is False and
                type(terminal['responses']) is int and terminal['responses'] == ROW_TOTAL and
                all(contract.ishash(terminal[k]) for k in ('predictions_sha256', 'admission_sha256')),
                'complete seven terminal seals required before gold')
        admission = read_bound(folder / 'admission.json', terminal['admission_sha256'], 16000)
        validate_admission(admission, binding, counts)
        prediction = read_bound(folder / 'predictions.json', terminal['predictions_sha256'], 500000)
        values, runtime = validate_predictions(prediction, binding, receipt, counts, registry[key],
                                               terminal['admission_sha256'])
        arrays.append(values)
        operational.append({'model_key': key, 'terminal_sha256': terminal_pin,
                            'predictions_sha256': terminal['predictions_sha256'],
                            'admission_sha256': terminal['admission_sha256'], **runtime})
    return arrays, operational


GOLD_FIELDS = ('id', 'para_id', 'para', 'question', 'choices', 'answerKey')


def match_truth(item, ancestry, reader):
    require(contract.keys(item, GOLD_FIELDS), 'unexpected official validation truth fields')
    choice = item['choices']
    if type(choice) is list:
        require(len(choice) == 2 and all(contract.keys(option, ('label', 'text')) for option in choice),
                'unexpected original option records')
        choice = {key: [option[key] for option in choice] for key in ('label', 'text')}
    require(contract.keys(choice, ('label', 'text')) and choice['label'] == ['A', 'B']
            and choice['text'] == reader['choices'] and item['id'] == ancestry['id']
            and item['para_id'] == ancestry['para_id'] and item['para'] == ancestry['para'] == reader['evidence']
            and item['question'] == ancestry['question'] == reader['question'] and item['answerKey'] in ('A', 'B'),
            'validation truth or native choice identity does not match the sealed source')
    return int(item['answerKey'] == 'B')


def open_owner_gold(views, order_path, parquet):
    # The orchestrator calls this only after sealed_readers succeeds.
    from pyarrow import BufferReader
    from pyarrow.parquet import ParquetFile

    order = read_bound(order_path, ORDER_PIN, 6000)
    require(order['native_author_order_sha256'] == NATIVE_ORDER and order['full_exact_parent_digest'] == PARENT_COMMIT
            and order['labels_read'] == 0, 'source order proof differs')
    val = source_order.rows(views / 'validation-ancestry.private.jsonl', source_order.VAL_ANCESTRY, contract.ROWS, 500000)
    reader = source_order.rows(views / 'validation-reader.private.jsonl', source_order.READER, contract.ROWS, 500000)
    require(source_order.hexdigest([r['id'] for r in val]) == NATIVE_ORDER, 'source order does not replay')
    parent = defaultdict(list)
    for i, row in enumerate(val):
        parent[row['para_id']].append(i)
    groups = [None] * contract.ROWS
    partitions = sorted(parent.values(), key=lambda seq: seq[0])
    for member in partitions:
        for i in member:
            groups[i] = member[0]
    compact = [{'dev_ordinals': seq, 'prior_scopes': [], 'train_join': False} for seq in partitions]
    require(source_order.hexdigest(compact) == PARENT_COMMIT, 'publisher group membership changed')
    gold_pin = contract.SOURCE_AUTHORITY['source_objects'][1]['sha256']
    payload = contract.private_read(parquet, 100000, gold_pin)
    require(len(payload) == 54296, 'pinned validation wire size differs')
    obj = ParquetFile(BufferReader(payload))
    require(obj.metadata.num_rows == contract.ROWS, 'pinned validation parquet count differs')
    answer = []
    for chunk in obj.iter_batches(batch_size=64, columns=list(GOLD_FIELDS)):
        for item in chunk.to_pylist():
            i = len(answer)
            require(i < contract.ROWS, 'too many official validation rows')
            answer.append(match_truth(item, val[i], reader[i]))
    require(len(answer) == contract.ROWS, 'complete official development gold did not replay')
    return answer, reader, groups


def evaluate(args, *, gold=open_owner_gold):
    contract.authenticate_protocol()
    engine = contract.verify_parent(args.e314)
    registry = contract.decode((engine / 'engine' / 'checkpoints.json').read_bytes())['models']
    arrays, operations = sealed_readers(args.results, args.receipt, args.receipt_sha256, registry)
    labels, reader, groups = gold(args.views, args.order_review, args.validation_parquet)
    stats = aggregate(arrays, labels, reader, groups)
    return {'study': contract.STUDY, 'protocol_sha256': contract.PROTOCOL_PIN,
            'reader_receipt_sha256': args.receipt_sha256, 'checkpoint_registry_sha256': contract.CHECKPOINT_REGISTRY_PIN,
            'source': source_authority(), 'ordinary_validation_answer_key_values_read': contract.ROWS,
            'official_test_objects_opened': 0, 'training_answer_key_values_read': 0,
            'exact_clean_status': 'withheld_missing_mandatory_prior_projections',
            'native_flip_status': 'withheld_unverified_release_lineage',
            'scope': 'all official development questions, zero-shot native gold rule supplied in the primary arm',
            'operations': operations, **stats}


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ('results', 'receipt', 'e314', 'views', 'order-review', 'validation-parquet', 'output'):
        parser.add_argument('--' + field, required=True, type=Path)
    parser.add_argument('--receipt-sha256', required=True)
    parser.add_argument('--ordinary-development-grading-authorized', action='store_true', required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        raise SystemExit('Fresh aggregate path is required.')
    try:
        report = evaluate(args)
        print(contract.write_owner(args.output, report), flush=True)
    except (OSError, ValueError, OverflowError, KeyError, TypeError, IndexError, AttributeError):
        raise SystemExit('QuaRTz grade failed a pinned source, custody, shape or release check.') from None


if __name__ == '__main__':
    main()
