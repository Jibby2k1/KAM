"""Independently authorize seven complete, model-bound PIQA outputs without reading the key."""
from argparse import ArgumentParser
import importlib
from math import isclose
import os
from pathlib import Path
import stat
import struct
import sys

from common_e346 import (APP_MAX, CONTINUATION, PROJECTION_MAX, PROTOCOL, ROWS, SOURCE_RECEIPT, STUDY,
                         auth_receipt, census, coordinates, decode, digest, encode, good_memory,
                         number, require, source_root)
from read_e346 import ADAPTER_HASH, CHECKS, FIELDS
from source_e346 import lock, seal


READER_PIN = '7f3d5d96d1e1a3706671a19551d001ab5012914321f17c3a89d1a18c681229c8'
CHECKPOINTS = ('0-untouched-pretrained', *(f'{s}-lower_lr_kl05-{arm}' for s in (731201, 731211, 731221)
                                          for arm in ('kam', 'dot')))
BINDING = {'study', 'protocol_sha256', 'source_receipt_sha256', 'reader_receipt_sha256', 'slot', 'model_key'}
TERMINAL = BINDING | {'status', 'responses', 'admission_sha256', 'predictions_sha256', 'gold_accessed'}
PREDICTIONS = BINDING | {'status', 'admission_sha256', 'rows', 'source_wire_sha256', 'letter_token_ids',
                          'base_checkpoint_registry_sha256', 'adapter_sha256', ADAPTER_HASH, 'memory',
                          'application_s', 'width_timing'}
BASE_ROW = {'ordinal', 'mode', 'solution'}
RUN_FILES = {'admission.json', 'predictions.json', 'terminal.json'}


def read_owner(path, cap, expect=None):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077 and
                0 < info.st_size <= cap, 'owner_seal_file_or_size_differs')
        raw = handle.read(info.st_size + 1)
    require(len(raw) == info.st_size and (expect is None or digest(raw) == expect), 'owner_seal_hash_or_size_differs')
    return raw


def read_doc(path, cap, expect=None):
    raw = read_owner(path, cap, expect)
    body = decode(raw)
    require(encode(body) == raw, 'owner_JSON_not_canonical')
    return body, digest(raw)


def private_dir(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
            'owner_seal_directory_not_isolated')


def base_module(e334):
    base = source_root(e334)
    sys.path.insert(0, str(base))
    module = importlib.import_module('common_e334')
    require(Path(module.__file__).resolve().parent == base, 'checkpoint_verifier_shadowed')
    return module


def positive(v):
    return number(v) and v > 0


def same_binding(data, fields, binding):
    return (type(data) is dict and data.keys() == fields and type(data['slot']) is int and
            all(data[k] == val for k, val in binding.items()))


def wash_admission(body, binding, geometry):
    require(same_binding(body, BINDING | set(FIELDS), binding) and body['passed'] is True and
            body['native_wire_opened_before_admission'] is False and good_memory(body['memory']) and
            positive(body['setup_s']) and positive(body['projected_s']) and
            body['setup_s'] < body['projected_s'] <= PROJECTION_MAX, 'generated_physical_admission_failed')
    cells = body['cells']
    require(type(cells) is list and len(cells) == len(geometry), 'generated_cell_roster_changed')
    total = 0.
    for cell, (mode, width, batches) in zip(cells, geometry, strict=True):
        require(type(cell) is dict and cell.keys() == {'mode','width','batches','generated_checks',
                'reference_max_delta','seconds'} and type(cell['width']) is int and type(cell['batches']) is int and
                (cell['mode'],cell['width'],cell['batches']) == (mode,width,batches),
                'generated_trial_geometry_out_of_scope')
        checks, seconds, delta = cell['generated_checks'], cell['seconds'], cell['reference_max_delta']
        require(type(checks) is dict and checks.keys() == set(CHECKS) and all(v is True for v in checks.values()) and
                type(seconds) is list and len(seconds) == 2 and all(positive(x) for x in seconds) and
                number(delta) and 0 <= delta <= .125, 'generated_numerical_or_timing_gate_failed')
        total += (batches + 1) * max(seconds)
    require(isclose(body['setup_s'] + 1.30 * total + 60., body['projected_s'], rel_tol=1e-12, abs_tol=1e-10),
            'generated_projection_does_not_replay')


def typed_float(value, *, bf16=False):
    if not number(value) or not -3.3895313893e38 <= value <= 3.3895313893e38:
        return False
    try:
        raw = struct.pack('>f', value)
        return struct.unpack('>f', raw)[0] == value and (not bf16 or raw[2:] == b'\0\0')
    except OverflowError:
        return False


def wash_predictions(body, binding, receipt, admission_pin, checkpoint_pin, weights, geometry, extents):
    require(same_binding(body, PREDICTIONS, binding) and body['status'] == 'complete' and
            body['admission_sha256'] == admission_pin and body['source_wire_sha256'] == receipt['blind_wire_sha256'] and
            body['letter_token_ids'] == receipt['letter_token_ids'] and
            body['base_checkpoint_registry_sha256'] == checkpoint_pin and
            body['adapter_sha256'] == weights['adapter_sha256'] and
            body[ADAPTER_HASH] == digest(weights['model_fingerprints'].encode()) and
            good_memory(body['memory']) and positive(body['application_s']) and body['application_s'] <= APP_MAX,
            'model_binding_or_native_inference_runtime_changed')
    seen = body['width_timing']
    require(type(seen) is list and len(seen) == len(geometry), 'native_timing_roster_changed')
    batch_s = 0.
    for row, (mode, width, batches) in zip(seen, geometry, strict=True):
        require(type(row) is dict and row.keys() == {'mode','width','seconds','first_native_batch_repeat_exact'} and
                type(row['width']) is int and (row['mode'],row['width']) == (mode,width) and
                row['first_native_batch_repeat_exact'] is True and type(row['seconds']) is list and
                len(row['seconds']) == batches and all(positive(s) for s in row['seconds']), 'native_batch_clock_changed')
        batch_s += sum(row['seconds'])
    require(batch_s <= body['application_s'], 'sum_of_synchronized_batches_exceeds_application_time')
    rows = body['rows']
    require(type(rows) is list and len(rows) == len(extents), 'native_scoring_rows_changed')
    for row, key, (chars,tokens) in zip(rows, coordinates(), extents, strict=True):
        require(type(row) is dict and (row.get('ordinal'),row.get('mode'),row.get('solution')) == key and
                type(row['ordinal']) is int and type(row['solution']) is int, 'native_ordinal_or_mode_changed')
        if key[1] in CONTINUATION:
            require(row.keys() == BASE_ROW | {'chars','target_tokens','logprob_sum'} and
                    type(row['chars']) is int and type(row['target_tokens']) is int and
                    (row['chars'],row['target_tokens']) == (chars,tokens) and row['target_tokens'] > 0 and
                    typed_float(row['logprob_sum']) and row['logprob_sum'] <= 0., 'invalid_native_continuation_score')
        else:
            require(row.keys() == BASE_ROW | {'logits'} and type(row['logits']) is list and len(row['logits']) == 2 and
                    all(typed_float(v,bf16=True) for v in row['logits']), 'invalid_native_BF16_letter_logits')
    return batch_s


def authenticated_wire(inference, base):
    private_dir(inference)
    require({p.name for p in inference.iterdir()} == {'reader-receipt.json','blind-wire.json'},
            'native_reader_bundle_has_unregistered_files')
    receipt, _ = read_doc(inference / 'reader-receipt.json', 32000, READER_PIN)
    auth_receipt(receipt, base)
    wire, _ = read_doc(inference / 'blind-wire.json', 64 * 1024 * 1024, receipt['blind_wire_sha256'])
    extents = []
    require(type(wire) is list and len(wire) == len(coordinates()), 'native_wire_row_count_changed')
    for row, key in zip(wire, coordinates(), strict=True):
        require(type(row) is dict and row.keys() == BASE_ROW | {'tokens','prefix','chars'} and
                (row['ordinal'],row['mode'],row['solution']) == key and type(row['tokens']) is list and
                0 < len(row['tokens']) < 4096, 'native_wire_geometry_binding_changed')
        if row['mode'] in CONTINUATION:
            require(type(row['prefix']) is int and 0 < row['prefix'] < len(row['tokens']) and
                    type(row['chars']) is int and 0 < row['chars'] <= 16000, 'native_wire_score_span_changed')
            extents.append((row['chars'],len(row['tokens'])-row['prefix']))
        else:
            require(row['chars'] is None and row['prefix'] is None, 'outside_letter_native_span')
            extents.append((None,None))
    require(census(wire) == receipt['physical_geometry'], 'native_wire_census_does_not_replay')
    return wire, receipt, extents


def qualification(results, inference, e334, e314):
    lock()
    base = base_module(e334)
    engine = base.verify_parent(e314)
    roster = base.decode((engine / 'engine' / 'checkpoints.json').read_bytes())['models']
    require(roster.keys() == set(CHECKPOINTS), 'retained_checkpoint_set_changed')
    wire, receipt, extents = authenticated_wire(inference, base)
    geometry = [(r['mode'],r['width'],r['batches']) for r in receipt['physical_geometry'] if r['batches']]
    operations, scores = [], []
    private_dir(results)
    require({p.name for p in results.iterdir()} == {f'run-{i:02d}' for i in range(len(CHECKPOINTS))},
            'exactly_seven_frozen_PIQA_results_required')
    for slot, checkpoint in enumerate(CHECKPOINTS):
        folder = results / f'run-{slot:02d}'
        private_dir(folder)
        require({p.name for p in folder.iterdir()} == RUN_FILES, 'unexpected_number_of_reader_output_files')
        binding = {'study': STUDY, 'protocol_sha256': PROTOCOL, 'source_receipt_sha256': SOURCE_RECEIPT,
                   'reader_receipt_sha256': READER_PIN, 'slot': slot, 'model_key': checkpoint}
        terminal, term_pin = read_doc(folder / 'terminal.json',6000)
        require(same_binding(terminal, TERMINAL, binding) and terminal['status'] == 'complete' and
                terminal['gold_accessed'] is False and type(terminal['responses']) is int and
                terminal['responses'] == len(extents) and all(base.ishash(terminal[k]) for k in
                ('predictions_sha256','admission_sha256')), 'not_all_seven_blind_terminal_seals_complete')
        admission, admit_pin = read_doc(folder / 'admission.json',32000,terminal['admission_sha256'])
        wash_admission(admission,binding,geometry)
        predictions, pred_pin = read_doc(folder / 'predictions.json',3 * 1024 * 1024,terminal['predictions_sha256'])
        secs = wash_predictions(predictions,binding,receipt,admit_pin,base.CHECKPOINT_REGISTRY_PIN,roster[checkpoint],
                                geometry,extents)
        scores.append(predictions['rows'])
        operations.append({'slot':slot,'model_key':checkpoint,'terminal_sha256':term_pin,
                           'admission_sha256':admit_pin,'predictions_sha256':pred_pin,
                           'adapter_sha256':predictions['adapter_sha256'],ADAPTER_HASH:predictions[ADAPTER_HASH],
                           'application_s':predictions['application_s'],'measured_batches_s':secs,
                           'projected_s':admission['projected_s'],'memory':predictions['memory'],
                           'maximum_generated_reference_delta':max(c['reference_max_delta'] for c in admission['cells']),
                           'numeric_and_no_early_wire_checks':True})
    return scores, wire, {'study':STUDY,'protocol_sha256':PROTOCOL,'status':'seven_complete_PIQA_reader_seals',
                          'source_receipt_sha256':SOURCE_RECEIPT,'reader_receipt_sha256':READER_PIN,
                          'blind_wire_sha256':receipt['blind_wire_sha256'],
                          'checkpoint_registry_sha256':base.CHECKPOINT_REGISTRY_PIN,'native_rows':ROWS,
                          'each_checkpoint_score_rows':len(extents),'geometry':receipt['physical_geometry'],
                          'letter_token_ids':receipt['letter_token_ids'],'operations':operations,
                          'ordinary_key_reads':0,'training_objects':0,'test_objects':0,'raw_scores_exported_here':False}


def inputs(parser):
    for name in ('results','inference','e334','e314'):
        parser.add_argument('--' + name,type=Path,required=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    inputs(cli)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    try:
        scores, wire, report = qualification(args.results,args.inference,args.e334,args.e314)
        print(seal(args.output, encode(report)))
    except (ValueError, OSError, TypeError, KeyError, RuntimeError):
        raise SystemExit('PIQA result qualification stopped. The answer key was not requested or opened.') from None
