"""Authenticate split E333/E324 completions and replay E314 before opening development gold."""

from argparse import ArgumentParser
from hashlib import sha256
from math import isclose
import os
from pathlib import Path
from statistics import median

from run_e333 import (APPLICATION_CAP, PHASES, PROJECTED_CAP, PROSPECTIVE_PIN, STUDY, load_parent, require,
                      selection)


SPLIT_BINDINGS = {
    'study', 'protocol_sha256', 'source_receipt_sha256', 'model_key', 'slot', 'phase',
    'predecessor_terminal_sha256',
}
SPLIT_TERMINAL = SPLIT_BINDINGS | {'status', 'rows', 'output_sha256', 'timing_admission_sha256', 'gold_accessed'}
SPLIT_TIMING = SPLIT_BINDINGS | {'generated_probe', 'phase_projection_s', 'phase_modes', 'go',
                                 'native_wire_opened_before_admission'}
SPLIT_RESULT = SPLIT_BINDINGS | {'source_wire_sha256', 'adapter_sha256', 'timing_admission_sha256',
                                 'application_s', 'memory', 'eos_ids', 'modes'}
MODE_FIELDS = {'rows', 'native_batch_seconds', 'first_batch_repeated_exactly'}


def verify_probe(g, probe, source, phase):
    fields = (g.ADMISSION_BASICS - g.BINDING_FIELDS) | {'preflight_elapsed_s'}
    require(type(probe) is dict and set(probe) == fields and
            all(probe[name] is True for name in g.ADMISSION_PARITY_FLAGS) and
            probe['native_wire_opened_before_admission'] is False and
            probe['original_geometry'] == source['geometry'] and
            g.memory_valid(probe['memory']) and g.positive_finite(probe['preflight_elapsed_s']),
            'Unexpected split generated parity, geometry or resource fields')
    widths, measured = probe['generated_input_widths'], probe['forced_by_mode_s']
    require(type(widths) is list and len(widths) == 8 and
            all(type(w) is int and 0 < w <= 422 for w in widths) and len(set(widths)) >= 3 and
            type(measured) is dict and set(measured) == set(g.MODES) and
            all(type(times) is list and len(times) == 2 and all(g.positive_finite(t) for t in times)
                for times in measured.values()), 'Split generated B8 or forced-decode geometry differs')
    batches = source['geometry']['full_batches']
    elapsed = probe['preflight_elapsed_s']
    original = elapsed + 1.2 * batches * sum(max(measured[mode]) for mode in g.MODES) + 70
    require(g.positive_finite(probe['projection_s']) and isclose(probe['projection_s'], original,
            rel_tol=1e-12, abs_tol=1e-9) and probe['go'] is (original <= g.MAX_PROJECTION_S),
            'Preflight original four-mode arithmetic or status differs')
    return elapsed + 1.2 * batches * sum(max(measured[mode]) for mode in PHASES[phase]) + 70


def mode_records(g, item, expected_modes, count, batches, budget):
    require(type(item) is dict and set(item) == set(expected_modes), 'Wrong exact reader mode roster')
    result = {}
    for mode in expected_modes:
        lane = item[mode]
        require(type(lane) is dict and set(lane) == MODE_FIELDS and
                lane['first_batch_repeated_exactly'] is True and
                type(lane['native_batch_seconds']) is list and len(lane['native_batch_seconds']) == batches and
                all(g.positive_finite(t) for t in lane['native_batch_seconds']),
                'Incomplete native batch replay or invalid decode clock')
        g.prediction_rows(lane['rows'], count, budget)
        result[mode] = {'rows': lane['rows'], 'timing': {'native_batches': batches,
                        'decode_total_seconds': sum(lane['native_batch_seconds']),
                        'median_native_batch_seconds': median(lane['native_batch_seconds'])}}
    return result


def verify_shared_result(g, doc, source, adapter, eos, timing_pin, application_cap):
    require(doc['source_wire_sha256'] == source['blind_wire_sha256'] and doc['adapter_sha256'] == adapter and
            doc['timing_admission_sha256'] == timing_pin and type(doc['eos_ids']) is list and
            len(doc['eos_ids']) > 0 and all(type(token) is int and token >= 0 for token in doc['eos_ids']) and
            doc['eos_ids'] == eos and g.positive_finite(doc['application_s']) and
            doc['application_s'] <= application_cap and g.memory_valid(doc['memory']),
            'Reader EOS, adapter, source wire, timing or memory differs')


def split_identity(slot, phase, previous, source_pin):
    return {'study': STUDY, 'protocol_sha256': PROSPECTIVE_PIN, 'source_receipt_sha256': source_pin,
            'model_key': previous['model_key'], 'slot': slot, 'phase': phase,
            'predecessor_terminal_sha256': previous['terminal_sha256']}


def split_matches(g, row, binding):
    return (type(row) is dict and type(row.get('slot')) is int and type(row.get('phase')) is int
            and g.matches(row, binding))


def original_eos(old, e314_work, slot, noted, key):
    folder = e314_work / f'run-{slot:02d}'
    path = folder / 'terminal.json'
    old.check(path, noted[key]['term'])
    terminal = old.read(path)
    require(terminal['model_key'] == key, 'Exact original terminal assignment differs')
    admit = folder / 'timing-admission.json'
    old.check(admit, terminal['timing_admission_sha256'])
    ids = old.read(admit)['effective_eos_ids']
    require(type(ids) is list and ids and all(type(token) is int and token >= 0 for token in ids),
            'Invalid original source of exact EOS ids')
    return ids


def reuse(g, old, folder, previous, source, adapter, eos, count, batches, budget):
    path = folder / 'terminal.json'
    old.check(path, previous['terminal_sha256'])
    terminal = old.read(path)
    binding = g.expected_binding(previous['model_key'])
    require(set(terminal) == g.TERMINAL_FIELDS and g.matches(terminal, binding) and
            terminal['status'] == 'complete' and type(terminal['rows']) is int and terminal['rows'] == count and
            terminal['gold_accessed'] is False, 'Wrong completed predecessor receipt')
    admission = folder / 'timing-admission.json'
    body = folder / 'predictions.json'
    old.check(admission, terminal['timing_admission_sha256'])
    old.check(body, terminal['output_sha256'])
    timing = old.read(admission)
    g.verify_admission(timing, binding, source)
    doc = old.read(body)
    require(set(doc) == g.PREDICTION_FIELDS and g.matches(doc, binding), 'Reused original prediction scope differs')
    verify_shared_result(g, doc, source, adapter, eos, terminal['timing_admission_sha256'], g.MAX_APPLICATION_S)
    modes = mode_records(g, doc['modes'], g.MODES, count, batches, budget)
    require(sum(v['timing']['decode_total_seconds'] for v in modes.values()) <= doc['application_s'] + 1e-9,
            'Decode clocks exceed original application duration')
    return modes, {'execution': 'reused-E324-complete', 'predecessor_terminal_sha256': previous['terminal_sha256'],
                   'scopes': [{'modes': list(g.MODES), 'terminal_sha256': previous['terminal_sha256'],
                               'output_sha256': terminal['output_sha256'],
                               'timing_admission_sha256': terminal['timing_admission_sha256'],
                               'application_s': doc['application_s'], 'timing_projection_s': timing['projection_s'],
                               'peak': doc['memory']}]}


def split_phase(g, old, folder, slot, phase, previous, source, adapter, eos, count, batches, budget):
    require({entry.name for entry in folder.iterdir()} == {'terminal.json', 'timing-admission.json', 'predictions.json'},
            'Split phase custody has extra or missing artifacts')
    binding = split_identity(slot, phase, previous, g.SOURCE_PIN)
    term_path = folder / 'terminal.json'
    terminal = old.read(term_path)
    require(type(terminal) is dict and set(terminal) == SPLIT_TERMINAL and split_matches(g, terminal, binding) and
            terminal['status'] == 'complete' and type(terminal['rows']) is int and terminal['rows'] == count and
            terminal['gold_accessed'] is False, 'Split terminal identity changed or phase incomplete')
    admission = folder / 'timing-admission.json'
    body = folder / 'predictions.json'
    old.check(admission, terminal['timing_admission_sha256'])
    old.check(body, terminal['output_sha256'])
    timing = old.read(admission)
    require(type(timing) is dict and set(timing) == SPLIT_TIMING and split_matches(g, timing, binding) and
            timing['go'] is True and timing['native_wire_opened_before_admission'] is False and
            timing['phase_modes'] == list(PHASES[phase]), 'Split timing identity, role order or opening fence differs')
    projected = verify_probe(g, timing['generated_probe'], source, phase)
    require(g.positive_finite(timing['phase_projection_s']) and projected <= PROJECTED_CAP and
            timing['phase_projection_s'] <= PROJECTED_CAP and isclose(timing['phase_projection_s'], projected,
            rel_tol=1e-12, abs_tol=1e-9), 'Split phase projection violates registered arithmetic or the 900s cap')
    doc = old.read(body)
    require(type(doc) is dict and set(doc) == SPLIT_RESULT and split_matches(g, doc, binding),
            'Split prediction identity or role fence differs')
    verify_shared_result(g, doc, source, adapter, eos, terminal['timing_admission_sha256'], APPLICATION_CAP)
    modes = mode_records(g, doc['modes'], PHASES[phase], count, batches, budget)
    require(sum(row['timing']['decode_total_seconds'] for row in modes.values()) <= doc['application_s'] + 1e-9,
            'Decode clocks exceed split application duration')
    return modes, {'phase': phase, 'modes': list(PHASES[phase]), 'terminal_sha256': old.sha(term_path),
                   'output_sha256': terminal['output_sha256'], 'timing_admission_sha256': terminal['timing_admission_sha256'],
                   'application_s': doc['application_s'], 'timing_projection_s': timing['phase_projection_s'],
                   'peak': doc['memory'], 'original_four_mode_projection_s': timing['generated_probe']['projection_s']}


def assemble(g, old, cfg, source, original, selected, e314_work, e324_work, split_work):
    roster = old.assignments(cfg)
    require(len(roster) == len(selected) == len(original) == 7 and set(selected) == set(range(7)),
            'Seven original identities must bind before full replay')
    winners = {f'run-{slot:02d}-phase-{phase}' for slot, item in selected.items()
               if item['kind'] == 'split' for phase in range(len(PHASES))}
    require(winners and {entry.name for entry in split_work.glob('run-*')} == winners,
            'Wrong split roster, reuse overlap or missing phase')
    count = cfg['scopes']['dev_rows']
    batches = source['geometry']['full_batches']
    budget = cfg['max_new_tokens']
    adapters = old.pins(cfg)
    output = {}
    for slot, triple in enumerate(roster):
        key = old.model_key(triple)
        previous = selected[slot]
        require(previous['model_key'] == key and previous['kind'] in ('reuse', 'split'), 'Changed model disposition')
        eos = original_eos(old, e314_work, slot, original, key)
        prior_dir = e324_work / f'run-{slot:02d}'
        # Reauthenticate the immutable predecessor even for groups executed in E333.
        old.check(prior_dir / 'terminal.json', previous['terminal_sha256'])
        adapter = adapters[key]['adapter_sha256']
        if previous['kind'] == 'reuse':
            modes, provenance = reuse(g, old, prior_dir, previous, source, adapter, eos, count, batches, budget)
            aggregate_scope = provenance['scopes'][0]
        else:
            records, scopes = {}, []
            for phase in range(len(PHASES)):
                path = split_work / f'run-{slot:02d}-phase-{phase}'
                phases, timing = split_phase(g, old, path, slot, phase, previous, source, adapter,
                                             eos, count, batches, budget)
                require(not records.keys() & phases.keys(), 'Visibility mode appears twice across physical jobs')
                records.update(phases)
                scopes.append(timing)
            require(set(records) == set(g.MODES), 'Split scopes do not form the original four visibility modes')
            modes = {mode: records[mode] for mode in g.MODES}
            provenance = {'execution': 'split-E333-two-scopes', 'predecessor_terminal_sha256': previous['terminal_sha256'],
                          'scopes': scopes}
            # These fields are only carried for the inherited row-oriented reducer.
            # A split model has no single comparable application timing scope.
            aggregate_scope = {'application_s': None, 'timing_projection_s': None, 'peak': None}
        rows = modes['full']['rows']
        before = original[key]['predictions']
        require(rows == before and g.encode(rows) == g.encode(before), 'Full context failed byte-exact E314 replay')
        output[key] = {'application_s': aggregate_scope['application_s'],
                       'timing_projection_s': aggregate_scope['timing_projection_s'], 'peak': aggregate_scope['peak'],
                       'modes': modes, 'provenance': provenance, 'old_terminal_sha256': original[key]['term'],
                       'full_row_list_canonical_sha256': sha256(g.encode(rows)).hexdigest(),
                       'complete_full_replay_rows': len(rows)}
    return output


def score_after_replay(g, old, cfg, source, verified, previous_grade, gold_path, author_path, original_note):
    require(len(verified) == 7 and sum(row['complete_full_replay_rows'] for row in verified.values()) ==
            7 * cfg['scopes']['dev_rows'], 'Every original full row must replay before any author code or label access')
    # The only entry point for the author code or sealed dev scorer role.
    author = old.reference_module(author_path, cfg['author_grader'])
    gold = old.opened_gold(gold_path, source, cfg)
    results = g.analysis(old, cfg, author, verified, gold, previous_grade)
    for architecture in results['pooled_by_architecture'].values():
        for mode in architecture.values():
            mode.pop('mean_checkpoint_native_decode_seconds')
    return {'study': STUDY, 'protocol_sha256': PROSPECTIVE_PIN, 'source_receipt_sha256': g.SOURCE_PIN,
            'status': 'complete_same_native_Ropes_development_field_visibility',
            'scopes': cfg['scopes'], 'source_geometry': source['geometry'],
            'source_wire_sha256': source['blind_wire_sha256'], 'author_grader_sha256': cfg['author_grader']['sha256'],
            'bootstrap_design': {'draws': g.DRAWS, 'seed': g.BOOTSTRAP_SEED, 'paired_seeds': cfg['model']['seeds'],
                                 'row_weighted_component_count': cfg['scopes']['dev_components']},
            'full_replay_completed_before_gold_access': True, 'native_test_accessed': False,
            'original_E314_terminal_sha256': {key: value['old_terminal_sha256'] for key, value in verified.items()},
            'E324_reuse_or_E333_split_provenance': {key: value['provenance'] for key, value in verified.items()},
            'full_canonical_row_list_sha256': {key: value['full_row_list_canonical_sha256']
                                              for key, value in verified.items()},
            'original_readback': original_note,
            'full_replay_rows_all_seven_models': sum(row['complete_full_replay_rows'] for row in verified.values()),
            'model_mode_rows_scored': 7 * len(g.MODES) * cfg['scopes']['dev_rows'],
            'timing_scope': 'Only per-lane native decode and per-job execution scope are reported.',
            'includes_no_raw_model_predictions_or_labels': True, 'results': results}


def main():
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    for name in ('e314-stage', 'e324-stage', 'source', 'e314-work', 'e324-work', 'split-work', 'gold', 'author', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    require(not a.output.exists(), 'Fresh aggregate path required')
    _, g = load_parent(a.e324_stage)
    old = g.inherited(a.e314_stage)
    cfg = old.plan()
    source = old.verify_source(a.source, g.SOURCE_PIN, cfg)
    original, previous_grade, note = g.verified_original(old, cfg, source, a.e314_work,
                                                         a.e324_stage / 'e314-published-summary.json')
    selected = selection(a.e324_work, g, cfg, source)
    verified = assemble(g, old, cfg, source, original, selected, a.e314_work, a.e324_work, a.split_work)
    require(cfg['scopes']['dev_rows'] == 1688, 'Exact E314 development denominator changed')
    packet = score_after_replay(g, old, cfg, source, verified, previous_grade, a.gold, a.author, note)
    print(old.write(a.output, packet), flush=True)


if __name__ == '__main__':
    main()
