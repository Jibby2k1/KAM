"""Group an original ROPES reader into two exact inference resource scopes."""

from argparse import ArgumentParser
from hashlib import file_digest
import importlib
import json
from math import isclose
import os
from pathlib import Path
import sys
from time import monotonic


HERE = Path(__file__).resolve().parent
STUDY = 'kam-e333-ropes-split-visibility-v1'
PROSPECTIVE_PIN = '9988a636f08e4584109cbe290312c1753e789e9159ce2e2eeb287fc96a3a41c7'
E324_MANIFEST = 'cc4c87a8f42a9ea2ebf90d8a57d459e158fa86550c171ba0b5837eaf4a3d006b'
PHASES = (('full', 'hide-both'), ('hide-background', 'hide-situation'))
PROJECTED_CAP = 900
APPLICATION_CAP = 1040


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_parent(e324_stage):
    parent = e324_stage.resolve()
    manifest = parent / 'E324_STAGE.sha256'
    require(digest(manifest) == E324_MANIFEST, 'Original E324 stage manifest differs')
    for row in manifest.read_text().splitlines():
        pin, name = row.split(maxsplit=1)
        file = (parent / name).resolve()
        require(file.is_relative_to(parent) and digest(file) == pin, 'Original E324 file differs')
    require(digest(HERE / 'PROSPECTIVE_E333.md') == PROSPECTIVE_PIN, 'E333 prospective source differs')
    sys.path.insert(0, str(parent))
    modules = [importlib.import_module(name) for name in ('run_e324', 'grade_e324')]
    require(all(Path(module.__file__).resolve().parent == parent for module in modules), 'E324 module shadowed')
    return tuple(modules)


def verify_probe(old_grade, probe, source):
    probe_fields = (old_grade.ADMISSION_BASICS - old_grade.BINDING_FIELDS) | {'preflight_elapsed_s'}
    require(set(probe) in (probe_fields, probe_fields | old_grade.BINDING_FIELDS), 'Unexpected generated E324 probe fields')
    widths = probe['generated_input_widths']
    times = probe['forced_by_mode_s']
    require(all(probe[name] is True for name in old_grade.ADMISSION_PARITY_FLAGS) and
            probe['native_wire_opened_before_admission'] is False and probe['original_geometry'] == source['geometry']
            and old_grade.memory_valid(probe['memory']) and old_grade.positive_finite(probe['preflight_elapsed_s'])
            and isinstance(widths, list) and len(widths) == 8 and len(set(widths)) >= 3
            and all(type(w) is int and 0 < w <= 422 for w in widths)
            and set(times) == set(old_grade.MODES)
            and all(isinstance(values, list) and len(values) == 2 and all(old_grade.positive_finite(t) for t in values)
                    for values in times.values()), 'E324 generated probe or numerical controls differ')
    projected = phase_projection(probe, source, old_grade.MODES)
    require(old_grade.positive_finite(projected) and old_grade.positive_finite(probe['projection_s']) and
            type(probe['go']) is bool and isclose(projected, probe['projection_s'], abs_tol=1e-9, rel_tol=1e-12) and
            probe['go'] == (projected <= old_grade.MAX_PROJECTION_S), 'E324 aggregate projection scope differs')


def phase_projection(probe, source, modes):
    times = probe['forced_by_mode_s']
    return probe['preflight_elapsed_s'] + 1.2 * source['geometry']['full_batches'] * sum(max(times[role]) for role in modes) + 70


def selection(e324_work, old_grade, cfg, source):
    from common_e314 import assignments, check, model_key, read

    require({file.name for file in e324_work.glob('run-*') if file.is_dir()} == {f'run-{i:02d}' for i in range(7)},
            'All original E324 reader slots must resolve before splitting any')
    roster = {}
    for slot, triple in enumerate(assignments(cfg)):
        key = model_key(triple)
        folder = e324_work / f'run-{slot:02d}'
        terminal = folder / 'terminal.json'
        row = read(terminal)
        binding = old_grade.expected_binding(key)
        require(old_grade.matches(row, binding) and row['gold_accessed'] is False, 'Old E324 terminal is out of scope')
        path = folder / 'timing-admission.json'
        check(path, row['timing_admission_sha256'])
        timing = read(path)
        require(old_grade.matches(timing, binding), 'Old E324 timing is bound to another reader')
        if row['status'] == 'complete':
            require(set(row) == old_grade.TERMINAL_FIELDS and row['rows'] == cfg['scopes']['dev_rows'],
                    'Old E324 complete terminal scope differs')
            old_grade.verify_admission(timing, binding, source)
            kind = 'reuse'
        else:
            require(set(row) == set(binding) | {'status', 'timing_admission_sha256', 'gold_accessed', 'native_wire_opened'}
                    and row['status'] == 'generated-admission-stop' and row['native_wire_opened'] is False
                    and timing['go'] is False and timing['projection_s'] > old_grade.MAX_PROJECTION_S
                    and not any((folder / name).exists() for name in ('predictions.json', 'masked_geometry.json')),
                    'E324 stop is not eligible for projected-time splitting')
            verify_probe(old_grade, timing, source)
            kind = 'split'
        roster[slot] = {'kind': kind, 'terminal_sha256': digest(terminal), 'model_key': key}
    require(len(roster) == 7 and any(row['kind'] == 'split' for row in roster.values()), 'No supported E324 split case')
    return roster


def native_identity(slot, phase, predecessor, source_pin):
    return {'study': STUDY, 'protocol_sha256': PROSPECTIVE_PIN, 'source_receipt_sha256': source_pin,
            'model_key': predecessor['model_key'], 'slot': slot, 'phase': phase,
            'predecessor_terminal_sha256': predecessor['terminal_sha256']}


def run(args, original, old_grade, cfg, source, selected):
    from common_e314 import assignments, check, pins, read, validate_tok, validate_wire, write

    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import generate, mixed_precision, pad
    from materialize_e314 import prompt_parts
    from runner_e314 import authenticate_loaded, generated, memory, require_runtime

    start = monotonic()
    require(args.index is not None and 0 <= args.index < 14, 'Unexpected split Slurm slot')
    slot, phase = divmod(args.index, 2)
    prior = selected[slot]
    require(prior['kind'] == 'split', 'Original reader already has a complete four-mode record')
    require_runtime(cfg, torch)
    where = args.work / f'run-{slot:02d}-phase-{phase}'
    where.mkdir(mode=0o700)
    binding = native_identity(slot, phase, prior, original.SOURCE_PIN)
    require(set(path.name for path in args.inference.iterdir()) == {'source-receipt.json', 'blind-wire.json'},
            'Unexpected E324 inference custody inventory')
    validate_tok(args.model_root / 'model', cfg)
    model, tok, stack, meta = load_checkpoint(args.model_root, *assignments(cfg)[slot])
    modes = PHASES[phase]
    try:
        eos_ids = authenticate_loaded(cfg, model, tok, meta, pins(cfg)[prior['model_key']])
        engine = model, stack, tok, torch, pad, mixed_precision
        torch.cuda.reset_peak_memory_stats()
        preflight = original.combined_preflight(engine, source, start, generate, generated, memory, prompt_parts)
        verify_probe(old_grade, preflight, source)
        projected = phase_projection(preflight, source, modes)
        timing_pin = write(where / 'timing-admission.json', {**binding, 'generated_probe': preflight,
                           'phase_projection_s': projected, 'phase_modes': list(modes), 'go': 0 < projected <= PROJECTED_CAP,
                           'native_wire_opened_before_admission': False})
        require(0 < projected <= PROJECTED_CAP, 'Split projection still exceeds frozen resource cap')
        file = args.inference / 'blind-wire.json'
        check(file, source['blind_wire_sha256'])
        rows = read(file)
        groups = validate_wire(rows, source, cfg, len(tok))
        pairs, _ = original.safe_source_geometry(rows, tok)
        result = {}
        for mode in modes:
            predictions = [None] * len(rows)
            times = []
            for batch in groups:
                require(monotonic() - start <= APPLICATION_CAP and old_grade.memory_valid(memory(torch)), 'Split resource bound reached')
                text = [rows[i]['tokens'] for i in batch]
                mask = [original.hidden_for(mode, pairs[i]) for i in batch]
                out, seconds = original.batch_decode(text, mask, tok.pad_token_id, engine)
                if not times:
                    again, _ = original.batch_decode(text, mask, tok.pad_token_id, engine)
                    require(again == out, 'Split first native batch repeat differs')
                times.append(seconds)
                for ordinal, (completion, ids, stop) in zip(batch, out, strict=True):
                    predictions[ordinal] = {'ordinal': ordinal, 'completion': completion, 'generated_tokens': len(ids), 'stop': stop}
            result[mode] = {'rows': predictions, 'native_batch_seconds': times, 'first_batch_repeated_exactly': True}
        elapsed = monotonic() - start
        peak = memory(torch)
        require(elapsed <= APPLICATION_CAP and old_grade.memory_valid(peak), 'Split complete resource bound reached')
        payload = write(where / 'predictions.json', {**binding, 'source_wire_sha256': source['blind_wire_sha256'],
                        'adapter_sha256': meta['adapter_sha256'], 'timing_admission_sha256': timing_pin,
                        'application_s': elapsed, 'memory': peak, 'eos_ids': eos_ids, 'modes': result})
        write(where / 'terminal.json', {**binding, 'status': 'complete', 'rows': len(rows),
              'output_sha256': payload, 'timing_admission_sha256': timing_pin, 'gold_accessed': False})
    finally:
        stack.close()


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('e314-stage', 'e324-stage', 'e324-work', 'inference'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('work', 'model-root'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--index', type=int)
    parser.add_argument('--select-only', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    original, old_grade = load_parent(args.e324_stage)
    old_grade.inherited(args.e314_stage)
    original.open_parent(args.e314_stage)
    from common_e314 import plan, verify_source

    cfg = plan()
    source = verify_source(args.inference / 'source-receipt.json', original.SOURCE_PIN, cfg)
    selected = selection(args.e324_work, old_grade, cfg, source)
    if args.select_only:
        print(json.dumps(selected, sort_keys=True))
    else:
        require(args.work is not None and args.model_root is not None, 'Fresh run and model paths are required')
        run(args, original, old_grade, cfg, source, selected)


if __name__ == '__main__':
    main()
