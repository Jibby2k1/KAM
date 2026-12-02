"""Read one frozen PIQA checkpoint only after physical generated admission."""
from argparse import ArgumentParser
from collections import defaultdict
import importlib
import json
from pathlib import Path
import os
import sys
from time import monotonic

from common_e346 import (APP_MAX, BATCH, CONTINUATION, PROJECTION_MAX, PROTOCOL, SOURCE_RECEIPT,
                         STUDY, auth_blind, auth_receipt, batches, coordinates, decode, good_memory,
                         number, require, source_root)


CHECKS = ('repeat_exact', 'permutation_exact', 'causal_future_exact', 'visible_effect_positive',
          'valid_padding_positions_exact', 'projection_decisions_exact', 'finite_target_values')
FIELDS = ('setup_s', 'projected_s', 'memory', 'passed', 'cells', 'native_wire_opened_before_admission')
ADAPTER_HASH = 'model_fingerprints_sha256'


def generated_batch(mode, width, span, pair):
    generated = []
    for i in range(BATCH):
        n = max(span + 1, 4, min(4095, width) - i // 2)
        count = min(i // 2 + 1, span)
        size = max(count, span - 1 + (i % 2)) if mode in CONTINUATION else 0
        require(n > size and 4 <= n <= min(4095, width), 'generated_probe_geometry_overflow')
        seq = [pair[(i + j // 3 + int(j == n - 1)) % 2] for j in range(n)]
        generated.append({'tokens': seq, 'prefix': n - size if size else None,
                          'chars': 6 + i if size else None})
    return generated


class Reader:
    def __init__(self, model, stack, tokenizer, torch, precision, letter_ids, model_contract):
        self.model = model
        self.stack = stack
        self.tok = tokenizer
        self.torch = torch
        self.precision = precision
        self.letters = torch.tensor(letter_ids, device='cuda', dtype=torch.long)
        self.model_contract = model_contract

    def pack(self, rows, width):
        torch = self.torch
        raw_ids, raw_mask = self.model_contract.pack_cpu([r['tokens'] for r in rows], width, self.tok.pad_token_id)
        tokens = torch.tensor(raw_ids, device='cuda', dtype=torch.long)
        mask = torch.tensor(raw_mask, device='cuda', dtype=torch.bool)
        pos = (mask.long().cumsum(-1) - 1).clamp_min(0)
        return tokens, mask, pos

    def model_hidden(self, packed):
        self.stack.context(packed[1], False)
        try:
            with self.torch.inference_mode(), self.precision():
                result = self.model.model(input_ids=packed[0], attention_mask=packed[1], position_ids=packed[2],
                                          use_cache=False, past_key_values=None)
                return result.last_hidden_state
        finally:
            self.stack.reset()

    def project(self, hidden, batch_index, query, *, reference):
        with self.torch.inference_mode(), self.precision():
            if reference:
                logits = self.model.lm_head(hidden)[batch_index, query]
            else:
                logits = self.model.lm_head(hidden[batch_index, query])
        require(logits.dtype == self.torch.bfloat16 and logits.ndim == 2, 'unexpected_head_precision_or_geometry')
        return logits

    def scores(self, rows, width, mode, *, packed=None, reference=False, earlier_letter=False):
        if packed is None:
            packed = self.pack(rows, width)
        torch = self.torch
        hidden = self.model_hidden(packed)
        if mode not in CONTINUATION:
            index = torch.arange(BATCH, device='cuda')
            pos = torch.full((BATCH,), width - 1 - int(earlier_letter), device='cuda', dtype=torch.long)
            logits = self.project(hidden, index, pos, reference=reference)
            return tuple(logits.index_select(-1, self.letters).float().unbind())
        indices, query, targets, counts = [], [], [], []
        for i, sample in enumerate(rows):
            tokens = sample['tokens']
            begin = sample['prefix']
            suffix = tokens[begin:]
            counts.append(len(suffix))
            indices.extend([i] * len(suffix))
            query.extend(range(width - len(tokens) + begin - 1, width - 1))
            targets.extend(suffix)
        require(len(indices) == len(query) == len(targets) == sum(counts) and
                all(0 <= q < width - 1 for q in query), 'causal_solution_projection_index_differs')
        index = torch.tensor(indices, device='cuda', dtype=torch.long)
        pos = torch.tensor(query, device='cuda', dtype=torch.long)
        target = torch.tensor(targets, device='cuda', dtype=torch.long)
        logits = self.project(hidden, index, pos, reference=reference)
        with torch.inference_mode():
            values = torch.log_softmax(logits.float(), -1).gather(-1, target[:, None]).squeeze(-1)
            return tuple(values.split(counts))

    def check_scores(self, values, mode):
        if len(values) != BATCH:
            return False
        torch = self.torch
        return all(v.dtype == torch.float32 and v.ndim == 1 and v.numel() > 0 and
                   bool(torch.isfinite(v).all()) and
                   (bool((v <= 0).all()) if mode in CONTINUATION else v.numel() == 2) for v in values)

    def exact(self, left, right):
        return len(left) == len(right) and all(
            self.torch.equal(a.contiguous().view(self.torch.int32), b.contiguous().view(self.torch.int32))
            for a, b in zip(left, right))

    def row_scores(self, values, mode):
        if mode in CONTINUATION:
            sums = self.torch.stack([row.sum() for row in values]).tolist()
            return [(score, row.numel()) for score, row in zip(sums, values, strict=True)]
        return self.torch.stack(values).tolist()

    def decisions(self, values, rows, mode):
        if mode not in CONTINUATION:
            return tuple((a > b) - (a < b) for a, b in (v.tolist() for v in values))
        pairs = self.row_scores(values, mode)
        out = []
        for i in range(0, BATCH, 2):
            values_to_check = tuple((pairs[j][0], pairs[j][0] / pairs[j][1], pairs[j][0] / rows[j]['chars'])
                                    for j in (i, i + 1))
            out.extend((a > b) - (a < b) for a, b in zip(*values_to_check))
        return tuple(out)

    def timed(self, rows, width, mode):
        self.torch.cuda.synchronize()
        start = monotonic()
        values = self.scores(rows, width, mode)
        require(self.check_scores(values, mode), 'real_projection_control_or_finiteness_failed')
        cooked = self.row_scores(values, mode)
        self.torch.cuda.synchronize()
        return cooked, monotonic() - start, values

    def generated_checks(self, rows, width, mode, pair):
        torch = self.torch
        packed = self.pack(rows, width)
        tokens, mask, pos = packed
        expected_pos = [[0] * (width - len(s['tokens'])) + list(range(len(s['tokens']))) for s in rows]
        padding = pos.tolist() == expected_pos and mask.sum(-1).tolist() == [len(s['tokens']) for s in rows]

        base = self.scores(rows, width, mode, packed=packed)
        repeat = self.scores(rows, width, mode, packed=packed)
        permutation = (3, 0, 6, 1, 7, 2, 5, 4)
        after = self.scores([rows[i] for i in permutation], width, mode)
        restored = tuple(after[permutation.index(i)] for i in range(BATCH))

        def mutated(column):
            out = tokens.clone()
            out[:, column] = torch.where(out[:, column] == pair[0], pair[1], pair[0])
            return out, mask, pos

        earlier = mode not in CONTINUATION
        independent = self.scores(rows, width, mode, packed=packed, earlier_letter=earlier)
        future = self.scores(rows, width, mode, packed=mutated(width - 1), earlier_letter=earlier)
        visible = self.scores(rows, width, mode, packed=mutated(width - 2), earlier_letter=earlier)
        reference = self.scores(rows, width, mode, packed=packed, reference=True)
        delta = max(float((a - b).abs().max().item()) for a, b in zip(base, reference, strict=True))
        values = (base, repeat, restored, independent, future, visible, reference)
        return {
            'repeat_exact': self.exact(base, repeat), 'permutation_exact': self.exact(base, restored),
            'causal_future_exact': self.exact(independent, future),
            'visible_effect_positive': not self.exact(independent, visible),
            'valid_padding_positions_exact': padding,
            'projection_decisions_exact': self.decisions(base, rows, mode) == self.decisions(reference, rows, mode),
            'finite_target_values': all(self.check_scores(val, mode) for val in values),
        }, delta


def guard(started, memory):
    require(monotonic() - started <= APP_MAX and good_memory(memory()), 'physical_time_or_memory_limit')


def admit(reader, receipt, started, memory):
    cells = []
    token_pair = receipt['letter_token_ids']
    for row in receipt['physical_geometry']:
        if not row['batches']:
            continue
        guard(started, memory)
        mode, width, span = row['mode'], row['width'], row['maximum_solution_span']
        samples = generated_batch(mode, width, span, token_pair)
        checks, delta = reader.generated_checks(samples, width, mode, token_pair)
        reader.timed(samples, width, mode)
        seconds = [reader.timed(samples, width, mode)[1] for _ in range(2)]
        cells.append({'mode': mode, 'width': width, 'batches': row['batches'], 'generated_checks': checks,
                      'reference_max_delta': delta, 'seconds': seconds})
    setup = monotonic() - started
    projected = setup + 1.30 * sum((x['batches'] + 1) * max(x['seconds']) for x in cells) + 60.
    peak = memory()
    passed = (good_memory(peak) and 0 < setup < projected <= PROJECTION_MAX and
              all(number(x['reference_max_delta']) and x['generated_checks'].keys() == set(CHECKS) and
                  all(x['generated_checks'].values()) and 0 <= x['reference_max_delta'] <= .125 and
                  all(number(t) and t > 0 for t in x['seconds']) for x in cells))
    return {'setup_s': setup, 'projected_s': projected, 'memory': peak, 'passed': passed,
            'cells': cells, 'native_wire_opened_before_admission': False}


def infer(reader, wire, receipt, started, memory):
    outputs = {}
    clocks = defaultdict(list)
    for mode, width, real, physical in batches(wire):
        guard(started, memory)
        group = (mode, width)
        values, elapsed, all_values = reader.timed(physical, width, mode)
        if not clocks[group]:
            repeated, _second_elapsed, repeat_tensors = reader.timed(physical, width, mode)
            require(values == repeated and reader.exact(all_values, repeat_tensors), 'native_first_batch_repeat_differs')
        require(number(elapsed) and elapsed > 0, 'invalid_native_batch_clock')
        clocks[group].append(elapsed)
        for row, score in zip(real, values):
            key = (row['ordinal'], mode, row['solution'])
            result = {'ordinal': key[0], 'mode': key[1], 'solution': key[2]}
            if mode in CONTINUATION:
                result.update(logprob_sum=score[0], target_tokens=score[1], chars=row['chars'])
            else:
                result.update(logits=score)
            require(key not in outputs, 'duplicate_output_identity')
            outputs[key] = result
    require(outputs.keys() == set(coordinates()), 'incomplete_native_score_roster')
    width_timing = []
    for row in receipt['physical_geometry']:
        mode, width, count = row['mode'], row['width'], row['batches']
        if count:
            measured = clocks[(mode, width)]
            require(len(measured) == count, 'native_width_clocks_out_of_scope')
            width_timing.append({'mode': mode, 'width': width, 'seconds': measured, 'first_native_batch_repeat_exact': True})
    return [outputs[key] for key in coordinates()], width_timing


def run(args, result):
    started = monotonic()
    e334 = source_root(args.e334_site)
    sys.path.insert(0, str(e334))
    base = importlib.import_module('common_e334')
    require(Path(base.__file__).resolve().parent == e334, 'E334_list_check_inherited_shadowed')
    common, engine, load, adapters = base.load_parent(args.e314_stage)
    import torch

    cfg = common.plan()
    engine.require_runtime(cfg, torch)
    scopes = base.assigned(cfg)
    require(type(args.slot) is int and 0 <= args.slot < len(scopes), 'model_slot_out_of_scope')
    model_key = common.model_key(scopes[args.slot])
    pins = common.pins(cfg)
    base.verify_tokenizer(args.model_root / 'model', cfg['tokenizer_files'])
    require({p.name for p in args.inference.iterdir()} == {'reader-receipt.json', 'blind-wire.json'},
            'inference_directory_contains_outside_scope')
    receipt = auth_receipt(decode(base.private_read(args.inference / 'reader-receipt.json', 32000,
                                                      args.reader_receipt_sha256)), base)
    binding = {'study': STUDY, 'protocol_sha256': PROTOCOL, 'source_receipt_sha256': SOURCE_RECEIPT,
               'reader_receipt_sha256': args.reader_receipt_sha256, 'slot': args.slot, 'model_key': model_key}
    model, tokenizer, stack, actual = load.load_checkpoint(args.model_root, *scopes[args.slot])
    try:
        engine.authenticate_loaded(cfg, model, tokenizer, actual, pins[model_key])
        reader = Reader(model, stack, tokenizer, torch, adapters.mixed_precision, receipt['letter_token_ids'], base)
        memory = lambda: engine.memory(torch)
        torch.cuda.reset_peak_memory_stats()
        gate = admit(reader, receipt, started, memory)
        admit_pin = base.write_owner(result / 'admission.json', {**binding, **gate})
        if not gate['passed']:
            base.write_owner(result / 'terminal.json', {**binding, 'status': 'generated-admission-stop',
                             'responses': 0, 'admission_sha256': admit_pin, 'predictions_sha256': None, 'gold_accessed': False})
            return 2
        blind = auth_blind(decode(base.private_read(args.inference / 'blind-wire.json', 64 * 1024 * 1024,
                receipt['blind_wire_sha256'])), receipt, tokenizer)
        rows, clocks = infer(reader, blind, receipt, started, memory)
        guard(started, memory)
        body = {**binding, 'status': 'complete', 'admission_sha256': admit_pin, 'rows': rows,
                'source_wire_sha256': receipt['blind_wire_sha256'], 'letter_token_ids': receipt['letter_token_ids'],
                'base_checkpoint_registry_sha256': base.CHECKPOINT_REGISTRY_PIN, 'adapter_sha256': actual['adapter_sha256'],
                ADAPTER_HASH: base.sha(actual['model_fingerprints'].encode()), 'memory': memory(),
                'application_s': monotonic() - started, 'width_timing': clocks}
        pin = base.write_owner(result / 'predictions.json', body)
        guard(started, memory)
        base.write_owner(result / 'terminal.json', {**binding, 'status': 'complete', 'responses': len(rows),
                         'admission_sha256': admit_pin, 'predictions_sha256': pin, 'gold_accessed': False})
        print(json.dumps({'slot': args.slot, 'status': 'complete', 'responses': len(rows)}), flush=True)
        return 0
    finally:
        stack.close()


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('e334-site', 'e314-stage', 'model-root', 'inference', 'work'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--slot', type=int, required=True)
    cli.add_argument('--reader-receipt-sha256', required=True)
    args = cli.parse_args()
    os.umask(0o077)
    result = args.work / f'run-{args.slot:02d}'
    result.mkdir(mode=0o700)
    raise SystemExit(run(args, result))
