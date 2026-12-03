"""Keyless E638 physical equal-dose crossover on the exact E632 stock runtime."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
from time import monotonic

import numpy as np

import represented_e632 as edit
import represented_e642 as paired
import run_e632 as base


HERE = Path(__file__).resolve().parent
STUDY = 'kam-e642-menu-equal-dose-v1'
PROTOCOL = '396abab3556ad75facecab3cd82ed7d64d737db26652b4830ce2bcd72b1faa78'
REGISTRATION = 'd20ce0d73257f47a15847ad5b0bb4c757ca50d66c195a81c02e3e440c0a9783a'
E632_GRADE = '409567af5fa5263877eacec4ccc6c8565bba7d020bb3ffd0a93e71b3816c24be'
E632_STAGE = '507fdea8fef6a54175bc4e3831b72594c2915f01e1015ed06b0eed1d821386a0'
PINNED = {'source/PROSPECTIVE_E638.md': PROTOCOL, 'source/REGISTRATION_E638.json': REGISTRATION,
          'source/equal_dose_e638.py': '64d19df481a4d93ba68aaa5286f483fd401191537ff83223511f3523ab1d045a',
          'source/run_e632.py': '3ede2feaf2bf731c07758f49b88a4d1ada60e6e814d1879b1dc55b06832c98ad',
          'source/represented_e632.py': 'ab588da6e1faf850a9d73d791860e77f20c6081f7271621aa78ccc764556f462'}


class Physical(base.Physical):
    # Same E632 attention mask, positions, precision, BandTap, and readout.
    def __call__(self, family, layout, category, *, stock=False, observe=False, prepared=None, position=None, action=None, readout=True):
        if prepared is None:
            return super().__call__(family, layout, category, stock=stock, observe=observe,
                                    position=position, action=action, readout=readout)
        self.bound()
        self.calls.take(category)
        paired.need(type(family) is int and 0 <= family < self.tokens.shape[0]
                    and type(layout) is int and 0 <= layout < 2 and not stock and not observe,
                    'registered-edited-b8-forward-geometry')
        base.no_hooks(self.model)
        paired.need(type(prepared) is paired.Prepared and prepared.family == self.families[family]
                    and prepared.role == self.role and position in edit.BANDS
                    and action in (*edit.TREATMENTS, 'same-world'), 'pre-admitted-frozen-paired-write-only')
        expected, issued = prepared.operands(layout, position, action)
        tap = edit.BandTap(self.model, self.ops, position, self.ops.from_bits(expected), self.ops.from_bits(issued))
        t = self.t
        payload = t.as_tensor(self.tokens[family, layout].copy(), dtype=t.long, device='cuda')
        paired.need(tuple(payload.shape) == (edit.BATCH, edit.WIDTH), 'fixed-b8-all-original-positions')
        with tap:
            result = self.model.model(input_ids=payload, attention_mask=self.physical,
                                      position_ids=self.positions, use_cache=False)
        base.no_hooks(self.model)
        hidden = result.last_hidden_state
        paired.need(self.ops.valid(hidden, edit.FULL_SHAPE), 'finite-bf16-stock-output-hidden')
        full = None
        if readout:
            full = self.model.lm_head(hidden[:, edit.READOUT, :].contiguous())
            paired.need(self.ops.valid(full, (edit.BATCH, edit.VOCAB)), 'finite-original-full-vocabulary-logits')
        return full, None


def capture_matched_role(driver, handles, strata, role, anchors, synchronize, tally):
    prepared, total_match, worst_match, worst_capture_and_prepare, noop_seconds = [], 0.0, 0.0, 0.0, 0.0
    audit = paired.Audit()
    for family, (handle, stratum) in enumerate(zip(handles, strata, strict=True)):
        t0 = monotonic()
        rectangle = np.empty((2, *edit.FULL_SHAPE), dtype='<u2')
        for layout in range(2):
            full, words = driver(family, layout, 'capture', observe=True, readout=family < base.TECH_FAMILIES)
            paired.need(type(words) is np.ndarray and words.shape == edit.FULL_SHAPE and edit.finite_bf16(words),
                        'complete-original-finite-68-row-donor')
            if family < base.TECH_FAMILIES:
                paired.need(np.array_equal(anchors[family,layout], driver.words(full)), 'returning-none-full-vocab-parity')
                tally['capture_returning_none_rows'] += edit.BATCH
            rectangle[layout] = words
        synchronize()
        match_t0 = monotonic()
        current = paired.prepare(role, handle, rectangle, stratum, audit, driver.bound)
        match_time = monotonic()-match_t0
        total_match += match_time
        worst_match = max(worst_match, match_time)
        prepared.append(current)
        synchronize()
        driver.bound()
        worst_capture_and_prepare = max(worst_capture_and_prepare, monotonic()-t0)
        if family < base.TECH_FAMILIES:
            noop_t0 = monotonic()
            for layout in range(2):
                for pos in edit.POSITIONS:
                    unchanged = driver(family, layout, 'technical', prepared=current, position=pos, action='same-world')[0]
                    paired.need(np.array_equal(anchors[family,layout], driver.words(unchanged)),
                                'same-world-write-exact-full-logit-parity')
                    tally['same_world_'+pos+'_rows'] += edit.BATCH
            synchronize()
            noop_seconds += monotonic()-noop_t0
    measured = {'measured_total_s': total_match, 'max_family_s': worst_match,
                'projected_assessment_matching_s': 128*worst_match}
    return prepared, audit.seal(len(handles)), 64*worst_capture_and_prepare, noop_seconds, measured


def validate_parent(path):
    parent = json.loads(base.read(path, E632_GRADE, 262_144))
    paired.need(parent.get('stage_sha256') == E632_STAGE and parent.get('status') == 'assessment-graded'
                and parent.get('role') == 'assessment' and parent.get('families') == 128
                and parent.get('technical_pass') is True and parent.get('stock_pass') is True
                and parent.get('classification') == 'menu-following' and parent.get('keys_stayed_local') is True
                and parent.get('row_scores_or_targets_emitted') is False,
                'exact-complete-positive-e632-parent')


def common_card(args, card, runtime, commission_pin):
    paired.need(card['source_sha256'] == args.source_sha256 and card['protocol_sha256'] == PROTOCOL
                and card['registration_sha256'] == REGISTRATION and card['e632_grade_sha256'] == E632_GRADE
                and card['commissioning_grade_sha256'] == commission_pin and card['role'] == args.role,
                'physical-worker-prior-and-linked-authority-chain')
    return {'study': STUDY, 'role': args.role, 'stage_sha256': args.stage_sha256, 'source_sha256': args.source_sha256,
            'e638_protocol_sha256': PROTOCOL, 'e638_registration_sha256': REGISTRATION,
            'e632_safe_assessment_sha256': E632_GRADE, 'commissioning_grade_sha256': commission_pin,
            'worker_sha256': args.worker_sha256, 'prompt_sha256': card['prompt_sha256'],
            'family_roster_sha256': card['family_roster_sha256'], 'families': edit.ROLES[args.role],
            'batch_size': edit.BATCH, 'width': edit.WIDTH, 'backend': base.BACKEND, 'runtime': runtime,
            'model': list(base.MODEL), 'keys_opened': False}


def technical_card(common, tally, dose, timing, match_timing, cap, peak):
    paired.need(dose['engagement']['pass'] is True, 'matching-engagement-before-technical-pass')
    paired.need(set(match_timing) == {'measured_total_s', 'max_family_s', 'projected_assessment_matching_s'}
                and all(type(v) is float and math.isfinite(v) and v > 0 for v in match_timing.values())
                and match_timing['projected_assessment_matching_s'] == 128*match_timing['max_family_s']
                and match_timing['projected_assessment_matching_s'] <= 2*timing['commissioning_capture_s']
                and match_timing['measured_total_s'] <= common['families']*match_timing['max_family_s']*(1+1e-12),
                'captured-matcher-time-included-in-projected-cap')
    return base.technical_card(common, tally, dose, timing, cap, peak) | {'matching_timing': match_timing}


def physical_run(args, worker, old, tokens, menus, handles, strata, commission_pin, begun, progress):
    import torch

    offline = (os.environ.get('HF_HUB_OFFLINE') == '1' and os.environ.get('TRANSFORMERS_OFFLINE') == '1'
               and not os.environ.get('SLURM_ARRAY_TASK_ID'))
    paired.need(offline and torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0,
                'offline-exactly-one-registered-cuda-device')
    setup_t0 = monotonic()
    runtime, model_identity, load_model, cast = old.gpu_runtime(args, base.NUMERIC, torch)
    paired.need(runtime == base.RUNTIME and model_identity == base.MODEL, 'exact-inherited-runtime-and-stock-model-revision')
    torch.cuda.reset_peak_memory_stats()
    calls = base.Calls(args.role)
    tally = dict.fromkeys(base.CANARY_NAMES, 0)

    def bound():
        return old.bound(torch, begun, base.NUMERIC)

    def load():
        bound()
        model, tokenizer = load_model(args.model)
        del tokenizer
        old.assert_model(torch, model, torch.bfloat16)
        base.no_hooks(model)
        driver = Physical(torch, model, tokens, menus, handles, args.role, calls, bound)
        torch.cuda.synchronize()
        bound()
        return model, driver

    progress.update(phase='stock-physical-canaries-and-matched-dose-admission', model_attempted=True)
    model, original = load()
    setup = monotonic()-setup_t0
    with old.forced_math(torch, cast):
        anchors, baseline = base.first_parity(original, torch.cuda.synchronize, tally)
        prepared, dose, capture, same_world, matching = capture_matched_role(
            original, handles, strata, args.role, anchors, torch.cuda.synchronize, tally)
    if dose['engagement']['pass'] is not True:
        progress.update(complete_dose_engagement=dose, live_matching_timing=matching)
        raise paired.Stop('e642-engagement-failed-before-edited-timing-and-role-scores')
    base.no_hooks(model)
    del original, model
    reload_t0 = monotonic()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    model, clean = load()
    setup += monotonic()-reload_t0
    common = common_card(args, worker, runtime, commission_pin)
    progress['phase'] = 'pristine-reload-and-full-shape-budget'
    with old.forced_math(torch, cast):
        replay, edited, compact = base.reload_and_numerical_probes(clean, prepared, anchors, torch.cuda.synchronize, tally)
        del anchors
        calls.verify(before_scoring=True)
        timing = {'model_load_and_fixed_setup_s': setup, 'commissioning_capture_s': capture,
                  'technical_replay_s': baseline+same_world+replay,
                  'worst_edited_score_b8_s': edited, 'worst_compact_reduce_b8_s': compact}
        tech = technical_card(common, tally, dose, timing, matching, bound(), int(torch.cuda.max_memory_reserved()))
        tech_pin = base.write(args.output/'technical.safe.json', base.wire(tech))
        progress['technical_sha256'] = tech_pin
        paired.need(args.role == 'commissioning' or tech['assessment_projected_seconds'] < base.NUMERIC['app_max_seconds'],
                    'assessment-live-engineering-projection-cap')
        progress['phase'] = 'complete-compact-only-menu-scoring'
        values = base.score(clean, args.role, prepared)
    torch.cuda.synchronize()
    old.assert_model(torch, model, torch.bfloat16)
    base.no_hooks(model)
    bound()
    calls.verify()
    progress['phase'] = 'sealed-compact-output'
    return base.publish(args, common, tech_pin, values, calls, monotonic()-begun, int(torch.cuda.max_memory_reserved()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role', required=True, choices=edit.ROLES)
    for name in ('worker', 'e568-source', 'e500', 'parent', 'e632-safe', 'model', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    for name in ('stage-sha256', 'source-sha256', 'worker-sha256'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--commissioning-grade', type=Path)
    p.add_argument('--commissioning-grade-sha256')
    args = p.parse_args()
    begun = monotonic()
    paired.need(args.output.is_absolute() and args.output.parent.resolve(strict=True) == args.output.parent,
                'fresh-canonical-role-output')
    args.output.mkdir(mode=0o700)
    progress = {'phase': 'source-and-commissioning-custody', 'model_attempted': False, 'technical_sha256': None}
    try:
        names = base.manifest(HERE.parent, 'E642_STAGE.sha256', args.stage_sha256, nested=True)
        required = {'source/run_e642.py', 'source/represented_e642.py', 'source/fixture_physical_e642.py',
                    'source/source_e642.py', 'source/E642_SOURCE.sha256'} | PINNED.keys()
        paired.need(required <= names.keys() and all(names[k] == v for k,v in PINNED.items())
                    and names['source/E642_SOURCE.sha256'] == args.source_sha256, 'complete-fixed-assembled-physical-stage')
        validate_parent(args.e632_safe)
        import source_e642 as source

        paired.need(source.stage(args.source_sha256) == args.source_sha256 and source.PROTOCOL == PROTOCOL
                    and source.REGISTRATION == REGISTRATION and source.E632_GRADE == E632_GRADE,
                    'exact-independent-source-authority')
        commission = source.scope_gate(args.role, stage_sha256=args.stage_sha256, source_sha256=args.source_sha256,
                                       commissioning_grade=args.commissioning_grade,
                                       commissioning_grade_sha256=args.commissioning_grade_sha256)
        worker, rows = source.load_worker(args.worker, args.worker_sha256, stage_sha256=args.stage_sha256,
                                          role=args.role, commissioning_grade_sha256=commission)
        common_card(args, worker, base.RUNTIME, commission)
        tokens, menus, handles = base.numeric_rows(rows, args.role, worker)
        expected_handles, strata = paired.source_roster(args.role)
        paired.need(handles == expected_handles, 'exact-hash-role-source-order-and-strata')
        old = base.runtime_source(args.e568_source)
        print(physical_run(args, worker, old, tokens, menus, handles, strata, commission, begun, progress))
    except Exception as error:
        reason = str(error)
        if isinstance(error, paired.match.Stop):
            reason = 'e642-'+reason
        base.write(args.output/'stopped.safe.json', base.wire({
            'study': STUDY, 'role': args.role, 'stage_sha256': args.stage_sha256, 'status': 'stopped',
            'keys_opened': False, 'exception_type': type(error).__name__,
            'reason': reason if re.fullmatch(r'e(?:500|568|632|642)-[a-z0-9-]+', reason) else 'runtime-or-input-exception',
            **progress,
        }))
        raise SystemExit('e642-stopped-see-count-only-receipt') from None


if __name__ == '__main__':
    main()
