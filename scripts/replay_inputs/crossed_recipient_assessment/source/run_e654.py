"""Keyless fixed-position crossed-recipient BF16 worker for frozen E649."""

import argparse
import gc
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
from time import monotonic

import numpy as np

import represented_e632 as edit
import represented_e654 as crossed
import run_e632 as old


HERE=Path(__file__).resolve().parent
STUDY='kam-e654-crossed-recipient-dose-v1'
PROTOCOL='f132538826b78044edee82345edcebe6bf37e31b13b9ec91aeb72694cf15f2d3'
REGISTRATION='83328c023abeb1106cb2bda405771ec52fb990be74cc064e88037fe5c9752396'
E644_GRADE='56d992cbaf3534f5c0f78b0663a2eb3175f054b63531f8a276cd7f6319c51981'
E644_STAGE='70c69f8758f11e521752e82b494e0fbde9812894c5dbb0c776ddbef1c0943c82'
PINNED={'source/PROSPECTIVE_E649.md':PROTOCOL,'source/REGISTRATION_E649.json':REGISTRATION,
        'source/cross_bf16_e649.py':'5a08d959c23c6ff6be02d845a5422b9d5263591a828eb76220d1f09022bb8673',
        'source/equal_dose_e638.py':'64d19df481a4d93ba68aaa5286f483fd401191537ff83223511f3523ab1d045a',
        'source/run_e632.py':'3ede2feaf2bf731c07758f49b88a4d1ada60e6e814d1879b1dc55b06832c98ad',
        'source/represented_e632.py':'ab588da6e1faf850a9d73d791860e77f20c6081f7271621aa78ccc764556f462'}
ACTIONS=tuple((p,s) for p in edit.POSITIONS for s in edit.LAYOUTS)
ARMS=('baseline',*(f'{p}-source-{s}' for p,s in ACTIONS))


def role_arms(role):
    crossed.need(role in edit.ROLES,'registered-physical-role')
    return ARMS[:1] if role=='commissioning' else ARMS


def call_plan(role):
    n=edit.ROLES[role]
    scoring=2*n*len(role_arms(role))
    return {'capture_b8':2*n,'technical_b8':128,'score_b8':scoring,'total_planned_b8':2*n+128+scoring,
            'hard_cap_b8':384 if role=='commissioning' else 1792}


class Calls(old.Calls):
    def __init__(self,role):
        self.plan=call_plan(role)
        self.counts=dict.fromkeys(('capture_b8','technical_b8','score_b8'),0)


class Physical(old.Physical):
    def __call__(self,family,layout,category,*,stock=False,observe=False,prepared=None,position=None,action=None,readout=True):
        if prepared is None:
            return super().__call__(family,layout,category,stock=stock,observe=observe,
                                    position=position,action=action,readout=readout)
        self.bound()
        self.calls.take(category)
        crossed.need(type(family) is int and 0 <= family < self.tokens.shape[0] and type(layout) is int
                     and 0 <= layout < 2 and not stock and not observe,'edited-fixed-b8-recipient-geometry')
        old.no_hooks(self.model)
        crossed.need(type(prepared) is crossed.Prepared and prepared.family == self.families[family]
                     and prepared.role == self.role and position in edit.BANDS
                     and action in (*edit.LAYOUTS,'same-world'),'pre-admitted-immutable-crossed-write')
        host,issued=prepared.operands(layout,position,action)
        tap=edit.BandTap(self.model,self.ops,position,self.ops.from_bits(host),self.ops.from_bits(issued))
        t=self.t
        ids=t.as_tensor(self.tokens[family,layout].copy(),dtype=t.long,device='cuda')
        crossed.need(tuple(ids.shape)==(edit.BATCH,edit.WIDTH),'all-original-b8-position-shape')
        with tap:
            result=self.model.model(input_ids=ids,attention_mask=self.physical,position_ids=self.positions,use_cache=False)
        old.no_hooks(self.model)
        hidden=result.last_hidden_state
        crossed.need(self.ops.valid(hidden,edit.FULL_SHAPE),'finite-exact-physical-hidden-retention')
        logits=None
        if readout:
            logits=self.model.lm_head(hidden[:,edit.READOUT,:].contiguous())
            crossed.need(self.ops.valid(logits,(edit.BATCH,edit.VOCAB)),'finite-exact-physical-menu-carrier')
        return logits,None


def capture_role(driver,handles,strata,role,anchors,sync,tally):
    audit=crossed.Audit()
    prepared=[]
    match_sum=worst_match=worst_capture=noop_clock=0.
    for f,(handle,stratum) in enumerate(zip(handles,strata,strict=True)):
        start=monotonic()
        states=np.empty((2,*edit.FULL_SHAPE),dtype='<u2')
        for r in range(2):
            logits,words=driver(f,r,'capture',observe=True,readout=f<old.TECH_FAMILIES)
            crossed.need(type(words) is np.ndarray and words.shape == edit.FULL_SHAPE and edit.finite_bf16(words),
                         'complete-finite-68-row-layout-capture')
            states[r]=words
            if f<old.TECH_FAMILIES:
                crossed.need(np.array_equal(anchors[f,r],driver.words(logits)),'returning-none-full-vocabulary-parity')
                tally['capture_returning_none_rows']+=edit.BATCH
        sync()
        started=monotonic()
        current=crossed.prepare(role,handle,states,stratum,audit,driver.bound)
        duration=monotonic()-started
        match_sum+=duration
        worst_match=max(duration,worst_match)
        prepared.append(current)
        sync()
        driver.bound()
        worst_capture=max(worst_capture,monotonic()-start)
        if f<old.TECH_FAMILIES:
            start=monotonic()
            for r in range(2):
                for p in edit.POSITIONS:
                    unchanged,_=driver(f,r,'technical',prepared=current,position=p,action='same-world')
                    crossed.need(np.array_equal(anchors[f,r],driver.words(unchanged)),'same-world-write-full-vocabulary-parity')
                    tally['same_world_'+p+'_rows']+=edit.BATCH
            sync()
            noop_clock+=monotonic()-start
    match={'measured_total_s':match_sum,'max_family_s':worst_match,'projected_assessment_matching_s':128*worst_match}
    return prepared,audit.seal(len(handles)),64*worst_capture,noop_clock,match


def reload_probes(driver,prepared,anchors,sync,tally):
    start=monotonic()
    edited=reduce=0.
    coverage={}
    for family in range(old.TECH_FAMILIES):
        for r in range(2):
            again=driver(family,r,'technical')[0]
            crossed.need(np.array_equal(anchors[family,r],driver.words(again)),'pristine-reload-full-vocabulary-parity')
            tally['pristine_reload_rows']+=edit.BATCH
            p,s=ACTIONS[family%len(ACTIONS)]
            coverage[r,p,s]=coverage.get((r,p,s),0)+1
            sync()
            begun=monotonic()
            after,_=driver(family,r,'technical',prepared=prepared[family],position=p,action=s)
            sync()
            edited=max(edited,monotonic()-begun)
            begun=monotonic()
            driver.compact(after,family,r)
            sync()
            reduce=max(reduce,monotonic()-begun)
            tally['edited_timing_probe_rows']+=edit.BATCH
    crossed.need(coverage == {(r,p,s):2 for r in range(2) for p,s in ACTIONS},'two-edited-timing-probes-each-of-eight-cells')
    return monotonic()-start,edited,reduce


def score(driver,role,prepared):
    n=edit.ROLES[role]
    arms=role_arms(role)
    values=np.empty((len(arms),n,2,2,2,2,2),dtype='<f4')
    for a in range(len(arms)):
        for f in range(n):
            for r in range(2):
                kwargs={}
                if a:
                    position,source=ACTIONS[a-1]
                    kwargs={'prepared':prepared[f],'position':position,'action':source}
                logits,_=driver(f,r,'score',**kwargs)
                values[a,f,r]=driver.compact(logits,f,r).reshape(2,2,2,2)
    return values


def validate_parent(path):
    a=json.loads(old.read(path,E644_GRADE,262_144))
    decision=a.get('decision',{})
    crossed.need(a.get('stage_sha256')==E644_STAGE and a.get('study')=='kam-e642-menu-equal-dose-v1'
                 and a.get('status')=='assessment-graded' and a.get('role')=='assessment' and a.get('families')==128
                 and a.get('complete') is True and a.get('technical_pass') is True and a.get('stock_pass') is True
                 and a.get('match_engagement_passed') is True and a.get('classification')=='below-one-logit'
                 and decision.get('adjusted_lower_all_first_seven_positive') is True
                 and decision.get('excludes_one_logit_at_this_dose') is True
                 and a.get('keys_stayed_local') is True and a.get('row_scores_or_targets_emitted') is False,
                 'exact-positive-but-below-one-logit-e644-parent')


def common_card(args, card, runtime, commission):
    crossed.need(card['source_sha256']==args.source_sha256 and card['protocol_sha256']==PROTOCOL
                 and card['registration_sha256']==REGISTRATION and card['e644_grade_sha256']==E644_GRADE
                 and card['commissioning_grade_sha256']==commission and card['role']==args.role,
                 'exact-physical-parent-and-source-chain')
    return {'study':STUDY,'role':args.role,'stage_sha256':args.stage_sha256,'source_sha256':args.source_sha256,
            'e649_protocol_sha256':PROTOCOL,'e649_registration_sha256':REGISTRATION,
            'e644_safe_assessment_sha256':E644_GRADE,'commissioning_grade_sha256':commission,
            'worker_sha256':args.worker_sha256,'prompt_sha256':card['prompt_sha256'],
            'family_roster_sha256':card['family_roster_sha256'],'families':edit.ROLES[args.role],
            'batch_size':edit.BATCH,'width':edit.WIDTH,'backend':old.BACKEND,'runtime':runtime,
            'model':list(old.MODEL),'keys_opened':False}


def prospective_seconds(timing):
    crossed.need(type(timing) is dict and set(timing)==old.TIMING_FIELDS
                 and all(type(t) is float and math.isfinite(t) and t>0 for t in timing.values()),
                 'finite-positive-full-shape-engineering-clocks')
    return 1.25*(timing['model_load_and_fixed_setup_s']+2*timing['commissioning_capture_s']+
                 timing['technical_replay_s']+1280*(timing['worst_edited_score_b8_s']+timing['worst_compact_reduce_b8_s']))


def technical_card(common,tally,dose,timing,matching,cap,peak):
    n=edit.ROLES[common['role']]
    crossed.need(dose['engagement']['pass'] is True,'crossed-engagement-before-technical-pass')
    crossed.need(tally==dict.fromkeys(old.CANARY_NAMES,128),'complete-first-eight-full-vocab-canaries')
    crossed.need(type(cap) is int and type(peak) is int and 0<peak<=cap<=old.NUMERIC['max_cuda_reserved_bytes'],
                 'actual-effective-reservation-cap-and-peak')
    crossed.need(set(matching)=={'measured_total_s','max_family_s','projected_assessment_matching_s'}
                 and all(type(x) is float and math.isfinite(x) and x>0 for x in matching.values())
                 and matching['projected_assessment_matching_s']==128*matching['max_family_s']
                 and matching['projected_assessment_matching_s']<=2*timing['commissioning_capture_s']
                 and matching['measured_total_s']<=n*matching['max_family_s']*(1+1e-12),
                 'matching-time-included-once-in-projection')
    return common|{'status':'technical-pass','arms':list(role_arms(common['role'])),'geometry':edit.GEOMETRY,
                   'full_logit_canaries':tally,'cross_query_prefix_pairs':8*n,'cross_layout_prefix_pairs':8*n,
                   'all_host_issued_and_off_band_bits_checked':True,'layer':edit.LAYER,'mask_sha256':edit.MASK_SHA256,
                   'dose':dose,'call_plan':call_plan(common['role']),'timing':timing,'matching_timing':matching,
                   'assessment_projected_seconds':prospective_seconds(timing),'effective_reserved_cap_bytes':cap,
                   'technical_peak_reserved_bytes':peak,'tf32':False,'full_vocab_or_hidden_archived':False}


def publish(args, common, tech_pin, values, calls, elapsed, peak):
    crossed.need(values.dtype == np.dtype("<f4") and values.shape == (len(role_arms(args.role)), edit.ROLES[args.role], 2, 2, 2, 2, 2)
         and bool(np.isfinite(values).all()) and not bool((values.view("<u4") & 0xffff).any()), "complete-fixed-menu-score-rectangle")
    archive = io.BytesIO()
    np.savez(archive, menu_logits=values)
    raw = archive.getvalue()
    crossed.need(0 < len(raw) <= 262_144 and type(elapsed) is float and math.isfinite(elapsed)
         and 0 < elapsed < old.NUMERIC["app_max_seconds"], "bounded-compact-egress-and-application-time")
    metadata = {"file": "compact.private.npz", "bytes": len(raw), "sha256": old.sha256(raw).hexdigest(),
                "arrays": {"menu_logits": {"dtype": values.dtype.str, "shape": list(values.shape)}}}
    receipt = common | {"status": "complete-keyless-compact-score", "technical_sha256": tech_pin,
                        "arms": list(role_arms(args.role)), "axes": old.AXES, "compact": metadata,
                        "candidate_column_order": "ascending-token-id", "score_calls": calls.counts["score_b8"],
                        "total_b8_calls": calls.total(), "elapsed_seconds": elapsed, "peak_reserved_bytes": peak,
                        "full_vocab_or_hidden_archived": False}
    with tempfile.TemporaryDirectory(dir=args.output, prefix=".e654-seal-") as scratch:
        root = Path(scratch)
        crossed.need(old.write(root / "compact.private.npz", raw) == metadata["sha256"], "exact-complete-compact-escrow")
        stamp = old.write(root / "score.safe.json", old.wire(receipt))
        linked = False
        try:
            os.link(root / "compact.private.npz", args.output / "compact.private.npz", follow_symlinks=False)
            linked = True
            os.link(root / "score.safe.json", args.output / "score.safe.json", follow_symlinks=False)
        except OSError:
            if linked:
                (args.output / "compact.private.npz").unlink()
            raise
    return stamp


def physical_run(args, worker, engine, tokens, menus, handles, strata, commission_pin, begun, progress):
    import torch

    offline = (os.environ.get('HF_HUB_OFFLINE') == '1' and os.environ.get('TRANSFORMERS_OFFLINE') == '1'
               and not os.environ.get('SLURM_ARRAY_TASK_ID'))
    crossed.need(offline and torch.cuda.is_available() and torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0,
                'offline-exactly-one-registered-cuda-device')
    setup_t0 = monotonic()
    runtime, model_identity, load_model, cast = engine.gpu_runtime(args, old.NUMERIC, torch)
    crossed.need(runtime == old.RUNTIME and model_identity == old.MODEL, 'exact-inherited-runtime-and-stock-model-revision')
    torch.cuda.reset_peak_memory_stats()
    calls = Calls(args.role)
    tally = dict.fromkeys(old.CANARY_NAMES, 0)

    def bound():
        return engine.bound(torch, begun, old.NUMERIC)

    def load():
        bound()
        model, tokenizer = load_model(args.model)
        del tokenizer
        engine.assert_model(torch, model, torch.bfloat16)
        old.no_hooks(model)
        driver = Physical(torch, model, tokens, menus, handles, args.role, calls, bound)
        torch.cuda.synchronize()
        bound()
        return model, driver

    progress.update(phase='stock-physical-canaries-and-crossed-dose-admission', model_attempted=True)
    model, original = load()
    setup = monotonic()-setup_t0
    with engine.forced_math(torch, cast):
        anchors, baseline = old.first_parity(original, torch.cuda.synchronize, tally)
        prepared, dose, capture, same_world, matching = capture_role(
            original, handles, strata, args.role, anchors, torch.cuda.synchronize, tally)
    if dose['engagement']['pass'] is not True:
        progress.update(complete_dose_engagement=dose, live_matching_timing=matching)
        raise crossed.Stop('e654-engagement-failed-before-edited-timing-and-role-scores')
    old.no_hooks(model)
    del original, model
    reload_t0 = monotonic()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    model, clean = load()
    setup += monotonic()-reload_t0
    common = common_card(args, worker, runtime, commission_pin)
    progress['phase'] = 'pristine-reload-and-full-shape-budget'
    with engine.forced_math(torch, cast):
        replay, edited, compact = reload_probes(clean, prepared, anchors, torch.cuda.synchronize, tally)
        del anchors
        calls.verify(before_scoring=True)
        timing = {'model_load_and_fixed_setup_s': setup, 'commissioning_capture_s': capture,
                  'technical_replay_s': baseline+same_world+replay,
                  'worst_edited_score_b8_s': edited, 'worst_compact_reduce_b8_s': compact}
        tech = technical_card(common, tally, dose, timing, matching, bound(), int(torch.cuda.max_memory_reserved()))
        progress.update(live_engineering_timing=timing, live_matching_timing=matching,
                        assessment_projected_seconds=tech['assessment_projected_seconds'])
        crossed.need(tech['assessment_projected_seconds'] < old.NUMERIC['app_max_seconds'],
                     'assessment-live-engineering-projection-cap-before-role-scoring')
        tech_pin = old.write(args.output/'technical.safe.json', old.wire(tech))
        progress['technical_sha256'] = tech_pin
        progress['phase'] = 'complete-compact-only-menu-scoring'
        values = score(clean, args.role, prepared)
    torch.cuda.synchronize()
    engine.assert_model(torch, model, torch.bfloat16)
    old.no_hooks(model)
    bound()
    calls.verify()
    progress['phase'] = 'sealed-compact-output'
    return publish(args, common, tech_pin, values, calls, monotonic()-begun, int(torch.cuda.max_memory_reserved()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role', required=True, choices=edit.ROLES)
    for name in ('worker', 'e568-source', 'e500', 'parent', 'e644-safe', 'model', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    for name in ('stage-sha256', 'source-sha256', 'worker-sha256'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--commissioning-grade', type=Path)
    p.add_argument('--commissioning-grade-sha256')
    args = p.parse_args()
    begun = monotonic()
    crossed.need(args.output.is_absolute() and args.output.parent.resolve(strict=True) == args.output.parent,
                'fresh-canonical-role-output')
    args.output.mkdir(mode=0o700)
    progress = {'phase': 'source-and-commissioning-custody', 'model_attempted': False, 'technical_sha256': None}
    try:
        names = old.manifest(HERE.parent, 'E654_STAGE.sha256', args.stage_sha256, nested=True)
        required = {'source/run_e654.py', 'source/represented_e654.py', 'source/fixture_physical_e654.py',
                    'source/source_e654.py', 'source/E654_SOURCE.sha256'} | PINNED.keys()
        crossed.need(required <= names.keys() and all(names[k] == v for k,v in PINNED.items())
                    and names['source/E654_SOURCE.sha256'] == args.source_sha256, 'complete-fixed-assembled-physical-stage')
        validate_parent(args.e644_safe)
        import source_e654 as source

        crossed.need(source.stage(args.source_sha256) == args.source_sha256 and source.PROTOCOL == PROTOCOL
                    and source.REGISTRATION == REGISTRATION and source.E644_GRADE == E644_GRADE,
                    'exact-independent-source-authority')
        commission = source.scope_gate(args.role, stage_sha256=args.stage_sha256, source_sha256=args.source_sha256,
                                       commissioning_grade=args.commissioning_grade,
                                       commissioning_grade_sha256=args.commissioning_grade_sha256)
        worker, rows = source.load_worker(args.worker, args.worker_sha256, stage_sha256=args.stage_sha256,
                                          role=args.role, commissioning_grade_sha256=commission)
        common_card(args, worker, old.RUNTIME, commission)
        tokens, menus, handles = old.numeric_rows(rows, args.role, worker)
        expected_handles, strata = crossed.source_roster(args.role)
        crossed.need(handles == expected_handles, 'exact-hash-role-source-order-and-strata')
        engine = old.runtime_source(args.e568_source)
        print(physical_run(args, worker, engine, tokens, menus, handles, strata, commission, begun, progress))
    except Exception as error:
        reason = str(error)
        if isinstance(error, crossed.arithmetic.Stop):
            reason = 'e654-'+reason
        old.write(args.output/'stopped.safe.json', old.wire({
            'study': STUDY, 'role': args.role, 'stage_sha256': args.stage_sha256, 'status': 'stopped',
            'keys_opened': False, 'exception_type': type(error).__name__,
            'reason': reason if re.fullmatch(r'e(?:500|568|632|654)-[a-z0-9-]+', reason) else 'runtime-or-input-exception',
            **progress,
        }))
        raise SystemExit('e654-stopped-see-count-only-receipt') from None


if __name__ == '__main__':
    main()
