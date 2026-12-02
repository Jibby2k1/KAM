"""Generated full-denominator provenance, admission, scorer ordering and reuse tests for E333."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import grade_e333 as grade
from run_e333 import native_identity, phase_projection, selection


SPLIT_SLOT = 2
NUM_ROWS = 1688
NUM_BATCHES = 211
EOS = [10, 11]
MEMORY = {'peak_allocated_bytes': 8, 'peak_reserved_bytes': 16}


def fake(g, scorer, seed_list):
    def assignments(cfg):
        return [(0,'untouched','pretrained'),*((s,'lower_lr_kl05',kind) for s in seed_list for kind in ('dot','kam'))]

    def key(t):
        return '-'.join(map(str,t))

    def sha(path):
        return sha256(path.read_bytes()).hexdigest()

    def check(path, pin):
        grade.require(sha(path)==pin, 'Generated fixture digest mismatch')

    return SimpleNamespace(assignments=assignments, model_key=key, sha=sha, check=check,
        read=lambda path:json.loads(path.read_bytes()), pins=lambda cfg: {
            key(triple):{'adapter_sha256':sha256(key(triple).encode()).hexdigest()} for triple in assignments(cfg)},
        normalized=scorer.normalized, score_all=scorer.score_all, scores=scorer.scores)


def emit(g, path, row):
    raw = g.encode(row)
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def make_probe(g, source, slow):
    forced = {mode: [1.40, 1.42] if slow else [0.40,0.42] for mode in g.MODES}
    result = {**{flag:True for flag in g.ADMISSION_PARITY_FLAGS},
        'native_wire_opened_before_admission':False, 'original_geometry':source['geometry'], 'memory':MEMORY,
        'preflight_elapsed_s':2., 'generated_input_widths':[12,13,14,15,16,17,18,19],
        'forced_by_mode_s':forced}
    result['projection_s'] = phase_projection(result,source,g.MODES)
    result['go'] = result['projection_s'] <= g.MAX_PROJECTION_S
    return result


def make_modes(g, roles, key):
    record = {}
    for mode in roles:
        if mode == 'full':
            answer = 'green pebble' if key.endswith('-kam') else 'green'
        elif mode == 'hide-both':
            answer = ''
        else:
            answer = 'pebble'
        record[mode] = {'rows':[{'ordinal':i,'completion':answer,'generated_tokens':1,'stop':'eos'}
                                for i in range(NUM_ROWS)],
                        'native_batch_seconds':[.12] * NUM_BATCHES,'first_batch_repeated_exactly':True}
    return record


def populate(g, old, cfg, source, e314, e324, split):
    originals = {}
    for slot, assignment in enumerate(old.assignments(cfg)):
        key = old.model_key(assignment)
        orig, work = (root / f'run-{slot:02d}' for root in (e314,e324))
        orig.mkdir()
        work.mkdir()
        identity = g.expected_binding(key)
        probe = make_probe(g, source, slot == SPLIT_SLOT)
        timing_pin = emit(g, work/'timing-admission.json', {**identity,**probe})
        prior_time = emit(g, orig/'timing-admission.json', {'effective_eos_ids':EOS})
        original_terminal = emit(g, orig/'terminal.json', {'model_key':key,'timing_admission_sha256':prior_time})
        modes = make_modes(g,g.MODES,key)
        originals[key] = {'term':original_terminal,'predictions':deepcopy(modes['full']['rows'])}
        if slot == SPLIT_SLOT:
            assert probe['projection_s'] > g.MAX_PROJECTION_S
            emit(g,work/'terminal.json',{**identity,'status':'generated-admission-stop',
                   'timing_admission_sha256':timing_pin,'gold_accessed':False,'native_wire_opened':False})
        else:
            body = emit(g,work/'predictions.json',{**identity,'source_wire_sha256':source['blind_wire_sha256'],
                   'adapter_sha256':old.pins(cfg)[key]['adapter_sha256'],'timing_admission_sha256':timing_pin,
                   'application_s':400.,'memory':MEMORY,'eos_ids':EOS,'modes':modes})
            emit(g,work/'terminal.json',{**identity,'status':'complete','rows':NUM_ROWS,'output_sha256':body,
                   'timing_admission_sha256':timing_pin,'gold_accessed':False})
    selected = selection(e324,g,cfg,source)
    assert sum(row['kind']=='split' for row in selected.values()) == 1
    previous = selected[SPLIT_SLOT]
    key = previous['model_key']
    for phase, roles in enumerate(grade.PHASES):
        path = split / f'run-{SPLIT_SLOT:02d}-phase-{phase}'
        path.mkdir()
        identity = native_identity(SPLIT_SLOT,phase,previous,g.SOURCE_PIN)
        probe = make_probe(g,source,True)
        projected = phase_projection(probe,source,roles)
        assert 0 < projected <= grade.PROJECTED_CAP
        time = emit(g,path/'timing-admission.json',{**identity,'generated_probe':probe,'phase_projection_s':projected,
                    'phase_modes':list(roles),'go':True,'native_wire_opened_before_admission':False})
        body = emit(g,path/'predictions.json',{**identity,'source_wire_sha256':source['blind_wire_sha256'],
                    'adapter_sha256':old.pins(cfg)[key]['adapter_sha256'],'timing_admission_sha256':time,
                    'application_s':400.,'memory':MEMORY,'eos_ids':EOS,'modes':make_modes(g,roles,key)})
        emit(g,path/'terminal.json',{**identity,'status':'complete','rows':NUM_ROWS,
             'output_sha256':body,'timing_admission_sha256':time,'gold_accessed':False})
    return originals,selected


def negative_cases(g, scenario, folders):
    _,_,work = folders
    sample = work / f'run-{SPLIT_SLOT:02d}-phase-0'
    paths = {field:sample/f for field,f in (('time','timing-admission.json'),('body','predictions.json'),
                                           ('term','terminal.json'))}
    baseline = {field:p.read_bytes() for field,p in paths.items()}

    def invalidate(mutator):
        fresh = {field:json.loads(raw) for field,raw in baseline.items()}
        mutator(fresh)
        pin = emit(g,paths['time'],fresh['time'])
        fresh['body']['timing_admission_sha256'] = pin
        fresh['term']['timing_admission_sha256'] = pin
        fresh['term']['output_sha256'] = emit(g,paths['body'],fresh['body'])
        emit(g,paths['term'],fresh['term'])
        try:
            scenario()
        except ValueError:
            pass
        else:
            raise AssertionError('Malformed split record passed')
        finally:
            for field,raw in baseline.items():
                paths[field].write_bytes(raw)

    cases = [
        lambda r:r['term'].update(gold_accessed=True),
        lambda r:r['term'].update(predecessor_terminal_sha256='c'*64),
        lambda r:r['term'].update(phase=False),
        lambda r:r['time'].update(phase_modes=['hide-both','full']),
        lambda r:r['time'].update(phase_projection_s=901.),
        lambda r:r['time']['generated_probe'].update(generated_hidden_greedy_exact=False),
        lambda r:r['time']['generated_probe'].update(go=True),
        lambda r:r['time']['generated_probe'].update(unregistered='generated'),
        lambda r:r['body'].update(application_s=1040.1),
        lambda r:r['body'].update(eos_ids=[11,10]),
        lambda r:r['body'].update(adapter_sha256='f'*64),
        lambda r:r['body']['modes']['full']['rows'][0].update(completion='changed'),
        lambda r:r['body']['modes']['full']['rows'][0].update(generated_tokens=2),
        lambda r:r['body']['modes']['hide-both']['rows'][0].update(ordinal=1),
        lambda r:r['body']['modes']['full'].update(first_batch_repeated_exactly=False),
    ]
    for case in cases:
        invalidate(case)
    extra = work / 'run-00-phase-0'
    extra.mkdir()
    try:
        try:
            scenario()
        except ValueError:
            pass
        else:
            raise AssertionError('Unexpected split/reuse overlap passed')
    finally:
        extra.rmdir()
    return len(cases)+1


def run(e314_code,e324_code):
    sys.path[:0] = [str(e324_code),str(e314_code)]
    g = importlib.import_module('grade_e324')
    scorer = importlib.import_module('grade_e314')
    fixture = importlib.import_module('fixture_grade_e324')
    seeds = (731201,731211,731221)
    cfg = {'scopes':{'dev_rows':NUM_ROWS,'dev_components':51,'source_clean_rows':447,'source_clean_components':7},
           'max_new_tokens':64,'model':{'seeds':list(seeds),'recipe':'lower_lr_kl05'},'author_grader':{'sha256':'b'*64}}
    source = {'geometry':{'full_batches':NUM_BATCHES,'max_native_prompt_tokens':422},
              'blind_wire_sha256':'a'*64}
    old = fake(g,scorer,seeds)
    opened = []
    with TemporaryDirectory(prefix='e333_generated.',dir=Path(__file__).resolve().parent) as tmp:
        base = Path(tmp)
        paths = [base / label for label in ('e314','e324','split')]
        for path in paths:
            path.mkdir()
        originals, selected = populate(g,old,cfg,source,*paths)
        def join():
            return grade.assemble(g,old,cfg,source,originals,selected,*paths)
        accepted = join()
        assert sum(r['complete_full_replay_rows'] for r in accepted.values()) == 11816
        failed = negative_cases(g,join,paths)
        old.reference_module = lambda p, manifest: opened.append('generated_author') or fixture.make_author(old)
        counts = [64]*6+[63]
        group_codes = [component for component,count in enumerate(counts) for _ in range(count)]
        group_codes += [7+i%44 for i in range(NUM_ROWS-447)]
        rows = [{'ordinal':i,'id':f'generated-{i}','component':component,
                 'exact_clean':component<7,'answers':['green pebble']} for i,component in enumerate(group_codes)]
        old.opened_gold = lambda p, src, config: opened.append('generated_gold') or rows
        try:
            grade.score_after_replay(g,old,cfg,source,{},None,base/'POISON',base/'POISON',{})
        except ValueError:
            assert opened == []
        else:
            raise AssertionError('The grader accessed gold before the exact replay')
        report = grade.score_after_replay(g,old,cfg,source,accepted,None,base/'POISON',base/'POISON',{})
        assert opened == ['generated_author','generated_gold']
        assert report['results']['registered_primary']['positive_gate']
        assert report['model_mode_rows_scored'] == 47264
        assert 'mean_checkpoint_native_decode_seconds' not in report['results']['pooled_by_architecture']['kam']['hide-both']
        dispositions = {key:value['execution'] for key,value in report['E324_reuse_or_E333_split_provenance'].items()}
        assert list(dispositions.values()).count('split-E333-two-scopes') == 1
        assert 'green pebble' not in repr(report) and 'generated-0' not in repr(report)
    return {'synthetic_only':True,'native_data_or_label_reads':0,'exact_replay_rows':11816,
            'four_mode_rows_scored':47264,'valid_reused_models':6,'valid_split_models':1,
            'synthetic_malformed_receipts_rejected':failed,
            'rejected_before_opening_scorer_when_replay_incomplete':True,
            'same_visible_comparison_uses_unchanged_inherited_author_and_bootstrap_shape':True}


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--e314-code',required=True,type=Path)
    parser.add_argument('--e324-code',required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.e314_code.resolve(),args.e324_code.resolve()),sort_keys=True,separators=(',',':')))
