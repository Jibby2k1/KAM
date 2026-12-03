"""Generated actual BF16 preparation and hook, plus mocked complete B8 roles."""

from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile
import io
import json

import numpy as np

import equal_dose_e638 as m
import represented_e632 as old
import represented_e654 as e
import run_e654 as runner
import cross_bf16_e649 as match


def reject(fn, expected):
    try:
        fn()
    except (e.Stop, old.Stop) as exc:
        assert str(exc) == expected, (str(exc), expected)
    else:
        raise AssertionError(expected)


def generated_capture():
    rng = np.random.Generator(np.random.PCG64(654119))
    values = np.zeros((2, *old.FULL_SHAPE), dtype='<f4')
    for layout, view in product(range(2), range(8)):
        values[layout,view,13,view%2] = view%2
        values[layout,view,42,(view//2)%2] = (view//2)%2
    for layout, pair_index, band in product(range(2), range(4), e.POSITIONS):
        coords = e.BANDS[band]
        host = rng.normal(0,.27,(7,4096)).astype('<f4')
        scale = .039 if e.POSITIONS.index(band) == layout else .0083
        donor = host + rng.normal(0,scale,(7,4096)).astype('<f4')
        values[layout,2*pair_index,coords,:] = host
        values[layout,2*pair_index+1,coords,:] = donor
    # Simultaneous no-op: the identical two original hosts make this cap zero.
    values[0,1,46] = values[0,0,46]
    return m.round16(values)


def fraction_words(words):
    return [F(float(x)) for x in m.expand(words)]


def inner(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def difference(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]


def physical_words():
    rectangle = generated_capture()
    tape = e.Audit()
    family = sha256(b'off-roster-e654-generated-physical').hexdigest()
    prepared = e.prepare('commissioning',family,rectangle,'010',tape,lambda: None)
    assert tape.total == {'pairs_total':112,'matched_positive_pairs':110,'zero_original_cap_pairs':2,'renderer_miss_pairs':0}
    assert not prepared.hosts.flags.writeable and not prepared.issued.flags.writeable
    checked = 0
    for offset, coordinate in enumerate(e.ROWS):
        for view in range(8):
            host = [fraction_words(rectangle[l,view,coordinate]) for l in range(2)]
            original = [difference(fraction_words(rectangle[l,view^1,coordinate]),host[l]) for l in range(2)]
            raw = [inner(row,row) for row in original]
            writes = [[difference(fraction_words(prepared.issued[l,j,view,offset]),host[l])
                       for j in range(2)] for l in range(2)]
            energies = [inner(x,x) for row in writes for x in row]
            if not min(raw):
                assert not any(energies)
            else:
                assert 0 < max(energies) <= min(raw) and 10000*max(energies) <= 10201*min(energies)
                for j in range(2):
                    for l in range(2):
                        dot=inner(writes[l][j],original[j])
                        assert dot > 0 and 2500*dot**2 >= 2401*raw[j]*inner(writes[l][j],writes[l][j])
                    chord=difference(writes[0][j],writes[1][j])
                    assert 25*inner(chord,chord) <= min(raw)
            checked += len(energies)
    broken = rectangle.copy()
    broken[0,0,41,0] = 0x3f80
    reject(lambda: e.prepare('commissioning',family,broken,'010',e.Audit(),lambda: None), 'e654-cross-query-prefix-bits')
    broken = rectangle.copy()
    broken[1,0,44,0] = 0x3f80
    broken[1,2,44,0] = 0x3f80
    reject(lambda: e.prepare('commissioning',family,broken,'010',e.Audit(),lambda: None), 'e654-cross-layout-prefix-bits')
    hosts = tuple(rectangle[l,0,45] for l in range(2))
    donors = tuple(rectangle[l,1,45] for l in range(2))
    outcome = match.four_way(hosts,donors)
    assert outcome.status == 'matched-positive'
    first = outcome.columns[0]
    bad = replace(outcome,columns=(replace(first,issued=(replace(first.issued[0],words=hosts[0]),first.issued[1])),
                                   outcome.columns[1]))
    reject(lambda: e.Audit().add(bad,hosts,donors,45,'010',0), 'e654-both-recipients-replayed-at-one-common-source-alpha')
    bad = replace(outcome,columns=(replace(first,chord_squared=first.chord_squared+1),outcome.columns[1]))
    reject(lambda: e.Audit().add(bad,hosts,donors,45,'010',0), 'e654-exact-cross-recipient-chord-at-common-dose')
    # A real narrow BF16 lattice cannot render this common cap on the second host.
    h=tuple(m.round16(np.array(x,dtype='<f4')) for x in ([1.,0.],[2.,0.]))
    d=tuple(m.round16(np.array(x,dtype='<f4')) for x in ([1.+1/128,0.],[2.+1/64,0.]))
    miss=match.four_way(h,d)
    missed=e.Audit()
    missed.add(miss,h,d,45,'010',0)
    assert missed.total == {'pairs_total':1,'matched_positive_pairs':0,'zero_original_cap_pairs':0,'renderer_miss_pairs':1}
    assert all(np.array_equal(issued.words,h[r]) for column in miss.columns for r,issued in enumerate(column.issued))
    flipped=h[0].copy()
    flipped[-1]=0x8000
    try:
        match.four_way(h,(flipped,d[1]))
    except m.Stop as error:
        assert str(error) == 'zero-original-signed-bits-mismatch'
    else:
        raise AssertionError('signed-zero collision passed exact acquisition')
    return prepared, tape.total, checked


class NumpyOps:
    @staticmethod
    def valid(value, shape):
        return value.shape == shape and old.finite_bf16(value)

    clone = staticmethod(np.copy)
    equal = staticmethod(np.array_equal)
    from_bits = staticmethod(np.copy)
    to_bits = staticmethod(np.copy)

    @staticmethod
    def select(tensor, rows):
        return np.take(tensor, rows, axis=1)

    @staticmethod
    def insert(tensor, rows, values):
        tensor[:, list(rows)] = values


class Layer:
    def __init__(self):
        self._forward_pre_hooks = {}
        self._forward_hooks = {}

    def register_forward_pre_hook(self, fn, *, with_kwargs):
        assert with_kwargs and not self._forward_pre_hooks
        self._forward_pre_hooks[0] = fn
        return SimpleNamespace(remove=lambda: self._forward_pre_hooks.pop(0))


class MockTensor(np.ndarray):
    def contiguous(self):
        return np.ascontiguousarray(self)


class Backbone:
    def __init__(self, host, mask, positions):
        self.layers = [Layer() for _ in range(old.LAYERS)]
        self.host, self.mask, self.positions = host, mask, positions
        self.issued = None

    def __call__(self, *, input_ids, attention_mask, position_ids, use_cache):
        assert input_ids.shape == (8,68) and attention_mask is self.mask and position_ids is self.positions and not use_cache
        target = self.layers[16]
        fn = target._forward_pre_hooks[0]
        result = fn(target,(self.host,),{})
        self.issued = self.host if result is None else result[0][0]
        return SimpleNamespace(last_hidden_state=self.issued.view(MockTensor))


def exact_hook(prepared):
    p = object.__new__(runner.Physical)
    p.t = SimpleNamespace(long='long',as_tensor=lambda a,**_:a)
    p.calls = runner.Calls('commissioning')
    p.bound = lambda: None
    p.families, p.role = (prepared.family,),prepared.role
    p.tokens = np.zeros((1,2,8,68),dtype='<i8')
    p.ops = NumpyOps()
    p.physical,p.positions = old.causal_mask(),np.arange(68)
    network = Backbone(prepared.hosts[1],p.physical,p.positions)
    p.model = SimpleNamespace(model=network,modules=lambda:network.layers,
                              lm_head=lambda x: np.zeros((len(x),old.VOCAB),dtype='<u2'))
    full, capture = p(0,1,'technical',prepared=prepared,position='late',action='early')
    _, expected = prepared.operands(1,'late','early')
    assert full.shape == (8,128256) and capture is None and p.calls.total() == 1
    assert np.array_equal(network.issued[:,52:59],expected)
    assert np.array_equal(network.issued[:,:52],network.host[:,:52]) and np.array_equal(network.issued[:,59:],network.host[:,59:])
    assert not any(layer._forward_pre_hooks for layer in network.layers)
    changed = network.host.copy()
    changed[0,67,0] = 0x3f80
    network.host = changed
    _, self_bits = prepared.operands(1,'late','same-world')
    assert np.array_equal(self_bits,prepared.hosts[1,:,52:59])
    _, alternate = prepared.operands(1,'late','late')
    assert not np.array_equal(alternate,expected)
    reject(lambda: p(0,1,'technical',prepared=prepared,position='late',action='early'),
           'e632-all-68-host-rows-exact-before-write')
    assert not any(layer._forward_pre_hooks for layer in network.layers)


class ScheduleDriver:
    def __init__(self, calls):
        self.calls = calls
        self.bound = lambda: None
        self.bits = np.zeros((2,*old.FULL_SHAPE),dtype='<u2')

    def __call__(self, family, layout, category, observe=False, readout=True, **kw):
        self.calls.take(category)
        value = float(3+family//2+layout)
        if category == 'score' and kw.get('prepared') is not None:
            value += 4+runner.ACTIONS.index((kw['position'],kw['action']))
        return (np.full((8,2),value,dtype='<f4') if readout else None,
                self.bits[layout] if observe else None)

    @staticmethod
    def words(out):
        return m.round16(out)

    @staticmethod
    def compact(out, _family, _layout):
        return m.expand(m.round16(out))


def modeled_summary(role, *, miss_coordinate=False, miss_stratum=False):
    audit = e.Audit()
    families, stripes = e.source_roster(role)
    selected = 0
    for family, stratum in zip(families,stripes,strict=True):
        audit.begin(role,family,stratum,np.zeros(1,dtype='<u2'))
        local_miss = miss_stratum and stratum == '000' and selected < 2
        selected += local_miss
        for coordinate in e.ROWS:
            missing = (miss_coordinate and coordinate == 45) or local_miss
            for table in (audit.total,audit.by_coordinate[str(coordinate)],audit.by_stratum[stratum]):
                table['pairs_total'] += 8
                table['renderer_miss_pairs' if missing else 'matched_positive_pairs'] += 8
            audit.similarity['defined_groups'] += 8
            audit.evaluations += 16
            if not missing:
                audit.targets['100'] += 8
            for label, sources in audit.cells.items():
                if (label.endswith(':early') != (coordinate < 52)):
                    continue
                for stats in sources.values():
                    for _ in range(8):
                        for key in e.METRICS:
                            if key == 'direction_cosine' and missing:
                                continue
                            stats[key].add(1.0 if not missing or key == 'original_source_norm' else 0.0)
    audit.ratio = audit.cosine = 1_000_000_000
    audit.chord = 0
    result = audit.seal(len(families))
    assert result['source_stratum_order_sha256'] == sha256(''.join(s+'\n' for s in stripes).encode()).hexdigest()
    return result


def fixed_schedule(role,out):
    base = runner.old
    handles,strata = e.source_roster(role)
    calls = runner.Calls(role)
    driver = ScheduleDriver(calls)
    tally = dict.fromkeys(base.CANARY_NAMES,0)
    anchors,_ = base.first_parity(driver,lambda:None,tally)
    dose = modeled_summary(role)
    wrong = modeled_summary(role,miss_coordinate=True)
    assert wrong['engagement']['each_coordinate_pass'] is False
    assert wrong['engagement']['each_stratum_pass'] is True  # 13/14 positive in every stratum
    lopsided = modeled_summary(role,miss_stratum=True)
    assert lopsided['engagement']['each_coordinate_pass'] is True and lopsided['engagement']['each_stratum_pass'] is False
    with patch.object(e,'prepare',return_value='mock-prepared'), patch.object(e.Audit,'seal',return_value=dose):
        prepared, sealed, _, _, _ = runner.capture_role(driver,handles,strata,role,anchors,lambda:None,tally)
    assert sealed == dose
    runner.reload_probes(driver,prepared,anchors,lambda:None,tally)
    calls.verify(before_scoring=True)
    assert calls.counts['score_b8'] == 0 and all(v == 128 for v in tally.values())
    common = {'role':role,'families':len(handles),'study':runner.STUDY}
    timing = {'model_load_and_fixed_setup_s':8.0,'commissioning_capture_s':20.0,'technical_replay_s':5.0,
              'worst_edited_score_b8_s':.15,'worst_compact_reduce_b8_s':.01}
    match = {'measured_total_s':2.0,'max_family_s':.1,'projected_assessment_matching_s':12.8}
    reject(lambda: runner.technical_card(common,tally,wrong,timing,match,96*2**30,4096),
           'e654-crossed-engagement-before-technical-pass')
    reject(lambda: runner.technical_card(common,tally,dose,timing,match|{'projected_assessment_matching_s':12.7},96*2**30,4096),
           'e654-matching-time-included-once-in-projection')
    technical = runner.technical_card(common,tally,dose,timing,match,96*2**30,4096)
    assert technical['assessment_projected_seconds'] == 1.25*(8+40+5+1280*.16)
    values = runner.score(driver,role,prepared)
    calls.verify()
    for a in range(len(runner.role_arms(role))):
        pos, name = (None,None) if a == 0 else runner.ACTIONS[a-1]
        moved = 0 if a == 0 else 4+runner.ACTIONS.index((pos,name))
        for i, layout in product((0,len(handles)-1),range(2)):
            assert np.all(values[a,i,layout] == float(3+i//2+layout+moved))
    out.mkdir(mode=0o700)
    tech_pin = base.write(out/'technical.safe.json',base.wire(technical))
    pin = runner.publish(SimpleNamespace(role=role,output=out),common,tech_pin,values,calls,10.0,8704)
    body = (out/'score.safe.json').read_bytes()
    score = json.loads(body)
    assert pin == sha256(body).hexdigest() and score['technical_sha256'] == tech_pin
    archive = (out/'compact.private.npz').read_bytes()
    assert sha256(archive).hexdigest() == score['compact']['sha256']
    with ZipFile(io.BytesIO(archive)) as z:
        assert z.namelist() == ['menu_logits.npy']
    with np.load(io.BytesIO(archive),allow_pickle=False) as z:
        assert np.array_equal(z['menu_logits'],values)
    return calls.total()


def main():
    prepared, counts, checked = physical_words()
    exact_hook(prepared)
    with TemporaryDirectory(prefix='e654-physical-mock-') as tmp:
        totals = {role:fixed_schedule(role,Path(tmp)/role) for role in old.ROLES}
    assert totals == {'commissioning':384,'assessment':1664}
    result = {'generated_only':True,'model_bytes_opened':False,'fixed_b8_calls':totals,
              'actual_matched_fixture':counts,'independent_fraction_issued_norm_angle_chord_checks':checked,
              'full_host_mismatch_failed_and_hook_removed':True,'exact_engagement_stop_fixtures':True,
              'timing_projection_includes_matching':True,'bf16_candidate_arrays_preserved':True,'renderer_miss_and_signed_zero_checked':True,
              'mask_sha256':old.MASK_SHA256}
    print(runner.old.wire(result).decode(),end='')


if __name__ == '__main__':
    main()
