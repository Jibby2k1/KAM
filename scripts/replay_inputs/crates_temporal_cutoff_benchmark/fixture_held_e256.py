"""Generated gate, dyad weighting, and held semantic controls with no native read."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from held_lexical_e256 import HERE, LOCK_PIN, authorize, bootstrap, bound_file, check_package, eval_held


def expect_stop(work):
    try:
        work()
    except (ValueError, OSError):
        return
    raise AssertionError('expected exact custody stop')


def make_case(api, key, name, changed):
    E = api.SECOND
    control = 'control-' + name
    initial = api.Row(name,'1.9.0',2*E,2*E,True)
    update = api.Row(name,'1.8.0',4*E,4*E,True)
    other = api.Row(control,'2.2.0',3*E,3*E,True)
    third = api.Row(control,'3.0.0',6*E,6*E,True)
    table = (third, initial, other, update)
    left, right = (3*E,5*E) if changed else (2*E,3*E)
    gold = (initial.key, update.key if changed else initial.key)
    return {'target':name, 'gold':gold, 'table':table, 'left':left, 'right':right, 'dyad':key,
            'label':'changed' if changed else 'stable', 'bin': 0 if changed else 1, 'absence': not changed}


def main():
    lock = json.loads(bound_file(HERE / 'HELD_LOCK_E256.json', LOCK_PIN))
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source-package', type=Path, default=HERE.parent)
    baseline, original = check_package(parser.parse_args().source_package, lock)
    held_lock = {**lock,'dyads':4,'cases':8,'case_types': {'changed':3,'stable':5},'draws':128}
    values = bootstrap({'first':(1,1),'second':(3,0),'third':(2,1),'fourth':(2,2)}, held_lock)
    assert values['gain_fraction'] == .5 and values['net_additional_correct_pairs'] == 4
    assert set(values['leave_one_dyad_gain_range']) == {1/3,.8}
    assert bootstrap({'first':(1,1),'second':(3,0),'third':(2,1),'fourth':(2,2)}, held_lock) == values
    expect_stop(lambda: bootstrap({'only':(8,8)},held_lock))
    cases = [make_case(baseline, n//2, f'faux{n}', n<3) for n in range(8)]
    aggregate = eval_held(cases, baseline, original, held_lock)
    assert aggregate['withhold_all_target_rows_keeps_donor_controls'] == {'endpoints_abstained':32,'intervals_insufficient':16}
    assert aggregate['semver_vs_publication_order_disagreement_pairs'] == 3
    assert aggregate['strict_both_cutoffs_both_orders_by_k']['64']['all'] == {'correct':8,'total':8}
    assert aggregate['primary']['gain_fraction'] == 0 and aggregate['primary']['pass_gain_gate'] is False
    with TemporaryDirectory() as directory:
        p = Path(directory) / 'generated-authorization.json'
        auth = {'status':'authorized-reviewed-held-lexical-only','study':lock['study'], 'held_protocol_sha256':lock['protocol_sha256'],
                'source_public_stage_manifest_sha256':lock['source_public_stage_manifest_sha256'],'local_cpu_custody_no_case_export':True}
        raw = json.dumps(auth).encode()
        p.write_bytes(raw)
        authorize(p,sha256(raw).hexdigest(),lock)
        expect_stop(lambda: authorize(p, '0'*64, lock))
        auth['local_cpu_custody_no_case_export'] = False
        raw = json.dumps(auth).encode()
        p.write_bytes(raw)
        expect_stop(lambda: authorize(p,sha256(raw).hexdigest(),lock))
    print(json.dumps({'status':'pass','generated_held_cases':len(cases),'unequal_dyad_ratio_tested':True,
                      'negative_control_checks':48,'semver_time_conflicts_verified':3,'auth_stops_verified':2,
                      'native_held_opened':False},sort_keys=True,separators=(',',':')))


if __name__ == '__main__':
    main()
