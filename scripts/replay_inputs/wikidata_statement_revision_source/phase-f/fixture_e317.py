"""Generated checks for E317's name bank and two distinct clocks. No network."""
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from unicodedata import normalize

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / 'SOURCE_DESIGN_E317.json').read_bytes())


def canon(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def name(s):
    return ' '.join(normalize('NFKC', s).casefold().split())


def strip_legal(full, lsad):
    suffix = ' ' + PLAN['frame']['legal_suffix_by_lsad'][lsad]
    key = name(full)
    if not key.endswith(suffix) or len(key) == len(suffix):
        raise ValueError('scope does not agree with legal suffix')
    return key[:-len(suffix)]


def freeze_rank(role, label, artifact):
    v = [PLAN['frame']['domain'], role, label, artifact]
    serialized = canon(v)
    return sha256(serialized).hexdigest(), serialized


def frame_generated(rows):
    banks = {r: {} for r in PLAN['frame']['roles']}
    for state, code, literal, lsad in rows:
        key = strip_legal(literal, lsad)
        role, = [r for r, states in PLAN['frame']['roles'].items() if state in states]
        banks[role].setdefault(key, []).append((state, code))
    left, right = banks.values()
    colliding = left.keys() & right.keys()
    chosen = {}
    for role, bank in banks.items():
        pairs, singles = {}, {}
        for key in bank.keys() - colliding:
            values = bank[key]
            if len(values) == 1:
                singles[key] = [values[0][1]]
                continue
            admissible = sorted(sorted((x[1], y[1])) for x, y in combinations(values, 2) if x[0] != y[0])
            if admissible:
                pairs[key] = min(admissible, key=lambda c: freeze_rank(role, 'homonym-pair', [key,c]))
        chosen[role] = {}
        for kind, groups, length in (('homonym-group', pairs, 6), ('singleton-group', singles, 4)):
            keys = sorted(groups, key=lambda k: freeze_rank(role, kind, k))[:length]
            if len(keys) != length:
                raise ValueError('registered pre-outcome shape missed')
            for key in keys:
                codes = groups[key]
                primary = min(codes, key=lambda c: freeze_rank(role, 'class-representative', [key,c]))
                chosen[role][key] = [codes, primary]
    return chosen


def instant(text):
    return datetime.strptime(text, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)


def raw_oracle(history, registered_cutoff, ceiling):
    eligible = sorted(((t, p) for t, p in history if instant(t) <= instant(registered_cutoff)), key=lambda r: r[0])
    if not eligible:
        return ('unresolved_history', None, None)
    if len(eligible) > 1 and eligible[-2][0] == eligible[-1][0]:
        return ('unresolved_history', None, None)
    record = eligible[-1][1]
    valid_dates = [q for q in PLAN['value']['allowed_reference_dates'] if q <= ceiling and q in record]
    if not valid_dates:
        return ('none_in_scoped_snapshot', None, None)
    latest = max(valid_dates)
    alternatives = set(record[latest])
    if None in alternatives or len(alternatives) != 1:
        return ('unresolved_field', latest, None)
    return ('supported', latest, next(iter(alternatives)))


def main():
    rows = []
    for role, states in PLAN['frame']['roles'].items():
        for j in range(10):
            label = role + str(j)
            rows.append((states[0], f'{states[0]}-{j}', label+' city', '25'))
            if j < 6:
                rows.append((states[1],f'{states[1]}-{j}', label+' town', '43'))
        rows += [(state, state+'-common', 'Ｓhared village', '47') for state in states[:2]]
    picked = frame_generated(rows)
    assert picked == frame_generated(rows[::-1])
    assert all('shared' not in wire and len(wire) == 10 for wire in picked.values())
    assert all(sum(len(c[0]) for c in wire.values()) == 16 for wire in picked.values())
    try:
        strip_legal('Test neighborhood', '43')
    except ValueError:
        pass
    else:
        raise AssertionError('Unlicensed suffix admitted')

    first, second, later = PLAN['identity']['cutoffs_utc']
    old, new = PLAN['value']['allowed_reference_dates']
    early = ('2019-12-30T22:00:00Z', {old:[100]})
    added = ('2022-12-31T22:00:00Z', {old:[100], new:[132,132]})
    correction = ('2024-01-01T12:00:00Z',{old:[100], new:[141]})
    conflicting = ('2022-12-31T23:00:00Z',{old:[100],new:[132,133]})
    ab = [early,added,correction]
    assert raw_oracle(ab,first,new) == ('supported',old,100)
    assert raw_oracle(ab,second,new) == ('supported',new,132)
    assert raw_oracle(ab,later,new) == ('supported',new,141)
    assert raw_oracle(ab,later,old) == ('supported',old,100)
    assert raw_oracle([early,conflicting],second,new) == ('unresolved_field',new,None)
    assert raw_oracle([added],first,new) == ('unresolved_history',None,None)
    assert raw_oracle([added],second,new) == ('supported',new,132)
    hidden = ('2022-12-31T23:00:00Z',{old:[100],new:[None]})
    assert raw_oracle([early,hidden],second,new) == ('unresolved_field',new,None)
    tied = (added[0],{old:[100],new:[144]})
    assert raw_oracle([early,added,tied],second,new) == ('unresolved_history',None,None)
    print(json.dumps({'status':'generated prospective geometry passed',
                      'case_clock_assertions':9, 'fixed_role_rows':[16,16],
                      'same_input_order_reversal_preserves_frame':True,
                      'cross_role_name_component_reserved':True,
                      'native_source_requests':0},sort_keys=True,separators=(',',':')))


if __name__ == '__main__':
    main()
