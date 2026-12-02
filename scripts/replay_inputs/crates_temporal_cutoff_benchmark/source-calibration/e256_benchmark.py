"""Offline E253 source replay and temporal table baselines. Aggregate outputs only."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import log1p
from pathlib import Path, PurePosixPath
import re
import sys


HERE = Path(__file__).resolve().parent
LOCK_SHA = 'b5eb13148cba244048fb1546b41863407a02307be1448be38d40cb39636c8991'
TOKENS = re.compile(r'[a-z0-9]+')
SECOND = 10**9


class Stop(ValueError):
    pass


def need(test, reason):
    if not test:
        raise Stop(reason)


def pin(data):
    return sha256(data).hexdigest()


def ordered_json(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def verified(path, digest, cap):
    size = path.stat().st_size
    need(0 < size <= cap, 'source file outside bounded size')
    data = path.read_bytes()
    need(len(data) == size and pin(data) == digest, 'source file digest changed')
    return data


def lex_key(s):
    return s.lower().replace('_', '-')


def trigrams(name):
    name = '^^' + lex_key(name) + '$$'
    return {name[i:i + 3] for i in range(len(name) - 2)}


def stable_key(salt, *fields):
    return pin('\0'.join((salt, *fields)).encode())


def match_donors(names, salt):
    names = sorted(names)
    need(len(names) % 2 == 0 and len(names) == len(set(names)), 'donor pool is not even and unique')
    grams = {n: trigrams(n) for n in names}
    ranked = []
    for left, right in combinations(names, 2):
        left_grams, right_grams = grams[left], grams[right]
        similarity = Fraction(len(left_grams & right_grams), len(left_grams | right_grams))
        ranked.append((-similarity, stable_key(salt, left, right), left, right))
    remaining = set(names)
    matched = []
    for negative, _, left, right in sorted(ranked):
        if left in remaining and right in remaining:
            remaining.difference_update((left, right))
            matched.append((left, right, -negative))
    need(not remaining and len(matched) * 2 == len(names), 'incomplete deterministic donor matching')
    return matched


@dataclass(frozen=True)
class Row:
    crate: str
    version: str
    api_ns: int
    index_ns: int | None
    stable: bool

    @property
    def key(self):
        return self.crate, self.version, self.api_ns


def render_time(ns):
    secs, fraction = divmod(ns, SECOND)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    base = (epoch + timedelta(seconds=secs)).strftime('%Y-%m-%dT%H:%M:%S')
    return base + (f'.{fraction:09d}'.rstrip('0') if fraction else '') + 'Z'


def row_text(row):
    exact = 'missing' if row.index_ns is None else render_time(row.index_ns)
    return f'{row.crate}\t{row.version}\t{render_time(row.api_ns)}\t{exact}'


def bank_order(rows, salt):
    return tuple(sorted(rows, key=lambda r: (stable_key(salt, r.crate, r.version, str(r.api_ns)), r.key)))


def exact_reader(rows, target, cutoff, rule='published_time'):
    eligible = [row for row in rows if lex_key(row.crate) == lex_key(target) and row.stable and row.api_ns <= cutoff]
    if not eligible:
        return None
    if rule == 'published_time':
        ordered = sorted(eligible, key=lambda row: (row.api_ns, row.version))
        winner = ordered[-1]
        if len(ordered) > 1 and ordered[-2].api_ns // SECOND == winner.api_ns // SECOND:
            return None
    else:
        need(rule == 'semver_order', 'unknown reader rule')
        winner = max(eligible, key=lambda row: tuple(int(component) for component in row.version.split('.')))
    return winner.key if winner.index_ns is not None else None


def interval_reader(rows, target, left, right, complete):
    if any(lex_key(row.crate) == lex_key(target) and row.stable and row.index_ns is not None and left < row.api_ns <= right
           for row in rows):
        return True
    return False if complete else None


class BM25:
    def __init__(self, rows, k1, b):
        self.rows = rows
        self.k1 = k1
        self.b = b
        self.words = [Counter(TOKENS.findall(row_text(r).lower())) for r in rows]
        self.lengths = [sum(ws.values()) for ws in self.words]
        self.average = sum(self.lengths) / len(rows)
        self.df = Counter(token for ws in self.words for token in ws)

    def retrieve(self, query, k):
        terms = sorted(set(TOKENS.findall(query.lower())))
        scores = []
        for i, (document, length) in enumerate(zip(self.words, self.lengths)):
            denom = self.k1 * (1 - self.b + self.b * length / self.average)
            score = 0.
            for q in terms:
                tf = document.get(q, 0)
                if tf:
                    df = self.df[q]
                    score += log1p((len(self.rows) - df + .5) / (df + .5)) * (self.k1 + 1) * tf / (tf + denom)
            scores.append((-score, i))
        return tuple(self.rows[i] for _, i in sorted(scores)[:k])


def load_source(stage, frozen, roster_file, lock):
    manifest = verified(stage / 'E253_STAGE.sha256', lock['source_stage_manifest_sha256'], 1 << 20)
    for line in manifest.decode().splitlines():
        digest, relative = line.split('  ', 1)
        parts = PurePosixPath(relative).parts
        need(parts and not relative.startswith('/') and '..' not in parts, 'source manifest path outside trusted stage')
        verified(stage / relative, digest, 16 << 20)
    sys.path.insert(0, str(stage.resolve()))
    import capture_e253 as old
    from oracle_e250 import audit_windows, capture_agree, owner_tokens, reach, stamp
    from replay_e250 import all_bridge_affected, reflect

    source, safe_identity = old.config()
    roster, routes = old.authenticate_roster(roster_file, source, safe_identity)
    native = json.loads(verified(frozen / 'aggregate-safe.json', lock['aggregate_sha256'], 1 << 20))
    owners = json.loads(verified(frozen / 'current-owners-safe.json', lock['owner_aggregate_sha256'], 1 << 20))
    need(native['status'] == 'qualified' and native['e250_roster_sha256'] == lock['canonical_roster_sha256'] and
         native['current_owner_receipt_sha256'] == lock['owner_aggregate_sha256'] and owners['owners_exact'] == 36 and
         owners['status'] == 'owner-refresh-exact', 'E253 aggregate and current-owner gate mismatch')
    ledger = verified(frozen / 'transport-private.jsonl', lock['private_ledger_sha256'], 1 << 20)
    request_expected = [(phase, kind, name, routes[name][index])
                        for phase, kinds in (('owners-refresh', [('owner', 2)]), ('history-1', [('api', 0), ('index', 1)]),
                                             ('history-2', [('api', 0), ('index', 1)]), ('owners-recheck', [('owner', 2)]))
                        for name in sorted(routes) for kind, index in kinds]
    frames = [old.jd(line) for line in ledger.splitlines()]
    need(len(frames) == len(request_expected) == native['transport']['complete_responses'] == 216 and
         native['transport']['retry_attempts'] == 0, 'E253 exact complete request scope changed')
    body, clocks, seen = {}, {}, set()
    total = 0
    previous = None
    for ordinal, (frame, expected) in enumerate(zip(frames, request_expected), 1):
        phase, kind, name, url = expected
        need((frame['ordinal'], frame['phase'], frame['kind'], frame['url'], frame['status'], frame['state']) ==
             (ordinal, phase, kind, url, 200, 'complete'), 'private transport route or state changed')
        when = datetime.fromisoformat(frame['utc'])
        need(when.utcoffset() == timedelta() and (previous is None or when > previous), 'request observation clocks changed')
        previous = when
        cap = source['transport'][{'owner':'max_owner_body_bytes','api':'max_api_history_bytes','index':'max_sparse_history_bytes'}[kind]]
        payload = verified(frozen / f'payload-{ordinal:03}.private', frame['body_sha256'], cap)
        need(len(payload) == frame['bytes'], 'source payload size changes')
        routed = phase, kind, name
        need(routed not in seen, 'duplicate capture phase route')
        seen.add(routed)
        body[routed] = payload
        clocks[routed] = (when, frame['body_sha256'])
        total += len(payload)
    need(total == native['transport']['response_body_bytes'], 'transport byte denominator changed')
    per_name = {r['representative']: (role, r) for role, rows in roster['panels'].items() for r in rows}
    histories = {name: tuple(tuple(body[phase, kind, name] for kind in ('api', 'index')) for phase in ('history-1', 'history-2'))
                 for name in per_name}
    finals = {n: body['owners-recheck', 'owner', n] for n in per_name}
    original_replay = reflect(roster, histories, finals)
    for k in ('scope', 'status', 'panels', 'history_typed_rejections', 'roster_sha256'):
        need(ordered_json(original_replay[k]) == ordered_json(native[k]), 'offline E253 aggregate source replay changed')
    groups = {r['representative']: r for r in roster['all_groups']}
    tokens = {n: set(g['tokens']) for n, g in groups.items()}
    reserved = {n for n, g in groups.items() if g['reserved']}
    original = old.ORACLE_LOCK
    lo, hi = [stamp(original[k]) for k in ('history_start', 'history_end')]
    data = {}
    for n, (role, r) in per_name.items():
        refresh = owner_tokens(body['owners-refresh', 'owner', n])
        need(sorted(refresh) == r['before_owner_tokens'], 'retained current owner tokens changed')
        try:
            own = owner_tokens(finals[n])
            tokens[n].update(own)
            need(sorted(own) == r['before_owner_tokens'], 'native role owner mismatch')
            joined = capture_agree(n, *histories[n])
            need(list(joined[1]) == r['expected_repository'], 'native role repository mismatch')
            for event in joined[2]:
                if lo <= event.api_ns <= hi:
                    ident, login, gh = event.publisher
                    tokens[n].update(('registry-user:' + str(ident), 'registry-login:' + login))
                    if gh is not None:
                        tokens[n].add(gh)
            if any(t.split(':', 1)[1].replace('_', '-') in original['reserved_prior_family_keys'] for t in tokens[n]
                   if t.startswith('github-org:')):
                reserved.add(n)
            observes = [clocks[phase, kind, n] for phase in ('history-1', 'history-2') for kind in ('api', 'index')]
            need(all(when > datetime.fromtimestamp(hi // SECOND, tz=timezone.utc) for when, _ in observes),
                 'capture predates a registered historical validity cutoff')
            data[n] = (role, joined, audit_windows(joined), observes)
        except old.Stop:
            continue
    affected = all_bridge_affected(groups, tokens, {n: role for n, (role, _) in per_name.items()}, reserved)
    panels = {role: {} for role in lock['roles']}
    for n, (role, joined, record, observed) in data.items():
        if n not in affected:
            panels[role][n] = joined, record, observed
    cuts = [tuple(stamp(t) for t in dates) for dates in original['windows']]
    for role, names in panels.items():
        classes = Counter(w['kind'] for _, audit, _ in names.values() for w in audit['windows'])
        frozen_role = lock['roles'][role]
        need(len(names) == frozen_role['components'] and classes['changed'] == frozen_role['changed'] and
             classes['stable'] == frozen_role['stable'], 'typed role replay changed declared quotas')
    return panels, cuts, reach


def cases_for(role, cut_pairs, reach, lock):
    pairs = match_donors(role, lock['donor_salt'])
    for a, b, proximity in pairs:
        table = bank_order([Row(n, event.version, event.api_ns, event.index_ns, event.plain)
                            for n in (a, b) for event in role[n][0][2]], lock['row_salt'])
        for n in (a, b):
            joined, audit, observed = role[n]
            for record in audit['windows']:
                label = record['kind']
                if label in ('changed', 'stable'):
                    index = record['time_bin']
                    left, right = cut_pairs[index]
                    native = [reach(joined[2], cutoff) for cutoff in (left, right)]
                    need(all(status == 'known' for status, _ in native), 'source oracle did not reproduce both winners')
                    gold = tuple((n, winner.version, winner.api_ns) for _, winner in native)
                    fallback = len([e for e in joined[2] if left < e.api_ns <= right and e.plain])
                    need((gold[0] != gold[1]) == (label == 'changed') == bool(fallback), 'source paired semantics disagree')
                    for rows in (table, table[::-1]):
                        need(tuple(exact_reader(rows, n, cutoff) for cutoff in (left, right)) == gold and
                             interval_reader(rows, n, left, right, complete=True) == bool(fallback),
                             'independent exact typed bank differs from source oracle')
                    yield {'target': n, 'dyad': (a, b), 'table': table, 'label': label, 'bin': index,
                           'left': left, 'right': right, 'gold': gold, 'absence': not fallback,
                           'nonplain_interval': any(not r.stable and left < r.api_ns <= right and r.crate == n for r in table),
                           'postright_stable': any(r.stable and r.api_ns > right and r.crate == n for r in table),
                           'nearest_qgram_overlap': proximity > 0, 'capture_receipt_count': len(observed)}


def table_census(items, lock):
    by_class = Counter(r['label'] for r in items)
    noisy = [r for r in items if r['nonplain_interval'] or r['postright_stable']]
    counts = {'windows': len(noisy), 'components': len({r['target'] for r in noisy}),
              'minimum_bins': len({r['bin'] for r in noisy})}
    table_lengths = [len(r['table']) for r in items]
    max_bytes = max(sum(len(row_text(row).encode()) + 1 for row in r['table']) for r in items)
    return {'cases': len(items), 'classes': dict(by_class), 'independent_donor_dyads': len({r['dyad'] for r in items}),
            'typed_full_oracle_endpoints_checked': 4*len(items), 'typed_full_oracle_intervals_checked': 2*len(items),
            'lookup_rows_min': min(table_lengths), 'lookup_rows_max': max(table_lengths), 'max_typed_table_bytes': max_bytes,
            'cases_with_nonplain_in_window': sum(r['nonplain_interval'] for r in items),
            'cases_with_stable_after_right': sum(r['postright_stable'] for r in items),
            'cases_with_positive_name_trigram_neighbor': sum(r['nearest_qgram_overlap'] for r in items),
            'future_model_native_noise_counts': counts,
            'future_model_native_noise_floor_passed': all(counts[k] >= v for k, v in lock['future_model_noise_floor'].items()),
            'four_capture_clock_records_per_target_verified': all(r['capture_receipt_count'] == 4 for r in items)}


def calibrate(items, lock):
    entries = {}
    knobs = lock['bm25']
    for case in items:
        n = case['target']
        cuts = case['left'], case['right']
        gold = case['gold']
        for orientation, table in [('hash_order', case['table']), ('mirror', case['table'][::-1])]:
            lexical = BM25(table, knobs['k1'], knobs['b'])
            methods = {'typed_exact': [table] * 2, 'latest_cutoff_blind': [table] * 2, 'semver_max_at_cutoff': [table] * 2}
            for cap in knobs['top_rows']:
                methods[f'bm25_top_{cap}'] = [lexical.retrieve(f'latest plain stable publication {n} at or before {render_time(cutoff)}', cap)
                                               for cutoff in cuts]
            for method, selected in methods.items():
                actual_cutoffs = [max(r.api_ns for r in table)] * 2 if method == 'latest_cutoff_blind' else cuts
                order = 'semver_order' if method == 'semver_max_at_cutoff' else 'published_time'
                predictions = [exact_reader(rows, n, time, order) for rows, time in zip(selected, actual_cutoffs)]
                recall = [any(r.key == truth for r in rows) for rows, truth in zip(selected, gold)]
                left, right = cuts
                shown = {r for rows in selected for r in rows}
                status = interval_reader(shown, n, left, right, complete=len(shown) == len(table))
                for tag in ('all', case['label'], f"bin_{case['bin']}"):
                    k = orientation, method, tag
                    r = entries.setdefault(k, Counter())
                    r.update({'cases': 1, 'endpoint_correct': sum(pred == truth for pred, truth in zip(predictions, gold)),
                              'pair_correct': int(tuple(predictions) == gold), 'gold_rows_present': sum(recall),
                              'endpoint_abstentions': sum(p is None for p in predictions),
                              'interval_known_correct': int(status is not None and status == (not case['absence'])),
                              'interval_unresolved': int(status is None)})
    result = {}
    for (orientation, method, slice_name), summary in entries.items():
        result.setdefault(orientation, {}).setdefault(method, {})[slice_name] = dict(summary)
    return result


def main():
    p = ArgumentParser(description=__doc__)
    for path in ('stage', 'capture', 'roster', 'output'):
        p.add_argument('--' + path, type=Path, required=True)
    p.add_argument('--calibration-baselines', action='store_true')
    args = p.parse_args()
    lock = json.loads(verified(HERE / 'SOURCE_LOCK_E256.json', LOCK_SHA, 1 << 20))
    need(args.output.parent.is_dir() and not args.output.exists(), 'fresh aggregate-only destination required')
    panels, cuts, reach = load_source(args.stage, args.capture, args.roster, lock)
    result = {'study': lock['study'], 'status': 'exact_offline_source_and_role_qualified', 'source_aggregate_sha256': lock['aggregate_sha256'],
              'role_source_census': {}, 'native_network_requests': 0, 'source_rows_or_endpoint_labels_exported': 0,
              'held_model_or_lexical_baseline_predictions_run': 0, 'native_model_prompts_written': 0}
    for role, records in panels.items():
        selected = list(cases_for(records, cuts, reach, lock))
        result['role_source_census'][role] = table_census(selected, lock)
        if role == 'calibration' and args.calibration_baselines:
            result['calibration_baselines_only'] = calibrate(selected, lock)
    with args.output.open('xb') as output:
        output.write(ordered_json(result))
    args.output.chmod(0o600)
    print(ordered_json({k: v for k,v in result.items() if k != 'calibration_baselines_only'}).decode(), end='')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError):
        raise SystemExit('E256 source or custody gate stopped. No private record printed.') from None
