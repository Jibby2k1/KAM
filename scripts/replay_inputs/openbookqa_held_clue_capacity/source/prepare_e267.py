"""Local only source gate, with exact answer-free projection and no packet generation."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from label_free_json import need, projection

HERE = Path(__file__).resolve().parent
LOCK_SHA = '9abf305fb483456ebf6a10ef4b9b15b9d8ca91194c98123f2523f887d99b5672'


def pack(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()


def pin(data):
    return sha256(data).hexdigest()


def checked(path, expected, cap):
    n = path.stat().st_size
    need(0 < n <= cap, 'input outside physical byte bound')
    raw = path.read_bytes()
    need(len(raw) == n and pin(raw) == expected, 'sole registered source bytes changed')
    return raw


def safe_json(path, expected):
    return json.loads(checked(path, expected, 2 << 20))


def writer(path, record):
    raw = pack(record)
    with open(path, 'xb', opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    return pin(raw)


def original_apis(lock):
    located = {'source_custody.py': lock['e252_source_custody_py_sha256'],
               'transport.py': lock['e252_transport_py_sha256'], 'prepare_e264.py': lock['e264_prepare_py_sha256']}
    for leaf, expected in located.items():
        checked(HERE / leaf, expected, 1 << 20)
    return importlib.import_module('source_custody'), importlib.import_module('prepare_e264')


def entry(row, labels):
    key, question = row['id'], row['question']
    need(isinstance(key, str) and key.strip() and isinstance(question['stem'], str) and question['stem'].strip(),
         'missing exact addressable question')
    choices = question['choices']
    need(len(choices) == len(labels) == 4 and {r['label'] for r in choices} == set(labels) and
         all(isinstance(r['text'], str) and r['text'].strip() for r in choices), 'malformed original readout choices')
    return (key, question['stem'], tuple((r['label'], r['text']) for r in choices), None)


def aligned(main, extra, labels, size, canon):
    fields = ('id', 'question')
    narrow = [projection(line, fields) for line in main.splitlines()]
    origin = [projection(line, (*fields, 'fact1')) for line in extra.splitlines()]
    a, b, facts = {}, {}, {}
    for row in narrow:
        k = entry(row, labels)
        need(k[0] not in a, 'repeated Main identity')
        a[k[0]] = k
    for row in origin:
        k = entry(row, labels)
        fact = row['fact1']
        need(k[0] not in b and isinstance(fact, str) and canon(fact), 'repeated Additional identity or invalid fact field')
        b[k[0]] = k
        facts[k[0]] = fact
    need(len(a) == len(b) == len(facts) == size and a == b, 'original Main/Additional answer-free alignment differs')
    return list(a.values()), facts


def read_archives(path, cfg, prior):
    spec = cfg['archive']
    need(path.stat().st_size == spec['bytes'], 'publisher archive declared size changed')
    checked(path, spec['sha256'], spec['maximum_actual_bytes'])
    paths = {r + '_' + view: spec[view][r] for r in cfg['roles'] for view in ('main', 'additional')}
    paths['openbook'] = spec['openbook']
    records = {}
    with ZipFile(path) as book:
        listed = book.namelist()
        for key, leaf in paths.items():
            name = spec['member_base'] + leaf
            need(listed.count(name) == 1, 'registered ZIP member missing or duplicated')
            with book.open(name) as source:
                raw = source.read(2_000_001)
            need(0 < len(raw) <= 2_000_000 and pin(raw) == prior['source_member_sha256'][key], 'registered ZIP member pin differs')
            records[key] = raw
    return records


def review_exclusions(packets, all_dev_originals, expected, canon):
    normalized = []
    for packet in packets:
        rows = [projection(raw, ('number','fact')) for raw in packet.splitlines()]
        need([row['number'] for row in rows] == list(range(1, 2 * expected + 1)) and
             all(type(row['number']) is int and isinstance(row['fact'], str) and canon(row['fact']) for row in rows),
             'frozen development reviewer denominator differs')
        values = {canon(row['fact']) for row in rows}
        need(len(values) == 2*expected, 'development reviewer clue identities repeated')
        normalized.append(values)
    need(len(normalized) == 2 and normalized[0] == normalized[1], 'independent reviewers saw different clue inventories')
    reviewed = normalized[0]
    origins = reviewed & all_dev_originals
    donors = reviewed - all_dev_originals
    need(len(origins) == len(donors) == expected, 'complete original/donor reservation sets did not close')
    return reviewed, origins, donors


def candidate_bank(lines, blocked, canon, content):
    words = defaultdict(list)
    for raw in lines:
        row = raw.strip().strip('"').strip()
        if row:
            words[canon(row)].append(row)
    viable = tuple((key, texts[0], content(key)) for key, texts in words.items() if len(texts) == 1 and key not in blocked)
    return words, viable


def assign(rows, facts, owners, excluded_owners, reviewed, candidates, config, tokenizer, lock, core, geometry):
    counters = Counter()
    adjacency = defaultdict(list)
    source_by_id = {}
    all_held = {r[0] for r in rows}
    for row in rows:
        sid = row[0]
        clue = core.canon(facts[sid])
        if owners[sid] in excluded_owners:
            counters['shared_development_archive_component_rows'] += 1
        elif clue in reviewed:
            counters['prior_review_clue_held_origin_rows'] += 1
        else:
            counters['retained_before_geometry'] += 1
            question = core.render(row, config['prompt'])
            labels = [l for l, _ in row[2]]
            token_ids = tuple(core.token_readout(tokenizer, question, labels))
            need(len(token_ids) == len(set(token_ids)) == 4, 'original readout token identity changed')
            owner = owners[sid]
            source_by_id[sid] = row
            adjacency[owner].extend(geometry.solve_case(candidates, row, facts[sid], clue, tokenizer, question,
                                                        token_ids, core.canon, counters))
    need(counters['shared_development_archive_component_rows'] + counters['prior_review_clue_held_origin_rows'] +
         counters['retained_before_geometry'] == len(all_held), 'held attrition denominator failed')
    edges = {}
    stable = core.stable
    for owner, choices in adjacency.items():
        ranking = sorted(choices, key=lambda c: (-c[2], stable([lock['selection_domain'], 'edge', owner, c[0], c[1]])))
        unique = {}
        for donor, sid, _ in ranking:
            unique.setdefault(donor, sid)
        if unique:
            edges[owner] = tuple(unique.items())
    allocation = geometry.maximum_matching(edges)
    need(len({donor for donor, _ in allocation.values()}) == len(allocation) and
         all(owners[sid] == key and key not in excluded_owners and core.canon(facts[sid]) not in reviewed and donor not in reviewed
             for key, (donor, sid) in allocation.items()), 'donor or component overlap invariant failed')
    selected = sorted(allocation.items(), key=lambda p: stable([lock['selection_domain'], 'review-order', p[0]]))
    return counters, edges, selected, source_by_id


def evidence_attestation(source, cfg, held, dev, facts, groups, report, core):
    dev_ids, held_ids = {r[0] for r in dev}, {r[0] for r in held}
    need(len(dev) == len(held) == 500 and not (dev_ids & held_ids) and len(facts) == 1000 and len(groups) == 1000 and
         source['publisher_additional_alignment'] == 'exact-main-additional-joins' and source['gold_fact_core_inventory_unique_matching_passed'] is True and
         source['calibration_components_disjoint_and_above_floor'] is True and source['calibration_src_audit'] == report and
         source['source_roles']['standard_calibration']['rows'] == report['calibration_rows_passing'] == 358 and
         source['prior_exact_question_keys'] == 0 and source['prior_normalized_question_historical_projection_sha256'] is None,
         'exact authenticated E252 archive source overlap or role counts differ')
    return {groups[sid] for sid in dev_ids}


def collect(args):
    from tokenizers import Tokenizer

    lock = safe_json(HERE / 'SOURCE_LOCK_E267.json', LOCK_SHA)
    cfg = safe_json(HERE / 'E252_LOCK.json', lock['e252_lock_sha256'])
    core, geometry = original_apis(lock)
    source = safe_json(args.e252_source_safe, lock['e252_source_safe_sha256'])
    screened = safe_json(args.e264_structural_safe, lock['e264_structure_sha256'])
    agree = safe_json(args.e264_review_safe, lock['e264_review_aggregate_sha256'])
    receipt = safe_json(args.e264_packet_receipt, lock['e264_packet_receipt_sha256'])
    people = lock['e264_reviews_each_condition_n']
    need(source['status'] == 'full-official-standard-roster-locked' and source['source_lock_sha256'] == lock['e252_lock_sha256'] and
         screened['passed_structural_floor'] is True and screened['possible_blind_review_components'] == people and
         agree['semantic_floor_passed'] is True and agree['groups'] == receipt['groups'] == people and
         receipt['views_per_review'] == 2 * people and receipt['original_structure_sha256'] == lock['e264_structure_sha256'],
         'prior exact development source evidence unreadable or admission not met')
    packets = [checked(getattr(args, 'packet_' + rev), receipt['reviewers'][rev]['packet_sha256'], 512 << 10)
               for rev in ('a', 'b')]
    checked(args.tokenizer, cfg['prompt']['tokenizer_sha256'], 32 << 20)
    checked(args.tokenizer.with_name('tokenizer_config.json'), cfg['prompt']['tokenizer_config_sha256'], 2 << 20)
    tok = Tokenizer.from_file(str(args.tokenizer))
    raw = read_archives(args.archive, cfg, source)
    source_rows, facts = {}, {}
    for role in cfg['roles']:
        rows, additions = aligned(raw[role + '_main'], raw[role + '_additional'], cfg['labels'],
                                  lock['native_rows_each_role'], core.canon)
        need(not facts.keys() & additions.keys(), 'source IDs overlap across publisher splits')
        source_rows[role] = rows
        facts.update(additions)
    retained_dev, owners, grouping = core.partition(source_rows, facts, set())
    excluded = evidence_attestation(source, cfg, source_rows['held'], source_rows['development'], facts, owners, grouping, core)
    need(lock['exclude_shared_development_archive_components'] is True and
         len({owners[r[0]] for r in retained_dev}) == 297, 'declared archive component scope changed')
    dev_origins = {core.canon(facts[r[0]]) for r in source_rows['development']}
    held_origins = {core.canon(facts[r[0]]) for r in source_rows['held']}
    exclusions, origins, donors = review_exclusions(packets, dev_origins, people, core.canon)
    words, candidates = candidate_bank(raw['openbook'].decode().splitlines(), dev_origins | held_origins | exclusions,
                                      core.canon, geometry.content)
    need(sum(map(len, words.values())) == cfg['decisions']['book_inventory_count'] and
         all(len(words[key]) == 1 for key in dev_origins | held_origins | exclusions), 'assigned/reviewed clue not exactly unique in original book')
    screen, edges, matched, info = assign(source_rows['held'], facts, owners, excluded, exclusions, candidates, cfg,
                                          tok, lock, core, geometry)
    floor = lock['structural_floor']
    passed = len(matched) >= floor
    plan = matched[:lock['maximum_review_groups']] if passed else []
    result = {'study': lock['study'], 'status': 'structurally_qualified' if passed else 'structural_capacity_stop',
              'source_lock_sha256': LOCK_SHA, 'source_member_pins': source['source_member_sha256'],
              'all_native_held_rows':len(source_rows['held']), 'all_native_held_components': grouping['components_before_calibration_filter']['held'],
              'shared_dev_held_components_reserved': grouping['shared_original_fact_or_question_groups'],
              'all_reviewed_prior_source_facts_reserved':len(exclusions), 'reviewed_prior_origins_reserved':len(origins),
              'reviewed_prior_donors_reserved':len(donors), 'all_held_assigned_facts_excluded_from_donor_bank':len(held_origins),
              'all_development_assigned_facts_excluded_from_donor_bank':len(dev_origins), 'filtered_unique_donor_inventory':len(candidates),
              'screen_counts':dict(screen), 'candidate_component_count':len(edges), 'matched_components_unique_donor':len(matched),
              'structural_floor':floor, 'ready_review_groups':len(plan),
              'frozen_plan_sha256': pin(pack(plan)) if plan else None, 'grade_capacity_qualified': None,
              'held_native_answers_decoded':0,'native_items_written':0,'native_model_data_or_outputs_opened':0,'model_inference_runs':0}
    return result, (plan, info, facts, words, core.stable)


def cli(parser):
    for field in ('archive','e252-source-safe','e264-structural-safe','e264-review-safe','e264-packet-receipt','packet-a','packet-b','tokenizer'):
        parser.add_argument('--'+field, required=True, type=Path)


def main():
    p = ArgumentParser(description=__doc__)
    cli(p)
    p.add_argument('--output',required=True,type=Path)
    args = p.parse_args()
    need(args.output.parent.stat().st_mode & 0o077 == 0 and not args.output.exists(), 'fresh owner-only aggregate destination required')
    result, _ = collect(args)
    digest = writer(args.output,result)
    print(pack({'status':result['status'],'aggregate_sha256':digest}).decode(),end='')
    return 0 if result['status'] == 'structurally_qualified' else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(pack({'status':'E267-source-or-custody-gate-stop','exception_class':type(error).__name__}).decode(),end='')
        raise SystemExit(1) from None
