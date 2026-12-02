"""Qualify globally fresh aligned source windows before assigning any model role."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from qualify_e243 import (ArticleParser, FIT_DIR, HELD_DIR, NATIVE_PRIOR_HEADING_FLOORS,
                          NATIVE_REGISTRY_COUNTS, SOURCE_ROLES, canonical_json, component_id,
                          duplicatesafe_json, file_attest, fit_tape, group_articles, need,
                          parquet_rows, projection_titles, sha, title_digest, window_ranges, write_private)

HERE = Path(__file__).resolve().parent
LOCK_SHA = 'f882e067c5908ce3d5a50f935c8251bfcd9e1664f260426ecefb17eb13439910'


def auth(path, pin):
    data = path.read_bytes()
    need(sha(data).hex() == pin, 'registered source receipt or lock changed')
    return duplicatesafe_json(data)


def windows(item, width):
    for start in window_ranges(item.body, width):
        payload = item.body[start:start + width]
        yield start, payload, sha(payload)


def rank(namespace, key):
    return sha(namespace.encode() + b'\0' + key)


def qualify(streams, base, policy, earlier_titles, heading_floors=None):
    need(set(streams) == set(SOURCE_ROLES), 'wrong source archive roles')
    width = base['physical_train_window_bytes']
    cap = base['max_source_decoded_bytes_per_shard']
    title_reserved = set(earlier_titles) | {title_digest(x) for x in base['additional_public_preview_title_names']}
    body_reserved, prior_windows = set(), set()
    parser_receipts = {}
    for source in SOURCE_ROLES[:-1]:
        parser = ArticleParser(streams[source], cap, keep_last=True)
        for item in parser:
            title_reserved.add(item.title_sha)
            body_reserved.add(item.body_sha)
            prior_windows.update(digest for _, _, digest in windows(item, width))
        if heading_floors is not None:
            need(parser.top_level_headings >= heading_floors[source], 'historical article floor failed')
        parser_receipts[source] = parser.counts()
    parser = ArticleParser(streams['candidate'], cap, keep_last=False)
    articles = list(parser)
    parser_receipts['candidate'] = parser.counts()
    counts = Counter(digest for item in articles for _, _, digest in windows(item, width))
    eligible_digests = {digest for digest, visits in counts.items() if visits == 1 and digest not in prior_windows}
    prior_overlap = sum(visits for digest, visits in counts.items() if digest in prior_windows)
    candidate_repeat = sum(visits for visits in counts.values() if visits > 1)
    both_exclusions = sum(visits for digest, visits in counts.items() if digest in prior_windows and visits > 1)
    totals = sum(counts.values())
    occurrence_receipt = {'candidate_complete_aligned_occurrences': totals, 'candidate_distinct_aligned_digests': len(counts),
                          'candidate_occurrences_matching_aligned_prior': prior_overlap,
                          'candidate_occurrences_in_repeated_candidate_digests': candidate_repeat,
                          'candidate_occurrences_matching_both_exclusions': both_exclusions,
                          'rejected_candidate_occurrences_union': prior_overlap + candidate_repeat - both_exclusions,
                          'fresh_globally_single_candidate_occurrences': len(eligible_digests),
                          'repeated_candidate_digests': sum(visits > 1 for visits in counts.values()),
                          'prior_distinct_aligned_digests': len(prior_windows),
                          'reconstructed_E243_selected_cases': 0}
    need(totals == occurrence_receipt['rejected_candidate_occurrences_union'] + len(eligible_digests),
         'aligned occurrence census has inconsistent denominators')
    del counts
    groups = group_articles(articles)
    cohort, attrition = [], Counter()
    for group in groups:
        if any(a.title_sha in title_reserved or a.body_sha in body_reserved for a in group):
            attrition['reserved_component'] += 1
            continue
        full_width = [a for a in group if len(a.body) >= width]
        if not full_width:
            attrition['short_component'] += 1
            continue
        rep = min(full_width, key=lambda item: (item.title_sha, item.body_sha, item.raw_sha, item.ordinal))
        starts = tuple(start for start, _, digest in windows(rep, width) if digest in eligible_digests)
        if not starts:
            attrition['representative_has_no_fresh_aligned_window'] += 1
            continue
        identifier = component_id(group)
        cohort.append((rank(policy['salts']['component_rank'], identifier), identifier, rep, starts))
    cohort.sort(key=lambda row: row[:2])
    roles = policy['role_counts']
    held_count, dev_count, train_count = roles['held_articles'], roles['development_articles'], roles['training_windows']
    base_receipt = {'study': policy['study'], 'parser': parser_receipts, 'old_stop_preserved': policy['predecessor_source_attempt'],
                    'global_occurrence_census': occurrence_receipt, 'article_component_count': len(groups),
                    'components_eligible_globally_fresh': len(cohort), 'component_removals': dict(attrition),
                    'candidate_selection_started_before_global_occurrence_count': False,
                    'physical_window_bytes': width, 'held_text_written': False, 'model_outcomes_opened': 0}
    need(len(groups) == len(cohort) + sum(attrition.values()), 'article census denominator differs')
    if len(cohort) < held_count + dev_count + 1:
        return {**base_receipt, 'status': 'fresh_article_component_capacity_stop'}, None
    held_rows, dev = [], bytearray()
    assigned_digests = set()

    def claim(body, start):
        row = body[start:start + width]
        digest = sha(row)
        need(digest in eligible_digests and digest not in assigned_digests and len(row) == width,
             'role commitment violates global uniqueness')
        assigned_digests.add(digest)
        return row, digest

    for role, candidates in (('held', cohort[:held_count]), ('development', cohort[held_count:held_count + dev_count])):
        for _, identifier, rep, starts in candidates:
            draw = rank(policy['salts'][role + '_window'], identifier)
            start = starts[int.from_bytes(draw, 'big') % len(starts)]
            row, digest = claim(rep.body, start)
            if role == 'held':
                held_rows.append({'component_sha256': identifier.hex(), 'article_ordinal': rep.ordinal,
                                  'start_byte': start, 'window_sha256': digest.hex()})
            else:
                dev.extend(row)
    train = bytearray()
    train_components = 0
    for _, _, rep, starts in cohort[held_count + dev_count:]:
        train_components += 1
        for start in starts:
            row, _ = claim(rep.body, start)
            train.extend(row)
            if len(train) == width * train_count:
                break
        if len(train) == width * train_count:
            break
    if len(train) < width * train_count:
        return {**base_receipt, 'status': 'fresh_training_window_capacity_stop',
                'fresh_train_windows_available': len(train) // width}, None
    need(len(assigned_digests) == train_count + dev_count + held_count, 'unique selected window denominator changed')
    held = canonical_json({'width': width, 'entries': held_rows})
    tapes = {seed: fit_tape(seed, train_count, policy['salts']['training_tape']) for seed in policy['fit_seeds']}
    base_receipt.update({'status': 'qualified_source_only', 'train_windows': train_count, 'train_components_used': train_components,
                         'development_components': dev_count, 'held_components': held_count,
                         'exact_role_and_aligned_prior_window_overlap': 0,
                         'global_fresh_window_gate_passed': True, 'train_window_bytes_sha256': sha(train).hex(),
                         'development_window_bytes_sha256': sha(dev).hex(), 'held_plan_sha256': sha(held).hex(),
                         'fit_index_tape_sha256': {str(seed): sha(tape).hex() for seed, tape in tapes.items()}})
    return base_receipt, (train, dev, held, tapes)


def main():
    p = ArgumentParser(description=__doc__)
    for role in SOURCE_ROLES:
        p.add_argument('--' + role.replace('_', '-'), type=Path, required=True)
    p.add_argument('--title-projection', type=Path, required=True)
    p.add_argument('--title-projection-sha256', required=True)
    p.add_argument('--projection-receipt', type=Path, required=True)
    p.add_argument('--projection-receipt-sha256', required=True)
    p.add_argument('--output-root', type=Path, required=True)
    args = p.parse_args()
    policy = auth(HERE / 'SOURCE_LOCK_E249.json', LOCK_SHA)
    base = auth(HERE / 'SOURCE_LOCK_E243.json', policy['immutable_e243_source_lock_sha256'])
    old_projection = auth(args.projection_receipt, args.projection_receipt_sha256)
    need(old_projection == {'history_count': 45079, 'scored_title_count': 480, 'all_projected_titles': 45559,
                            'title_projection_sha256': args.title_projection_sha256,
                            'non_title_private_values_decoded': 0, 'raw_titles_emitted': 0},
         'original prior title projection is not correctly authenticated')
    titles, counts = projection_titles(args.title_projection, args.title_projection_sha256, base)
    need(counts == NATIVE_REGISTRY_COUNTS, 'prior title counts changed')
    need(args.output_root.parent.is_dir() and not args.output_root.exists(), 'new owner-only source output required')
    files = {role: file_attest(getattr(args, role), base['files'][role]) for role in SOURCE_ROLES}
    streams = {role: parquet_rows(getattr(args, role)) for role in SOURCE_ROLES}
    receipt, payload = qualify(streams, base, policy, titles, NATIVE_PRIOR_HEADING_FLOORS)
    receipt.update({'archives': files, 'source_lock_sha256': LOCK_SHA, 'title_projection_sha256': args.title_projection_sha256,
                    'title_projection_receipt_sha256': args.projection_receipt_sha256, 'title_projection_counts': counts})
    with TemporaryDirectory(dir=args.output_root.parent, prefix='.e249-qualified-') as tmp:
        out = Path(tmp) / 'sealed'
        out.mkdir(mode=0o700)
        if payload is not None:
            train, dev, held, tapes = payload
            (out / FIT_DIR).mkdir(mode=0o700)
            (out / HELD_DIR).mkdir(mode=0o700)
            write_private(out / FIT_DIR / 'train-windows.u8', train)
            write_private(out / FIT_DIR / 'development-windows.u8', dev)
            for seed, tape in tapes.items():
                write_private(out / FIT_DIR / f'fit-order-{seed}.u32le', tape)
            write_private(out / HELD_DIR / 'plan.json', held)
        write_private(out / 'qualification.json', canonical_json(receipt))
        need(not args.output_root.exists(), 'new owner-only source output required')
        out.rename(args.output_root)
    print(canonical_json(receipt).decode(), end='')
    return 0 if payload is not None else 2


if __name__ == '__main__':
    raise SystemExit(main())
