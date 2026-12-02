"""Verify E188's source locks, corpus accounting, and public aggregate consistency."""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(name):
    return json.loads((ROOT / name).read_bytes())


def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


def verify():
    source_docs = {'GAP_PROTOCOL.md', 'README.md', 'SOURCE_METADATA.md', 'SOURCE_RESULT.md',
                   'acquire_gap.py', 'gap-design.json', 'metadata-scope-freeze.json',
                   'qualify_gap.py', 'replay.py', 'verify_gap.py', 'verify_public.py'}
    receipts = {'pre-source-lock.json', 'native-capture.json', 'source-qualification.json', 'independent-source-readback.json'}
    expected = sorted(source_docs | {'receipts/' + n for n in receipts})
    files = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    require(files == expected and (ROOT / 'SHA256SUMS').read_text().splitlines() == [f'{digest(n)}  {n}' for n in files],
            'file allowlist or manifest differs')
    prereg = load('receipts/pre-source-lock.json')
    design = load('gap-design.json')
    raw = load('receipts/native-capture.json')
    outcome = load('receipts/source-qualification.json')
    audit = load('receipts/independent-source-readback.json')
    discovery = load('metadata-scope-freeze.json')
    require(prereg['before_author_tsv_body_requests'] and prereg['exact_targets_dev_held'] == [96, 384]
            and not prereg['canonical_redirect_queries_authorized'] and all(prereg['pre_source_fixture'].values())
            and discovery['scope_sha256'] == digest('SOURCE_METADATA.md'), 'preregistered scope differs')
    publisher = {'publisher-meta-private/branch.json', 'publisher-meta-private/tree.json',
                 'publisher-meta-private/README.md', 'publisher-meta-private/LICENSE'}
    refs = prereg['source_sha256']
    require(set(refs) == {'GAP_PROTOCOL.md', 'gap-design.json', 'SOURCE_METADATA.md', 'metadata-scope-freeze.json',
                          'acquire_gap.py', 'qualify_gap.py'} | publisher, 'source pin list differs')
    require(all(digest(n) == h for n, h in refs.items() if n not in publisher)
            and all(re.fullmatch(r'[a-f0-9]{64}', refs[n]) for n in publisher), 'source hash commitment differs')
    require(refs['publisher-meta-private/README.md'] == design['publisher_readme_sha256']
            and refs['publisher-meta-private/LICENSE'] == design['publisher_licence_sha256'] == raw['license_sha256'],
            'license or documentation pin differs')
    require(outcome['pre_source_lock_sha256'] == raw['pre_source_lock_sha256'] == digest('receipts/pre-source-lock.json')
            and outcome['native_capture_sha256'] == digest('receipts/native-capture.json')
            and audit['source_qualification_sha256'] == digest('receipts/source-qualification.json'), 'receipt chain differs')
    require(outcome['status'] == 'literal_source_candidates_admitted' and all(outcome['fixture'].values())
            and outcome['all_prior_and_roles_use_title_identity_only'] and not outcome['redirect_complete_independence_proven']
            and not outcome['prior_docred_full_page_ids_resolved'] and not outcome['human_evidence_or_rationale_claimed']
            and not outcome['model_scores_or_prompts_generated'] and not audit['scores_or_prompts_made'], 'admission scope differs')
    uintake = 0
    for role, spec in design['roles'].items():
        obj = raw['objects'][role]
        expected_url = f"https://raw.githubusercontent.com/{design['repository']}/{design['publisher_commit']}/{spec['file']}"
        require(obj['url'] == expected_url and obj['file'] == spec['file']
                and obj['bytes'] == spec['bytes'] and obj['git_blob_sha1'] == spec['git_blob_sha1']
                and re.fullmatch(r'[a-f0-9]{64}', obj['sha256']), 'official TSV pin differs')
        uintake += obj['bytes']
    require(uintake == 1320978 and raw['metadata_bytes'] == 21899
            and uintake + raw['metadata_bytes'] == raw['publisher_total_body_bytes'] == outcome['publisher_total_body_bytes'] == 1342877
            <= design['cumulative_publisher_body_cap_bytes'] == 4000000, 'publisher byte accounting differs')
    expected_counts = {'dev': (454, 328, 295, 238, 96, 22, 15, 0),
                       'held': (2000, 1825, 1379, 1297, 384, 50, 42, 4)}
    for role, locked in expected_counts.items():
        by = outcome['source_split_census'][role]
        import_names = ('native_rows', 'normalized_titles', 'source_per_row_geometry_pass', 'eligible_component_count', 'admitted_count')
        computed = tuple(by[n] for n in import_names) + (by['row_attrition']['prior_article_reservation'],
                   by['prior_overlap_union_titles'], by['native_rows_in_duplicate_normalized_snippet'])
        require(computed == locked and by['native_rows'] == design['roles'][role]['rows']
                and by['native_rows'] == by['eligible_component_count'] + sum(by['row_attrition'].values())
                and by['source_per_row_geometry_pass'] == by['eligible_component_count'] + by['row_attrition']['second_eligible_row_same_article'],
                'split denominators or attrition changed')
        target = by['requested_each_of_four_cells']
        require(len(by['eligible_counts_by_gender_and_author_answer']) == 4
                and all(n >= target for n in by['eligible_counts_by_gender_and_author_answer'].values())
                and sum(by['eligible_counts_by_gender_and_author_answer'].values()) == by['eligible_component_count']
                and list(audit['admitted_strata_counts'][role].values()) == [target] * 4
                and target * 4 == by['admitted_count'] and by['native_rows_in_label_conflict'] == by['normalized_cross_split_titles_in_role'] == 0,
                'fixed stratification or duplicate scope changed')
        require(audit['author_raw_exact_character_offsets'][role] == {f'{x}-exact': by['native_rows'] for x in ('A', 'B', 'Pronoun')},
                'native physical offsets differ')
        geometry = by['admitted_source_geometry']
        require(geometry['max_anchor_distance_difference'] == 4 and geometry['max_character_width_difference'] == 3,
                'registered non-mention distance or length difference changed')
    prior = outcome['prior_catalogue_normalized_keys']
    require(prior == {'restored_wikipedia_reservations': 28977, 'tabfact_published_table_pages': 9957}
            and outcome['prior_normalized_key_union'] == 38803
            and outcome['cross_split_normalized_title_components_excluded'] == 0, 'reservation counts differ')
    require(audit['unique_normalized_page_count_across_roles'] == sum(v['admitted_count'] for v in outcome['source_split_census'].values()) == 480
            and audit['exact_map_and_aggregate_replayed'] and audit['independent_join_verified'] and audit['private_artifact_permissions_verified'],
            'independent map checks differ')
    require(all(audit[k] == outcome[k] and re.fullmatch(r'[a-f0-9]{64}', audit[k])
                for k in ('blinded_source_map_sha256', 'scorer_seal_sha256')), 'private commitments differ')
    print('E188 checksums, acquisition bounds, exact offsets, overlap counts, and 96/384 source admission verified.')


if __name__ == '__main__':
    verify()
