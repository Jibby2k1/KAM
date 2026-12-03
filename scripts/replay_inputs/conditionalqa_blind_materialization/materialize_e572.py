"""Rejoin exact E570 source winners and write separate blind numerical and owner key artifacts."""

import argparse
from collections import Counter
from dataclasses import dataclass
import html
from importlib.util import module_from_spec, spec_from_file_location
import inspect
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

import blind_tokens_e572 as blind


ROOT = Path(__file__).resolve().parent
STUDY = blind.STUDY
ROLE = blind.ROLE
PARENT_SAFE = '7362c59bfd2971bea30dbba6cd28832036fdf238612556f60ac29f5a2726e88d'
PARENT_STAGE = '187e92f35489691eff647d6e446c48fff87be80c3d8463893fb66e16533bbcf6'
GOLD_STUDY = 'kam-conditionalqa-owner-gold-e572-v1'
ROSTER = {'PROSPECTIVE_E572.md', 'SOURCE_LOCK_E572.json', 'materialize_e572.py', 'blind_tokens_e572.py',
          'fixture_e572.py', 'GENERATED_E572.safe.json', 'README.md'}
PIN_ORDER = ('original_train_questions', 'development_questions', 'shared_document_carrier')
ASSIGN = '                selections[group] = (order, shape)\n'
CALLBACK = '                _record_winner(group, a, b, shape, order, assets[url]["contents"])\n'


@dataclass(frozen=True)
class Winner:
    component: str
    endpoints: tuple
    shape: tuple
    original_elements: tuple
    order: tuple


def require(value, reason):
    blind.require(value, reason)


def read_exact(path, pin, cap):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= cap,
            'bounded_canonical_source_receipt')
    raw = path.read_bytes()
    require(len(raw) <= cap and blind.digest(raw) == pin, 'exact_source_receipt_sha256')
    return raw


def verify_stage(pin):
    raw = read_exact(ROOT / 'E572_STAGE.sha256', pin, 16384)
    seen = set()
    for line in raw.decode('ascii').splitlines():
        stamp, file = line.split('  ', 1)
        require(file in ROSTER and file not in seen, 'exact_e572_stage_member_names')
        read_exact(ROOT / file, stamp, 2 * 1024**2)
        seen.add(file)
    require(seen == ROSTER, 'exact_e572_stage_roster')
    info = blind.decode((ROOT / 'SOURCE_LOCK_E572.json').read_bytes())
    require(info['study'] == STUDY and info['role'] == ROLE and info['e570_safe_sha256'] == PARENT_SAFE and
            info['e570_stage_sha256'] == PARENT_STAGE and
            info['hpg_transfer_authorized_by_this_stage'] is False and
            info['e5']['tokenizer_sha256'] == blind.TOKENIZER_SHA and
            info['e5']['revision'] == blind.ENCODER_REVISION and info['e5']['long_input_policy_sha256'] == blind.LONG_POLICY,
            'same_compiled_e572_family_and_source_locks')
    return info


def historical_source(folder):
    require(folder.is_absolute() and folder.resolve(strict=True) == folder and folder.is_dir(), 'canonical_e570_source_folder')
    raw = read_exact(folder / 'E570_STAGE.sha256', PARENT_STAGE, 16384)
    manifests = [line.split('  ', 1) for line in raw.decode('ascii').splitlines()]
    pin, = [stamp for stamp, file in manifests if file == 'qualify_e570.py']
    source = folder / 'qualify_e570.py'
    read_exact(source, pin, 1 * 1024**2)
    spec = spec_from_file_location('e572_inherited_e570', source)
    mod = module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.verify_stage(PARENT_STAGE)
    return mod


def prior_result(parent, source, raw, lock):
    require(blind.digest(raw) == PARENT_SAFE, 'exact_e570_completed_source_receipt')
    result = source.decode(raw)
    counts = lock['required_sources']
    frame = result['result']
    require(result['study'] == parent.STUDY and result['role'] == ROLE and result['stage_sha256'] == PARENT_STAGE and
            result['author_commit'] == lock['publisher_commit'] and result['status'] == 'count_complete' and
            result['e566_development_safe_sha256'] == lock['e566_development_safe_sha256'], 'positive_e570_source_ancestry')
    expected = {'native_source_geometry_gate_passed': True, 'phase': ROLE, 'strict_component_count': counts['pairs'],
                'strong_component_count': counts['strong'], 'strong_nonadjacent_selected_components': counts['nonadjacent'],
                'strong_different_section_selected_components': counts['different_section'],
                'official_test_question_member_opened': False, 'full_carrier_records_decoded_outside_train_dev_union': 0,
                'original_development_documents_excluded': 59, 'original_development_questions_excluded': 285,
                'native_rows_ids_or_key_material_emitted': False, 'no_model_or_assessment': True}
    require(all(frame[k] == v for k, v in expected.items()) and counts['endpoints'] == 2 * counts['pairs'],
            'exact_e570_positive_pair_and_held_role_counts')
    objects = result['authenticated_source_objects']
    fixed = {'original_train_questions': parent.TRAIN_PIN, **source.PINS}
    require(objects == {k: {'bytes': size, 'git_blob_sha1': blob, 'sha256': lock['source_object_sha256'][k]}
                       for k, (size, blob) in fixed.items()}, 'exact_e570_three_source_bindings')
    return frame, fixed


def replay_exact_winners(parent, source, raw, expected, scope=None):
    inputs = (source, *(raw[k] for k in PIN_ORDER))
    role = {} if scope is None else {'scope': scope}
    require(parent.qualify(*inputs, **role) == expected, 'verbatim_e570_exact_full_aggregate_replay')
    template = inspect.getsource(parent.qualify)
    require(template.count(ASSIGN) == 1 and CALLBACK not in template, 'single_exact_passive_winner_instrumentation_site')
    tracked = template.replace(ASSIGN, ASSIGN + CALLBACK)
    require(tracked.replace(CALLBACK, '') == template, 'one_reversible_e570_trace_insertion')
    picks = {}

    def capture(group, first, second, shape, order, contents):
        picks[group] = Winner(group, (first, second), shape, tuple(contents), order)

    namespace = {**vars(parent), '_record_winner': capture}
    exec(compile(tracked, '<verified-e570-winner-observer>', 'exec', dont_inherit=True), namespace)
    require(namespace['qualify'](*inputs, **role) == expected, 'traced_e570_exact_full_aggregate_replay')
    require(len(picks) == expected['strict_component_count'] and
            all(sum(row.shape[i] for row in picks.values()) == expected[k] for i, k in enumerate(
                ('strong_component_count', 'strong_nonadjacent_selected_components', 'strong_different_section_selected_components'))),
            'exact_rejoined_winner_and_stratum_totals')
    return tuple(picks.values())


def release_key(path, sha):
    require(path.is_absolute() and path.resolve(strict=True) == path, 'canonical_owner_release_key_path')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as stream:
        meta = os.fstat(stream.fileno())
        require(stat.S_ISREG(meta.st_mode) and meta.st_uid == os.getuid() and stat.S_IMODE(meta.st_mode) == 0o600 and meta.st_size == 32,
                'fresh_owner_key_exact_32_bytes')
        raw = stream.read(33)
    require(len(raw) == 32 and blind.digest(raw) == sha, 'exact_owner_release_key_commitment')
    return raw


def products(parent, source, wins, train_raw, secret, release_id, pins):
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', release_id) is not None, 'fixed_nonidentifying_release_name')
    native = {row['id']: row for row in source.decode(train_raw)}
    seen_native_ids, rows, owner = set(), [], []
    aggregate = {'endpoints_support_fits_at_3': 0, 'endpoints_support_fits_at_5': 0,
                 'both_support_sets_fit_at_5': 0, 'pair_union_fits_at_5': 0, 'strict_pairs': len(wins),
                 'strong_pairs': sum(row.shape[0] for row in wins)}
    bank_width_counts = Counter()

    def tag(domain, identity):
        return parent.opaque_handle(secret, release_id, pins, domain, identity)

    for chosen in wins:
        a, b = chosen.endpoints
        require(a.url == b.url and a.identifier not in seen_native_ids and b.identifier not in seen_native_ids and
                a.identifier != b.identifier, 'one_exact_pair_on_one_raw_document_per_component')
        seen_native_ids.update((a.identifier, b.identifier))
        bank = list(chosen.original_elements)
        parsed, complete = source.full_document(a.url, {'contents': bank})
        require(complete == 'complete' and len(parsed.kinds) == len(bank), 'exact_original_untouched_element_roster')
        identities = [native[side.identifier] for side in (a, b)]
        require(all(source.project_endpoint(row, parsed)[0] == side for row, side in zip(identities, (a,b), strict=True)) and
                source.pair_shape(a, b, parsed)[0] == chosen.shape and
                chosen.order == (not chosen.shape[0], parent.pair_priority(a,b)), 'independent_native_winner_original_ordinal_rejoin')
        visible = [html.unescape(source.TAG.fullmatch(cell.strip()).group(2)) for cell in bank]
        bank_width_counts[len(bank)] += 1
        typed_pair = sorted((a.identifier, b.identifier), key=blind.wire)
        pair_id = tag('pair', [chosen.component, a.url, typed_pair])
        bank_id = tag('roster-commitment', [a.url, bank])
        endpoints = []
        for side, raw in zip((a,b), identities, strict=True):
            identifier = tag('endpoint', [a.url, side.identifier])
            supports = sorted(side.support)
            require(supports and min(supports) >= 0 and max(supports) < len(visible), 'exact_owned_support_index_in_full_bank')
            rows.append({'request': identifier, 'query': raw['scenario'] + '\n\n' + raw['question'], 'bank': visible})
            endpoints.append({'request': identifier, 'support_ordinals': supports})
            aggregate['endpoints_support_fits_at_3'] += len(supports) <= 3
            aggregate['endpoints_support_fits_at_5'] += len(supports) <= 5
        owner.append({'pair': pair_id, 'members': endpoints, 'candidate_bank_width': len(bank), 'keyed_original_tagged_bank': bank_id,
                      'strong': chosen.shape[0], 'nonadjacent': chosen.shape[1], 'different_section': chosen.shape[2]})
        aggregate['both_support_sets_fit_at_5'] += max(len(a.support),len(b.support)) <= 5
        aggregate['pair_union_fits_at_5'] += len(a.support | b.support) <= 5
    rows.sort(key=lambda q: q['request'])
    ordinals = {row['request']: i for i, row in enumerate(rows)}
    require(len(ordinals) == len(rows) == 2 * len(owner) and len({p['pair'] for p in owner}) == len(owner), 'fresh_distinct_opaque_handles')
    for pair in owner:
        for member in pair['members']:
            member['ordinal'] = ordinals[member['request']]
        pair['members'].sort(key=lambda m: m['ordinal'])
    owner.sort(key=lambda p: p['pair'])
    tokenizable = {'study': STUDY, 'role': ROLE, 'requests': rows}
    below_five = sum(count for width, count in bank_width_counts.items() if width < 5)
    return tokenizable, owner, {'requests': len(rows), 'candidate_occurrences': sum(len(r['bank']) for r in rows),
                               'full_bank_width_pairs': dict(sorted(bank_width_counts.items())),
                               'full_bank_width_below_five_pairs': below_five,
                               'full_bank_width_below_five_endpoints': 2 * below_five, **aggregate}


def token_process(tokenizer, to_read, destination, scope, safe_sha):
    raw = blind.wire(to_read)
    require(len(raw) <= blind.PIPE_CAP, 'bounded_owner_anon_blind_pipe')
    destination.mkdir(mode=0o700, exist_ok=False)
    cmd = [sys.executable, '-B', str(ROOT / 'blind_tokens_e572.py'), '--output', str(destination), '--tokenizer', str(tokenizer),
           '--pipe-bytes', str(len(raw)), '--pipe-sha256', blind.digest(raw), '--source-safe-sha256', safe_sha,
           '--requests', str(scope['requests'])]
    env = {**os.environ, 'TOKENIZERS_PARALLELISM': 'false', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    proc = subprocess.run(cmd, input=raw, capture_output=True, check=False, env=env, timeout=180)
    require(proc.returncode == 0 and re.fullmatch(rb'[0-9a-f]{64}\n', proc.stdout) is not None,
            'blind_tokenizer_subprocess_failed')
    stamp = proc.stdout.decode('ascii').strip()
    for item in destination.iterdir():
        status = item.lstat()
        require(stat.S_ISREG(status.st_mode) and status.st_uid == os.getuid() and stat.S_IMODE(status.st_mode) == 0o600,
                'every_blind_product_is_owner_only')
    seal = blind.decode(read_exact(destination / 'token-receipt.safe.json', stamp, 16384))
    require({f.name for f in destination.iterdir()} == blind.BLIND_FILES and
            seal['study'] == STUDY and seal['role'] == ROLE and seal['source_safe_sha256'] == safe_sha and
            seal['blind_input_sha256'] == blind.digest(raw) and seal['questions'] == scope['requests'] and
            seal['candidate_instances'] == scope['candidate_occurrences'] and
            seal['tokenizer_sha256'] == blind.TOKENIZER_SHA and seal['encoder_revision'] == blind.ENCODER_REVISION and
            seal['long_input_policy_sha256'] == blind.LONG_POLICY and seal['no_truncation'] is True and
            seal['all_lexical_and_e5_occurrence_offsets_match'] is True and
            seal['gold_or_model_scores_opened'] is False and seal['native_raw_files_or_gold_key_opened_by_blind_process'] is False and
            seal['no_encoding_or_ranking_ran'] is True, 'exact_complete_blind_pre_gold_seal')
    for file, label in (('tokens.private.npz', 'tokens_sha256'), ('request-index.private.npz', 'request_index_sha256'),
                        ('lexical-terms.private.npz', 'lexical_terms_sha256')):
        read_exact(destination / file, seal[label], blind.PIPE_CAP)
    return seal, stamp


def publish(output, tokenizer, tokenizable, keys, census, release_id, stage, source_pin):
    require(output.is_absolute() and output.parent.resolve(strict=True) == output.parent, 'canonical_fresh_owner_output')
    blind.private_folder(output.parent)
    output.mkdir(mode=0o700, exist_ok=False)
    tokens, token_stamp = token_process(tokenizer, tokenizable, output / 'blind-reader', census, source_pin)
    grade = output / 'owner-grading'
    grade.mkdir(mode=0o700, exist_ok=False)
    private = {'study': GOLD_STUDY, 'role': ROLE, 'release_id': release_id, 'source_safe_sha256': source_pin,
               'token_receipt_sha256': token_stamp, 'tokens_sha256': tokens['tokens_sha256'],
               'request_index_sha256': tokens['request_index_sha256'], 'pairs': keys}
    gold_hash = blind.write_new(grade / 'gold.private.json', blind.wire(private))
    safe = {'study': STUDY, 'role': ROLE, 'release_id': release_id, 'stage_sha256': stage, 'source_safe_sha256': source_pin,
            'e570_exact_selection_rejoined': True, 'owner_grading_key_write_after_blind_token_seal': True, 'census': census,
            'blind_receipt_sha256': token_stamp, 'owner_gold_key_sha256': gold_hash,
            'tokens_sha256': tokens['tokens_sha256'], 'request_index_sha256': tokens['request_index_sha256'],
            'lexical_terms_sha256': tokens['lexical_terms_sha256'], 'numeric_arrays_are_owner_restricted_content': True,
            'raw_request_text_written_to_disk_by_stage': False, 'hpg_or_external_transfer_authorized': False,
            'publisher_official_test_question_member_opened': False, 'new_model_fit_or_scoring_authorized': False,
            'author_scenario_parent_field_unverified': True, 'known_sharc_shared_govuk_ancestry_exact_crosswalk_unresolved': True,
            'prior_kam_or_model_training_complete_source_independence_unverified': True, 'status': 'owner_materialization_complete'}
    return blind.write_new(output / 'handoff.safe.json', blind.wire(safe))


def execute(a):
    lock = verify_stage(a.stage_sha256)
    parent = historical_source(a.e570_source)
    source = parent.inherited_e566(a.e566_source)
    parent.verify_prior(source, read_exact(a.e566_safe, lock['e566_development_safe_sha256'], 16384))
    prior, object_pins = prior_result(parent, source, read_exact(a.e570_safe, PARENT_SAFE, 32768), lock)
    paths = dict(zip(PIN_ORDER, (a.original_train_questions, a.development_exclusion_questions, a.shared_document_carrier), strict=True))
    data = {k: source.sealed_bytes(p, object_pins[k]) for k, p in paths.items()}
    pins = tuple(blind.digest(data[k]) for k in PIN_ORDER)
    require(pins == tuple(lock['source_object_sha256'][k] for k in PIN_ORDER), 'three_rejoined_source_sha256_values')
    secret = release_key(a.owner_release_key, a.owner_release_key_sha256)
    winners = replay_exact_winners(parent, source, data, prior)
    reader, grade, census = products(parent, source, winners, data['original_train_questions'], secret, a.release_id, pins)
    require(census['strict_pairs'] == lock['required_sources']['pairs'] and census['requests'] == lock['required_sources']['endpoints'],
            'frozen_401_pairs_and_802_endpoint_denominator')
    print(publish(a.output, a.tokenizer, reader, grade, census, a.release_id, a.stage_sha256, PARENT_SAFE))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('e570-source','e570-safe','e566-source','e566-safe','original-train-questions','development-exclusion-questions',
                 'shared-document-carrier','tokenizer','owner-release-key','output'):
        p.add_argument('--'+flag, type=Path, required=True)
    for flag in ('stage-sha256','owner-release-key-sha256','release-id'):
        p.add_argument('--'+flag, required=True)
    try:
        execute(p.parse_args())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError, subprocess.TimeoutExpired):
        raise SystemExit('e572-exact-source-or-custody-stop') from None


if __name__ == '__main__':
    main()
