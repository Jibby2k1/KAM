"""Prepare E177 source-only carriers using the hash-locked E171 locator stream."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from hashlib import file_digest, sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'protocol.json'


def fingerprint(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def sealed(path, sha):
    assert fingerprint(path) == sha, path.name
    return read(path)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def save(path, value):
    with path.open('xb') as stream:
        stream.write(canonical(value) + b'\n')
    path.chmod(0o600)
    return fingerprint(path)


def load_module(path, pin, name):
    assert fingerprint(path) == pin
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def census(args, cfg, prior, old, tokenizer, lexical):
    dev, e164 = old.load_corpora(args, prior)
    e164_normal = {old.normalized(t) for t in e164}
    assert not e164_normal.intersection(map(old.normalized, dev))
    e171 = sealed(args.e171_protocol, cfg['e171_protocol_sha256'])
    old_roster = sealed(args.e171_receipt, cfg['e171_source_receipt_sha256'])
    old_roles = sealed(args.e171_groups, cfg['e171_private_groups_sha256'])
    assert old_roster['group_map_sha256'] == cfg['e171_private_groups_sha256']
    assert old_roster['author_source_pin_sha256'] == cfg['author_dev_sha256'] == fingerprint(args.development)
    assert old_roster['qualified_roster_pair_commitment'] == cfg['prior_qualified_pair_commitment']
    assert old_roster['rows'] == old_roster['groups'] == cfg['excluded_e171_groups']
    assert tuple(sorted(map(int, old_roles))) == tuple(range(cfg['excluded_e171_groups']))
    reached = set()
    all_groups = []
    old_commit = sha256()
    for index, text in enumerate(dev):
        normalized = old.normalized(text)
        if normalized in reached:
            continue
        reached.add(normalized)
        status, proof = old.scan(text, tokenizer, prior, lexical)
        if status != 'eligible':
            continue
        old_commit.update(bytes.fromhex(proof['commitment']))
        old_order = old.key(e171['roster_hash_domain'], e171['selector_hash_label'], normalized)
        new_order = old.key(cfg['roster_hash_domain'], cfg['selector_hash_label'], normalized)
        all_groups.append((old_order, new_order, index, text, proof))
    assert old_commit.hexdigest() == cfg['prior_qualified_pair_commitment']
    assert len(all_groups) == len({row[0] for row in all_groups}) == len({row[1] for row in all_groups}) == cfg['qualified_groups']
    e171_selection = sorted(all_groups)[:cfg['excluded_e171_groups']]
    assert sha256(''.join(r[0] for r in e171_selection).encode()).hexdigest() == old_roster[
        'paired_selected_group_hashes_commitment']
    assert [row[2] for row in e171_selection] == [old_roles[str(i)]['group'] for i in range(len(e171_selection))]
    excluded = {r[2] for r in e171_selection}
    remaining = sorted((r[1:] for r in all_groups if r[2] not in excluded))
    assert len(remaining) == cfg['available_disjoint_groups'] and all(r[1] not in excluded for r in remaining)
    selected = remaining[:cfg['rows']]
    assert len(selected) == cfg['rows'] and not {old.normalized(t) for _, _, t, _ in selected}.intersection(e164_normal)
    return selected, excluded, len(reached)


def geometry(cfg, context, target, a, b):
    n, t = len(context), len(target)
    recent = cfg['last_local_context_tokens']
    distance = cfg['distance_bucket_width']
    width = n + t - 1
    assert 0 < t and n > recent and width <= cfg['max_physical_width']
    ceiling = cfg['width_ceilings'][bisect_left(cfg['width_ceilings'], width)]
    pad = ceiling - width
    assert len(a) == len(b) in (1, 2) and not set(a).intersection(b)
    assert (n - max(a) - 1) // distance == (n - max(b) - 1) // distance
    for span in (a, b):
        assert sorted(span) == span == list(range(span[0], span[-1] + 1))
        assert all(0 <= i < n - recent for i in span)
    layout = [None] * pad + list(range(width))
    restricted = [q is not None and q >= n - recent for q in layout]
    for span in (a, b):
        expanded = [keep or q in span for keep, q in zip(restricted, layout)]
        assert [q for q, now, was in zip(layout, expanded, restricted) if now and not was] == span
        assert sum(expanded) == recent + t - 1 + len(span)
        assert not any(expanded[:pad])
        for j in range(t):
            predictor = pad + n + j - 1
            causal = {q for q, live in enumerate(expanded[:predictor + 1]) if live}
            assert causal == set(range(pad + n - recent, predictor + 1)) | {pad + p for p in span}
            assert predictor in causal
    return width, ceiling


def build(args, cfg):
    from tokenizers import Tokenizer

    prior = sealed(args.qualifier.parent / 'protocol.json', cfg['original_source_protocol_sha256'])
    qualification = sealed(args.qualification_receipt, cfg['original_source_receipt_sha256'])
    baseline = sealed(args.e164_source_receipt, cfg['e164_source_receipt_sha256'])
    assert qualification['provisional_pair_commitment_sha256'] == cfg['prior_qualified_pair_commitment']
    assert qualification['source_gate_passed'] is True and qualification['model_predictions_opened'] == 0
    assert prior['local_cutoff_width'] == cfg['last_local_context_tokens']
    assert prior['old_distance_bucket'] == cfg['distance_bucket_width']
    old = load_module(args.qualifier, cfg['original_source_qualifier_sha256'], 'e171_original_qualifier')
    locator = load_module(args.e171_builder, cfg['e171_builder_sha256'], 'e171_frozen_locator')
    lexical = old.load_e168(args.e168_source, prior)
    tokenizer = old.get_tokenizer(args.tokenizer, args.e164_source_receipt)
    raw = Tokenizer.from_file(str(args.tokenizer / 'tokenizer.json'))
    selected, excluded, distinct = census(args, cfg, prior, old, tokenizer, lexical)
    rows, hashes, role_map = [], [], {}
    width_counts, width_target_max, target_counts, arms, span_counts = (Counter() for _ in range(5))
    widths, max_kept, source_widths = [], 0, []
    for i, (order, source, text, proof) in enumerate(selected):
        carrier, target_span, sham_span = locator.locate(text, proof, tokenizer, raw, old, prior, lexical)
        context, tokens, surface, offsets = carrier
        target_positions = list(range(*target_span[1]))
        sham_positions = list(range(*sham_span[1]))
        for positions, word in ((target_positions, target_span[0]), (sham_positions, sham_span[0])):
            extra = locator.collateral(surface, offsets, word, positions)
            assert extra['outside_nonspace_chars'] == 0
        flip = int(old.key(cfg['roster_hash_domain'], cfg['blind_assignment_label'], order), 16) % 2
        a, b = (sham_positions, target_positions) if flip else (target_positions, sham_positions)
        enabled = 'keep_b' if flip else 'keep_a'
        width, ceiling = geometry(cfg, context, tokens, a, b)
        row = {'id': i, 'context': context, 'target': tokens,
               'keep_a_key_positions': a, 'keep_b_key_positions': b}
        rows.append(row)
        hashes.append(sha256(canonical(row)).hexdigest())
        role_map[str(i)] = {'group': source, 'target_mode': enabled}
        widths.append(width)
        source_widths.append(len(context))
        width_counts[ceiling] += 1
        width_target_max[ceiling] = max(width_target_max[ceiling], len(tokens))
        target_counts[len(tokens)] += 1
        arms[enabled] += 1
        span_counts[len(a)] += 1
        max_kept = max(max_kept, cfg['last_local_context_tokens'] + len(tokens) - 1 + len(a))
    assert len(rows) == len(hashes) == len(role_map) == cfg['rows']
    assert len({v['group'] for v in role_map.values()}) == cfg['rows']
    assert not set(v['group'] for v in role_map.values()).intersection(excluded)
    args.out.mkdir(mode=0o700)
    inference, scorer = args.out / 'inference', args.out / 'scorer'
    for folder in inference, scorer:
        folder.mkdir(mode=0o700)
    native = save(inference / 'private-held.json', rows)
    allowlist = save(inference / 'private-allowlist.json', hashes)
    groups = save(scorer / 'private-groups.json', role_map)
    receipt = {
        'study': cfg['study'], 'rows': len(rows), 'groups': len(role_map),
        'width_buckets': [{'ceiling': w, 'rows': count, 'max_target_tokens': width_target_max[w]}
                          for w, count in sorted(width_counts.items())],
        'target_tokens': sum(x * n for x, n in target_counts.items()), 'target_token_histogram': target_counts,
        'input_context_le_32': 0, 'input_context_gt_32': len(rows),
        'physical_inputs_min_median_max': [min(widths), median(widths), max(widths)],
        'native_context_min_median_max': [min(source_widths), median(source_widths), max(source_widths)],
        'held_wire_sha256': native, 'group_map_sha256': groups, 'allowlist_sha256': allowlist,
        'stack_tokenizer_file_pins': baseline['stack_tokenizer_file_pins'],
        'normalized_overlap_E164_rows': 0, 'normalized_overlap_E171_rows': 0,
        'author_source_pin_sha256': cfg['author_dev_sha256'],
        'mask_span_width_counts': span_counts, 'source_assignments_by_blinded_mode': arms,
        'prior_e171_excluded_groups': len(excluded), 'qualified_groups': cfg['qualified_groups'],
        'remaining_unscored_eligible_groups': cfg['available_disjoint_groups'],
        'author_normalized_distinct_groups': distinct,
        'prior_qualified_pair_commitment': cfg['prior_qualified_pair_commitment'],
        'exact_prior_locator_pair_recoveries': len(rows), 'selected_normalized_group_commitment_sha256': sha256(
            ''.join(x[0] for x in selected).encode()).hexdigest(),
        'exact_geometric_target_predecessor_checks': 2 * sum(x * n for x, n in target_counts.items()),
        'tokenizer_source_backend_roundtrip_exact': len(rows),
        'independent_absolute_padded_position_checks': 2 * len(rows),
        'physical_b8_batches_per_view': sum((n + cfg['batch'] - 1) // cfg['batch'] for n in width_counts.values()),
        'maximum_add_back_visible_keys': max_kept,
        'conditional_geometry': 'all original positions; local 32 with prior target subtokens, + exactly one distal span',
        'grouping': 'one exact normalized passage per row; no source book identity available',
        'scorer_roles_separate': True, 'private_scorer_role_separate': True,
        'within_16_token_bucket_and_equal_width': True, 'carriers_tokens_preserved': True,
        'independent_semantic_irrelevance_review': False,
        'source_outcome_or_model_score_files_opened': 0,
        'model_outputs_opened': 0, 'gpu_actions': 0, 'source_protocol_sha256': fingerprint(PLAN),
        'builder_sha256': fingerprint(Path(__file__)),
    }
    save(inference / 'source-receipt.json', receipt)
    save(scorer / 'source-receipt.json', receipt)


def parse():
    p = ArgumentParser(description=__doc__)
    for name in ('qualifier', 'qualification-receipt', 'development', 'e164-test', 'tokenizer',
                 'e164-source-receipt', 'e168-source', 'e171-builder', 'e171-protocol', 'e171-receipt',
                 'e171-groups', 'out'):
        p.add_argument(f'--{name}', type=Path, required=True)
    return p.parse_args()


if __name__ == '__main__':
    build(parse(), read(PLAN))
