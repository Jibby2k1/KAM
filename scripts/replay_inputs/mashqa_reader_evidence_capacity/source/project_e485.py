"""MASH-QA E485 owner-local source eligibility only. No model, rank or token output."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import importlib
from pathlib import Path
import re
import string
import sys

import reader_source_e480 as control


ROOT = Path(__file__).resolve().parent
STUDY = 'kam-e485-mashqa-answer-source-feasibility-v1'
PROTOCOL = '6f3d07e1251df553206f930a247a42866f5b46c680f5a6c40aae85eeec873589'
E480_SOURCE = 'f7f08d45fe40727ba2db5dd9f389024edb75d51b794764c8716c58bad2b9ef35'
E466_STAGE = '8bb7a5b60a2e0c9046b9441da5afd3257913de719ef300e5c8f0261b394515e2'
E466_MATERIALIZATION = '98784d2345cad49cecd415d3362360f305c3dff3de297088f85fa8745fbfefa5'
TOKENIZER = 'c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78'
SPECIAL = {'<|begin_of_text|>': 128000, '<|start_header_id|>': 128006,
           '<|end_header_id|>': 128007, '<|eot_id|>': 128009}
INSTRUCTION = ('Using only the excerpts, quote the text needed to answer the question in the original order. '
               'If the excerpts do not contain the answer, write “Insufficient evidence”.')
ROLE_GATES = {'assessment': (250, 384), 'tuning': (48, 48)}
NATIVE_REASONS = {'reference_equals_reserved_abstention', 'reference_source_copy_mismatch',
                  'all_support_does_not_fit_at_five', 'any_retrieved_top_five_prompt_over_width',
                  'author_answer_over_generation_cap', 'empty_normalized_original_support_piece',
                  'outside_union_lexically_distinct_capacity', 'injective_position_length_match_not_possible',
                  'paired_total_evidence_length_balance', 'source_fragment_reserved_token',
                  'reference_normalization_empty'}
MEMBERS = {'PROSPECTIVE_E485.md', 'reader_source_e480.py', 'project_e485.py', 'fixture_e485.py',
           'GENERATED.safe.json', 'README.md'}
need = control.require


def digest(raw):
    return sha256(raw).hexdigest()


def lock_e485(expected):
    raw = (ROOT / 'E485_STAGE.sha256').read_bytes()
    need(digest(raw) == expected, 'e485-stage-manifest-changed')
    manifest = {}
    for line in raw.decode('ascii').splitlines():
        pin, name = line.split('  ', 1)
        need(name in MEMBERS and name not in manifest, 'e485-stage-member')
        manifest[name] = pin
    need(set(manifest) == MEMBERS and manifest['PROSPECTIVE_E485.md'] == PROTOCOL
         and manifest['reader_source_e480.py'] == E480_SOURCE, 'e485-stage-member')
    for name, pin in manifest.items():
        need(digest((ROOT / name).read_bytes()) == pin, 'e485-stage-source-changed')


def load_e466(base):
    path = base / 'mashqa_unused_train_assessment_e466/stage-v1'
    need(base.is_absolute() and base == base.resolve(), 'e485-parent-path')
    raw = (path / 'E466_STAGE.sha256').read_bytes()
    need(digest(raw) == E466_STAGE, 'e485-parent-stage')
    for line in raw.decode('ascii').splitlines():
        expected, name = line.split('  ', 1)
        check = path / name
        need(check.resolve().is_relative_to(path) and digest(check.read_bytes()) == expected,
             'e485-parent-stage-member')
    sys.path.insert(0, str(path))
    contract = importlib.import_module('common_e466')
    material = importlib.import_module('materialize_e466')
    need(Path(contract.__file__).resolve() == path / 'common_e466.py'
         and Path(material.__file__).resolve() == path / 'materialize_e466.py', 'e485-parent-import-origin')
    contract.stage(E466_STAGE)
    return contract, material


class FragmentTokens:
    """Pinned independent literal BPE fragments and immutable chat framing."""
    def __init__(self, backend):
        self.backend = backend
        need(all(backend.token_to_id(token) == idx for token, idx in SPECIAL.items()),
             'e485-tokenizer-special-identity')
        bos, start, end, eot = SPECIAL.values()
        self.prefix = (bos, start) + self.ordinary('user') + (end,) + self.ordinary(
            '\n\n' + INSTRUCTION + '\n\nQuestion:\n')
        self.excerpt_header = self.ordinary('\n\nExcerpts:\n')
        self.separator = self.ordinary('\n\n')
        self.suffix = (eot, start) + self.ordinary('assistant') + (end,) + self.ordinary('\n\n')
        need(self.separator, 'e485-empty-separator')

    def ordinary(self, value):
        need(type(value) is str and value != '', 'e485-empty-fragment')
        ids = tuple(self.backend.encode(value, add_special_tokens=False).ids)
        need(ids and all(type(i) is int and 0 <= i for i in ids), 'e485-token-fragment-ids')
        need(all(i < 128000 for i in ids), 'e485-source-fragment-reserved-token')
        need(self.backend.decode(list(ids), skip_special_tokens=False) == value,
             'e485-source-fragment-roundtrip-mismatch')
        return ids

    def no_evidence(self, question):
        return len(self.prefix) + len(self.ordinary(question)) + len(self.excerpt_header) + len(self.suffix)

    def sentence_lengths(self, original):
        return tuple(len(self.ordinary(sentence)) + len(self.separator) for sentence in original)

    def render(self, question, inventory, positions):
        body = tuple(token for i in positions for token in self.ordinary(inventory[i]) + self.separator)
        return self.prefix + self.ordinary(question) + self.excerpt_header + body + self.suffix


def load_tokenizer(path, io):
    import tokenizers
    raw = io.read(path, TOKENIZER, 20 * 1024**2)
    tokenizer = tokenizers.Tokenizer.from_str(raw.decode('utf-8'))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return FragmentTokens(tokenizer), tokenizers.__version__


@dataclass(frozen=True)
class Endpoint:
    handle: str
    word: str
    support: tuple
    candidate: object
    author_pos: int
    native_id: tuple
    e466_ordinal: int | None = None


@dataclass(frozen=True)
class Twin:
    component: str
    endpoints: tuple


def raw_join(payload, endpoint):
    doc = endpoint.candidate
    need(type(doc.entry) is int and 0 <= doc.entry < len(payload['data']), 'e485-native-entry-coordinate')
    entry = payload['data'][doc.entry]
    need(type(entry['paragraphs']) is list and len(entry['paragraphs']) == 1, 'e485-author-paragraph-count')
    paragraph = entry['paragraphs'][0]
    need(type(endpoint.author_pos) is int and 0 <= endpoint.author_pos < len(paragraph['qas']),
         'e485-native-question-coordinate')
    qa = paragraph['qas'][endpoint.author_pos]
    native_id = qa.get('id')
    need(type(native_id) in (int, str) and (type(native_id).__name__, native_id) == endpoint.native_id
         and paragraph['context'] == doc.context, 'e485-native-question-or-context-identity')
    # A real publisher answer that normalizes to empty has no string metric.
    # Verify the exact native anchors before classifying it as ineligible.
    references = qa.get('answers')
    if (qa.get('is_impossible') is False and type(references) is list and len(references) == 1
            and type(references[0]) is dict and type(references[0].get('text')) is str
            and references[0]['text'].strip() and not control.normalize(references[0]['text'])):
        row = references[0]
        need(qa.get('question') == endpoint.word and 'answer_start' in row,
             'e485-native-reference-without-normalized-form-identity')
        coords = control.coordinates(paragraph.get('sent_starts'), len(doc.context))
        offsets = control.coordinates(row.get('answer_starts'), len(doc.context))
        mapped = [coords[i] for i in endpoint.support]
        need(len(offsets) == len(mapped) and set(offsets) == set(mapped),
             'e485-native-reference-without-normalized-form-support')
        slices = tuple(doc.context[lo:lo+n] for lo, n in coords)
        quote = control.quote(slices, endpoint.support)
        answer = control.OriginalAnswer(row['text'], slices, coords, endpoint.support,
                                        type(row['answer_start']).__name__, quote == row['text'],
                                        not control.normalize(quote),
                                        all(a+1 == b for a, b in zip(endpoint.support, endpoint.support[1:])))
    else:
        answer = control.map_author_answer(paragraph=paragraph, qa=qa, original_question=endpoint.word,
                                          registered_supports=endpoint.support)
    need(answer.coordinates == doc.coordinates and answer.inventory == doc.sentences,
         'e485-original-candidate-order-or-extent')
    return answer


def exact_endpoint(source, docs, group, originals, nonce, component, inventory, handle, word, support, ordinal):
    matching = []
    for d in (docs[i] for i in group):
        if d.coordinates is None:
            continue
        identity = source.digest((d.context, d.coordinates))
        if source.safe_handle(nonce, 'inventory', [component, identity]) != inventory:
            continue
        for pos, (q, literal) in enumerate(zip(d.q, originals[(d.role, d.entry)], strict=True)):
            expected = source.safe_handle(nonce, 'endpoint', [component, identity, q.source_id, d.entry, pos])
            if expected == handle:
                need(q.gold == frozenset(support) and literal == word, 'e485-endpoint-hmac-word-support')
                matching.append(Endpoint(handle, word, tuple(support), d, pos, q.source_id, ordinal))
    need(len(matching) == 1, 'e485-native-endpoint-hmac-not-unique')
    return matching[0]


def assessment_twins(source, contract, material, safe, docs, lookups, originals, nonce, schedule, ledger):
    expected = {'study': contract.STUDY, 'protocol_sha256': contract.PROTOCOL, 'stage_sha256': E466_STAGE,
                'role': contract.ROLE, 'literal_source_role': '_train', 'archive_sha256': contract.ARCHIVE,
                'e448_source_graph_sha256': contract.GRAPH, 'source_capacity_sha256': contract.CAPACITY,
                'e450_handoff_sha256': contract.E450_HANDOFF, 'e461_projection_sha256': contract.E461_PROJECTION,
                'membership_ledger_sha256': ledger['pure_train_member_ledger_sha256'],
                'assessment_schedule_sha256': ledger['assessment_twin_ledger_sha256'],
                'reserved_source_component_counts': contract.ROLE_COUNTS,
                'assessment_source_geometry': contract.GEOMETRY, 'archived_val_test_truth_values_decoded': 0,
                'prior_fit_tune_sidecars_opened': False, 'explicit_twin_group_in_blind_wire': False,
                'owner_keys_transfer_authorized': False, 'predictions_or_checkpoint_opened': False}
    need(all(type(safe.get(k)) is type(v) and safe.get(k) == v for k, v in expected.items()),
         'e485-original-e466-materialization-scope')
    mirrors = [material.recover_twin(source, docs, lookups[row['component']], originals, nonce, row)
               for row in schedule]
    files, shape, owner = material.output_products(mirrors, nonce)
    need(shape == safe['shape'] and owner == safe['owner_key_pins']
         and shape['questions'] == 1544 and shape['candidate_instances'] == 58904
         and shape['twins'] == 772, 'e485-e466-complete-replayed-artifacts')
    paired = contract.io.strict_json(files['owner-private/role-twins.private.json'])['twins']
    result = []
    for twin, pair in zip(mirrors, paired, strict=True):
        scope = twin.schedule
        group = lookups[scope['component']]
        need(pair['component'] == scope['component'] and pair['inventory'] == scope['inventory']
             and pair['twin'] == scope['twin'], 'e485-e466-replayed-twin-scope')
        endpoints = tuple(exact_endpoint(source, docs, group, originals, nonce, scope['component'],
                                         scope['inventory'], handle, twin.questions[i], twin.supports[i],
                                         pair['question_ordinals'][i]) for i, handle in enumerate(scope['endpoints']))
        need(all(endpoint.candidate.sentences == twin.sentences for endpoint in endpoints),
             'e485-e466-replayed-sentence-identity')
        result.append(Twin(scope['component'], endpoints))
    return result


def tuning_twins(source, material, docs, lookups, originals, nonce, members):
    result = []
    entries = {d.entry: d for d in docs}
    for membership in members:
        if membership['role'] != 'tuning':
            continue
        component = membership['component']
        inventories = defaultdict(list)
        for idx in lookups[component]:
            d = docs[idx]
            if d.coordinates is None:
                continue
            material.checked_sentences(d.context, d.coordinates, d.sentences)
            key = (d.context, d.coordinates, d.sentences)
            inventories[key].extend((q, word, d.entry, pos) for pos, (q, word) in enumerate(
                zip(d.q, originals[(d.role, d.entry)], strict=True)))
        canonical = []
        for inventory, rows in inventories.items():
            identity, _, exact, _, _, _ = source.gate.one_inventory(*inventory, rows)
            if exact is not None:
                canonical.append((exact, identity, inventory, rows))
        if not canonical:
            continue
        exact, identity, inventory, rows = min(canonical, key=lambda c: (c[0], c[1]))
        selected = source.gate.old.exact_winner('train', inventory, rows)
        need(selected is not None and selected[0] == exact and len(selected[1]) == 2,
             'e485-tune-canonical-strict-twin-not-replayed')
        endpoints = []
        for q, word, entry, pos in selected[1]:
            handle = source.safe_handle(nonce, 'endpoint', [component, identity, q.source_id, entry, pos])
            endpoints.append(Endpoint(handle, word, tuple(sorted(q.gold)), entries[entry], pos, q.source_id))
        result.append(Twin(component, tuple(endpoints)))
    return result


def independent_normalize(value):
    sans_punctuation = value.lower().translate(str.maketrans('', '', string.punctuation))
    return tuple(re.sub(r'\b(a|an|the)\b', ' ', sans_punctuation).split())


def check_controls(answer, other, endpoint, tokens, limits, result):
    oracle, sham, filler = (tuple(result[tag]) for tag in ('oracle', 'sham', 'filler'))
    matching = dict(result['gold_to_sham'])
    union = set(answer.support).union(other.support)
    need(len(oracle) == len(sham) == 5 and tuple(sorted(set(oracle))) == oracle
         and tuple(sorted(set(sham))) == sham and set(filler).isdisjoint(union)
         and set(oracle) == set(answer.support) | set(filler)
         and set(sham) == set(matching.values()) | set(filler) and set(sham).isdisjoint(union)
         and set(oracle) & set(sham) == set(filler) and set(matching) == set(answer.support)
         and len(set(matching.values())) == len(matching), 'e485-independent-oracle-sham-injection')
    copy = ' '.join(answer.inventory[i].strip() for i in oracle if i in answer.support)
    need(independent_normalize(copy) == independent_normalize(answer.author_answer),
         'e485-independent-oracle-reference-reconstruction')
    for gold, donor in matching.items():
        n = len(answer.inventory)
        need(5 * donor // n == 5 * gold // n and abs(limits[donor] - limits[gold]) <= max(2, limits[gold] // 4),
             'e485-independent-exact-donor-bin-width')
    lengths = [len(tokens.render(endpoint.word, answer.inventory, indices)) for indices in (oracle, sham, ())]
    largest = lengths[-1] + sum(sorted(limits, reverse=True)[:5])
    need(lengths[:2] == [lengths[-1] + n for n in result['paired_evidence_fragment_tokens']]
         and largest == result['largest_possible_prompt'] and max(lengths) <= largest
         and largest <= result['physical_prompt_bucket'] <= control.PROMPT_CAP,
         'e485-independent-rendered-width')
    return lengths


def measure_endpoint(answer, other, endpoint, tokens, scalars, hist):
    scalars['raw_source_order_copy_exact'] += answer.literal_source_order_reconstruction
    scalars['normalized_source_order_copy_exact'] += answer.normalized_source_order_reconstruction
    scalars['contiguous_support'] += answer.support_ordinal_contiguous
    hist['legacy_answer_start_type'][answer.legacy_start_kind] += 1
    hist['endpoint_support_width'][len(answer.support)] += 1
    hist['candidate_width'][len(answer.inventory)] += 1
    try:
        limits = tokens.sentence_lengths(answer.inventory)
        question_len = tokens.no_evidence(endpoint.word)
        answer_len = len(tokens.ordinary(answer.author_answer))
    except control.SourceError as exc:
        if str(exc) != 'e485-source-fragment-reserved-token':
            raise
        return None, 'source_fragment_reserved_token'
    widest = question_len + sum(sorted(limits, reverse=True)[:5])
    scalars['worst_five_prompt_exceeds_width'] += widest > control.PROMPT_CAP
    scalars['reference_exceeds_generation_cap'] += answer_len > control.GENERATION_CAP
    scalars['max_any_five_prompt_tokens'] = max(scalars['max_any_five_prompt_tokens'], widest)
    scalars['max_reference_tokens'] = max(scalars['max_reference_tokens'], answer_len)
    scalars['max_candidate_fragment_tokens'] = max(scalars['max_candidate_fragment_tokens'], max(limits))
    hist['reference_tokens'][answer_len] += 1
    if not control.normalize(answer.author_answer):
        return None, 'reference_normalization_empty'
    controls, reason = control.design_oracle_sham(answer, other.support, limits, question_len, answer_len, endpoint.handle)
    if controls is None:
        need(reason in NATIVE_REASONS, 'e485-unknown-source-exclusion')
        return None, reason
    lengths = check_controls(answer, other, endpoint, tokens, limits, controls)
    hist['eligible_prompt_bucket'][controls['physical_prompt_bucket']] += 1
    controls['rendered_oracle_sham_and_empty_tokens'] = lengths
    controls['endpoint'] = endpoint.handle
    if endpoint.e466_ordinal is not None:
        controls['e466_ordinal'] = endpoint.e466_ordinal
    return controls, 'admitted'


def measure(payload, twins, tokens, role, input_components):
    need(role in ROLE_GATES and len(twins) <= input_components, 'e485-source-scope-denominator')
    components = [twin.component for twin in twins]
    handles = [e.handle for twin in twins for e in twin.endpoints]
    need(len(set(components)) == len(components) and len(set(handles)) == len(handles) == 2 * len(twins),
         'e485-whole-twin-or-endpoint-duplication')
    endpoint_reasons, twin_failures, census, union_sizes = Counter(), Counter(), Counter(), Counter()
    hist = defaultdict(Counter)
    plans = []
    for twin in twins:
        answers = tuple(raw_join(payload, e) for e in twin.endpoints)
        one, two = answers
        need(one.inventory == two.inventory and one.coordinates == two.coordinates
             and len(one.inventory) >= 6 and set(one.support) - set(two.support)
             and set(two.support) - set(one.support)
             and twin.endpoints[0].word != twin.endpoints[1].word
             and twin.endpoints[0].native_id != twin.endpoints[1].native_id, 'e485-exact-strict-shared-inventory')
        union = set(one.support).union(two.support)
        union_sizes[len(union)] += 1
        census['candidate_instances'] += 2 * len(one.inventory)
        census['both_endpoint_supports_fit_at_five'] += max(len(one.support), len(two.support)) <= 5
        controls = []
        failures = set()
        for i, endpoint in enumerate(twin.endpoints):
            plan, reason = measure_endpoint(answers[i], answers[1-i], endpoint, tokens, census, hist)
            endpoint_reasons[reason] += 1
            if plan is None:
                failures.add(reason)
            else:
                controls.append(plan)
        if not failures:
            plans.append({'component': twin.component, 'endpoints': controls})
        twin_failures.update(failures)
    minimum, ceiling = ROLE_GATES[role]
    passed = len(plans) >= minimum
    plans.sort(key=lambda row: (control.stable('e485-component-' + role, row['component']), row['component']))
    selected = plans[:ceiling] if passed else []
    selected_buckets = Counter(e['physical_prompt_bucket'] for item in selected for e in item['endpoints'])
    counts = {'pure_reserved_components': input_components, 'strict_components_censused': len(twins),
              'no_canonical_strict_pair': input_components - len(twins), 'endpoints_censused': len(handles),
              'eligible_whole_components': len(plans), 'admission_floor': minimum, 'selection_cap': ceiling,
              'selected_components': len(selected), 'selected_endpoints': 2 * len(selected), 'source_gate_passed': passed,
              'endpoint_first_exclusion_or_admitted': dict(endpoint_reasons),
              'twin_overlapping_first_endpoint_failure_types': dict(twin_failures),
              'candidate_and_reference_census': dict(census),
              'exact_original_twin_support_union_width': dict(union_sizes),
              'endpoint_histograms': {name: dict(terms) for name, terms in hist.items()},
              'selected_endpoint_prompt_buckets': dict(selected_buckets)}
    return counts, selected


def prepare(args):
    lock_e485(args.stage_sha256)
    need(args.output.is_absolute() and args.output.parent.resolve() == args.output.parent
         and not args.output.exists() and not args.output.is_symlink(), 'e485-fresh-owner-output')
    need((args.e466_materialization is not None) == (args.role == 'assessment'),
         'e485-assessment-and-tuning-materialization-boundary')
    contract, material = load_e466(args.parents)
    io = contract.io
    tokens, tokenizers_version = load_tokenizer(args.tokenizer, io)
    source = contract.replay_parent(args.parents)
    ledger = io.strict_json(io.read(args.e461_receipt, contract.E461_PROJECTION, 128 * 1024, private=True))
    material.e461_receipt(ledger)
    members = material.ordered_jsonl(io.read(args.e461_membership, ledger['pure_train_member_ledger_sha256'],
                                             2 * 1024**2, private=True))
    schedule = material.ordered_jsonl(io.read(args.e461_schedule, ledger['assessment_twin_ledger_sha256'],
                                              2 * 1024**2, private=True))
    material.validate_ledgers(members, schedule, contract.ROLE_COUNTS, contract.GEOMETRY, contract.PURE_DOCUMENTS)
    handoff = io.strict_json(io.read(args.e450_handoff, contract.E450_HANDOFF, 128 * 1024, private=True))
    need(handoff['study'] == source.gate.old.STUDY and handoff['stage_sha256'] == contract.E450_STAGE
         and handoff['source_sha256'] == contract.ARCHIVE and handoff['source_graph_sha256'] == contract.GRAPH
         and handoff['source_capacity_sha256'] == contract.CAPACITY, 'e485-e450-nonce-provenance')
    nonce = io.read(args.e450_nonce, handoff['owner_nonce_sha256'], 32, private=True)
    need(len(nonce) == 32, 'e485-e450-owner-nonce')
    if args.role == 'assessment':
        safe_e466 = io.strict_json(io.read(args.e466_materialization, E466_MATERIALIZATION, 128 * 1024, private=True))
    docs, induced, originals, _, pure = source.gate.train_source(args.archive, args.e448_graph, args.e448_capacity)
    need(pure == len(members), 'e485-historical-pure-train-component-census')
    lookups = material.join_membership(source, docs, induced, members, nonce)
    if args.role == 'assessment':
        twins = assessment_twins(source, contract, material, safe_e466, docs, lookups, originals, nonce, schedule, ledger)
        input_components = contract.COUNT
    else:
        twins = tuning_twins(source, material, docs, lookups, originals, nonce, members)
        input_components = contract.ROLE_COUNTS['tuning']
        need({t.component for t in twins}.isdisjoint(row['component'] for row in schedule),
             'e485-tune-assessment-component-overlap')
    literal = source.gate.old.source.old
    with literal.arc.authenticated_zip(args.archive) as archive:
        train = literal.bound_roles(archive)['train']
        payload = io.strict_json(literal.role_bytes(archive, train))
    counts, selected = measure(payload, twins, tokens, args.role, input_components)
    if args.role == 'assessment':
        need(counts['strict_components_censused'] == 772 and counts['endpoints_censused'] == 1544
             and counts['candidate_and_reference_census']['candidate_instances'] == 58904
             and counts['candidate_and_reference_census']['both_endpoint_supports_fit_at_five'] == 501,
             'e485-complete-assessment-denominator-and-support-count')
    files = {}
    private_plan = None
    if args.include_private_plan and counts['source_gate_passed']:
        private_plan = io.encode({'study': STUDY, 'role': args.role, 'protocol_sha256': PROTOCOL,
                                  'stage_sha256': args.stage_sha256, 'cases': selected})
        files['owner-private/replay-plan.private.json'] = private_plan
    safe = io.encode({'study': STUDY, 'protocol_sha256': PROTOCOL, 'stage_sha256': args.stage_sha256,
                      'e480_control_sha256': E480_SOURCE, 'e466_stage_sha256': E466_STAGE,
                      'e466_materialization_sha256': E466_MATERIALIZATION if args.role == 'assessment' else None,
                      'e461_projection_sha256': contract.E461_PROJECTION,
                      'e450_handoff_sha256': contract.E450_HANDOFF, 'archive_sha256': contract.ARCHIVE,
                      'e448_graph_sha256': contract.GRAPH, 'e448_capacity_sha256': contract.CAPACITY,
                      'tokenizer_sha256': TOKENIZER, 'tokenizers_version': tokenizers_version,
                      'role': args.role, 'literal_archive_role': '_train',
                      'candidate_slots': control.WIDTH, 'max_prompt_tokens': control.PROMPT_CAP,
                      'max_answer_tokens': control.GENERATION_CAP, 'counts': counts,
                      'owner_private_plan_sha256': digest(private_plan) if private_plan is not None else None,
                      'literal_archive_other_roles_opened': 0, 'model_score_reads': 0, 'number_of_tokens_written': 0,
                      'source_cues_or_answers_written': 0, 'assessment_outputs_used_for_tuning': False})
    files['projection.safe.json'] = safe
    source.gate.old.engine.write_tree(args.output, files)
    return digest(safe)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage-sha256', required=True)
    parser.add_argument('--role', choices=ROLE_GATES, required=True)
    for name in ('parents', 'archive', 'e448-graph', 'e448-capacity', 'e450-handoff', 'e450-nonce',
                 'e461-receipt', 'e461-membership', 'e461-schedule', 'tokenizer', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--e466-materialization', type=Path)
    parser.add_argument('--include-private-plan', action='store_true')
    args = parser.parse_args()
    try:
        print(prepare(args))
    except control.SourceError as error:
        message = str(error)
        if re.fullmatch(r'e48[05][-_][A-Za-z0-9_-]+', message):
            raise SystemExit(message) from None
        raise SystemExit('E485 owner source run stopped.') from None
    except Exception as error:
        raise SystemExit(f'E485 owner source run stopped ({type(error).__name__}).') from None


if __name__ == '__main__':
    main()
