"""Seal an aggregate WIQA census after the original split / matched-pair checks."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from pathlib import Path
import re
import sys
from tarfile import open as tar_open
import unicodedata

from acquire_e319 import PROSPECTIVE_PIN, TRANSPORT_PIN, load_plan, pin, require


PRIOR_CODE_PIN = 'e41c13ed68e2c80fcc2c7058bc8c014d10fbb9e7cada56a2b04c5ad06ac1ba35'
SEALED_TRANSFER_PIN = 'a2aa8c656696f23f08daf1c8fa9a70b893f293836273647e1ca816e1b3dfe5f5'
WORD = re.compile(r'\w+')
CUE_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
FRONT = re.compile('suppose ', re.IGNORECASE)
MIDDLE = re.compile(' happens, how will it affect ', re.IGNORECASE)
PREFIXES = ('kam-e319-topic-v1/', 'kam-e319-pair-v1/')
CUES = frozenset("""more less fewer much many little few least most increase increases increased increasing decrease decreases
decreased decreasing reduce reduces reduced reducing reduction grow grows grew growing growth rise rises rose rising fall falls fell falling
higher lower high low greater smaller enlarge expand shrink drop drops speed faster slower accelerate accelerates accelerated decelerate
decelerates decelerated boost boosts boosted prevent prevents prevented avoid avoids avoided inhibit inhibits inhibited stop stops stopped
allow allows allowed support supports supported hinder hinders hindered without with not no none never cannot can't isn't aren't wasn't
weren't didn't doesn't don't won't wouldn't couldn't more-than less-than positive negative absence presence lack lacks lacking""".split())
TYPE_ALIASES = {
    'in para effect': 'in_paragraph', 'inpara effect': 'in_paragraph', 'direct': 'in_paragraph',
    'exogeneous effect': 'exogenous', 'exogenous effect': 'exogenous', 'indirect': 'exogenous',
    'inpara distractor': 'in_paragraph_no_effect', 'in para distractor': 'in_paragraph_no_effect',
    'outofpara distractor': 'out_of_paragraph_no_effect', 'out of para distractor': 'out_of_paragraph_no_effect',
}
OPTIONS = (('A', 'more'), ('B', 'less'), ('C', 'no effect'))
SERIALIZED_LABELS = {'A': 'more', 'B': 'less', 'C': 'no_effect'}
TRAIN_FORBIDDEN = {b'"answer_label"', b'"answer_label_as_choice"', b'"choices"'}


def canon(text):
    return ' '.join(WORD.findall(unicodedata.normalize('NFKC', text).casefold()))


def label_free_key(text):
    return sha256(canon(text).encode()).hexdigest()


def safe_json_digest(salt, payload):
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return sha256(salt.encode() + raw).hexdigest()


@dataclass(frozen=True)
class Row:
    phase: str
    key: str
    paragraph: str
    graph: str
    topic: str
    steps: tuple
    stem: str
    source_type: str | None = None
    path_len: int | None = None
    winner: str | None = None
    options: tuple = ()

    def keys(self, question=True):
        pairs = [('topic', self.topic), ('paragraph', self.paragraph), ('graph', self.graph),
                 ('complete_ordered_paragraph', tuple(map(canon, self.steps)))]
        if question:
            pairs.extend((('qa_id', canon(self.key)), ('stem', canon(self.stem))))
        return tuple(p for p in pairs if p[1])


def source_without_test(directory):
    transfer = directory / 'transport-receipt.safe.json'
    require(pin(transfer) == SEALED_TRANSFER_PIN, 'author transfer independently anchored before row parsing')
    plan = load_plan()
    receipt = json.loads(transfer.read_bytes())
    require(receipt['study'] == plan['study'] and receipt['protocol_sha256'] == PROSPECTIVE_PIN and
            receipt['transport_plan_sha256'] == TRANSPORT_PIN and receipt['official_test_question_bytes_read'] == 0 and
            receipt['official_zip_fetched'] is False and set(receipt['objects']) == set(plan['objects']),
            'source custody scope differs')
    result = {}
    for role, spec in plan['objects'].items():
        f = directory / f'{role}.private'
        require(f.stat().st_size == spec['bytes'] and pin(f) == receipt['objects'][role]['body_sha256'],
                'staged raw artifact differs from sealed bytes')
        result[role] = f
    return result, plan


def prior_module(code_path):
    require(pin(code_path) == PRIOR_CODE_PIN, 'prior projection implementation differs')
    spec = spec_from_file_location('published_e311_projection', code_path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def author_paragraph_id(value):
    require(isinstance(value, str) and value.strip(), 'empty or non-string author paragraph identity')
    return value.strip().removeprefix('propara_')


def paragraph_topics(path):
    result = {}
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        require(set(reader.fieldnames) == {'para_id', 'prompt', 'topic', 'partition'}, 'author TSV schema differs')
        for row in reader:
            role = row['partition']
            if role == 'test':
                continue
            require(role in ('train', 'dev'), 'unrecognized author topic partition')
            key = author_paragraph_id(row['para_id'])
            topic = canon(row['topic'])
            value = (topic, role)
            require(topic and (key not in result or result[key] == value), 'ambiguous author topic or paragraph role')
            result[key] = value
    return result


def parse_row(line, phase, topic_map, redact):
    if phase == 'train':
        row, omitted = redact(line, TRAIN_FORBIDDEN)
        require(omitted == 3 and all(row['question'][name] in ('', []) for name in
                ('answer_label', 'answer_label_as_choice', 'choices')), 'training answers decoded or original format changed')
    else:
        row = json.loads(line)
        omitted = 0
    q, m = row['question'], row['metadata']
    steps = tuple(q['para_steps'])
    paragraph = author_paragraph_id(m['para_id'])
    require(paragraph in topic_map and topic_map[paragraph][1] == phase, 'author paragraph role lineage unresolved')
    require(isinstance(m['ques_id'], str) and canon(m['ques_id']) and
            isinstance(m['graph_id'], str) and m['graph_id'] and len(steps) > 0 and
            all(isinstance(x, str) for x in steps) and canon(' '.join(steps)) and
            isinstance(q['stem'], str) and canon(q['stem']), 'empty or changed shape of original source')
    common = (phase, m['ques_id'], paragraph, m['graph_id'], topic_map[paragraph][0], steps, q['stem'])
    if phase == 'train':
        return Row(*common), omitted
    options = tuple((choice['label'], choice['text']) for choice in q['choices'])
    answer = q['answer_label_as_choice']
    require(options == OPTIONS and answer in SERIALIZED_LABELS and SERIALIZED_LABELS[answer] == q['answer_label'],
            'official original label-to-choice mapping differs')
    kind = TYPE_ALIASES.get(m['question_type'].lower().replace('_', ' ').strip(), 'other')
    length = m['path_len']
    require(type(length) is int and length >= 0, 'invalid publisher path length')
    return Row(*common, kind, length, answer, options), omitted


def load_rows(files, plan, redact):
    topics = paragraph_topics(files['paragraph_topic_partition'])
    all_rows = []
    counts = {}
    for phase, file_role in [('train', 'train_exclusion'), ('dev', 'development')]:
        erased = 0
        phase_rows = []
        with files[file_role].open('rb') as f:
            for line in f:
                if not line.strip():
                    continue
                r, n = parse_row(line, phase, topics, redact)
                phase_rows.append(r)
                erased += n
        require(len(phase_rows) == len({r.key for r in phase_rows}) == plan['objects'][file_role]['expected_rows'],
                'author role count or raw question identity differs')
        counts[phase] = {'rows': len(phase_rows), 'paragraphs': len({r.paragraph for r in phase_rows}),
                         'graphs': len({r.graph for r in phase_rows}), 'topics': len({r.topic for r in phase_rows}),
                         'answer_and_choice_fields_removed_before_json': erased}
        all_rows.extend(phase_rows)
    return all_rows, counts


def prior_ropes(path, legacy):
    legacy.checked(path, 'archive')
    stems, facts = set(), set()
    with tar_open(path, 'r:*') as tar:
        allowed = {'ropes-train-dev-v1.0', *(entry[0] for entry in legacy.MEMBERS.values()),
                   'ropes-train-dev-v1.0/._.DS_Store', 'ropes-train-dev-v1.0/.DS_Store', 'ropes-train-dev-v1.0/README.txt'}
        require(len(tar.getmembers()) == len(allowed) and set(tar.getnames()) == allowed,
                'original ROPES authorized archive changed')
        for name, size, digest, paragraphs, answers in legacy.MEMBERS.values():
            with tar.extractfile(name) as member:
                data = member.read()
            require(len(data) == size and sha256(data).hexdigest() == digest, 'prior ROPES member changed')
            root, omitted = legacy.projected_json(data, {b'"answers"'})
            require(omitted == answers, 'prior ROPES labels were not fully masked')
            native = [p for article in root['data'] for p in article['paragraphs']]
            require(len(native) == paragraphs, 'prior ROPES source framing changed')
            for p in native:
                for field in ('background', 'situation'):
                    paragraph = p[field]
                    if canon(paragraph):
                        facts.add(label_free_key(paragraph))
                        facts.update(legacy.sentence_hashes(paragraph))
                stems.update(label_free_key(q['question']) for q in p['qas'])
    return stems, facts


def prior_inventory(args, legacy):
    scopes = {}
    methods = {'ropes': lambda p: prior_ropes(p, legacy), 'sciq': legacy.previous_sciq,
               'openbook': legacy.previous_openbook, 'eqasc': legacy.previous_eqasc}
    for name, method in methods.items():
        path = getattr(args, name)
        scopes[name] = (method(path), pin(path)) if path is not None else (None, None)
    return scopes


def ds_components(rows, *, question):
    parents = list(range(len(rows)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    known = {}
    for i, row in enumerate(rows):
        for key in row.keys(question):
            if key not in known:
                known[key] = i
            else:
                x, y = root(i), root(known[key])
                if x != y:
                    parents[max(x,y)] = min(x,y)
    return tuple(root(i) for i in range(len(rows)))


def prior_hit(row, inventory):
    stem_hashes, context_hashes = inventory
    return (label_free_key(row.stem) in stem_hashes,
            label_free_key(' '.join(row.steps)) in context_hashes,
            any(len(canon(step).split()) >= 8 and label_free_key(step) in context_hashes for step in row.steps))


def blind_roles(rows, component, clean):
    members = defaultdict(list)
    for i, row in enumerate(rows):
        if component[i] in clean and row.phase == 'dev':
            members[component[i]].append(row)
    digest_by_component = {}
    for i, content in members.items():
        identities = {item for row in content for item in row.keys()}
        payload = sorted((list(x) for x in identities), key=lambda x: (x[0], x[1]))
        digest_by_component[i] = safe_json_digest(PREFIXES[0], payload)
    require(len(set(digest_by_component.values())) == len(digest_by_component), 'component digest collision')
    order = sorted(digest_by_component, key=digest_by_component.get)
    result = {group: 'calibration' if i < len(order)//3 else 'assessment' for i, group in enumerate(order)}
    return result, digest_by_component


def split_frame(text):
    before = tuple(FRONT.finditer(text))
    after = tuple(MIDDLE.finditer(text))
    if len(before) != 1 or len(after) != 1 or before[0].start() != 0 or before[0].end() >= after[0].start():
        return None
    cause = text[before[0].end():after[0].start()]
    effect = text[after[0].end():]
    return (cause, effect) if canon(cause) and canon(effect) else None


def fingerprints(cause):
    cue_words = CUE_WORD.findall(unicodedata.normalize('NFKC', cause).casefold().replace('’', "'"))
    cues = tuple(word for word in cue_words if word in CUES)
    content = tuple(canon(' '.join(word for word in cue_words if word not in CUES)).split())
    return len(canon(cause).split()), cues, content, frozenset(content)


def pair_level(a, b, frames, cue_sig, *, edge_hops_sensitivity=False):
    if {a.winner, b.winner} != {'A', 'B'}:
        return 0
    parsed_a, parsed_b = frames[a.key], frames[b.key]
    max_length = 4 if edge_hops_sensitivity else 3
    if (parsed_a is None or parsed_b is None or parsed_a[1] != parsed_b[1] or
            a.options != b.options or a.source_type != b.source_type or
            a.source_type not in ('in_paragraph', 'exogenous') or
            a.path_len != b.path_len or not (2 if edge_hops_sensitivity else 1) <= a.path_len <= max_length or canon(a.stem) == canon(b.stem)):
        return 1
    n_a, cues_a, data_a, set_a = cue_sig[a.key]
    n_b, cues_b, data_b, set_b = cue_sig[b.key]
    if canon(parsed_a[0]) == canon(parsed_b[0]) or n_a != n_b or cues_a != cues_b:
        return 2
    if data_a == data_b or 2 * len(set_a & set_b) < len(set_a | set_b):
        return 3
    return 4


def conflicts_for(dev):
    groups = defaultdict(list)
    for r in dev:
        groups[r.steps, canon(r.stem)].append(r)
    return {row.key for g in groups.values() if len({r.winner for r in g}) > 1 for row in g}


LEVELS = ('opposed_ab_same_raw_process_graph', 'matched_literal_effect_type_path_options', 'same_count_ordered_cues',
          'cue_and_content_balanced')
ROLES = ('calibration', 'assessment')


def witness_pairs(dev, row_to_group, roles, *, edge_hops_sensitivity=False):
    par_graph = defaultdict(list)
    frames = {x.key: split_frame(x.stem) for x in dev}
    cues = {k:fingerprints(x[0]) for k,x in frames.items() if x is not None}
    flagged = conflicts_for(dev)
    for r in dev:
        par_graph[r.paragraph, r.graph, r.steps].append(r)
    safe_counts = {'all_dev_tiers': Counter(), 'clean_tiers': {a: Counter() for a in ROLES},
                   'clean_positive_pairs_by_type_and_raw_path': Counter(), 'clean_cue_pairs_by_type_and_raw_path': Counter()}
    supports = {a: {stage:set() for stage in LEVELS} for a in ROLES}
    selected = {}
    for v in par_graph.values():
        for a,b in combinations(v,2):
            if a.key in flagged or b.key in flagged:
                continue
            level = pair_level(a,b,frames,cues,edge_hops_sensitivity=edge_hops_sensitivity)
            if not level:
                continue
            assert row_to_group[a.key] == row_to_group[b.key]
            group = row_to_group[a.key]
            role = roles.get(group)
            for stage in LEVELS[:level]:
                safe_counts['all_dev_tiers'][stage] += 1
                if role:
                    safe_counts['clean_tiers'][role][stage] += 1
                    supports[role][stage].add(group)
            if role and level >= 2:
                key = f'{role}/{a.source_type}/raw-{a.path_len}'
                safe_counts['clean_positive_pairs_by_type_and_raw_path'][key] += 1
                if level == 4:
                    safe_counts['clean_cue_pairs_by_type_and_raw_path'][key] += 1
                    option = (safe_json_digest(PREFIXES[1], sorted((a.key,b.key))), role, group, a, b)
                    previous = selected.get(a.graph)
                    if previous is None or option[0] < previous[0]:
                        selected[a.graph] = option
    gset = defaultdict(set)
    types = defaultdict(Counter)
    count = Counter()
    used_keys = set()
    for pair in selected.values():
        _,role,group,a,b = pair
        require(not (used_keys & {a.key,b.key}),'row reused in fixed graph witness')
        used_keys.update((a.key,b.key))
        gset[role].add(group)
        gset[role + '/' + a.source_type].add(group)
        count[role] += 1
        types[role][a.source_type] += 1
    summary = {phase:{'selected_pairs':count[phase], 'supported_independent_components':len(gset[phase]),
                      'selected_pairs_by_type':dict(types[phase]),
                      'in_paragraph_independent_components':len(gset[phase+'/in_paragraph'])} for phase in ROLES}
    names = {stage: safe_counts['all_dev_tiers'][stage] for stage in LEVELS}
    sanitized = {'all_dev_tiers':names,
                 'clean_tiers': {a:{stage:safe_counts['clean_tiers'][a][stage] for stage in LEVELS} for a in ROLES},
                 'clean_supporting_components_by_tier':{a:{k:len(v) for k,v in supports[a].items()} for a in ROLES},
                 'clean_positive_pairs_by_type_and_raw_path':dict(safe_counts['clean_positive_pairs_by_type_and_raw_path']),
                 'clean_cue_pairs_by_type_and_raw_path':dict(safe_counts['clean_cue_pairs_by_type_and_raw_path']),
                 'matched_witness':summary, 'exact_same_context_normalized_question_conflicting_label_rows':len(flagged),
                 'unparseable_stem_frames':sum(x is None for x in frames.values()), 'matched_records_reused':False,
                 'selected_graph_commitment_sha256':safe_json_digest('kam-e319-witness-v1/',sorted(x[0] for x in selected.values()))}
    return sanitized


def graph_analysis(rows, inventories, components, *, edge_hops=False):
    train = {components[i] for i,x in enumerate(rows) if x.phase == 'train'}
    dev = [(i,r) for i,r in enumerate(rows) if r.phase == 'dev']
    by_group = Counter(components[i] for i,_ in dev)
    previous = set()
    overlap = {}
    for name,(data,_sha) in inventories.items():
        if data is None:
            overlap[name] = {'verified':False}
            continue
        groups = set()
        counts = Counter()
        for i,r in dev:
            flags = prior_hit(r,data)
            for flag,key in zip(flags,('stem','complete_paragraph','eight_word_original_step'),strict=True):
                counts[key] += int(flag)
            if any(flags):
                counts['union_rows'] += 1
                groups.add(components[i])
        previous.update(groups)
        overlap[name] = {'verified':True,'affected_components':len(groups),**dict(counts)}
    clean = set(by_group) - (train | previous)
    roles, pins = blind_roles(rows,components,clean)
    pairs = witness_pairs([r for _,r in dev],{r.key: components[i] for i,r in dev},roles,edge_hops_sensitivity=edge_hops)
    c,a = (pairs['matched_witness'][p] for p in ROLES)
    pass_checks = {'calibration_components_6':c['supported_independent_components']>=6,
                   'assessment_components_12':a['supported_independent_components']>=12,
                   'calibration_selected_12':c['selected_pairs']>=12,'assessment_selected_36':a['selected_pairs']>=36,
                   'assessment_in_paragraph_components_4':a['in_paragraph_independent_components']>=4,
                   'assessment_in_paragraph_pairs_8':a['selected_pairs_by_type'].get('in_paragraph',0)>=8,
                   'named_prior_inventories_complete':all(x['verified'] for x in overlap.values())}
    return {'development_components':len(by_group),
            'development_components_touching_train':len(set(by_group)&train),
            'development_components_touching_named_prior':len(previous),
            'would_leave_exact_clean_components':len(clean),
            'would_leave_exact_clean_rows':sum(by_group[i] for i in clean),
            'largest_clean_component_rows':max((by_group[i] for i in clean),default=0),
            'clean_role_component_counts_before_pairing':{a:sum(x==a for x in roles.values()) for a in ROLES},
            'clean_role_commitment_sha256':safe_json_digest('kam-e319-roles-v1/',sorted((pins[i],v) for i,v in roles.items())),
            'source_overlap':overlap,
            'pair_census':pairs, 'independence_and_capacity_gates':pass_checks, 'all_gates_pass':all(pass_checks.values())}


def load_base(args):
    files, plan = source_without_test(args.custody)
    legacy = prior_module(args.prior_code)
    rows, counts = load_rows(files,plan,legacy.projected_json)
    inventories = prior_inventory(args,legacy)
    return rows,counts,inventories,plan


def audit(args):
    rows,counts,inventories,plan = load_base(args)
    primary_groups = ds_components(rows,question=True)
    context_groups = ds_components(rows,question=False)
    primary_fit = graph_analysis(rows,inventories,primary_groups)
    context_fit = graph_analysis(rows,inventories,context_groups)
    sensitivity = graph_analysis(rows,inventories,primary_groups,edge_hops=True)
    dev = [r for r in rows if r.phase=='dev']
    return {'study':plan['study'],'protocol_sha256':PROSPECTIVE_PIN,'transport_sha256':SEALED_TRANSFER_PIN,
            'prior_project_artifact_sha256':{k:s for k,(_,s) in inventories.items()},'prior_project_code_sha256':PRIOR_CODE_PIN,
            'publisher_role_counts':counts,'publisher_development_question_type_counts':dict(Counter(x.source_type for x in dev)),
            'publisher_development_gold_option_counts':dict(Counter(x.winner for x in dev)),
            'publisher_development_raw_path_length_counts':dict(Counter(x.path_len for x in dev)),
            'binding_scope_author_raw_path_length_1_to_3':primary_fit,
            'descriptive_context_grouping_without_question_links':context_fit,
            'descriptive_paper_1_to_3_edge_scope_raw_path_length_2_to_4':sensitivity,
            'publisher_test_questions_opened':False,'published_examples_or_ids':False,'model_evidence_collected':False,
            'source_outcome':'source-capacity-pass' if primary_fit['all_gates_pass'] else 'source-capacity-stop'}


def arguments():
    parser = ArgumentParser()
    parser.add_argument('--custody', type=Path,required=True)
    parser.add_argument('--prior-code',type=Path, required=True)
    for name in ('ropes','sciq','openbook','eqasc'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--output',type=Path,required=True)
    return parser.parse_args()


if __name__ == '__main__':
    args = arguments()
    data = audit(args)
    with args.output.open('x') as f:
        f.write(json.dumps(data,sort_keys=True,indent=2,allow_nan=False) + '\n')
    print(data['source_outcome'], pin(args.output))
