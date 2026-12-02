"""Scoring for frozen QuaRTz choice logits. All reports are aggregates."""
from collections import Counter, defaultdict
import re
from unicodedata import normalize

import numpy as np


CONDITIONS = ('full', 'question-only', 'rule-only', 'options-only')
LAYOUTS = ('native', 'mirror')
PAIRED_SLOTS = ((1, 2), (3, 4), (5, 6))
SEEDS = (731201, 731211, 731221)
DRAWS = 8192
SOURCE_ROWS = 384
WORD_RE = re.compile(r'[^\W_]+', re.UNICODE)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metric(correct, margins):
    require(correct.ndim == margins.ndim == 1 and correct.shape == margins.shape, 'score geometry differs')
    n = int(correct.size)
    return {
        'rows': n,
        'correct': int(correct.sum()),
        'accuracy': float(correct.mean()) if n else None,
        'conditional_nll_nats': float(np.logaddexp(0., -margins).mean()) if n else None,
    }


def class_scores(correct, margins, gold):
    classes = [metric(correct[gold == i], margins[gold == i]) for i in range(2)]
    accuracy = [c['accuracy'] for c in classes]
    return {
        'A': classes[0],
        'B': classes[1],
        'balanced_accuracy': float(np.mean(accuracy)) if all(a is not None for a in accuracy) else None,
    }


def grade_condition(logits, label):
    # Widen before addition, subtraction and conditional-log-loss computation.
    raw = np.asarray(logits, dtype=np.float64)
    require(raw.shape == (label.size, 2, 2) and np.isfinite(raw).all(), 'invalid paired choice logits')
    d0 = raw[:, 0, 0] - raw[:, 0, 1]
    d1 = raw[:, 1, 0] - raw[:, 1, 1]
    aligned = np.column_stack((d0, -d1, (d0 - d1) / 2))
    mapping_one = np.column_stack(((d0 < 0), (d1 >= 0), (aligned[:, 2] < 0))).astype(np.int8)
    # Independent remapping through explicit displayed choices and scalar signed gaps.
    mapping_two, loss_margins = [], []
    for left, right in raw:
        picks = [0 if left[0] >= left[1] else 1,
                 1 if right[0] >= right[1] else 0]
        gap = ((left[0] - left[1]) + (right[1] - right[0])) / 2
        picks.append(0 if gap >= 0 else 1)
        mapping_two.append(picks)
        loss_margins.append(gap)
    require(np.array_equal(mapping_one, mapping_two) and np.array_equal(aligned[:, 2], loss_margins),
            'independent choice identity disagrees')
    correct = mapping_one == label[:, None]
    sign = 1. - 2. * label
    gaps = aligned * sign[:, None]
    summary = {}
    for j, name in enumerate((*LAYOUTS, 'mirror_pooled')):
        part = correct[:, j]
        view = metric(part, gaps[:, j])
        view['official_class'] = class_scores(part, gaps[:, j], label)
        view['exact_ties'] = int(np.count_nonzero(aligned[:, j] == 0))
        if j < 2:
            view['displayed_first_picks'] = int(np.count_nonzero(raw[:, j, 0] >= raw[:, j, 1]))
        summary[name] = view
    summary['both_layouts_correct'] = int((correct[:, 0] & correct[:, 1]).sum())
    summary['both_layouts_correct_rate'] = summary['both_layouts_correct'] / label.size
    summary['aligned_layout_disagreement'] = int((mapping_one[:, 0] != mapping_one[:, 1]).sum())
    return summary, correct[:, 0]


def paired_difference(per_model):
    base = np.asarray(per_model[0], dtype=float)
    fit = np.asarray(per_model, dtype=float)
    result = [fit[k] - fit[d] for k, d in PAIRED_SLOTS]
    return {
        'untouched': base.tolist(),
        'kam_mean': np.mean([fit[k] for k, _ in PAIRED_SLOTS], axis=0).tolist(),
        'dot_mean': np.mean([fit[d] for _, d in PAIRED_SLOTS], axis=0).tolist(),
        'kam_minus_dot_by_seed': {str(seed): delta.tolist() for seed, delta in zip(SEEDS, result)},
        'kam_minus_dot_mean': np.mean(result, axis=0).tolist(),
    }


def grouped_interval(hit, groups, *, draws=DRAWS):
    require(hit.shape[0] == 7 and hit.ndim == 2 and type(draws) is int and draws > 0,
            'invalid primary complete-reader matrix')
    size = hit.shape[1]
    if groups is None:
        return {'status': 'withheld_unverified_parent_grouping'}
    require(len(groups) == size, 'invalid grouping length')
    components = defaultdict(list)
    for i, group in enumerate(groups):
        require(type(group) is int and 0 <= group < size, 'invalid parent membership')
        components[group].append(i)
    spans = sorted(components.values(), key=lambda orders: orders[0])
    n = len(spans)
    if n < 2:
        return {'status': 'withheld_too_few_parent_groups', 'groups': n}
    counts = np.array([len(idx) for idx in spans], dtype=np.int64)
    paired = np.stack([hit[k].astype(np.int64) - hit[d].astype(np.int64) for k, d in PAIRED_SLOTS])
    success = np.stack([paired[:, ids].sum(axis=1) for ids in spans], axis=1)
    picks = np.random.Generator(np.random.PCG64(324137)).integers(n, size=(draws, n))
    seed_draws = np.random.Generator(np.random.PCG64(324139)).integers(3, size=(draws, 3))
    totals = counts[picks].sum(axis=1)
    estimates = np.stack([v[picks].sum(axis=1) / totals for v in success], axis=1)
    macro = np.stack([(v / counts)[picks].mean(axis=1) for v in success], axis=1)

    def interval(samples):
        return np.quantile(100 * samples, [.025, .975], method='linear').tolist()

    return {'status': 'qualified_grouping', 'groups': n, 'maximum_group_rows': int(counts.max()),
            'draws': draws, 'groups_rng_seed': 324137, 'paired_seed_rng_seed': 324139,
            'primary_group_conditional_interval_pp': interval(estimates.mean(axis=1)),
            'crossed_groups_and_paired_seeds_descriptive_interval_pp':
                interval(np.take_along_axis(estimates, seed_draws, axis=1).mean(axis=1)),
            'equal_group_macro_difference_pp': float(100 * (success / counts).mean()),
            'equal_group_macro_interval_pp': interval(macro.mean(axis=1))}


def words(text):
    return WORD_RE.findall(normalize('NFKC', text).casefold())


def earliest(field, target):
    if target:
        for i in range(len(field) - len(target) + 1):
            if field[i:i + len(target)] == target:
                return i
    return float('inf')


def winner(values, *, lower=False):
    a, b = values
    if a == b:
        return None
    return int(a > b) if lower else int(a < b)


def lexical_choices(options, question, rule):
    question_words = words(question)
    rule_words = words(rule)
    option_words = [words(item) for item in options]
    option_bags = [Counter(item) for item in option_words]

    def overlap(visible):
        searchable = Counter(visible)
        return winner([sum((searchable & bag).values()) for bag in option_bags])

    return {
        'always_displayed_a': 0,
        'always_displayed_b': 1,
        'shorter_option_words': winner([len(item) for item in option_words], lower=True),
        'earliest_exact_option_in_question': winner([earliest(question_words, item) for item in option_words], lower=True),
        'question_multiset_overlap': overlap(question_words),
        'rule_multiset_overlap': overlap(rule_words),
        'visible_fields_multiset_overlap': overlap(question_words + rule_words),
    }


def lexical_control(reader_rows, label):
    all_modes = {}
    for condition in CONDITIONS:
        routed = {}
        for layout in LAYOUTS:
            covered, covered_correct, forced_correct = Counter(), Counter(), Counter()
            mirror = layout == 'mirror'
            for row, gold in zip(reader_rows, label, strict=True):
                options = row['choices'][::-1] if mirror else row['choices']
                question = row['question'] if condition in ('full', 'question-only') else ''
                rule = row['evidence'] if condition in ('full', 'rule-only') else ''
                displayed_gold = int(gold) ^ int(mirror)
                for key, chosen in lexical_choices(options, question, rule).items():
                    if chosen is not None:
                        covered[key] += 1
                        covered_correct[key] += int(chosen == displayed_gold)
                    forced = row['ordinal'] % 2 if chosen is None else chosen
                    forced_correct[key] += int(forced == displayed_gold)
            routed[layout] = {
                key: {'rows': int(label.size), 'covered': covered[key], 'covered_correct': covered_correct[key],
                      'covered_accuracy': covered_correct[key] / covered[key] if covered[key] else None,
                      'ties_or_no_match': int(label.size) - covered[key], 'all_rows_correct': forced_correct[key],
                      'all_rows_accuracy': forced_correct[key] / label.size}
                for key in sorted(forced_correct)
            }
        all_modes[condition] = routed
    return all_modes


def aggregate(score_arrays, official_labels, reader_rows, groups):
    gold = np.asarray(official_labels, dtype=np.int8)
    n = gold.size
    require(gold.shape == (len(reader_rows),) and n > 0 and np.isin(gold, [0, 1]).all(),
            'invalid provided official labels')
    data = np.asarray(score_arrays, dtype=np.float64)
    require(data.shape == (7, n, len(CONDITIONS), len(LAYOUTS), 2),
            'incomplete seven-reader scores')
    views, hits = [], []
    contrasts = {}
    for reader in data:
        reader_stats, reader_hits = {}, []
        for i, condition in enumerate(CONDITIONS):
            stats, hit = grade_condition(reader[:, i, :, :], gold)
            reader_stats[condition] = stats
            reader_hits.append(hit)
        views.append(reader_stats)
        hits.append(reader_hits[0])
    for partial in ('question-only', 'rule-only'):
        differences = []
        for row in views:
            full, removed = row['full']['native'], row[partial]['native']
            differences.append([100 * (full['accuracy'] - removed['accuracy']),
                                full['conditional_nll_nats'] - removed['conditional_nll_nats']])
        contrasts[f'full_minus_{partial}'] = {
            'coordinate_order': ['accuracy_pp', 'conditional_nll_nats'],
            'per_reader': differences, **paired_difference(differences)}
    primary = [[100 * row['full']['native']['accuracy'], row['full']['native']['conditional_nll_nats']] for row in views]
    return {'rows': int(n), 'official_class_counts': {'A': int((gold == 0).sum()), 'B': int((gold == 1).sum())},
            'native_full_pair_comparison': {'coordinate_order': ['accuracy_pp', 'conditional_nll_nats'],
                                            **paired_difference(primary)},
            'native_full_parent_uncertainty': grouped_interval(np.array(hits), groups),
            'per_reader': views, 'visible_field_contrasts': contrasts,
            'lexical_reader_controls': lexical_control(reader_rows, gold)}
