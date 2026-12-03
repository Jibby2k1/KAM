"""Explain which part of the sealed generated E548 output contract failed."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

import numpy as np


STUDY = 'kam-generated-e551-code-membership-v1'
PARENT_STAGE = '8bc1d6cd368181a9fa98e07951ef1c81cc307b068a1a3acc67f1b99f688731da'
PARENT_CODE = 'bd6997d39df99eb97f4dcb2f44b75b81aa47201e13ad36094142674978063e09'
PARENT_SEAL = '3f46112cda97f2852e10c32b95137719e9ed8ee48381173f7bb0b752e6b9d4da'
PARENT_GRADE = '8c6616e03f1bb88453506d0e57d79426e9c0c80fb630560e67f8c851241f8dfb'
TEMPLATE = '53e4b2c58bf1c35ee40ea85299ccd9ba1bba64d65f2422b78e5b4c95bfb9047a'
TOKENIZER = 'c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78'
SCOPE = ('factual_clean', 'factual_corrupted')
PASS_FIELDS = ('strict_alternate', 'canonical_top1', 'group_top1', 'full_exact')


def require(ok, problem):
    if not ok:
        raise ValueError('e551-' + problem)


def pinned(path, expected, bound):
    require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= bound, 'pinned-file-bounds')
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, 'pinned-file-digest')
    return raw


def single(engine, form):
    text = ' ' + form
    ids = engine.encode(text, add_special_tokens=False).ids
    if len(ids) == 1 and engine.decode(ids, skip_special_tokens=False) == text:
        return ids[0]
    return None


def code_groups(engine, words):
    groups = {}
    for word in words:
        lower = single(engine, word)
        if lower is None:
            continue
        aliases = {single(engine, form) for form in (word, word.title(), word.upper())}
        groups[lower] = tuple(sorted(aliases - {None}))
    tokens = [token for group in groups.values() for token in group]
    require(len(set(tokens)) == len(tokens) and 2 <= len(groups) <= len(words), 'disjoint-canonical-and-case-rosters')
    return dict(sorted(groups.items()))


def logsumexp(values):
    maximum = float(values.max())
    return maximum + float(np.log(np.exp(values - maximum).sum(dtype=np.float64)))


def measure_row(values, gold, alternate, roster, groups, accepted, outside):
    require(np.isfinite(values).all() and gold != alternate and gold in groups and alternate in groups, 'finite-parent-code-row')
    v = values.astype(np.float64)
    exact = int(np.argmax(v))
    canonical_logits = v[roster]
    grouped_logits = np.array([logsumexp(v[list(groups[code])]) for code in roster])
    code_index = roster.index(gold)
    v_total, c_total, a_total = (logsumexp(v), logsumexp(canonical_logits), logsumexp(v[accepted]))
    full_nll = v_total - v[gold]
    canonical_nll = c_total - v[gold]
    group_nll = a_total - grouped_logits[code_index]
    c_penalty, a_penalty = v_total - c_total, v_total - a_total
    group_full_nll = v_total - grouped_logits[code_index]
    require(abs(full_nll - canonical_nll - c_penalty) < 1e-11 and
            abs(group_full_nll - group_nll - a_penalty) < 1e-11 and
            abs(logsumexp(grouped_logits) - a_total) < 1e-11, 'exact-partition-accounting-up-to-fp64')
    if exact == gold:
        category = 'canonical_target'
    elif exact in groups[gold]:
        category = 'other_case_of_target'
    elif exact in accepted:
        category = 'another_registered_identity'
    else:
        category = 'outside_accepted_code_tokens'
    return {
        'strict_alternate': bool(v[gold] > v[alternate]), 'alternate_tie': bool(v[gold] == v[alternate]),
        'canonical_top1': roster[int(np.argmax(canonical_logits))] == gold,
        'group_top1': roster[int(np.argmax(grouped_logits))] == gold, 'full_exact': exact == gold,
        'canonical_top_tie': bool(np.count_nonzero(canonical_logits == canonical_logits.max()) > 1),
        'group_top_tie': bool(np.count_nonzero(grouped_logits == grouped_logits.max()) > 1),
        'full_nll': float(full_nll), 'canonical_nll_given_roster': float(canonical_nll),
        'canonical_roster_mass_penalty': float(c_penalty), 'group_nll_given_group_union': float(group_nll),
        'group_union_mass_penalty': float(a_penalty), 'group_full_nll': float(group_full_nll),
        'canonical_roster_mass': float(np.exp(-c_penalty)), 'group_union_mass': float(np.exp(-a_penalty)),
        'target_minus_alternate': float(v[gold] - v[alternate]),
        'best_outside_minus_best_target_alias': float(v[outside].max() - v[list(groups[gold])].max()),
        'full_first_category': category,
    }


def summary(scores, targets, groups):
    roster = list(groups)
    accepted = sorted(token for group in groups.values() for token in group)
    outside = np.ones(scores.shape[-1], dtype=bool)
    outside[accepted] = False
    require(outside.any() and scores.shape[:2] == (len(targets), 2), 'nonempty-outside-and-paired-shape')
    pairs = [[measure_row(scores[i, w], pair[w], pair[1 - w], roster, groups, accepted, outside)
              for w in range(2)] for i, pair in enumerate(targets)]
    reports = {}
    for world, rows in zip(SCOPE, zip(*pairs, strict=True), strict=True):
        report = {}
        for name, example in rows[0].items():
            if isinstance(example, bool):
                report[name + '_count'] = sum(row[name] for row in rows)
            elif isinstance(example, float):
                report['mean_' + name] = mean(row[name] for row in rows)
        report['full_first_categories'] = dict(Counter(row['full_first_category'] for row in rows))
        reports[world] = report
    return {'families': len(targets), 'canonical_codes': len(roster), 'accepted_case_tokens': len(accepted),
            'worlds': reports, 'both_world_counts': {field: sum(all(row[field] for row in pair) for pair in pairs)
                                                     for field in PASS_FIELDS}}


def evaluate(args):
    tokenizers = import_module('tokenizers')
    require(tokenizers.__version__ == '0.22.2', 'pinned-tokenizer-runtime')
    root = args.parent.resolve(strict=True)
    parent_py = root / 'canary_e548.py'
    pinned(parent_py, PARENT_CODE, 128 * 1024)
    sys.path.insert(0, str(root))
    parent = import_module('canary_e548')
    require(Path(parent.__file__).resolve() == parent_py, 'exact-parent-module')
    parent.stage(Path(__file__).resolve().parent, 'E551_STAGE.sha256', args.stage_sha256)
    cal = root / 'calibration'
    pack = SimpleNamespace(stage_sha256=PARENT_STAGE, generator=root/'generator', pack=cal/'pack.safe.json')
    parent.verify_source(pack)
    seal = json.loads(pinned(root/'gpu-run-v1/score-seal.safe.json', PARENT_SEAL, 8192))
    grade = json.loads(pinned(root/'owner/calibration-decision.safe.json', PARENT_GRADE, 8192))
    require(seal['stage_sha256'] == grade['stage_sha256'] == PARENT_STAGE and
            grade['score_seal_sha256'] == PARENT_SEAL and not grade['decision']['pass'] and
            seal['status'] == 'complete' and seal['keys_opened'] is False and
            seal['donor_held_or_native_opened'] is grade['donor_held_native_or_intervention_run'] is False,
            'unaltered-stopped-parent')
    raw = root / 'gpu-run-v1/calibration-logits.private.npy'
    require(raw.resolve(strict=True) == raw and raw.stat().st_size == seal['bytes'] and
            raw.stat().st_size <= 64 * 2 * parent.VOCAB * 4 + 4096 and parent.digest(raw) == seal['logits_sha256'],
            'exact-protected-logits')
    scores = np.load(raw, mmap_mode='r', allow_pickle=False)
    require(scores.shape == (64, 2, parent.VOCAB) and scores.dtype == np.float32, 'exact-score-storage')
    key_pairs = parent.parse_packets(root/'owner/competence-keys.owner.jsonl', parent.KEYS, 19048)
    families, _ = parent.prompts(cal/'competence-prompts.owner.jsonl')
    require([pair[0]['family'] for pair in key_pairs] == families, 'exact-parent-family-join')
    targets = [tuple(row['answer_token_id'] for row in pair) for pair in key_pairs]
    template = json.loads(pinned(pack.generator/'E541_TEMPLATE_LOCK.json', TEMPLATE, 8192))
    pinned(args.tokenizer, TOKENIZER, 10 * 1024 * 1024)
    engine = tokenizers.Tokenizer.from_file(str(args.tokenizer))
    groups = code_groups(engine, template['candidate_code_words'])
    require(len(groups) == 13 and sum(map(len, groups.values())) == 28, 'fixed-canonical-and-alias-roster-sizes')
    result = summary(scores, targets, groups)
    require(result['both_world_counts']['full_exact'] == grade['decision']['both_worlds_exact_greedy'], 'same-parent-paired-count')
    for world in SCOPE:
        a = result['worlds'][world]
        b = grade['decision'][world]
        require(a['full_exact_count'] == b['full_vocabulary_first_token_greedy_correct'] and
                abs(a['mean_full_nll'] - b['mean_full_vocabulary_first_token_nll_nats']) < 1e-12, 'same-parent-world-grade')
    receipt = {'study': STUDY, 'stage_sha256': args.stage_sha256, 'parent_score_seal_sha256': PARENT_SEAL,
               'parent_failed_grade_sha256': PARENT_GRADE, 'model_or_intervention_ran': False,
               'held_donor_or_native_opened': False, 'historic_gate_changed': False, 'result': result}
    print(parent.emit(args.output, receipt))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True, type=Path)
    parser.add_argument('--tokenizer', required=True, type=Path)
    parser.add_argument('--stage-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    evaluate(parser.parse_args())
