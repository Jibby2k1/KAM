"""Count mechanically matched source evidence on the already retained OpenBookQA development role."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
STUDY = 'kam-e264-openbookqa-assigned-fact-dev-feasibility-v1'
SOURCE_SHA = '20d84c6fb006858a4b498a3696bba6ac4cb980dbdf489818dd5608d0bc2bc84b'
E252_SHA = '0a4bd42b84a7b3947cdbc60c5137d34c550b8d3e38f10549b91d3f4326466ac4'
PREPARE_SHA = '92b2610152dc2ffd46abcfe74da18cb8dc544586953b1dadfa1bd10697dc4679'
PRIOR_ROLE_SIZE = 358
FLOOR = 24
REVIEW_COUNT = 48
STOP = frozenset(('a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'can', 'for', 'from', 'has', 'in', 'is', 'it',
                  'of', 'on', 'or', 'that', 'the', 'their', 'they', 'this', 'to', 'was', 'were', 'what', 'when',
                  'where', 'which', 'while', 'who', 'will', 'with', 'would', 'you'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f'bad pinned input {path.name}')
    return raw


def digest(parts):
    raw = json.dumps(parts, separators=(',', ':'), ensure_ascii=False).encode()
    return sha256(raw).hexdigest()


def content(text):
    return frozenset(word for word in text.split() if len(word) > 1 and word not in STOP)


def phrase_present(fact, option):
    return bool(option) and f' {option} ' in f' {fact} '


def feature(fact, question_terms, options_terms):
    return (len(fact & question_terms), tuple(len(fact & option) for option in options_terms))


def maximum_matching(adjacency):
    owners, assigned = {}, {}

    def augment(owner, seen):
        for donor, case in adjacency[owner]:
            if donor in seen:
                continue
            seen.add(donor)
            if donor not in owners or augment(owners[donor], seen):
                owners[donor] = owner
                assigned[owner] = (donor, case)
                return True
        return False

    for owner in sorted(adjacency, key=lambda x: (len(adjacency[x]), digest([STUDY, 'owner', x]))):
        augment(owner, set())
    require(len(set(owners)) == len(assigned), 'reuse inside component matching')
    return assigned


def members(archive, config, source):
    names = {'main': config['main']['development'], 'additional': config['additional']['development'],
             'book': config['openbook']}
    fields = {'main': 'development_main', 'additional': 'development_additional', 'book': 'openbook'}
    with ZipFile(archive) as zipped:
        result = {}
        for kind, leaf in names.items():
            with zipped.open(config['member_base'] + leaf) as path:
                raw = path.read(2_000_001)
            require(len(raw) <= 2_000_000 and sha256(raw).hexdigest() == source[fields[kind]],
                    'wrong exact development/book member')
            result[kind] = raw
    return result


def geometry(tokenizer, fact, prompt, labels):
    prefix = 'Fact:'
    text = f'{prefix} {fact}\n{prompt}'
    before = len(prefix) + 1
    after = before + len(fact)
    encoded = tokenizer.encode(text, add_special_tokens=False)
    impacted = [i for i, bounds in enumerate(encoded.offsets) if bounds[0] < after and bounds[1] > before]
    if not impacted or impacted != list(range(impacted[0], impacted[-1]+1)):
        return None
    continuation = []
    for label in labels:
        row = tokenizer.encode(text + ' ' + label, add_special_tokens=False).ids
        if len(row) != len(encoded.ids) + 1 or row[:-1] != encoded.ids:
            return None
        continuation.append(row[-1])
    return (tuple(encoded.ids[:impacted[0]]), len(impacted), tuple(encoded.ids[impacted[-1]+1:]),
            tuple(continuation), len(encoded.ids))


def solve_case(candidates, row, fact, normalized, tokenizer, prompt, original_labels, canon, counts):
    _, question, choices, _ = row
    terms = content(canon(question))
    norm_choices = tuple(canon(x) for _, x in choices)
    options = tuple(content(x) for x in norm_choices)
    true_feature = feature(content(normalized), terms, options)
    if any(phrase_present(normalized, x) for x in norm_choices):
        counts['real_fact_contains_full_choice'] += 1
        return []
    if not true_feature[0]:
        counts['real_fact_no_shared_question_content_word'] += 1
        return []
    base = geometry(tokenizer, fact, prompt, tuple(label for label, _ in choices))
    if base is None or base[3] != original_labels:
        counts['real_fact_geometry_or_option_interface_failed'] += 1
        return []
    counts['real_fact_passed'] += 1
    same_words = content(normalized)
    viable = []
    for donor, text, words in candidates:
        if feature(words, terms, options) != true_feature:
            continue
        if any(phrase_present(donor, x) for x in norm_choices):
            continue
        if geometry(tokenizer, text, prompt, tuple(label for label, _ in choices)) != base:
            continue
        score = len(same_words & words) / len(same_words | words)
        viable.append((donor, row[0], score))
    if not viable:
        counts['no_matching_donor_geometry'] += 1
    else:
        counts['has_matched_donor_geometry'] += 1
    return viable


def run(args):
    from tokenizers import Tokenizer

    require(args.out.parent.is_dir() and (args.out.parent.stat().st_mode & 0o077) == 0,
            'create an owner-only output parent')
    src = args.source_package
    checked(src/'source_custody.py', PREPARE_SHA)
    sys.path.insert(0, str(src))
    from source_custody import aligned, canon, partition, render, stable

    cfg = json.loads(checked(src/'E252_LOCK.json', E252_SHA))
    source = json.loads(checked(args.source_safe, SOURCE_SHA))
    checked(args.archive, cfg['archive']['sha256'])
    raw = members(args.archive, cfg['archive'], source['source_member_sha256'])
    encoded_dev = json.loads(checked(args.dev_reader, source['source_roles']['standard_calibration']['private_input_sha256']))
    require(encoded_dev['role'] == 'development' and len(encoded_dev['rows']) == PRIOR_ROLE_SIZE,
            'wrong previously sealed development role')
    original_wire = {row['code']: row for row in encoded_dev['rows']}
    tokenizer_path = args.tokenizer
    checked(tokenizer_path, cfg['prompt']['tokenizer_sha256'])
    checked(tokenizer_path.with_name('tokenizer_config.json'), cfg['prompt']['tokenizer_config_sha256'])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    labels = cfg['labels']
    all_dev, facts = aligned([json.loads(line) for line in raw['main'].splitlines()],
                             [json.loads(line) for line in raw['additional'].splitlines()], labels, 500)
    _, groups, _ = partition({'development': all_dev, 'held': []}, facts, set())
    usable_book = defaultdict(list)
    for line in raw['book'].decode().splitlines():
        text = line.strip().strip('"').strip()
        if text:
            usable_book[canon(text)].append(text)
    in_dev = {canon(x) for x in facts.values()}
    require(len(all_dev) == 500 and sum(map(len, usable_book.values())) == 1326 and
            all(len(usable_book[n]) == 1 for n in in_dev), 'original block and originating facts changed')
    candidates = [(key, values[0], content(key)) for key, values in usable_book.items()
                  if len(values) == 1 and key not in in_dev]
    # Encode on demand with the full source-specific boundary. No prompt is exported.
    counts = Counter()
    retained_owners, adjacency = set(), defaultdict(list)
    for row in all_dev:
        sid = row[0]
        code = stable([cfg['study'], 'development', sid])
        if code not in original_wire:
            continue
        orig = original_wire.pop(code)
        prompt = render(row, cfg['prompt'])
        require(orig['prompt'] == prompt, 'rendering differs from authorized source role')
        owner = groups[sid]
        retained_owners.add(owner)
        counts['retained_development'] += 1
        adjacency[owner].extend(solve_case(candidates, row, facts[sid], canon(facts[sid]), tokenizer, prompt,
                                                tuple(orig['option_token_ids']), canon, counts))
    require(not original_wire and len(retained_owners) == 297 and counts['retained_development'] == PRIOR_ROLE_SIZE,
            'sealed development cohort did not reproduce')
    matches = {}
    for owner, choices in adjacency.items():
        sorted_choices = sorted(choices, key=lambda x: (-x[2], digest([STUDY, 'edge', owner, x[0], x[1]])))
        sequence = {}
        for donor, sid, _ in sorted_choices:
            sequence.setdefault(donor, sid)
        if sequence:
            matches[owner] = tuple(sequence.items())
    allocation = maximum_matching(matches)
    require(len({donor for donor, _ in allocation.values()}) == len(allocation), 'a donor fact was reused')
    selection = sorted(allocation.items(), key=lambda x: digest([STUDY, 'review-order', x[0]]))[:REVIEW_COUNT]
    result = {'study': STUDY, 'mode': 'mechanical-development-source-only', 'native_calibration_components': len(retained_owners),
              'eligible_nontarget_fact_bank': len(candidates), 'screen_counts': dict(counts),
              'components_with_candidate_donor': len(matches), 'matched_components_distinct_donors': len(allocation),
              'structural_floor': FLOOR, 'passed_structural_floor': len(allocation) >= FLOOR,
              'possible_blind_review_components': len(selection) if len(selection) >= FLOOR else 0,
              'source_review_outcomes': None, 'held_roles_opened': False, 'checkpoints_or_scores_opened': False}
    record = json.dumps(result, sort_keys=True, separators=(',', ':')).encode() + b'\n'
    with args.out.open('xb') as handle:
        handle.write(record)
    args.out.chmod(0o600)
    print(record.decode(), end='')


def main():
    parser = ArgumentParser(description=__doc__)
    for path in ('source-package', 'source-safe', 'archive', 'dev-reader', 'tokenizer', 'out'):
        parser.add_argument('--'+path, required=True, type=Path)
    run(parser.parse_args())


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError):
        raise SystemExit('E264 custody or geometry check stopped.') from None
