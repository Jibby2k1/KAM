"""Count source families with two exact-width donors containing whole original spans."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from survey import assign_span, available_runs, grouping, independent_segments, words


def padded_donor_windows(runs, spans, width, allowance):
    candidates = set()
    for left, right in spans:
        extra = width - (right - left)
        if not 0 <= extra <= allowance:
            continue
        for run_left, run_right in runs:
            if run_left <= left and right <= run_right:
                earliest = max(run_left, right - width)
                latest = min(left, run_right - width)
                candidates.update((start, start + width) for start in range(earliest, latest + 1))
                break
    return candidates


def fixture():
    runs = ((0, 45), (60, 100))
    spans = ((4, 26), (64, 88), (30, 61), (100, 120))
    assert padded_donor_windows(runs, spans, 24, 0) == {(64, 88)}
    gained = padded_donor_windows(runs, spans, 24, 2)
    assert gained == {(2, 26), (3, 27), (4, 28), (64, 88)}
    assert independent_segments(gained, 24) == 2
    assert independent_segments(padded_donor_windows(((0, 30),), ((2, 26), (3, 27)), 24, 4), 24) == 1


def main(inputs, tokenizer, output):
    fixture()
    data, codec = inputs.read_bytes(), Tokenizer.from_file(str(tokenizer))
    root = Path(__file__).resolve().parent
    lock = json.loads((root / 'bounded-lock.json').read_bytes())
    for key, file in (('source', root/'bounded_donors.py'), ('protocol',root/'bounded-protocol.json'),
                      ('original_source',root/'survey.py'), ('training',inputs), ('tokenizer',tokenizer)):
        assert sha256(file.read_bytes()).hexdigest() == lock['sources'][key]
    corpus = json.loads(data)['documents']
    families, _ = grouping(corpus)
    counts = {n: {'Entailment': set(), 'Contradiction': set()} for n in (0, 2, 4, 8)}
    for doc, family in zip(corpus, families, strict=True):
        text = doc['text']
        enc = codec.encode(text, add_special_tokens=False)
        if not 512 <= len(enc.ids) <= 4096:
            continue
        starts, stops = zip(*enc.offsets, strict=True)
        spans = [assign_span(starts, stops, left, right) for left, right in doc['spans']]
        annotations = doc['annotation_sets'][0]['annotations']
        protected = [spans[i] for row in annotations.values() for i in row['spans']]
        normalized_contract = ' '.join(words(text))
        for row in annotations.values():
            if len(set(row['spans'])) != 1 or row['choice'] not in ('Entailment','Contradiction'):
                continue
            span = row['spans'][0]
            left, right = spans[span]
            width = right - left
            if not 24 <= width <= 192:
                continue
            a, b = doc['spans'][span]
            normalized_witness = ' '.join(words(text[a:b]))
            if not normalized_witness or normalized_contract.count(normalized_witness) != 1:
                continue
            runs = available_runs(len(enc.ids), protected + [(max(0, left - 32), min(len(enc.ids), right + 32))])
            for n, groups in counts.items():
                candidates = padded_donor_windows(runs, spans, width, n)
                if independent_segments(candidates, width) >= 2:
                    groups[row['choice']].add(family)
    cells = {}
    for n, groups in counts.items():
        entail, contra = groups.values()
        cells[n] = {'any_groups': len(entail | contra), 'entailment_groups': len(entail),
                    'contradiction_groups': len(contra), 'overlap': len(entail & contra),
                    'max_balanced_per_label': min(len(entail), len(contra), len(entail | contra) // 2)}
    assert cells[0] == {'any_groups': 34, 'entailment_groups': 29, 'contradiction_groups': 10,
                        'overlap': 5, 'max_balanced_per_label': 10}
    result = {'protocol': 'contractnli-complete-donor-bounded-natural-context-v1',
              'lock_sha256': sha256((root / 'bounded-lock.json').read_bytes()).hexdigest(),
              'cells': cells, 'minimum_geometry_gate_28_per_label_passed': cells[8]['max_balanced_per_label'] >= 28,
              'source_geometry_only': True, 'held_out_or_model_outcomes_read': False,
              'semantic_donor_irrelevance_labels_generated': False, 'synthetic_span_geometry_fixture_passed': True}
    with output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write('\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for option in ('inputs','tokenizer','output'):
        parser.add_argument(option, type=Path)
    args = parser.parse_args()
    main(args.inputs, args.tokenizer, args.output)
