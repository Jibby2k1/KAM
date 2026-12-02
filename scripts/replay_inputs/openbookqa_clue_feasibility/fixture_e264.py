"""Use invented short facts to check exact support geometry and donor uniqueness."""

from collections import Counter
from itertools import combinations
import json
import re
from types import SimpleNamespace

from prepare_e264 import content, feature, geometry, maximum_matching, phrase_present, solve_case


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        parts = list(re.finditer(r'\w+|[^\w\s]', text))
        return SimpleNamespace(ids=[m.group() for m in parts], offsets=[m.span() for m in parts])


def main():
    tokenizer = WordTokenizer()
    question = 'What changes when clouds grow?'
    choices = (('A', 'night sky'), ('B', 'winter lake'), ('C', 'spring day'), ('D', 'summer field'))
    wire_row = ('toy-id', question, choices, 'A')
    prompt = 'Question: '+question+'\n'+'\n'.join(f'{label}. {value}' for label, value in choices)+'\nAnswer:'
    labels = tuple(label for label, _ in choices)
    true = 'Clouds scatter blue rays.'
    good = 'Clouds contain tiny drops.'
    bad_width = 'Clouds contain drops.'
    overlap = 'Clouds brighten day early.'
    blocked_phrase = 'Clouds cover night sky.'
    normalize = lambda text: ' '.join(re.findall(r'\w+', text.lower()))
    assert phrase_present(normalize(blocked_phrase), 'night sky')
    assert not phrase_present(normalize(true), 'rays blue')
    assert feature(content(normalize(true)), content(normalize(question)), tuple(content(x) for _,x in choices)) == (1,(0,0,0,0))
    assert geometry(tokenizer, true, prompt, labels) == geometry(tokenizer, good, prompt, labels)
    assert geometry(tokenizer, true, prompt, labels) != geometry(tokenizer, bad_width, prompt, labels)
    donors = [(normalize(text), text, content(normalize(text))) for text in (good, bad_width, overlap, blocked_phrase)]
    outcomes = solve_case(donors, wire_row, true, normalize(true), tokenizer, prompt, labels, normalize, Counter())
    assert [(donor, sid) for donor, sid, _ in outcomes] == [(normalize(good), 'toy-id')]
    # Exhaustively validate maximum cardinality and disjoint assignments for three owners and three donors.
    edges = tuple((owner, donor) for owner in range(3) for donor in range(3))
    for mask in range(1 << len(edges)):
        possible = [edge for i, edge in enumerate(edges) if mask >> i & 1]
        adj = {o: [(d, str(o)) for x, d in possible if x == o] for o in range(3)}
        matching = maximum_matching(adj)
        brute = max(n for n in range(4) if any(len({o for o, _ in q}) == len({d for _, d in q}) == n
                                               for q in combinations(possible, n)))
        assert len(matching) == brute
        assert len({d for d, _ in matching.values()}) == brute
    print(json.dumps({'generated_matching_cases':512, 'exact_geometry_donors_validated':4,
                      'no_native_text_opened':True, 'passed':True}, sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()
