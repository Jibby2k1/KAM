from fractions import Fraction
from itertools import permutations, product
import json


def position_query(position, token):
    return 2 * position + token, position - token


def position_key(position, token):
    return position - 2 * token, position + token


def score(query, key):
    return sum(a * b for a, b in zip(query, key))


def main():
    repeated_tables = 0
    checks_of_decisions = 0
    preserved_odds = 0
    contextual_witnesses = 0
    for query_token, alias_a, alias_b, value_a, value_b in product(range(3), repeat=5):
        if alias_a == alias_b:
            continue
        for place_a, place_b in permutations(range(1, 5), 2):
            details = {place_a: value_a, place_b: value_b}
            query = position_query(5, query_token)
            tables = []
            odds = []
            choices = []
            typed = []
            for aliases, distractor in ({place_a: alias_a, place_b: alias_b}, 3), (
                {place_a: alias_b, place_b: alias_a}, 6
            ):
                table = tuple(score(query, position_key(i, details[i])) for i in (place_a, place_b))
                tables.append(table)
                masses = tuple(Fraction(2) ** entry for entry in table)
                denominator = sum(masses) + distractor
                normalized = tuple(mass / denominator for mass in masses)
                assert denominator != 0
                odds.append(normalized[0] / normalized[1])
                choices.append((place_a, place_b)[table[1] > table[0]])
                contextual_scores = {i: int(aliases[i] == alias_a) for i in aliases}
                assert sorted(contextual_scores.values()) == [0, 1]
                typed.append(max(contextual_scores, key=contextual_scores.get))
            assert tables[0] == tables[1]
            repeated_tables += 1
            assert sum(p == expected for p, expected in zip(choices, (place_a, place_b))) == 1
            checks_of_decisions += 1
            assert odds[0] == odds[1]
            preserved_odds += 1
            assert typed == [place_a, place_b]
            contextual_witnesses += 1
    print(json.dumps({
        "identical_restricted_tables": repeated_tables,
        "deterministic_choice_pairs": checks_of_decisions,
        "differing_denominator_pairs": preserved_odds,
        "typed_key_witnesses": contextual_witnesses,
        "scope": "generated exact rational rowwise fixture",
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
