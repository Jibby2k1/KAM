"""Generated HiTab formula, ambiguity, coverage and simulated transport checks."""
from copy import deepcopy
from fractions import Fraction

import annotation_upper_e475 as hitab
import fetch_annotation_e475 as transport


def reject(action, reason):
    try:
        action()
    except (hitab.Stop, hitab.Exclusion) as error:
        assert reason in str(error), str(error)
        return
    raise AssertionError('invalid generated HiTab input accepted')


def annotation(identity, table, supports, *, source='statcan', question=None):
    names = [pick for pick, _ in supports]
    c = dict(supports)
    key_map = {name: f'({index}, 3)' for name, index in supports}
    values = {key_map[q]: index+2 for q,index in supports}
    return {'id': str(identity), 'table_id': str(table), 'table_source': source, 'question': question or f'Generated question {identity}',
            'linked_cells': {'entity_link': {'top': {'generated label': {'(0, 0)': 'Text'}}},
                             'quantity_link': {'[ANSWER]': values, 'context': {'(0, 2)': 777}}},
            'aggregation': ['sum'], 'answer_formulas': ['='+'+'.join(names)],
            'answer': [sum(q+2 for q in c.values())], 'reference_cells_map': key_map}


def lines(rows):
    return b''.join(map(hitab.encode, rows))


def boundary(strong=60, ordinary=200):
    rows = []
    for i in range(ordinary):
        source = 'statcan' if i % 2 else 'nsf'
        rows.append(annotation(2*i, i, [('A1', 1), ('A2', 2)], source=source))
        right = [('B1', 3), ('B2', 4)] if i < strong else [('A1', 1), ('B1', 3)]
        rows.append(annotation(2*i+1, i, right, source=source))
    return rows


def check_formulas():
    assert hitab.range_references('AA3', 'Z2') == ('Z2', 'AA2', 'Z3', 'AA3')
    assert hitab.range_references('A1', 'B2') == ('A1', 'B1', 'A2', 'B2')
    formula = hitab.Formula('=SUM(A1:A3,$A$1) + 50% - (A3*3)/A2')
    tree = formula.parse()
    assert formula.used == {'A1', 'A2', 'A3'} and formula.counted == 6
    expected = 3+5+7+3+Fraction(1,2)-Fraction(21,5)
    assert hitab.run_expression(tree, {'A1': Fraction(3), 'A2': Fraction(5), 'A3': Fraction(7)}) == expected
    row = annotation('a', 'b', [('A1', 1), ('A2', 2), ('A3', 3)])
    row['answer_formulas'] = ['=SUM($A$1:A3,A1)']
    row['answer'] = [15]
    result = hitab.formula_join(row)
    assert result.status == 'computed-exact-author-join' and len(result.operands) == 3 and result.basic
    changed = deepcopy(row)
    changed['answer'] = [99]
    assert hitab.formula_join(changed).status == 'computed-target-disagrees-with-repaired-annotation'
    changed = deepcopy(row)
    del changed['reference_cells_map']['A2']
    assert hitab.formula_join(changed).status == 'missing-expanded-formula-reference'
    changed = deepcopy(row)
    changed['reference_cells_map']['A2'] = '(1, 3)'
    assert hitab.formula_join(changed).status == 'operand-map-and-answer-quantity-links-disagree'
    changed = deepcopy(row)
    changed['linked_cells']['quantity_link']['[ANSWER]']['(1,3)'] = 3
    assert hitab.formula_join(changed).status == 'duplicate-normalized-operand-coordinate'
    changed = deepcopy(row)
    changed['reference_cells_map']['$A$1'] = '(1, 3)'
    assert hitab.formula_join(changed).status == 'duplicate-normalized-excel-reference'
    changed = deepcopy(row)
    changed['answer_formulas'] = ['=A3']
    assert hitab.formula_join(changed).status == 'direct-reference-or-result-cell-only'
    changed['answer_formulas'] = ['=IF(A1>A2,A1,A2)']
    assert hitab.formula_join(changed).status.startswith('unsupported-')
    changed['answer_formulas'] = ['=XLOOKUP(A1,A2:A3,A2:A3)']
    assert hitab.formula_join(changed).status.startswith('unsupported-')
    changed['answer_formulas'] = ['=MAX(A1:A3)']
    changed['answer'] = [5]
    assert not hitab.formula_join(changed).basic and hitab.formula_join(changed).status == 'computed-exact-author-join'
    changed['answer_formulas'] = ['=[a.xlsx]Sheet!A1+A2']
    assert hitab.formula_join(changed).status.startswith('unsupported-')
    changed['answer_formulas'] = ['=A1/(A2-A2)']
    del changed['reference_cells_map']['A3']
    del changed['linked_cells']['quantity_link']['[ANSWER]']['(3, 3)']
    assert hitab.formula_join(changed).status == 'division-by-zero'
    return result


def check_counts():
    current = boundary()
    good = hitab.analyze(lines(current))
    assert good['ordinary_exact_computed_table_upper'] == 200 and good['strong_exact_computed_table_upper'] == 60
    assert good['annotation_upper_bound_gate_met'] and not good['final_report_family_gate_verified']
    assert not hitab.analyze(lines(boundary(ordinary=199)))['annotation_upper_bound_gate_met']
    assert not hitab.analyze(lines(boundary(strong=59)))['annotation_upper_bound_gate_met']
    ambiguous = deepcopy(current[0])
    ambiguous['id'] = 'new-id'
    ambiguous['question'] = '  ' + ambiguous['question'].upper()
    ambiguous['answer_formulas'] = ['=A1']
    changing = hitab.analyze(lines(current+[ambiguous]))
    assert not changing['annotation_upper_bound_gate_met'] and changing['ordinary_exact_computed_table_upper'] == 199
    assert changing['by_publisher_source']['nsf']['ambiguous_normalized_question_groups'] == 1
    extra = [annotation('out0', 'out', [('A1', 1), ('A2', 2)], source='wikipedia'),
             annotation('out1', 'out', [('A1', 3), ('A2', 4)], source='wikipedia')]
    scope = hitab.analyze(lines(current+extra))
    assert scope['ordinary_exact_computed_table_upper'] == 200 and scope['full_repaired_role']['annotation_rows'] == 402
    assert scope['by_publisher_source']['other-source']['tables_with_two_distinct_questions'] == 1
    assert b'Generated question' not in hitab.encode(scope)
    reject(lambda: hitab.analyze(lines(current + [current[0]])), 'duplicate-authored-question-id')
    reject(lambda: hitab.analyze(lines(current[:-1] + [{**current[-1], 'extra': 'x'}])), 'row-schema')
    reject(lambda: hitab.analyze(lines(current[:-1] + [{**current[-1], 'table_source': 'wikipedia'}])), 'mixed-publisher-source')
    reject(lambda: hitab.analyze(b'{"id":1,"id":2}\n'), 'duplicate-json-field')
    # Independent small Boolean mask enumeration of all arity pairs.
    for a in range(16):
        for b in range(16):
            x = frozenset(i for i in range(4) if a & (1<<i))
            y = frozenset(i for i in range(4) if b & (1<<i))
            exclusive = min((a & ~b).bit_count(), (b & ~a).bit_count())
            assert hitab.pair_inventory((x, y)) == (int(exclusive>=1), int(exclusive>=2))


class Reply:
    def __init__(self, status, headers, body):
        self.status = status
        self._headers = headers
        self._body = body
        self.count = None

    def getheaders(self):
        return self._headers

    def read(self, count):
        self.count = count
        return self._body[:count]


class Connection:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def close(self):
        pass

    def request(self, method, url, *, headers):
        self.calls.append((method, url, headers['Accept-Encoding']))

    def getresponse(self):
        return self.response


def check_wire():
    body = b'generated test body\n'
    fields = [('Content-Length', str(len(body))), ('Content-Type', hitab.RAW_MEDIA), ('ETag', f'"{hitab.RAW_ETAG}"')]
    def simulate(status, headers, payload):
        call = Connection(Reply(status, headers, payload))
        def connector(host):
            assert host == 'raw.githubusercontent.com'
            return call
        return call, lambda: transport.capture(connector, len(body), hitab.git_blob(body))
    call, outcome = simulate(200, fields, body)
    assert outcome() == body and call.calls == [('GET', transport.URL_PATH, 'identity')]
    assert call.response.count == len(body)+1
    _, redirected = simulate(302, fields, body)
    reject(redirected, 'single-200')
    _, duplicate = simulate(200, fields + [fields[0]], body)
    reject(duplicate, 'duplicate-transport')
    _, encoded = simulate(200, fields + [('content-encoding', 'gzip')], body)
    reject(encoded, 'transport-bindings')
    _, mismatch = simulate(200, fields, body[:-1]+b'x')
    reject(mismatch, 'byte-count-or-git-blob')
    _, oversized = simulate(200, fields, body+b'x')
    reject(oversized, 'byte-count-or-git-blob')


def verify():
    check_formulas()
    check_counts()
    check_wire()
    return {'study': 'kam-hitab-e475-generated-annotation-capacity-v1', 'native_body_or_network_opened': False,
            'exact_operand_versus_result_cell_separation': True, 'strict_rational_join_and_repaired_target_match': True,
            'formula_range_expansion_and_alias_fail_closed': True, 'two_track_threshold_boundaries_200_and_60': True,
            'disagreed_question_variants_in_full_denominator': True, 'independent_small_mask_checks': 256,
            'single_fixed_scope_transport_simulated': True}


if __name__ == '__main__':
    print(hitab.encode(verify()).decode('ascii'), end='')
