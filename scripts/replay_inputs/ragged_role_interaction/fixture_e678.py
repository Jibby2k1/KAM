#!/usr/bin/env python3
"""Deterministic generated native-role invariance and failure fixtures."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
import json

from role_contrast_e678 import (Cell, RoleUnit, VIEWS, check_query_witness, check_witness, component_mean,
                                endpoint_report, endpoints_engaged, expected_panel, margin_contrast,
                                original_rival_lanes)


def invented_cell(i, row, column, value):
    return Cell(i, (row,), (column,), True, (11, 30+row, 12, 40+column, 13, value, 14),
                f'r{row}', f'c{column}', (1,2), (3,4), (5,6))


def scope_stop(fn, reason):
    try:
        fn()
    except ValueError as error:
        assert str(error) == reason
    else:
        raise AssertionError(reason)


def text_card(x):
    return {name: str(value) for name, value in x.items()}


def scores(panel, kind):
    result = []
    base = {101:0,102:1,103:-1,104:4}
    for view in panel:
        endpoints = []
        for _, row in view:
            visible_row, visible_column, value = row[1], row[3], row[5]
            row_delta = 3 * (visible_row == 30)
            column_delta = 2 * (visible_column == 40)
            adjustment = {
                'additive': 0,
                'joint': int((visible_row, visible_column) == (30,40)),
                'value_row': int(value == 101 and visible_row == 30),
                'one_axis': -column_delta,
                'blind': -(row_delta+column_delta),
            }[kind]
            endpoints.append(base[value] + row_delta + column_delta + adjustment)
        result.append(tuple(endpoints))
    return tuple(result)


def independently_enumerate():
    # Matrix finite separability and common shift cancellation on integer fields.
    checked = 0
    for s00, s10, s01, s11 in product(range(-2,3), repeat=4):
        x = margin_contrast(((s00,0),(s10,0),(s01,0),(s11,0)),0,1)
        reconstructed = tuple(s00 + a*(s10-s00) + b*(s01-s00) for a,b in VIEWS)
        assert (x.mixed == 0) == (reconstructed == x.observed)
        offset = (7,-11,5,13)
        v = tuple((value+bias,bias) for value,bias in zip(x.observed,offset,strict=True))
        assert margin_contrast(v,0,1) == x
        checked += 1
    return checked


def main():
    row_roles = (RoleUnit('r0','row',1,(30,)), RoleUnit('r1','row',1,(31,)))
    column_roles = (RoleUnit('c0','column',1,(40,)), RoleUnit('c1','column',1,(41,)))
    cells = (invented_cell(0,0,0,101), invented_cell(1,0,1,102), invented_cell(2,1,0,103))
    assert {(x.native_rows[0],x.native_columns[0]) for x in cells} == {(0,0),(0,1),(1,0)}
    panel = expected_panel(cells,row_roles,column_roles)
    assert len(panel) == 4 and all(len(view) == 3 for view in panel)
    assert check_witness(cells,row_roles,column_roles,panel) == panel
    query = (66,67,68)
    check_query_witness(query,(query,)*4)
    scope_stop(lambda: check_query_witness(query,(query,query,query,(66,67,69))), 'fixed-native-query')
    rivals = original_rival_lanes(cells)
    assert rivals == (((1,), (2,)), ((0,), ()), ((), (0,)))
    assert endpoints_engaged(cells,panel,rivals,0)
    assert not endpoints_engaged(cells,panel,rivals,2)
    alias_roles = (row_roles[0], replace(row_roles[1], tokens=(30,)))
    alias_cells = (*cells[:2], replace(cells[2], original_tokens=(11,30,12,40,13,103,14)))
    alias_panel = expected_panel(alias_cells,alias_roles,column_roles)
    assert not endpoints_engaged(alias_cells,alias_panel,rivals,0)
    scope_stop(lambda: endpoints_engaged(cells,panel,rivals,-1), 'native-gold-ordinal')
    scope_stop(lambda: check_witness(cells,row_roles,column_roles,panel[:3]), 'complete-linked-views')
    shortened = (panel[0], panel[1][:2], panel[2], panel[3])
    scope_stop(lambda: check_witness(cells,row_roles,column_roles,shortened), 'whole-native-bank-view')
    reordered = (panel[0], tuple(reversed(panel[1])), panel[2], panel[3])
    scope_stop(lambda: check_witness(cells,row_roles,column_roles,reordered), 'physical-candidate-order')
    token = panel[1][0][1]
    position_shift = (panel[0],((0,token[:2]+(92,)+token[2:]), *panel[1][1:]),panel[2],panel[3])
    scope_stop(lambda: check_witness(cells,row_roles,column_roles,position_shift), 'fixed-token-width')
    value_tamper = (panel[0],((0,token[:5]+(999,)+token[6:]), *panel[1][1:]),panel[2],panel[3])
    scope_stop(lambda: check_witness(cells,row_roles,column_roles,value_tamper), 'exact-field-edit-and-outside-span')
    aliases = (replace(cells[0], row_span=(1,3)), *cells[1:])
    scope_stop(lambda: expected_panel(aliases,row_roles,column_roles), 'exact-native-role-tokens')
    # A true logical lane becomes unmatched once headers land at differing absolute offsets.
    changed_span = replace(cells[1], row_span=(2,3))
    assert original_rival_lanes((cells[0],changed_span,cells[2]))[0] == ((),(2,))
    # A source shape with more competitors remains ragged and uses all the available rivals.
    cells_extra = (*cells,invented_cell(3,0,2,104))
    column_extra = (*column_roles,RoleUnit('c2','column_extra',1,(42,)))
    extra = expected_panel(cells_extra,row_roles,column_extra)
    assert original_rival_lanes(cells_extra)[0] == ((1,3),(2,))
    assert check_witness(cells_extra,row_roles,column_extra,extra) == extra

    additive = scores(panel,'additive')
    assert margin_contrast(additive,0,1).observed == (1,1,-3,-3)
    assert margin_contrast(additive,0,2).observed == (4,-2,4,-2)
    base = endpoint_report(additive,0,rivals)
    assert base == {'mixed_absolute':0,'mixed_signed':0,'row_blocked':0,'row_enabled':6,
                    'column_blocked':0,'column_enabled':4}
    genuine = scores(panel,'joint')
    assert margin_contrast(genuine,0,1).observed == (2,1,-4,-3)
    assert margin_contrast(genuine,0,2).observed == (5,-3,4,-2)
    joint = endpoint_report(genuine,0,rivals)
    assert joint['mixed_absolute'] == 2 and joint['mixed_signed'] == 2
    value_row = endpoint_report(scores(panel,'value_row'),0,rivals)
    assert value_row['row_blocked'] == 1 and value_row['mixed_absolute'] == value_row['column_blocked'] == 0
    blind = endpoint_report(scores(panel,'blind'),0,rivals)
    assert all(value == 0 for value in blind.values())
    one_axis = endpoint_report(scores(panel,'one_axis'),0,rivals)
    assert one_axis['column_enabled'] == 0 and one_axis['row_enabled'] == 6
    moved_positions = tuple(((5+a+b)**2,25,25) for a,b in VIEWS)
    position_only_artifact = endpoint_report(moved_positions,0,rivals)
    assert position_only_artifact['mixed_absolute'] == 2
    no_bank_normalization = tuple(tuple(Fraction(2)**value for value in row) for row in additive)
    probabilities = tuple(tuple(x/sum(row) for x in row) for row in no_bank_normalization)
    probability_artifact = endpoint_report(probabilities,0,rivals)
    assert probability_artifact['mixed_absolute'] != 0
    assert component_mean([[base,base,base],[joint]])['mixed_absolute'] == 1
    assert component_mean([[base,base,base,joint]])['mixed_absolute'] == Fraction(1,2)
    print(json.dumps({'generated_only':True,'three_cell_native_shape':True,'all_view_custody_fixtures_passed':True,
                      'exact_finite_factorization_and_shift_cases':independently_enumerate(),
                      'separable':text_card(base),'joint':text_card(joint),'value_by_row_only':text_card(value_row),
                      'role_blind':text_card(blind),'one_axis_only':text_card(one_axis),
                      'invalid_moving_position_mixed':str(position_only_artifact['mixed_absolute']),
                      'probability_difference_mixed':str(probability_artifact['mixed_absolute'])},sort_keys=True))


if __name__ == '__main__':
    main()
