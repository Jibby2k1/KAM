"""Generated-only verification of E428 train roles, matched controls, and auxiliary loss."""

from dataclasses import replace
from itertools import permutations
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from e424_features import Corpus, Scope
from e424_io import Stop, digest, encode, write_new
from e428_objective import LAMBDAS, common_choice, loss, packed_updates, read_targets, target_map, twin_tuning
from match_e428_pairs import CALIPER, best_match, pairs_for, parse_edges, read_edges
from project_e428_edges import edge_roles, local_carrier


SYN_MINIMA = {"fit": (1, 1), "tuning": (1, 1)}


def text_item(ordinal, word):
    return {"ordinal": ordinal, "kind": "text", "zone": "pre", "text": f"generated {word}"}


def table_item(ordinal, label, value):
    return {"ordinal": ordinal, "kind": "table", "zone": "table", "corner": "",
            "columns": ["value"], "row_label": label, "cells": [value],
            "author_text": f"the {label} of value is {value} ;".replace("  ", " ")}


def generated_source():
    scopes, ledger, wires, labels, panels = {}, [], {}, {}, {}
    teacher = ((0, 3), (1, 4))
    kinds = np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8)
    frame = [text_item(i, f"sentence-{i}") for i in range(3)]
    frame += [table_item(3, "", "value"), table_item(4, "line A", "1"), table_item(5, "line B", "2")]
    for role_index, role in enumerate(("fit", "tuning")):
        scopes[role] = Scope(role, digest(b"synthetic-parent"), digest(role.encode()), 2, 1,
                             support=digest(f"{role}-supports".encode()), dimension=8, candidates=12)
        wires[role] = [{"ordinal": i, "question": f"generated question {role} {i}", "candidates": frame}
                       for i in range(2)]
        labels[role] = [{"ordinal": i, "support_ordinals": list(teacher[i])} for i in range(2)]
        company = f"Generated{role_index}"
        report = f"{company}/2100"
        group = digest(role.encode())
        for i, wire in enumerate(wires[role]):
            hashes = local_carrier(wire, i)
            page = f"{report}/page_1.pdf"
            ledger.append({"source_ordinal": len(ledger), "author_id": f"{page}-{i}", "company": company,
                           "report": report, "page": page, "assignment": role, "role_ordinal": i,
                           "component_sha256": group, "pool_sha256": hashes[0], "normalized_pool_sha256": hashes[1],
                           "normalized_question_sha256": hashes[2]})
        orthogonal = np.eye(8, dtype=np.float32)
        panels[role] = Corpus(scopes[role], orthogonal[:2], orthogonal[2:], np.array([0, 1], np.int32),
                              np.tile(np.arange(6, dtype=np.int32), 2), np.tile(kinds, 2),
                              np.array([0, 6, 12], np.int64), (group, group), teacher,
                              {"owner_label_receipt_sha256": group})
    return panels, (scopes, ledger, wires, labels)


def rejects(f, reason):
    try:
        f()
    except Stop as error:
        assert str(error) == reason, str(error)
    else:
        raise AssertionError(f"no expected rejection for {reason}")


def independent_optimum():
    rng = np.random.default_rng(428707)
    for _ in range(96):
        scores = rng.integers(-5, 5, size=8).astype(float) / 4.
        kinds = np.array([0, 1, 0, 0, 0, 1, 1, 1])
        refs = [0, 1, 2, 2, 3, 4, 5, 6]
        feasible = []
        for b in permutations(range(2, 8), 2):
            if refs[b[0]] == refs[b[1]] or any(kinds[i] != kinds[j] for i, j in enumerate(b)):
                continue
            gaps = [abs(float(scores[x] - scores[y])) for x, y in enumerate(b)]
            if max(gaps) <= CALIPER:
                feasible.append((max(gaps), fsum(gaps), b))
        expected = min(feasible)[2] if feasible else None
        assert best_match(scores, kinds, refs, [0, 1], list(range(2, 8))) == expected


def independent_gradient(targets, pairs):
    rows = np.asarray([0, 3, 1], np.int64)
    packet = packed_updates(rows, targets)
    assert packet[2] == 2 and len(packet[0][0]) == 8 and abs(float(packet[1].sum()) - 2. / 3) < 1e-7
    raw = torch.arange(18, dtype=torch.float32).reshape(3, 6) / 8.
    for name in ("genuine_twin", "matched_background"):
        scores = raw.detach().clone().requires_grad_()
        measured = loss(torch, scores, packet, name)
        measured.backward()
        expected_scores = raw.detach().clone().requires_grad_()
        direction_terms = []
        for i, row in enumerate(rows):
            if row not in targets:
                continue
            t = targets[row]
            other = t.rival if name == "genuine_twin" else t.background
            scores_for_direction = [torch.logaddexp(expected_scores.new_zeros(()), expected_scores[i, n] -
                                                     expected_scores[i, p]) for p in t.own for n in other]
            direction_terms.append(torch.stack(scores_for_direction).mean())
        expected = sum(direction_terms) / len(rows)
        expected.backward()
        assert torch.allclose(expected, measured, atol=1e-7, rtol=1e-7)
        assert torch.allclose(scores.grad, expected_scores.grad, atol=1e-7, rtol=1e-7)
        assert not scores.grad[1].any()
    assert loss(torch, raw, packed_updates(np.asarray([3]), targets), "genuine_twin").item() == 0.
    ideal = np.asarray([9., 0., 0., 8., 0., 0., 0., 9., 0., 0., 8., 0.])
    out = twin_tuning(ideal, np.asarray([0, 6, 12]), ((0, 3), (1, 4)), pairs)
    assert out == {"strict_exclusive_both": 1., "strict_and_complete_at_3": 1.}


def tuning_guard():
    seeds = [0, 1, 2, 3, 4]
    zero = {s: {"complete_at_3": .70} for s in seeds}
    grid = {}
    for arm in ("genuine_twin", "matched_background"):
        for lam in LAMBDAS:
            for seed in seeds:
                grid[arm, lam, seed] = {"complete_at_3": .71, "strict_exclusive_both": lam,
                                        "strict_and_complete_at_3": .60, "recall_at_3": .75}
    grid["matched_background", 1., 2]["complete_at_3"] = .66
    assert common_choice(zero, grid, seeds) == .5
    for entry in grid.values():
        entry["complete_at_3"] = .55
    assert common_choice(zero, grid, seeds) is None


def test(root):
    torch.set_num_threads(1)
    panels, owner = generated_source()
    product = edge_roles(*owner)
    assert len(product) == 2
    for role, panel in panels.items():
        meta, raw = product[role]
        assert len(raw.splitlines()) == 1 and b"Generated" not in raw and b"support" not in raw
        path = root / f"{role}-edges"
        path.mkdir(mode=0o700)
        edge_file = write_new(path / "twin-edges.private.jsonl", raw)
        edge_pin = write_new(path / "twin-edges.safe.json", encode({**meta, "edges_sha256": edge_file}))
        edges = read_edges(path, edge_pin, panel)
        rows, counts = pairs_for(panel, edges, SYN_MINIMA)
        assert counts["selected_pairs"] == counts["pair_components"] == 1
        assert counts["directed_comparisons"] == 8 and counts["eligible_for_fit"]
        assert rows[0]["left_background"] == rows[0]["right_background"] == [2, 5]
        pairs = root / f"{role}-pairs"
        pairs.mkdir(mode=0o700)
        pair_data = write_new(pairs / "twin-pairs.private.jsonl", b"".join(map(encode, rows)))
        pair_pin = write_new(pairs / "twin-role.safe.json", encode(
            {**counts, "twin_pairs_sha256": pair_data, "owner_edge_receipt_sha256": edge_pin}))
        targets, authentic = read_targets(pairs, pair_pin, panel, SYN_MINIMA)
        independent_gradient(targets, authentic)
        altered = rows[0].copy()
        altered["left_background"] = [2, 4]
        rejects(lambda: target_map(panel, [altered]), "e428-aux-background-exact-replay")
        blind = replace(panel, scope=replace(panel.scope, role="official-development", components=None),
                        groups=None, supports=None)
        rejects(lambda: pairs_for(blind, edges, SYN_MINIMA), "e428-train-role-only")
        bad_refs = panel.kref.copy()
        bad_refs[1] = 0
        rejects(lambda: pairs_for(replace(panel, kref=bad_refs), edges, SYN_MINIMA), "e428-same-pool-replay")
        duplicate = panel.kref.copy()
        duplicate[[1, 7]] = 0
        selected, summary = pairs_for(replace(panel, kref=duplicate), edges, SYN_MINIMA)
        assert not selected and summary["edge_rejections"]["duplicate_query_or_exclusive_reference"] == 1
    rejects(lambda: parse_edges([{"edge_ordinal": i, "left": 0, "right": 1} for i in (0, 1)], 2),
            "e428-edge-order-or-duplicate")
    altered = owner[1].copy()
    altered[0] = {**altered[0], "pool_sha256": "0" * 64}
    rejects(lambda: edge_roles(owner[0], altered, owner[2], owner[3]), "e428-owner-digest-reconstruction")
    independent_optimum()
    tuning_guard()
    return {"study": "kam-e428-generated-qualification-v1", "native_data_opened": False,
            "case_count_independent_bruteforce_matches": 96, "fit_and_tuning_synthetic_pairs_each": 1,
            "directed_comparisons_per_synthetic_role": 8, "same_shape_genuine_and_background_loss": True,
            "two_arm_manual_float_and_gradient_match": True, "source_and_pair_tamper_stop": True,
            "dev_role_without_held_keys_stops": True, "no_aux_update_for_unpaired_ordinals": True,
            "registered_ordinary_tuning_guard": True, "source_ordinal_only_projection": True}


if __name__ == "__main__":
    with TemporaryDirectory() as path:
        print(encode(test(Path(path).resolve())).decode("ascii"), end="")
