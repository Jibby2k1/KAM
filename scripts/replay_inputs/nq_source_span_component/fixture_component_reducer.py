"""Invented sealed roots and full 96-article grids. No source/model/HPG reads."""
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import component_statistics as plan
import component_tapes as tape
import reduce_fresh_components as reduce
from fixture_fresh_components import Fixture, pin
from span_exchange import SourcePositions


HOSTS, BANKS = plan.HOSTS, plan.BANKS


def session_score(mean, token_count):
    return {"mean": float(mean), "first": float(mean), "summed": float(mean)*token_count}


def generate_cell(case, seed, state):
    stock = {host: session_score(-2.1 + .10*h, case.target_tokens) for h, host in enumerate(HOSTS)}
    table, geometry = {}, {}
    archived = {cut: {host: {} for host in HOSTS} for cut in ("embedding", "post_block16")}
    for g, group in enumerate(BANKS):
        rows = case.source_rows[g]
        count = case.source_rows[0]
        row_positions = (0,) if g == 0 else (1,) if g == 1 else (0, 1)
        xdiff = np.repeat(np.array([.65, .25])[list(row_positions)], count)
        udiff = np.repeat(np.array([.125, -.25])[list(row_positions)], count)
        z_diff = xdiff + udiff
        norm_x, norm_u, norm_z = map(float, map(np.linalg.norm, (xdiff, udiff, z_diff)))
        offsets = ((.14, .02), (.01, .02), (.17, .05))[g]
        geometry[group] = {"rows": rows, "mixed_represented_add_frobenius": 0., "x_donor_frobenius": norm_x,
                           "cast_u_donor_frobenius": norm_u, "native_z_donor_frobenius": norm_z,
                           tape.RATIO: norm_z / (norm_x + norm_u), "hosts": {}}
        table[group] = {}
        for h, host in enumerate(HOSTS):
            other = HOSTS[1-h]
            lower = stock[host]["mean"]
            table[group][host] = {}
            geometry[group]["hosts"][host] = {}
            for corner in tape.CORNERS:
                x, u = (int(c == "S") for c in corner)
                delta = (x-h)*xdiff + (u-h)*udiff
                norm = float(np.linalg.norm(delta))
                changed = int(np.count_nonzero(delta))
                dose = {"row_count": rows, "changed_rows": changed, "frobenius": norm,
                        "radial_cosine": None if norm == 0. else float(np.sum(delta)/(norm*math.sqrt(rows)))}
                # A legitimate double-precision cosine can land just outside its theoretical range.
                if dose["radial_cosine"] is not None:
                    dose["radial_cosine"] = max(-1., min(1., dose["radial_cosine"]))
                words = {**dose, "rms_row_l2": norm / math.sqrt(rows)}
                if x != h or u != h:
                    words["edit_audit"] = {"group": group, "rows": rows, "changed_outgoing_rows": changed,
                                           "self_replay_exact": False}
                geometry[group]["hosts"][host][corner] = words
                score_change = (x-h)*offsets[0] + (u-h)*offsets[1] + (x*u-h*h)*.01
                if g == 0:
                    if state[0] == plan.SILU and state[1] == 256:
                        score_change += (u-h)*.08
                    score_change += (x-h) * ((seed % 7)*.0001 + int(case.opaque, 16)*.000001)
                summary = session_score(lower + score_change, case.target_tokens)
                table[group][host][corner] = summary
                if x == u == 1-h:
                    archived["post_block16"][host][group] = {"score": summary.copy(), "geometry": dose.copy()}
            archived["embedding"][host][group] = deepcopy(archived["post_block16"][host][group])
            if group == "union":
                archived["embedding"][host][group]["score"] = stock[other].copy()
    return ({"id": case.opaque, "stock": stock, "source_components": table, "geometry": geometry,
             "controls": tape.CONTROLS.copy()},
            {"id": case.opaque, "stock": deepcopy(stock), "cuts": archived})


def trial(branch):
    articles = tuple(tape.Article(f"{n + 750:064x}", plan.BANDS[n//48], 1 + n % 3,
                                  (1 + n % 3, 1 + n % 3, 2*(1 + n % 3))) for n in range(96))
    active = tuple((seed, *state) for seed in plan.SEEDS for state in plan.STATES[branch])
    rows, headers, prior = {}, {}, {}
    for state in active:
        header = {"study": "invented" , "got": list(state), "branch": branch}
        rows[state] = {**header, "rows": []}
        headers[state] = header
        prior[state] = []
        for case in articles:
            fresh, archived = generate_cell(case, state[0], state[1:])
            rows[state]["rows"].append(fresh)
            prior[state].append(archived)
    return rows, headers, prior, articles


class PureTapeTests(TestCase):
    def test_all_architecture_branches_and_axes(self):
        for branch in plan.STATES:
            with self.subTest(branch=branch):
                args = trial(branch)
                values, physical = tape.admit_scores(*args, branch=branch)
                states = plan.STATES[branch]
                self.assertEqual(values.shape, (96, 3, len(states), 3, 2, 2, 2))
                self.assertEqual(values.dtype, np.float64)
                state = (plan.SEEDS[0], *states[0])
                row = args[0][state]["rows"][0]
                self.assertEqual(values[0, 0, 0, 0, 1, 0, 1], row["source_components"]["W"]["sham"]["RS"]["mean"])
                self.assertEqual(values[0, 0, 0, 0, 1, 1, 0], row["source_components"]["W"]["sham"]["SR"]["mean"])
                self.assertNotEqual(values[0, 0, 0, 0, 1, 0, 1], values[0, 0, 0, 0, 1, 1, 0])
                summary = plan.analyze(values, branch=branch, states=states, seeds=plan.SEEDS, bands=plan.BANDS)
                self.assertTrue(summary["decision"]["component_decisions"]["residual"]["material_specific_transport"])
                endpoint = tape.endpoint_mirrors(values, states)["top4-silu:256"]["W"]
                self.assertAlmostEqual(endpoint["signed_transport"]["mean"], (endpoint["acquisition"]["mean"]+endpoint["loss"]["mean"])/2)
                self.assertAlmostEqual(endpoint["host_neutral_drift"]["mean"], 0.)
                levels = physical["top4-silu:256"]
                self.assertEqual(levels["W"]["bank"]["mixed_represented_add_frobenius"]["zero_cells"], 288)
                self.assertEqual(levels["C"]["hosts"]["removed"]["SS"]["byte_identical_to_host"]["identical_cells"], 288)
                safe = json.dumps({"inference": summary, "geometry": physical, "endpoints": endpoint})
                self.assertTrue(all(case.opaque not in safe for case in args[-1]))

    def test_roster_numeric_technical_and_archived_fail_closed(self):
        base = trial("focal")
        state = next(iter(base[0]))
        for flaw, expected in [("new order", "private article order"), ("old order", "private article order"),
                               ("width role", "article identity"), ("control count", "technical controls"),
                               ("historical endpoint", "archived endpoints"), ("new diagonal", "archived endpoints"),
                               ("public geometry", "immutable row coverage"), ("union", "disjoint union"),
                               ("float", "finite fixed-target")]:
            with self.subTest(flaw=flaw):
                current, headers, prior, articles = deepcopy(base)
                row = current[state]["rows"][0]
                if flaw == "new order": current[state]["rows"].reverse()
                if flaw == "old order": prior[state].reverse()
                if flaw == "width role": articles = (replace(articles[0], band=plan.BANDS[1]), *articles[1:])
                if flaw == "control count": row["controls"]["native_forwards"] = 23
                if flaw == "historical endpoint": prior[state][0]["cuts"]["post_block16"]["sham"]["W"]["score"]["first"] += 1
                if flaw == "new diagonal": row["source_components"]["W"]["sham"]["SS"]["first"] += 1
                if flaw == "public geometry": row["geometry"]["W"]["hosts"]["sham"]["SR"]["row_count"] = 0
                if flaw == "union": row["geometry"]["union"]["mixed_represented_add_frobenius"] = 1.
                if flaw == "float": row["source_components"]["W"]["sham"]["SR"]["mean"] = float("nan")
                with self.assertRaisesRegex(ValueError, expected):
                    tape.admit_scores(current, headers, prior, articles, branch="focal")


class SealTests(TestCase):
    def test_authority_records_all_before_private_payloads(self):
        with TemporaryDirectory() as root:
            f = Fixture(Path(root))
            worker = reduce.worker
            gate_sha = pin(f.new_gate)
            gate = worker.read_gate(f.new_gate, gate_sha, f.new, f.context, f.materials["engineering"])
            refs = []
            for index, state in enumerate(f.context.states):
                label = worker.fresh.state_label(state)
                actual = worker.identity(f.context, f.materials["confirmation"], state, "confirmation", str(10001+index),
                                         gate_sha, gate["engineering_receipts"][label]["execution_sha256"])
                out = worker.destination(f.new, "confirmation", state)
                receipt = worker.publish(out, actual, [dict(fake=index) for _ in range(96)])
                refs.append([str(state[0]), state[1], str(state[2]), pin(receipt), actual["job_id"], pin(out/worker.SCORE_NAME)])
            verified = reduce.state_refs(refs)
            calls = []
            original = worker.native.signed

            def spy(path, *args, **kwargs):
                if path.name in (worker.RECEIPT_NAME, worker.SCORE_NAME): calls.append(path.name)
                return original(path, *args, **kwargs)

            with patch.object(worker.native, "signed", side_effect=spy):
                raw, headers, jobs = reduce.authenticate_states(f.new, verified, gate, gate_sha, f.context, f.materials["confirmation"])
            count = len(f.context.states)
            self.assertEqual(calls, [worker.RECEIPT_NAME]*count + [worker.SCORE_NAME]*count)
            self.assertEqual(set(raw), set(f.context.states))
            self.assertEqual(set(headers), set(f.context.states))
            self.assertEqual(len(jobs), count)
            bad_digest = deepcopy(verified)
            bad_digest[f.context.states[-1]]["score_tape_sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "receipt differs"):
                reduce.authenticate_states(f.new, bad_digest, gate, gate_sha, f.context, f.materials["confirmation"])
            missing = deepcopy(verified)
            old = missing.pop(f.context.states[-1])
            with self.assertRaisesRegex(ValueError, "exactly the branch-selected"):
                reduce.authenticate_states(f.new, missing, gate, gate_sha, f.context, f.materials["confirmation"])
            changed = worker.destination(f.new, "confirmation", f.context.states[-1])/worker.SCORE_NAME
            self.assertEqual(pin(changed), old["score_tape_sha256"])
            changed.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "SHA-256 commitment"):
                reduce.authenticate_states(f.new, verified, gate, gate_sha, f.context, f.materials["confirmation"])

    def test_end_to_end_safe_receipt(self):
        with TemporaryDirectory() as root:
            f = Fixture(Path(root))
            worker = reduce.worker
            f.context.predecessor["role_scope"] = "invented_known_overlap_only"
            f.args.out = f.new / "aggregate.safe.json"
            f.args.state = []
            authoritative_old_gate = worker.native.read_json(f.old_gate, pin(f.old_gate), private=True)
            new_gate = worker.read_gate(f.new_gate, pin(f.new_gate), f.new, f.context, f.materials["engineering"])
            for i, case in enumerate(f.cases["confirmation"]):
                case.row["target"] = [14] * (1 + i % 3)
                count = 1 + i % 3
                case.positions = SourcePositions(tuple(range(1, 1+count)), tuple(range(20, 20+count)), 40)
            roster = reduce.article_roles(f.cases["confirmation"])
            for index, state in enumerate(f.context.states):
                label = worker.fresh.state_label(state)
                old_row = f.context.predecessor["schedulers"][label]
                old_dir = worker.fresh.destination(f.previous, "confirmation", state)
                old_meta = worker.fresh.identity(f.context.old_common, f.materials["confirmation"], f.context.authority, state,
                                                "confirmation", old_row["execution_job_id"],
                                                authoritative_old_gate["engineering_receipts"][label]["execution_sha256"], pin(f.old_gate))
                old_tape, old_exec = (old_dir / name for name in (worker.ARCHIVE_SCORE_NAME, worker.ARCHIVE_RECEIPT_NAME))
                old_tape.unlink()
                old_exec.unlink()
                records = [generate_cell(case, state[0], state[1:]) for case in roster]
                old_header = {"study": worker.fresh.TAPE, **{key: old_meta[key] for key in worker.fresh.TAPE_IDENTITY}}
                worker.native.write_once(old_tape, {**old_header, "rows": [past for _, past in records]})
                old_row["score_tape_sha256"] = pin(old_tape)
                worker.native.write_once(old_exec, worker.fresh.execution_receipt(old_meta, pin(old_tape)))
                old_row["execution_sha256"] = pin(old_exec)
                new_meta = worker.identity(f.context, f.materials["confirmation"], state, "confirmation", str(11001+index),
                                           pin(f.new_gate), new_gate["engineering_receipts"][label]["execution_sha256"])
                out = worker.destination(f.new, "confirmation", state)
                execution = worker.publish(out, new_meta, [new for new, _ in records])
                f.args.state.append([str(state[0]), state[1], str(state[2]), pin(execution), new_meta["job_id"],
                                     pin(out / worker.SCORE_NAME)])
            with patch.object(worker, "read_context", return_value=f.context), \
                 patch.object(worker, "read_material", side_effect=f.fake_material), \
                 patch.object(worker.fresh, "read_cases", side_effect=f.fake_cases):
                receipt = reduce.run(f.args)
                with self.assertRaisesRegex(ValueError, "written once"):
                    reduce.run(f.args)
            sealed = worker.native.read_json(f.args.out, pin(f.args.out), private=True)
            self.assertEqual(receipt["study"], reduce.STUDY)
            self.assertEqual(sealed["selection"]["all_selected_confirmation_article_state_pairs"], 288)
            self.assertEqual(sealed["selection"]["articles_by_width"], dict.fromkeys(plan.BANDS, 48))
            self.assertTrue(sealed["custody"]["archived_stock_endpoints_and_whole_bank_geometry_replayed"])
            self.assertFalse(sealed["custody"]["per_article_values_exported"])
            self.assertTrue(all(case.opaque.encode() not in f.args.out.read_bytes() for case in roster))

    def test_strict_json(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            reduce.strictly_decode(b'{"first":0,"first":1}')
        with self.assertRaisesRegex(ValueError, "non-finite JSON"):
            reduce.strictly_decode(b'{"first":NaN}')


if __name__ == "__main__":
    main()
