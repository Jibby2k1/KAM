"""Invented-source checks for native parity, the 12-state barrier and paired confirmation inference."""

from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from fixture_source_span import GeneratedAdapter, GeneratedModel, GeneratedStack
import fresh_span_statistics as stats
import native_contract as native
import reduce_fresh_span as grade
import run_fresh_span as worker


def pin_value(value):
    return sha256(native.canon(value)).hexdigest()


def pin_file(path):
    return sha256(path.read_bytes()).hexdigest()


def fail(function, message):
    try:
        function()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"expected guard {message}")


def source():
    return {
        "study": worker.SOURCE_STUDY, "protocol_sha256": worker.SOURCE_PROTOCOL, "hf_revision": worker.PUBLISHER_REVISION,
        "metadata_sha256": worker.REGISTRY, "source_container": "official_hf_default_train_parquet",
        "original_gcs_member_byte_equivalence_claimed": False, "overlap_scope": "authenticated_known_roles_only",
        "status": "provisional_capacity_pass", "provisional_membership_sealed": True, "model_run": False,
        "mechanism_or_score_used": False, "worker_tokens_materialized": False, "tokenizer_sha256": native.TOKENIZER_SHA256,
        "tokenizer_config_sha256": native.TOKENIZER_CONFIG_SHA256, "registered_prefix_plan": [6, 12, 24],
        "first_passing_prefix": 6, "prefixes": [{"prefix": 6, "provisional_gate_passed": True}],
        "driver_sha256": "1" * 64, "geometry_sha256": "2" * 64, "annotation_sha256": "3" * 64,
        "history_ledger_sha256": "d" * 64, "membership_key_sha256": "f" * 64,
        "membership_files_sha256": {"engineering": "a" * 64, "confirmation": "b" * 64},
        "additional_known_history": {"named_sources": {"generated-history": {"status": "verified_projection"}},
                                     "unavailable": {"fictional-unavailable": "invented"}},
        "historical_nq": {},
    }


def roles(role, src):
    base = worker.binding(src, pin_value(src), role)
    wire = {"study": worker.WIRE, **base, "rows": []}
    ranges = {"study": worker.RANGES, **base, "rows": []}
    count = worker.ROLE_COUNTS[role]
    for n in range(2 * count):
        width = 2060 + n if n < count else 4100 + n
        # Opaque identities deliberately do not use lexical sort.
        key = sha256(f"fictional:{role}:{n}".encode()).hexdigest()
        intact = native.HEADER + [12] * (width - len(native.HEADER) - len(native.SUFFIX)) + native.SUFFIX
        intact[8:13], intact[21:26], intact[40:45] = [6, 7, 8, 9, 1], [9, 10, 2, 1, 3], [6, 22, 3, 48, 17]
        removed, sham = intact.copy(), intact.copy()
        removed[8:13], sham[21:26] = intact[40:45], intact[40:45]
        row = {"id": key, "prompt_width": width, "receiver": width - len(native.SUFFIX) - 2}
        wire["rows"].append({**row, "target": [29, 8], "views": {"intact": intact, "removed": removed, "sham": sham}})
        ranges["rows"].append({**row, "edit_ranges": [{"removed": [8, 13], "sham": [21, 26], "donor": [40, 45]}]})
    ranges["wire_sha256"] = pin_value(wire)
    material = {
        "study": worker.MATERIAL, **base, "membership_key_sha256": src["membership_key_sha256"], "first_passing_prefix": 6,
        "articles": 2 * count, "articles_by_width": dict.fromkeys(worker.BANDS, count),
        "exact_ordinal_case_and_geometry_replays": 2 * count, "exact_same_donor_pairs": 2 * count,
        "model_state_roster": worker.STATE_ROSTER, "roles_disjoint_checks_passed": True, "source_scope": worker.ROSTER_SCOPE,
        "model_run": False, "outcomes_read": False, "unselected_source_rows_rendered": False,
        "history_ledger_sha256": src["history_ledger_sha256"],
        "expanded_history_status_by_role": {"generated-history": "verified_projection"},
        "expanded_history_unavailable_roles": ["fictional-unavailable"], "authenticated_source_members_read": 6,
        "wire_sha256": pin_value(wire), "ranges_sha256": pin_value(ranges), "witness_tokens_total": 2 * count * 5,
    }
    worker.admit_material(material, src, pin_value(src), role)
    cases = worker.admit_cases(wire, ranges, src, material)
    return material, wire, ranges, cases


def score(x):
    return {"mean": float(x), "first": float(x), "summed": float(2 * x)}


def invented_scores(cases, state, mode="gain"):
    seed, arm, age = state
    f = worker.SEEDS.index(seed)
    level = ({("top4-linear", 64): .2, ("top4-linear", 256): .27,
              ("top4-silu", 64): .21, ("top4-silu", 256): .52} if mode == "gain"
             else dict.fromkeys(((a, t) for a in worker.ARMS for t in worker.AGES), .26))
    rows = []
    for i, case in enumerate(cases):
        base = -.8 - .015 * i - .015 * f
        stock = {"removed": score(base - .73), "sham": score(base)}
        w = level[arm, age] + (i - 47.5) * .004 - (f - 1) * .025
        cuts = {cut: {host: {} for host in worker.HOSTS} for cut in worker.CUTS}
        for cut in worker.CUTS:
            for h, host in enumerate(worker.HOSTS):
                delta = (w, -.05, .18) if cut == "post_block16" else (.75, -.02, .73)
                for g, group in enumerate(worker.SETS):
                    value = stock[host]["mean"] + (1 if h == 0 else -1) * delta[g]
                    if cut == "embedding" and group == "union":
                        value = stock[worker.HOSTS[1 - h]]["mean"]
                    cuts[cut][host][group] = {"score": score(value), "geometry": {
                        "row_count": (5, 5, 10)[g], "changed_rows": (3, 4, 7)[g],
                        "frobenius": (3., 4., 5.)[g], "radial_cosine": (-.1, .2)[h],
                    }}
        rows.append({"id": case.row["id"], "stock": stock, "cuts": cuts})
    return rows


def pair_test(cases):
    headers = {state: {"study": worker.TAPE, "seed": state[0], "arm": state[1], "age": state[2]} for state in worker.STATES}
    tapes = {state: {**headers[state], "rows": invented_scores(cases, state)} for state in worker.STATES}
    a, b, doses = grade.admit_scores(tapes, headers, cases)
    result = stats.analyze(a, b)
    assert doses.shape == (96, 3, 2, 2, 2, 2, 3, 4)
    assert result["decision"]["source_transport_replicated"]
    assert all(row["gain_supported"] for row in result["decision"]["architecture_contrasts"].values())
    expected = dict(zip(stats.PRIMARY, (.52, .57, .25, .24), strict=True))
    assert all(np.isclose(row["mean"], expected[name]) for name, row in result["primary"]["estimates"].items())
    draws = stats.article_draws()
    assert (draws[:, :48] < 48).all() and (draws[:, 48:] >= 48).all()
    primary = stats.primary_data(stats.contrasts(a, b))
    pair = np.asarray([primary[key].mean(axis=1) for key in stats.PRIMARY]).T
    from_first_principles = np.quantile(np.max(np.abs(pair[draws].mean(axis=1) - pair.mean(axis=0)), axis=1), .95)
    assert np.isclose(from_first_principles, result["primary"]["simultaneous_radius"])

    null_tapes = {state: {**headers[state], "rows": invented_scores(cases, state, mode="equivalent")} for state in worker.STATES}
    null_stocks, null_edits, _ = grade.admit_scores(null_tapes, headers, cases)
    derivation = stats.contrasts(null_stocks, null_edits)
    simultaneous = stats.simultaneous(derivation, draws)
    verdict = stats.decide(result["states"]["top4-silu"]["256"]["stock_sham_minus_removed"], simultaneous)
    assert verdict["source_transport_replicated"]
    assert all(row["practically_equivalent"] and not row["gain_supported"]
               for row in verdict["architecture_contrasts"].values())

    key = worker.STATES[0]
    tapes[key]["rows"][0]["cuts"]["embedding"]["sham"]["union"]["score"] = score(-10.)
    fail(lambda: grade.admit_scores(tapes, headers, cases), "opposite native stock")
    tapes[key] = {**headers[key], "rows": list(reversed(invented_scores(cases, key)))}
    fail(lambda: grade.admit_scores(tapes, headers, cases), "opaque order")


def body_test(src, mats, cases):
    fake_authority = {"fits": {str(seed): {arm: {"checkpoints": {str(age): pin_value([seed, arm, age]) for age in worker.AGES}}
                                         for arm in worker.ARMS} for seed in worker.SEEDS}}
    common = {"materialization_sha256_by_role": {role: pin_value(value) for role, value in mats.items()},
              **{key: "0" * 64 for key in ("protocol_sha256", "source_protocol_sha256", "source_receipt_sha256",
                                          "source_registry_sha256")}}
    with TemporaryDirectory() as proposed:
        root = Path(proposed)
        eng_refs, hold_refs = {}, []
        for i, state in enumerate(worker.STATES):
            j = str(50 + i)
            meta = worker.identity(common, mats["engineering"], fake_authority, state, "engineering", j, None)
            d = worker.destination(root, "engineering", state)
            worker.publish(d, meta, None)
            eng_refs[worker.state_label(state)] = {"execution_sha256": pin_file(d / "execution.safe.json"), "job_id": j}
        fail(lambda: worker.engineering_roster(root, dict(list(eng_refs.items())[:-1]), common, mats["engineering"], fake_authority),
             "all 12 engineering states")
        gate = worker.engineering_roster(root, eng_refs, common, mats["engineering"], fake_authority)
        assert gate["model_states"] == 12 and gate["embedding_union_likelihood_checks"] == 384
        assert gate["confirmation_wire_opened"] is False
        gate_pin = pin_value(gate)
        for i, state in enumerate(worker.STATES):
            j = str(70 + i)
            eng = eng_refs[worker.state_label(state)]
            meta = worker.identity(common, mats["confirmation"], fake_authority, state, "confirmation", j,
                                   eng["execution_sha256"], gate_pin)
            d = worker.destination(root, "confirmation", state)
            worker.publish(d, meta, invented_scores(cases, state))
            hold_refs.append((*map(str, state), eng["execution_sha256"], eng["job_id"], pin_file(d / "execution.safe.json"), j))
        raw, headers, accounting = grade.archive_tapes(root, hold_refs, gate, fake_authority, common, mats["confirmation"], gate_pin)
        assert len(raw) == len(headers) == len(accounting) == len(worker.STATES)
        grade.admit_scores({state: json.loads(body) for state, body in raw.items()}, headers, cases)
        tape = worker.destination(root, "confirmation", worker.STATES[2]) / "span-scores.private.json"
        tape.write_bytes(tape.read_bytes() + b" ")
        fail(lambda: grade.archive_tapes(root, hold_refs, gate, fake_authority, common, mats["confirmation"], gate_pin),
             "SHA-256 commitment")


@torch.inference_mode()
def run():
    torch.manual_seed(141)
    torch.set_num_threads(1)
    src = source()
    worker.admit_source(src)
    e, _, _, engineering = roles("engineering", src)
    c, w, r, cases = roles("confirmation", src)
    assert not set(case.row["id"] for case in engineering) & set(case.row["id"] for case in cases)
    failed = deepcopy(r)
    failed["rows"][0]["edit_ranges"][0]["donor"] = [41, 46]
    fail(lambda: worker.admit_cases(w, failed, src, c), "source/donor replay")
    failed = deepcopy(w)
    failed["rows"][0]["target"].append(128000)
    fail(lambda: worker.admit_cases(failed, r, src, c), "fixed target")
    # The same local native wrapper sees an ordinary BF16 causal forward with a fixed continuation.
    fake = engineering[0]
    fake_row = dict(fake.row, receiver=49, prompt_width=54)
    fake_row["views"] = {host: [5] * 5 + words[5:54] for host, words in fake.row["views"].items()}
    mini = worker.development.Case(fake_row, worker.development.SourcePositions(
        fake.positions.witness, fake.positions.control, 49))
    adapter = GeneratedAdapter(8).eval()
    model = GeneratedModel(adapter).eval()
    output = worker.native_case(model, GeneratedStack(adapter), nullcontext, mini, 0, engineering=True, device="cpu", hidden=8)
    assert output["cuts"]["embedding"]["sham"]["union"]["score"] == output["stock"]["removed"]
    assert not adapter._forward_hooks and not model.model.embed_tokens._forward_hooks
    pair_test(cases)
    body_test(src, {"engineering": e, "confirmation": c}, cases)
    print("Invented case custody, generated native BF16 parity, 12-state seals, paired decisions and corruptions passed.")


if __name__ == "__main__":
    os.umask(0o077)
    run()
