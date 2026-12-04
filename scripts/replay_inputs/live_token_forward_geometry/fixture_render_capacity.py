"""Generate cases for exact replay ordering, conservative graphs and private release."""

from argparse import Namespace
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import run_render_capacity as wrapper


def fail_with(call, message):
    try:
        call()
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(f"expected fail-closed result: {message}")


def fake_rows():
    result = []
    tags = ["linked", "unlinked", "unlinked", "linked", "unlinked", "linked"]
    handles = [frozenset(("ab",)), frozenset(("ab", "bc")), frozenset(("bc",)),
               frozenset(("de",)), frozenset(("de",)), frozenset(("unknown",))]
    for index, (cohort, keys) in enumerate(zip(tags, handles, strict=True)):
        result.append({"id": f"generated-private-row-{index}", "index": index,
                       "cohort": cohort, "keys": keys, "reject": index == len(tags) - 1})
    return result


def example_source(original, rows):
    module = SimpleNamespace(Components=original.Components)
    titles = ("Invented sender", "Invented gold", "Invented foil")
    module.fixed_candidate = lambda row, rank, words: ((titles, row["cohort"]), None)
    module.overlap_flags = lambda row, selected, exposure, old, title_key: ({"prior_id": row["reject"]}, row["keys"])

    def run(_):
        graph, accepted = original.Components(), dict.fromkeys(wrapper.COHORTS, 0)
        for row in rows:
            raw, _ = module.fixed_candidate(row, None, None)
            selected, cohort = raw
            flags, keys = module.overlap_flags(row, selected, None, None, None)
            if not any(flags.values()):
                accepted[cohort] += 1
                graph.add(keys, cohort)
        return {"study": wrapper.FIRST_STUDY, "implementation_sha256": wrapper.FIRST_DRIVER_PIN,
                "source_decision": "pre_render_balanced_capacity_stops", "protocol_sha256": sha256(b"prior protocol").hexdigest(),
                "old_reservations_sha256": sha256(b"old ledger").hexdigest(), "supplement_sha256": sha256(b"new ledger").hexdigest(),
                "no_models_run": True, "no_prompts_rendered": True, "raw_artifacts_exported": False,
                "native_post_reservation_rows": accepted, "connected_component_capacity": graph.summary()}
    module.run = run
    return module, titles


def renderer_result(row):
    reasons = ["matched_null", "gold_partial", "matched_null", "no_matched_same_article_null", "matched_null"]
    reason = reasons[row["index"]]
    render_pass, null = reason in wrapper.RENDER_PASS_REASONS, reason == "matched_null"
    return SimpleNamespace(reason=reason, render_pass=render_pass, null_pass=null,
                           gold_tokens=7 if render_pass else None, foil_tokens=8 if render_pass else None,
                           null_tokens=6 if null else None)


def test_connectivity(source, titles):
    sealed = wrapper.as_bytes(source.run(None))
    candidate, overlap = source.fixed_candidate, source.overlap_flags
    pending, full = wrapper.replay_first(source, None, sealed)
    assert source.fixed_candidate is candidate and source.overlap_flags is overlap
    assert len(pending) == 5 and all(c[1] == titles for c in pending)
    rendered_calls = []

    def renderer(tokenizer, row, shown, cohort):
        assert tokenizer == "GENERATED" and shown == titles and cohort == row["cohort"] and not row["reject"]
        rendered_calls.append(row["index"])
        return renderer_result(row)

    result = wrapper.measure(source, SimpleNamespace(qualify=renderer), "GENERATED", pending, full)
    assert not pending and rendered_calls == list(range(5))
    assert result["audited_rows_by_native_stratum"] == {"linked": 2, "unlinked": 3}
    assert result["terminal_reason_counts_by_native_stratum"]["unlinked"]["gold_partial"] == 1
    render = result["exact_mirrored_render"]
    assert render["eligible_rows"] == {"linked": 2, "unlinked": 2}
    assert render["full_admitted_connectivity_restricted_to_eligible"]["mixed"] == 2
    assert render["connectivity_recomputed_on_eligible_only"]["components"] == 3
    matched = result["exact_mirrored_render_with_matched_null"]
    assert matched["eligible_rows"] == {"linked": 1, "unlinked": 2}
    conservative = matched["full_admitted_connectivity_restricted_to_eligible"]
    induced = matched["connectivity_recomputed_on_eligible_only"]
    assert (conservative["components"], conservative["mixed"], conservative["unlinked_only"]) == (2, 1, 1)
    assert (induced["components"], induced["mixed"], induced["unlinked_only"]) == (3, 0, 2)
    failed = source.run(None) | {"unexpected_census_field": True}
    fail_with(lambda: wrapper.replay_first(source, None, wrapper.as_bytes(failed)), "byte-identically")
    assert source.fixed_candidate is candidate and source.overlap_flags is overlap
    bad = renderer_result({"index": 0})
    bad.reason = "invented-case-secret"
    fail_with(lambda: wrapper.validate_qualification(bad), "nonregistered")


def fixture_inputs(root):
    def save(name, body):
        path = root / name
        path.write_bytes(body)
        return path, sha256(body).hexdigest()
    protocol, protocol_pin = save("protocol.md", b"Invented render protocol")
    _, tokenizer_pin = save("tokenizer.json", b"Invented tokenizer")
    _, config_pin = save("tokenizer_config.json", b"Invented config")
    renderer, renderer_pin = save("renderer.py", b"Invented renderer")
    args = Namespace(protocol=protocol, protocol_sha256=protocol_pin, source_receipt=root / "source.safe.json",
                     renderer=renderer, renderer_sha256=renderer_pin, tokenizer_dir=root,
                     repo=root, train=root, dev=root, old_receipt=root, old_reservations=root,
                     supplement=root, source_protocol=root, source_driver=root, out=root / "render-capacity.safe.json")
    return args, tokenizer_pin, config_pin


def test_authenticated_order(source, root):
    args, tokenizer_pin, config_pin = fixture_inputs(root)
    sealed = wrapper.as_bytes(source.run(None))
    args.source_receipt.write_bytes(sealed)
    receipt_pin = sha256(sealed).hexdigest()
    mock_renderer = SimpleNamespace(REASONS=wrapper.REASONS, RENDER_PASS_REASONS=wrapper.RENDER_PASS_REASONS,
                                    load_tokenizer=lambda _: None, qualify=lambda tokenizer, row, titles, cohort: renderer_result(row))
    def loader(path, pin, name):
        module = source if name.endswith("first_source") else mock_renderer
        assert name not in sys.modules
        sys.modules[name] = module
        return module
    with patch.multiple(wrapper, FIRST_RECEIPT_PIN=receipt_pin, TOKENIZER_PIN=tokenizer_pin, TOKENIZER_CONFIG_PIN=config_pin), \
         patch.object(wrapper, "load_verified", side_effect=loader) as mocked:
        wrapper.write(args)
        raw = args.out.read_bytes()
        report = json.loads(raw)
        assert report["byte_identical_original_source_replay"] is True
        assert report["balanced_source_decision"] == "pre_render_balanced_capacity_stops"
        assert report["case_or_roster_exported"] is False and report["models_run"] is False
        assert stat.S_IMODE(args.out.stat().st_mode) == 0o600 and b"generated-private-row" not in raw
        assert mocked.call_count == 5
        fail_with(lambda: wrapper.write(args), "fresh aggregate")
        assert args.out.read_bytes() == raw
        args.out.unlink()
        actual_source = source.run
        with patch.object(source, "run", side_effect=lambda args: actual_source(args) | {"wrong_note": "drift"}):
            fail_with(lambda: wrapper.write(args), "byte-identically")
        assert mocked.call_count == 6, "loaded renderer helpers despite prior census mismatch"
        assert not args.out.exists()
        args.source_receipt.write_bytes(sealed + b" ")
        fail_with(lambda: wrapper.write(args), "independent commitment")
        assert mocked.call_count == 6, "opened source driver before authenticating prior receipt"


def main():
    path = Path(sys.argv[1])
    source = wrapper.load_verified(path, wrapper.FIRST_DRIVER_PIN, "_generated_original_2wiki_capacity")
    test_connectivity(example_source(source, fake_rows())[0], ("Invented sender", "Invented gold", "Invented foil"))
    with TemporaryDirectory(prefix="generated-2wiki-render-capacity-") as root:
        test_authenticated_order(example_source(source, fake_rows())[0], Path(root))
    print("Generated exact source replay, no early rendering, conservative graph and custody checks passed")


if __name__ == "__main__":
    main()
