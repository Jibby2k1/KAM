"""Generated source, graph, exact exposure and blind handoff checks."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import panel_exposure as exposure
import seal_panel as panel


class Graph:
    def __init__(self, roots, bits):
        self.parents = roots
        self.cohorts = bits

    def root(self, i):
        return self.parents[i]


def blocked(f, *args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError("invalid generated source passed")


def exact_exposures():
    raw = "Ｑuiet Café atlas: maps matter."
    assert exposure.normalized(raw) == ("quiet", "café", "atlas", "maps", "matter")
    needle = exposure.normalized(raw)
    index = exposure.ExactIndex([("full", needle), ("small", ("separate",))])
    assert index.match(("start", *needle, "end")) == {"full"}
    assert index.match(needle[:-1]) == set() and index.match((*needle[:-1], "else")) == set()
    docs = tuple(exposure.corpus_documents(BytesIO(b"here separate\n\x00\nother terminal")))
    assert docs == (("here", "separate"), ("other", "terminal"))
    assert not any(exposure.ExactIndex([("cross", ("separate", "other"))]).match(row) for row in docs)

    with TemporaryDirectory() as folder:
        corpus = Path(folder)
        pins = {}
        for domain in exposure.DOMAINS:
            content = ("noise.\n\x00\n" + (raw if domain == "wiki" else "other")).encode()
            (corpus / f"{domain}-train.bin").write_bytes(content)
            pins[domain] = sha256(content).hexdigest()
        (corpus / "manifest.json").write_bytes(panel.packed(
            {"corpus": {key + "-train": {"sha256": value} for key, value in pins.items()}}))
        previous, exposure.CORPUS_PINS = exposure.CORPUS_PINS, pins
        try:
            rows = [({"question": raw, "context": [("earlier", ["one"]), ("gold", ["two"]), ("foil", ["three"])]},
                     ("earlier", "gold", "foil"))]
            found, coverage = exposure.exact_source_matches(corpus, rows)
            assert found == {(0, "question", "wiki")} and all(item["nonempty_documents"] == 2 for item in coverage["corpora"].values()) and coverage["nonempty_pattern_count"] == 7
            (corpus / "code-train.bin").write_bytes(b"changed")
            blocked(exposure.exact_source_matches, corpus, rows)
        finally:
            exposure.CORPUS_PINS = previous

    class ToyTokenizer:
        all_special_ids = {99}

        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            return ([8] if text.startswith(" ") else []) + [ord(c) - 96 for c in text.strip()]

    matched = {0: {"visible": {"gold": "abc", "foil": "wxy", "null": "yz"}}}
    stream = np.array([0, 1, 2, 0, 1, 2, 3, 0, 24, 25, 0, 0, 0])
    plans = {731201: (np.array([0, 4, 8]),)}
    hits, coverage = exposure.exact_rendered_sentence_matches(ToyTokenizer(), matched, (stream,), plans, 4, ("wiki",))
    assert hits == {(0, "gold", 731201, "wiki")}
    assert coverage == {"row_role_coverage": 3, "unique_variants_per_row_role_summed": 6, "issued_windows_scanned": 3}

    # A complete word sequence spanning issued windows does not count.
    no_hit, _ = exposure.exact_rendered_sentence_matches(
        ToyTokenizer(), {0: {"visible": {"gold": "abc"}}}, (np.array([0, 1, 2, 3]),),
        {731201: (np.array([0, 2]),)}, 2, ("wiki",))
    assert not no_hit


def component_and_wire():
    labels = ["unlinked", "unlinked", "linked", "unlinked", "unlinked", "unlinked", "linked", "linked", "unlinked"]
    roots = [0, 0, 2, 2, 4, 4, 6, 7, 8]
    graph = Graph(roots, [2, 2, 3, 2, 2, 2, 1, 1, 2])
    rows = [({"id": f"invented-{i}"}, (), label, ()) for i, label in enumerate(labels)]
    shape = {"words": (tuple(range(31)), tuple(range(1, 33))),
             "masks": {role: (tuple(range(4 * i, 4 * (i + 1))), tuple(range(4 * i + 1, 4 * (i + 1) + 1)))
                       for i, role in enumerate(panel.SPANS)}}
    # Original mixed root 2 has only a linked member left. Exposed row 5 has no
    # null render itself and blocks root 4. The exact-token diagnostic hits root 8.
    matched = {i: shape for i in (0, 1, 2, 4, 6, 7, 8)}
    normal, token = {(5, "question", "wiki")}, {(8, "foil", 731201, "code")}
    selection = min((0, 1), key=lambda i: panel.stamp((panel.SELECT_SALT + f"invented-{i}").encode()))
    strict, capacity = panel.components(rows, graph, matched, normal, token, panel.WHOLLY_NORMALIZED_ONLY)
    assert strict == {0: selection, 6: 6, 7: 7, 8: 8}
    assert capacity["pure_components_before_audit"] == {"linked": 2, "unlinked": 3}
    assert capacity["pure_components_after_audit"] == {"linked": 2, "unlinked": 2}
    assert capacity["row_exclusions"] == {"exposed_rows": 1, "mixed_rows": 1}
    strict, _ = panel.components(rows, graph, matched, normal, token, panel.WHOLLY_NORMALIZED_AND_ISSUED)
    assert strict == {0: selection, 6: 6, 7: 7}
    data = rows, graph, matched, normal, token
    secret = bytes(range(32))
    views, roles, _ = panel.materialize(data, secret, panel.WHOLLY_NORMALIZED_ONLY, "p", "s")
    duplicate, duplicate_key, _ = panel.materialize(data, secret, panel.WHOLLY_NORMALIZED_ONLY, "p", "s")
    bound = panel.candidate_commitment(secret, *data)
    assert bound == panel.candidate_commitment(secret, *data)
    assert bound != panel.candidate_commitment(secret[::-1], *data)
    assert bound != panel.candidate_commitment(secret, rows, graph, matched, normal, set())
    assert panel.packed(views) == panel.packed(duplicate) and panel.packed(roles) == panel.packed(duplicate_key)
    assert roles["wire_sha256"] == panel.stamp(panel.packed(views))
    assert Counter(row["cohort"] for row in roles["rows"]) == {"linked": 2, "unlinked": 2}
    assert "invented-" not in panel.packed(views).decode() and "gold_option" not in panel.packed(views).decode()
    assert all(set(row) == {"id", "presentations"} for row in views["rows"])
    for worker, owner in zip(views["rows"], roles["rows"], strict=True):
        assert worker["id"] == owner["id"]
        for ids, truth in zip(worker["presentations"], owner["orders"], strict=True):
            index = truth["gold_option"]
            assert ids == shape["words"][index]
            assert all(truth["mask"][span] == shape["masks"][span][index] for span in panel.SPANS)

    malformed = rows.copy()
    malformed[5] = malformed[0]
    blocked(panel.components, malformed, graph, matched, normal, token, panel.WHOLLY_NORMALIZED_ONLY)


def archive_sizing():
    archive = {"case_records_exported": False, "held_input_opened": False, "new_inference_run": False,
               "independent_null_replicas_exact": True, "original_archive_margin_words_exact": True,
               "variance_and_planning": {"by_cohort": {"unlinked": {"empirical_family_sd": .002, "families": 70}}}}
    sizes = panel.required_families(archive)
    assert sizes["required_unlinked"] == 8
    assert sizes["families_by_target_pp"]["0.25"] == {"nominal": 6, "inflated": 8}
    archive["held_input_opened"] = True
    blocked(panel.required_families, archive)


def native_projection(renderer, repo, directory):
    runner = renderer.with_name("run_render_capacity.py")
    package_scripts = repo / "scripts/replay_inputs/live_token_even_route"
    with ExitStack() as cleanup:
        baseline = panel.module("fit_fixture_runner", runner, panel.pinned(runner, panel.RENDER_RUNNER_PIN))
        cleanup.callback(sys.modules.pop, "fit_fixture_runner")
        for helper, digest in baseline.RENDER_HELPERS.items():
            folder = renderer.parent if helper == "development_spans" else package_scripts
            name = folder / (helper + ".py")
            panel.module(helper, name, panel.pinned(name, digest))
            cleanup.callback(sys.modules.pop, helper)

        native = panel.pinned(renderer, panel.NATIVE_RENDERER_PIN)
        original = panel.module("render_null", renderer, native)
        cleanup.callback(sys.modules.pop, "render_null")
        private = panel.module("fixture_projection", renderer, panel.projection(native))
        cleanup.callback(sys.modules.pop, "fixture_projection")
        sys.path.insert(0, str(renderer.parent))
        cleanup.callback(sys.path.pop, 0)
        from fixture_render_null import TITLES, invented
        tokenizer = original.load_tokenizer(directory)
        for case, cohort in ((invented(), "linked"), (invented(gold=("Cedar.",)), "linked")):
            payload = {}
            plain = original.qualify(tokenizer, case, TITLES, cohort)
            projected = private.qualify(tokenizer, case, TITLES, cohort, payload)
            assert vars(plain) == vars(projected)
            checked = panel.check_geometry(plain, payload)
            if plain.null_pass:
                assert set(checked["masks"]) == set(panel.SPANS)
                tampered = {**payload, "null": payload["gold"]}
                blocked(panel.check_geometry, plain, tampered)
            else:
                assert checked is None


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--native", nargs=3, type=Path, metavar=("RENDERER", "REPO", "TOKENIZER"))
    args = cli.parse_args()
    exact_exposures()
    component_and_wire()
    archive_sizing()
    if args.native:
        native_projection(*args.native)
    print("Generated exposure, span, component and label-blind contract checks passed.")


if __name__ == "__main__":
    main()
