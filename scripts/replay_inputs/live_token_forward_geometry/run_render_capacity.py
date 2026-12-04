"""Replay the sealed 2Wiki source census before counting render and null eligibility."""

from argparse import ArgumentParser, Namespace
from collections import Counter, deque
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import NamedTemporaryFile
from types import ModuleType


STUDY = "kam-2wiki-forward-natural-mix-render-capacity-v1"
FIRST_STUDY = "kam-2wiki-forward-source-capacity-v1"
FIRST_RECEIPT_PIN = "3c780b8abee53f7f61cc18731c2f0f2f844d97340b9704608e35d88d67f8626c"
FIRST_DRIVER_PIN = "c06f3d0a499b96faf55b0caa5e943d7b26d089253afcb4f4a0601aa79e640778"
TOKENIZER_PIN = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG_PIN = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
RENDER_HELPERS = {
    "tag_hotpot_evidence": "a1fc4d80a81b1585675bc6665aa6b1fa033433b660c68fd5fde89c6c83d506ca",
    "qualify_evidence_token_masks": "30590bc27e4243b3fc322f549cc83245a972eafebdac113d209a385cebf3fa27",
    "development_spans": "65a58138dba5b9066813350de18449f683ec7e2468c5a4391e35e647f97568e2",
}
HEX = re.compile(r"[0-9a-f]{64}\Z")
COHORTS = ("linked", "unlinked")
RENDER_PASS_REASONS = frozenset({"no_matched_same_article_null", "matched_null"})
REASONS = RENDER_PASS_REASONS | {
    "earlier_provenance_unaligned", "missing_visible_bridge_link", "missing_visible_linked_foil_link",
    "gold_no_answer_annotation", "foil_no_lexical_sentence", "foil_answer_alias",
    *(f"{role}_{status}" for role in ("gold", "foil")
      for status in ("empty", "unaligned", "partial", "truncated", "mirror_mismatch", "too_few_tokens")),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def as_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def pinned(path, digest):
    require(type(digest) is str and HEX.fullmatch(digest) is not None, "an independent SHA-256 is required")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        require(stat.S_ISREG(os.fstat(handle.fileno()).st_mode), "a pinned input is not an ordinary file")
        raw = handle.read()
    require(sha256(raw).hexdigest() == digest, "a source, renderer or protocol failed its independent commitment")
    return raw


def load_verified(path, digest, name):
    source = pinned(path, digest)
    require(name not in sys.modules, "the private driver module is already loaded")
    module = ModuleType(name)
    module.__file__ = str(path.resolve())
    sys.modules[name] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def replay_first(source, args, sealed):
    """Capture exact admissions from the isolated, unedited original source logic."""
    original_candidate, original_overlap = source.fixed_candidate, source.overlap_flags
    admitted, full_graph = deque(), source.Components()
    pending = None

    def candidate_with_capture(row, rank, words):
        nonlocal pending
        require(pending is None, "the first selector did not complete its previous overlap check")
        candidate, why = original_candidate(row, rank, words)
        if candidate is not None:
            pending = (row, *candidate)
        return candidate, why

    def overlap_with_capture(row, selected, exposure, old, title_key):
        nonlocal pending
        require(pending is not None and pending[0] is row and pending[1] == selected and pending[2] in COHORTS,
                "the first selector did not send its fixed candidate unchanged to exposure checking")
        flags, keys = original_overlap(row, selected, exposure, old, title_key)
        if not any(flags.values()):
            full_graph.add(keys, pending[2])
            admitted.append((*pending, keys))
        pending = None
        return flags, keys

    source.fixed_candidate, source.overlap_flags = candidate_with_capture, overlap_with_capture
    try:
        replayed = source.run(args)
    finally:
        source.fixed_candidate, source.overlap_flags = original_candidate, original_overlap
    require(pending is None and as_bytes(replayed) == sealed, "the original source census did not replay byte-identically")
    counts = Counter(candidate[2] for candidate in admitted)
    require({cohort: counts[cohort] for cohort in COHORTS} == replayed["native_post_reservation_rows"]
            and full_graph.summary() == replayed["connected_component_capacity"],
            "captured source admissions differ from the exact previously counted population")
    return admitted, full_graph


def surviving_components(connected_bits):
    counts = Counter(connected_bits.values())
    linked, unlinked, mixed = (counts[bit] for bit in (1, 2, 3))
    total = linked + unlinked + mixed
    return {"components": total, "linked_only": linked, "unlinked_only": unlinked, "mixed": mixed,
            "linked_capacity_alone": linked + mixed, "unlinked_capacity_alone": unlinked + mixed,
            "max_equal_per_stratum": min(linked + mixed, unlinked + mixed, total // 2),
            "key_types": ["normalized_displayed_title", "normalized_displayed_body", "normalized_question"]}


class Eligibility:
    def __init__(self, source, full_graph):
        self.full = full_graph
        self.induced = source.Components()
        self.counts = dict.fromkeys(COHORTS, 0)
        self.eligible_bits_by_original_component = {}

    def add(self, index, cohort, keys):
        self.counts[cohort] += 1
        self.induced.add(keys, cohort)
        component = self.full.root(index)
        bit = 1 if cohort == "linked" else 2
        self.eligible_bits_by_original_component[component] = self.eligible_bits_by_original_component.get(component, 0) | bit

    def summary(self):
        conservative = surviving_components(self.eligible_bits_by_original_component)
        induced = self.induced.summary()
        for field in ("components", "linked_capacity_alone", "unlinked_capacity_alone", "max_equal_per_stratum"):
            require(conservative[field] <= induced[field], "eligible-only connectivity was tighter than full connectivity")
        require(all(conservative[f"{cohort}_capacity_alone"] <= self.counts[cohort] for cohort in COHORTS),
                "eligible component capacity exceeds eligible rows")
        return {"eligible_rows": self.counts, "full_admitted_connectivity_restricted_to_eligible": conservative,
                "connectivity_recomputed_on_eligible_only": induced}


def validate_qualification(qualified):
    reason = qualified.reason
    require(type(qualified.render_pass) is bool and type(qualified.null_pass) is bool
            and type(reason) is str and reason in REASONS
            and qualified.render_pass is (reason in RENDER_PASS_REASONS) and qualified.null_pass is (reason == "matched_null"),
            "renderer returned a nonregistered pass/reason combination")
    for count in (qualified.gold_tokens, qualified.foil_tokens, qualified.null_tokens):
        require(count is None or type(count) is int and count >= 0, "renderer returned an invalid span token count")
    if qualified.render_pass:
        require(all(type(count) is int and count >= 4 for count in (qualified.gold_tokens, qualified.foil_tokens)),
                "a rendered candidate has fewer than four usable gold or foil keys")
    if qualified.null_pass:
        require(type(qualified.null_tokens) is int and qualified.null_tokens >= 4,
                "a matched null has fewer than four usable keys")


def measure(source, renderer, tokenizer, admitted, full_graph):
    counts = {cohort: Counter(dict.fromkeys(sorted(REASONS), 0)) for cohort in COHORTS}
    rendered, matched = Eligibility(source, full_graph), Eligibility(source, full_graph)
    index = 0
    while admitted:
        row, titles, cohort, keys = admitted.popleft()
        qualified = renderer.qualify(tokenizer, row, titles, cohort)
        validate_qualification(qualified)
        counts[cohort][qualified.reason] += 1
        if qualified.render_pass:
            rendered.add(index, cohort, keys)
        if qualified.null_pass:
            matched.add(index, cohort, keys)
        index += 1
        del row, titles, qualified, keys
    require(index == len(full_graph.parents), "not all of the exact source-admitted rows were audited")
    return {"audited_rows_by_native_stratum": {cohort: counts[cohort].total() for cohort in COHORTS},
            "terminal_reason_counts_by_native_stratum": {cohort: dict(counts[cohort]) for cohort in COHORTS},
            "exact_mirrored_render": rendered.summary(), "exact_mirrored_render_with_matched_null": matched.summary()}


def run(args):
    require(bool(pinned(args.protocol, args.protocol_sha256).strip()), "owner-approved render protocol is empty")
    sealed = pinned(args.source_receipt, FIRST_RECEIPT_PIN)
    previous = json.loads(sealed)
    require(previous["study"] == FIRST_STUDY and previous["implementation_sha256"] == FIRST_DRIVER_PIN
            and previous["source_decision"] == "pre_render_balanced_capacity_stops"
            and previous["no_models_run"] is True and previous["no_prompts_rendered"] is True
            and previous["raw_artifacts_exported"] is False,
            "the sealed original receipt does not admit this separate natural-mix capacity audit")
    source_name, renderer_name = "_kam_2wiki_render_first_source", "_kam_2wiki_render_native_null"
    source = load_verified(args.source_driver, FIRST_DRIVER_PIN, source_name)
    try:
        first_args = Namespace(repo=args.repo, train=args.train, dev=args.dev, old_receipt=args.old_receipt,
                               old_reservations=args.old_reservations, supplement=args.supplement, protocol=args.source_protocol,
                               protocol_sha256=previous["protocol_sha256"], old_reservations_sha256=previous["old_reservations_sha256"],
                               supplement_sha256=previous["supplement_sha256"])
        admitted, full_graph = replay_first(source, first_args, sealed)
        with ExitStack() as imports:
            existing = args.repo / "scripts" / "replay_inputs" / "live_token_even_route"
            for helper, digest in RENDER_HELPERS.items():
                folder = args.renderer.parent if helper == "development_spans" else existing
                load_verified(folder / (helper + ".py"), digest, helper)
                imports.callback(sys.modules.pop, helper)
            renderer = load_verified(args.renderer, args.renderer_sha256, renderer_name)
            imports.callback(sys.modules.pop, renderer_name)
            require(renderer.REASONS == REASONS and renderer.RENDER_PASS_REASONS == RENDER_PASS_REASONS,
                    "the pinned renderer does not declare the registered capacity status schema")
            pinned(args.tokenizer_dir / "tokenizer.json", TOKENIZER_PIN)
            pinned(args.tokenizer_dir / "tokenizer_config.json", TOKENIZER_CONFIG_PIN)
            result = measure(source, renderer, renderer.load_tokenizer(args.tokenizer_dir), admitted, full_graph)
    finally:
        del sys.modules[source_name]
    require(result["audited_rows_by_native_stratum"] == previous["native_post_reservation_rows"],
            "the render audit did not cover the complete fixed source-admitted population")
    return {"study": STUDY, "scope": "owner-only natural-mix source capacity, publisher train",
            "source_receipt_sha256": FIRST_RECEIPT_PIN, "source_driver_sha256": FIRST_DRIVER_PIN,
            "byte_identical_original_source_replay": True, "balanced_source_decision": previous["source_decision"],
            "original_source_component_capacity": previous["connected_component_capacity"],
            "protocol_sha256": args.protocol_sha256, "renderer_sha256": args.renderer_sha256,
            "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "renderer_helper_sha256": RENDER_HELPERS,
            "tokenizer_sha256": TOKENIZER_PIN, "tokenizer_config_sha256": TOKENIZER_CONFIG_PIN,
            "case_or_roster_exported": False, "models_run": False, **result}


def write(args):
    info = args.out.parent.lstat()
    require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
            and info.st_uid == os.geteuid() and not args.out.exists() and not args.out.is_symlink(),
            "use a fresh aggregate path in a separate owner-owned mode-0700 directory")
    result = run(args)
    with NamedTemporaryFile(prefix=".2wiki-render-capacity-", dir=args.out.parent) as draft:
        draft.write(as_bytes(result))
        draft.flush()
        os.link(draft.name, args.out)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("source-driver", "source-receipt", "source-protocol", "repo", "train", "dev", "old-receipt",
                "old-reservations", "supplement", "renderer", "tokenizer-dir", "protocol", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("renderer-sha256", "protocol-sha256"):
        parser.add_argument(f"--{key}", required=True)
    write(parser.parse_args())


if __name__ == "__main__":
    main()
