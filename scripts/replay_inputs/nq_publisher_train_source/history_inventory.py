"""Authenticate and project the 13 public NQ role commitments, with no scores."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from source_components import Key, Reservation, article_keys, canonical_id, require


# These are independent prior role commitments, not input-body hashes.
REGISTRY = {
    "nq-blind-manifest.json": ("blind_relocation", "62b60c89001c250d729451f3e536457e4364834264d225ced848663dd6153a27", 48),
    "nq-cached-readers-manifest.json": ("cached_readers", "550f85bfac923c86fb21a2013c855df0a962ff573ff33c6688f63df0a8c5801a", 96),
    "nq-full-context-calibration-manifest.json": ("full_calibration", "1467b25a5c118b24da2a365b269fb57a53290de008bd69bcbaf0f1147f6318a1", 144),
    "nq-full-context-transfer-manifest.json": ("full_test", "f16148a59640e3ee6006859fa18b1e7863835ee0aa170a1fd1c96f5b86b49efb", 192),
    "nq-native-calibration-manifest.json": ("native_calibration", "52e361799c201117d296a8852e9f1a8d2e08f6d743748f17433719ecbd6f9a17", 200),
    "nq-native-layout-manifest.json": ("native_layout", "52c504a5af3b7b04bc9e7537c53c8232b1347982319624c3590fb5548b904865", 128),
    "nq-native-test-manifest.json": ("native_test", "bb83506ce6ad9b239df8434ccdf932c5be8630254e3409713b909121c30e1f14", 192),
    "nq-position-anchor-manifest.json": ("position_anchors", "5cedf62f2e83f110322298f37ee4159bdd6f5653f48ed27d0e201b4e76dcb889", 36),
    "nq-question-prior-manifest.json": ("question_prior", "ba82b5826bed60f658d39bd5998335eaec8c290ec4571dd071806aaba5d205fb", 336),
    "nq-question-window-manifest.json": ("question_windows", "ee29d5230dccc8d99daf6746b5aef55bdd5b27fbe43b64b8442ba264413053d0", 128),
    "nq-wide-probe-manifest.json": ("wide_probe_with_upstream_and_later_derivatives", "4878417ac51bc677b4aaf72cf092c202d38d4b5f7e9bc7b04b5fa1c9b598dd80", 56),
    "nq-witness-edit-manifest.json": ("witness_edits", "e5f311e267481f6ac7d11b7cf51b4eac540c7f1880f476da3ff1988370813e5d", 24),
    "nq-witness-relocation-manifest.json": ("witness_relocation", "680b5094473d62fb9cf4169c3e3c5cc8b5820a4a7264bb89b416c07a32ed3099", 48),
}

BASE = ("full_calibration", "full_test", "blind_relocation", "witness_relocation", "wide_probe_with_upstream_and_later_derivatives")
NATIVE = ("native_calibration", "native_test")
PAIR_ROLES = frozenset((*NATIVE, "full_calibration", "full_test", "cached_readers", "native_layout", "question_windows"))


def manifest_rows(record, role):
    if role == "question_prior":
        panels = record["panels"]
        require(set(panels) == {"calibration", "test"}, "question-prior manifest panels changed")
        return [row for name in ("calibration", "test") for row in panels[name]]
    if role in PAIR_ROLES:
        slot = "cases" if role == "cached_readers" else "pairs"
        return [pair[name] for pair in record[slot] for name in ("supported", "unanswerable")]
    return record["cases"]


def get_keys(row):
    keys = {Key("nq_id", canonical_id(row["id"]))}
    for name, kind in (("title_sha256", "legacy_title"), ("question_sha256", "legacy_query_words"),
                       ("input_sha256", "legacy_input_tokens"), ("original_sha256", "legacy_input_tokens")):
        if name in row:
            keys.add(Key(kind, row[name]))
    # question_prior.token_sha256 describes the prompt without the article.
    return frozenset(keys)


def trusted_reservations(directory):
    roles, by_id, metadata = defaultdict(list), defaultdict(set), {}
    for basename, (role, pin, expected) in REGISTRY.items():
        payload = (directory / basename).read_bytes()
        require(sha256(payload).hexdigest() == pin, "an archived NQ role manifest failed its exact SHA-256")
        rows = manifest_rows(json.loads(payload), role)
        require(len(rows) == expected, "an archived NQ manifest role count changed")
        metas = []
        for row in rows:
            keys = get_keys(row)
            identity = canonical_id(row["id"])
            by_id[identity].update(keys)
            roles[role].append(Reservation(role, keys))
            metas.append(keys)
        metadata[role] = {"manifest": basename, "sha256": pin, "rows": len(rows), "distinct_by_key": coverage(metas)}
    base_ids = {key.value for role in BASE for row in roles[role] for key in row.keys if key.namespace == "nq_id"}
    native_ids = {key.value for role in NATIVE for row in roles[role] for key in row.keys if key.namespace == "nq_id"}
    require((len(base_ids), len(native_ids), len(by_id)) == (488, 392, 880) and not base_ids & native_ids
            and set(by_id) == base_ids | native_ids, "the 488/392 historical NQ union no longer reproduces")
    for keys in by_id.values():
        require({key.namespace for key in keys} == {"nq_id", "legacy_title", "legacy_query_words", "legacy_input_tokens"}
                and len(keys) == 4, "the original roles disagree on a publisher article or omit its legacy identities")
    findings = {"roles": metadata, "base_distinct_ids": len(base_ids), "later_native_distinct_ids": len(native_ids),
                "unique_by_key": coverage(by_id.values()), "counts_only": True,
                "whole_historical_bodies_joined": 0, "historical_witnesses_joined": 0}
    return tuple(entry for entries in roles.values() for entry in entries), dict(by_id), findings


def coverage(groups):
    result = defaultdict(set)
    for keys in groups:
        for key in keys:
            result[key.namespace].add(key.value)
    return {name: len(values) for name, values in sorted(result.items())}


def bind_recovered_row(row, anchors, *, role, answer_free_fields):
    """Tie a source-authenticated historic projection back to its immutable public keys.

    The caller has already checked the source member SHA and extracted an entire
    model-visible body from the registered representation. No annotation answers
    or outcomes are used here. Failed raw joins leave the archived keys usable.
    """
    identity = canonical_id(row)
    require(Key("nq_id", identity) in anchors, "publisher row is outside the committed historic roster")
    verified = article_keys(publisher_id=identity, **answer_free_fields)
    for kind in ("legacy_title", "legacy_query_words"):
        expected = {key for key in anchors if key.namespace == kind}
        reproduced = {key for key in verified if key.namespace == kind}
        require(not expected or len(expected) == 1 and expected == reproduced,
                "historic source identity did not reproduce its title or question commitment")
    return Reservation(role, verified | frozenset(anchors))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, required=True)
    args = cli.parse_args()
    _, _, report = trusted_reservations(args.directory)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
