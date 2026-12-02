"""E437 MultiRC source projection and separate label-free E419 token stage."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import hmac
from io import BytesIO
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
E435_CODE = "ec329addee9f8b1be8f6bee135e2f63118e8a12fd709d252e1bfe71be27c6047"
if sha256((HERE / "e435_source.py").read_bytes()).hexdigest() != E435_CODE:
    raise RuntimeError("E437 parent source code identity")
import e435_source as parent


STUDY = "kam-multirc-owner-blind-e437-v1"
PROTOCOL = "a8aa526a71f5f600cb52544454a1893a4f532bba8b85e66f80d0da17ddf87ceb"
CENSUS = "4ee9b55c00b3403edc5dce545a7440140f23206b396a92499e796001b920718c"
E435_STAGE = "bf8492c0acd128b36b45ef5b6e444f11fd9cf35c1ece007d1e1c5b0049d11214"
E5_TOKENIZER = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
E5_REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
E5_POLICY = "38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4"
SCOPES = {"fit": (297, 2466), "tuning": (95, 779),
          "official-development": (54, 108), "official-test": (79, 158)}
HELD = {"official-development": "val", "official-test": "test"}
LABEL_STUDY = "kam-multirc-owner-support-ordinals-e437-v1"
ENCODER_SOURCE = "3d93016444e279aeb4e2a6f7d347abf4f7c2606c83a6b131292b51561a70fa3e"
E5_LOCK = "23b011c841d0802e32fe7e07ab23af60b02c6c8556321540ed9ba96eaecb787d"
ENCODER_FILES = {"e419/E5_LOCK.json": E5_LOCK, "e419/LONG_INPUT_POLICY.md": E5_POLICY,
                 "e419/embed_finqa_e5.py": ENCODER_SOURCE}
STAGE_FILES = {"PROSPECTIVE_E437.md", "handoff_e437.py", "e435_source.py", "fixture_e437.py",
               "README.md", "GENERATED_E437.safe.json"} | set(ENCODER_FILES)
need, encode, digest = parent.need, parent.encode, parent.digest


def verify_stage(pin):
    raw = parent.read(HERE / "E437_STAGE.sha256", pin, 4096)
    members = {}
    for line in raw.decode("ascii").splitlines():
        item = line.split("  ", 1)
        need(len(item) == 2 and parent.pin(item[0]) and item[1] in STAGE_FILES and item[1] not in members,
             "handoff-stage-member")
        members[item[1]] = item[0]
    need(set(members) == STAGE_FILES and members["PROSPECTIVE_E437.md"] == PROTOCOL
         and members["e435_source.py"] == E435_CODE
         and all(members[k] == v for k,v in ENCODER_FILES.items()), "handoff-stage-source-binding")
    for name, sha in members.items():
        parent.read(HERE / name, sha, 192 * 1024)


def source_replay(archive, census):
    raw_safe = parent.read(census, CENSUS, 192 * 1024)
    historical = parent.strict_json(raw_safe)
    need(historical["study"] == parent.STUDY and historical["stage_sha256"] == E435_STAGE
         and historical["publisher_archive_sha256"] == parent.ARCHIVE and historical["count_only"] is True
         and historical["qualification"]["decisions"]["pure_test_at_least_80_document_components"] is False,
         "exact-e435-result-scope")
    raw = parent.read(archive, parent.ARCHIVE, parent.ARCHIVE_BYTES, private=True)
    need(len(raw) == parent.ARCHIVE_BYTES, "exact-e435-archive-size")
    d, a, meta = parent.regular_archive(raw)
    recomputed = parent.qualify(d, a)
    need(recomputed == historical["qualification"] and meta == historical["archive_metadata"],
         "independent-full-e435-census-replay")
    return d, a, recomputed


def select_roles(doc_bytes, annotations, aggregate, expected=parent.ROLES, scopes=SCOPES):
    docs = {name: parent.document(blob) for name, blob in doc_bytes.items()}
    options = {role: parent.parse_options(annotations[role], expected[role][0], docs)[0] for role in parent.ROLES}
    groups, links = parent.components(options, docs)
    raw_role = {a: b for b, a in HELD.items()}
    roles, held = defaultdict(list), defaultdict(list)
    pure_counts = Counter()
    for group in groups:
        children = set(r for r, d in group)
        if len(children) != 1:
            continue
        publication, = children
        pure_counts[publication] += 1
        eligible_docs = []
        for node in group:
            doc_id = node[1]
            queries = []
            for option_set in options[publication][doc_id].values():
                parsed, _ = parent.collapse(option_set, doc_id, docs[doc_id])
                if parsed is not None:
                    queries.append(parsed)
            if queries:
                eligible_docs.append((node, queries))
        if publication == "train":
            schedule = [(node, docs[node[1]].raw_key, docs[node[1]].normalized_key) for node in group]
            select = parent.scoped_hash("fit-tuning-allocation", schedule)
            dest = "tuning" if int(select[-2:], 16) < 64 else "fit"
            for node, queries in eligible_docs:
                sorted_queries = sorted(queries, key=lambda q: (parent.scoped_hash("question", q.wording), q.wording))
                roles[dest].append((node, select, docs[node[1]], sorted_queries))
        else:
            paired = [(node, pair) for node, q in eligible_docs if (pair := parent.one_twin(q)) is not None]
            if paired:
                node, pair = min(paired, key=lambda a: (parent.scoped_hash("within-role-document", a[0]), a[0]))
                group_id = parent.scoped_hash("e437-held-source-group", group)
                held[publication].append((node, pair))
                roles[raw_role[publication]].append((node, group_id, docs[node[1]], pair))
    for role in SCOPES:
        active = roles[role]
        n_queries = sum(len(x[3]) for x in active)
        n_groups = len({x[1] for x in active})
        need((n_groups, n_queries) == scopes[role], "e437-frozen-exact-role-count")
        if role in HELD:
            pub = HELD[role]
            need(parent.support_summary(held[pub], docs) == aggregate["pure_role_pair_counts_after_component_filter"][pub],
                 "e437-exact-e435-held-geometry")
        else:
            x = aggregate["fit_and_tuning_from_pure_train_only"][role]
            need((n_groups, n_queries) == (x.get("components_with_any_clean_query", 0), x.get("clean_query_count", 0)),
                 "e437-exact-e435-train-geometry")
    if scopes == SCOPES:
        need(not links and pure_counts == {"train": 399, "val": 56, "test": 83}
             and len(held["test"]) == 79 and len(held["val"]) == 54,
             "e437-independent-publisher-components")
    return roles


def opaque(nonce, tag, value):
    return hmac.digest(nonce, encode([STUDY, tag, value]), "sha256").hex()


def role_material(role, selected, nonce):
    rows, docs, twin_joins = [], [], []
    for node, group, original_doc, good_questions in selected:
        did = opaque(nonce, "doc", [role, node])
        gid = opaque(nonce, "component", group)
        questions = [q.wording for q in good_questions]
        source_candidates = original_doc.sentences
        element = {"document": did, "sentences": source_candidates, "questions": questions}
        docs.append(element)
        span = []
        for q in good_questions:
            local = len(rows)
            support = sorted(q.support_sentences)
            need(support and 0 <= support[0] and support[-1] < len(source_candidates),
                 "verified-support-in-frozen-inventory")
            rows.append({"ordinal": local, "component": gid, "support_ordinals": support})
            span.append(local)
        if role in HELD:
            need(len(span) == 2, "held-exact-two-questions")
            twin_joins.append({"document": did, "component": gid, "question_ordinals": span,
                               "candidate_width": len(source_candidates)})
    blind = encode({"study": STUDY, "role": role, "documents": docs})
    labels = b"".join(encode(item) for item in rows)
    shapes = {"documents": len(docs), "components": len({row["component"] for row in rows}),
              "questions": len(rows), "candidate_instances": sum(len(x["sentences"]) * len(x["questions"]) for x in docs),
              "twins": len(twin_joins), "blind_sha256": digest(blind)}
    twin_key = encode({"study": LABEL_STUDY, "role": role, "blind_sha256": digest(blind),
                       "labels_sha256": digest(labels), "twins": twin_joins}) if role in HELD else None
    return blind, labels, twin_key, shapes


def write_part(path, raw):
    fd = os.open(path, os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def role_products(roles, nonce):
    private, shapes, key_pins = {}, {}, {}
    for role in SCOPES:
        blind, labels, twin, shape = role_material(role, roles[role], nonce)
        private[f"blind-roles/{role}/reader.private.json"] = blind
        private[f"support-roles/{role}/role-labels.private.jsonl"] = labels
        info = {"study": LABEL_STUDY, "role": role, "blind_input_sha256": digest(blind),
                "labels_sha256": digest(labels), "questions": shape["questions"], "components": shape["components"]}
        private[f"support-roles/{role}/owner-labels.safe.json"] = encode(info)
        key_pins[role] = {"support_receipt_sha256": digest(encode(info))}
        if twin is not None:
            private[f"twin-roles/{role}/role-twins.private.json"] = twin
            key_pins[role]["held_twin_key_sha256"] = digest(twin)
        shapes[role] = shape
    groups_seen = set()
    for role in SCOPES:
        original_groups = {row[1] for row in roles[role]}
        need(groups_seen.isdisjoint(original_groups), "held-source-role-disjoint-census")
        groups_seen.update(original_groups)
    return private, shapes, key_pins


def write_tree(path, files):
    need(path.is_absolute() and path.parent == path.parent.resolve() and not path.exists() and not path.is_symlink(),
         "fresh-owner-output-tree")
    tmp = Path(tempfile.mkdtemp(dir=path.parent, prefix=".multirc-e437-"))
    try:
        for name, raw in files.items():
            out = tmp / name
            out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            # Intermediate parents created by pathlib may have broader default permissions.
            intermediate = out.parent
            while intermediate != tmp:
                intermediate.chmod(0o700)
                intermediate = intermediate.parent
            write_part(out, raw)
        need(not path.exists() and not path.is_symlink(), "fresh-owner-output-tree")
        tmp.rename(path)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def tokenizer(path):
    from tokenizers import Tokenizer
    raw = parent.read(path, E5_TOKENIZER, 12 * 1024**2)
    t = Tokenizer.from_str(raw.decode("utf-8"))
    t.no_truncation()
    t.no_padding()
    need(t.token_to_id("[PAD]") == 0 and t.token_to_id("[CLS]") == 101
         and t.token_to_id("[SEP]") == 102 and t.get_vocab_size() == 30522, "exact-e5-tokenizer-boundary")
    return t


def token_arrays(t, neutral, role, shape):
    need(type(neutral) is dict and set(neutral) == {"study", "role", "documents"}
         and neutral["study"] == STUDY and neutral["role"] == role
         and type(neutral["documents"]) is list and len(neutral["documents"]) == shape["documents"],
         "held-label-free-neutral-envelope")
    cache = {"query": {}, "passage": {}}
    roster = {"query": {}, "passage": {}}
    prefixes = {k: tuple(t.encode(f"{k}: ", add_special_tokens=False).ids) for k in cache}
    need(all(len(pref) == 2 for pref in prefixes.values()), "frozen-prefix-width")

    def ref(mode, text):
        if text not in cache[mode]:
            ids = tuple(t.encode(f"{mode}: {text}").ids)
            need(4 <= len(ids) <= 8192 and ids[0] == 101 and ids[-1] == 102 and ids[1:3] == prefixes[mode]
                 and all(0 < i < 30522 for i in ids), "original-candidate-exact-token-budget")
            cache[mode][text] = roster[mode].setdefault(ids, len(roster[mode]))
        return cache[mode][text]

    ids_seen, qref, kref, offsets = set(), [], [], [0]
    for doc in neutral["documents"]:
        need(type(doc) is dict and set(doc) == {"document", "sentences", "questions"}
             and parent.pin(doc["document"]) and doc["document"] not in ids_seen
             and all(type(doc[n]) is list and doc[n] and all(type(x) is str and x.strip() for x in doc[n])
                     for n in ("sentences", "questions")), "label-free-fixed-candidate-row")
        ids_seen.add(doc["document"])
        need(role not in HELD or len(doc["questions"]) == 2, "held-neutral-two-questions")
        inventory = [ref("passage", sentence) for sentence in doc["sentences"]]
        for question in doc["questions"]:
            qref.append(ref("query", question))
            kref.extend(inventory)
            offsets.append(len(kref))
    need(len(qref) == shape["questions"] and len(kref) == shape["candidate_instances"],
         "frozen-real-occurrence-geometry")
    qs, ks = tuple(roster["query"]), tuple(roster["passage"])

    def flatten(rows):
        return np.r_[np.int64(0), np.cumsum(list(map(len, rows)), dtype=np.int64)], np.asarray(
            [token for seq in rows for token in seq], dtype=np.int32)

    qoff, qt = flatten(qs)
    koff, kt = flatten(ks)
    arrays = {"query_sequence_indptr": qoff, "query_tokens": qt, "query_reference": np.asarray(qref, np.int32),
              "candidate_sequence_indptr": koff, "candidate_tokens": kt, "candidate_reference": np.asarray(kref, np.int32),
              "candidate_kind": np.zeros(len(kref), np.uint8), "candidate_indptr": np.asarray(offsets, np.int64)}
    note = {"questions": len(qref), "candidate_instances": len(kref), "table_rows": 0,
            "unique_query_tokens": len(qs), "unique_passage_tokens": len(ks),
            "query_unique_token_total": len(qt), "passage_unique_token_total": len(kt),
            "query_max_tokens": max(map(len, qs)), "passage_max_tokens": max(map(len, ks)),
            "long_query_sequences": sum(len(v) > 512 for v in qs),
            "long_passage_sequences": sum(len(v) > 512 for v in ks),
            "long_query_instances": sum(len(qs[i]) > 512 for i in qref),
            "long_passage_instances": sum(len(ks[i]) > 512 for i in kref),
            "no_truncation": True, "gold_or_model_scores_opened": False}
    return arrays, note


def packed_tokens(arrays):
    b = BytesIO()
    np.savez_compressed(b, **arrays)
    return b.getvalue()


def project(args):
    # Verify the exact historical E435 output before preparing any role.
    docs, annotation, check = source_replay(args.archive, args.e435_census)
    k = parent.read(args.owner_nonce, args.owner_nonce_sha256, 32, private=True)
    need(len(k) == 32, "owner-nonce-size")
    selected = select_roles(docs, annotation, check)
    files, shape, keys = role_products(selected, k)
    receipt = encode({"study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": args.stage_sha256,
                      "source_census_sha256": CENSUS, "archive_sha256": parent.ARCHIVE,
                      "owner_nonce_sha256": args.owner_nonce_sha256,
                      "exact_e435_census_replayed": True, "roles": shape, "support_pins": keys,
                      "held_roles_merged": False, "test_admits_independent_80_component_claim": False,
                      "pooled_descriptive_components_only": 133, "model_or_predictions_opened": False})
    files["handoff.safe.json"] = receipt
    write_tree(args.output, files)
    return digest(receipt)


def tokenize(args):
    receipt = parent.strict_json(parent.read(args.handoff, args.handoff_sha256, 192 * 1024))
    need(receipt["study"] == STUDY and receipt["stage_sha256"] == args.stage_sha256
         and receipt["source_census_sha256"] == CENSUS and receipt["protocol_sha256"] == PROTOCOL
         and receipt["held_roles_merged"] is False, "native-handoff-source-receipt")
    role, shape = args.role, receipt["roles"][args.role]
    need((shape["components"], shape["questions"]) == SCOPES[role], "native-token-role-census")
    raw = parent.read(args.blind, shape["blind_sha256"], 24 * 1024**2, private=True)
    neutral = parent.strict_json(raw)
    arrays, note = token_arrays(tokenizer(args.tokenizer), neutral, role, shape)
    numeric = packed_tokens(arrays)
    token_receipt = encode({"study": STUDY, "protocol_sha256": PROTOCOL, "role": role,
                            "source_safe_sha256": args.handoff_sha256, "blind_input_sha256": shape["blind_sha256"],
                            "e435_source_census_sha256": CENSUS, "tokens_sha256": digest(numeric),
                            "encoder_revision": E5_REVISION, "tokenizer_sha256": E5_TOKENIZER,
                            "long_input_policy_sha256": E5_POLICY, "source_archive_opened_by_token_process": False, **note})
    write_tree(args.output, {"tokens.private.npz": numeric, "token-receipt.safe.json": token_receipt})
    return digest(token_receipt)


def main():
    p = ArgumentParser(description=__doc__)
    stages = p.add_subparsers(dest="mode", required=True)
    a, b = stages.add_parser("project"), stages.add_parser("tokens")
    for stage in (a, b):
        stage.add_argument("--stage-sha256", required=True)
        stage.add_argument("--output", type=Path, required=True)
    for name in ("archive", "e435-census", "owner-nonce"):
        a.add_argument("--" + name, type=Path, required=True)
    a.add_argument("--owner-nonce-sha256", required=True)
    for name in ("handoff", "blind", "tokenizer"):
        b.add_argument("--" + name, type=Path, required=True)
    b.add_argument("--handoff-sha256", required=True)
    b.add_argument("--role", choices=tuple(SCOPES), required=True)
    args = p.parse_args()
    try:
        verify_stage(args.stage_sha256)
        print((project if args.mode == "project" else tokenize)(args))
    except (ValueError, OSError, TypeError, KeyError, OverflowError, EOFError):
        raise SystemExit("e437-owner-projection-or-token-custody-invariant") from None


if __name__ == "__main__":
    main()
