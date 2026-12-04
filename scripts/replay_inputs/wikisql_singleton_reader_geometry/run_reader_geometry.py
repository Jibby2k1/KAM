"""Count held-ready WikiSQL layouts without releasing prompts or running a model."""

from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer, __version__ as tokenizer_version

import fixed_winner_projection
import paired_reader_render
import run_train_singleton_source as source


PROTOCOL = "5bd44416965c3927a7eed43ac1f03f20bc5ea30fbcebcbe6ac4b7347cc1f7c94"
CAPACITY = "068c765b7105fff5d627f58676d8e4f76f54530368c8576648d87c56322f7cbe"
TOKENIZER = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
STUDY = "kam-wikisql-singleton-reader-token-geometry-v1"
seal, e641 = source.seal, source.e641


class ExactTokenizer:
    def __init__(self, path, config):
        seal.require(tokenizer_version == "0.22.2", "the-exact-tokenizer-runtime-is-required")
        seal.signed_bytes(path, TOKENIZER, 32_000_000)
        seal.signed_bytes(config, TOKENIZER_CONFIG, 2_000_000)
        self.tokenizer = Tokenizer.from_file(str(path))

    def __call__(self, text, *, add_special_tokens, truncation, return_attention_mask, return_offsets_mapping):
        seal.require(not add_special_tokens and not truncation and not return_attention_mask and return_offsets_mapping,
                     "the-fixed-template-supplies-all-special-tokens")
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        return {"input_ids": encoded.ids, "offset_mapping": encoded.offsets}


def previous_programs():
    modules = (e641, seal, source.source_graph, source.singleton_train_census, source.reserve_triad_pool,
               source.historical_test, source.literal_pairs)
    return {Path(module.__file__).name: source.digest(Path(module.__file__)) for module in modules}


def replay_candidates(args, capacity):
    graph_module = source.source_graph
    transport_lock, admitted = source.authenticate(args)
    source.owner_archive(args)
    test_rows, historic_components, historical_roles, history_pins = source.historical_test.load_historical_test(
        source.PUBLISHER, args.old_table_bundle, args.old_half_qualification, first_receipt=args.old_first_capacity,
        second_receipt=args.old_second_capacity, count_protocol=args.protocol)
    with TemporaryDirectory(prefix=".wiki-geometry-source-", dir=args.output.parent) as directory:
        area = Path(directory)
        transport = e641.verified_member_stream(args.archive, area, transport_lock)
        seal.require(all(transport[key] == count for key, count in seal.TRANSPORT.items())
                     and transport["dev_member_seals"] == admitted and transport["excluded_members_traversed"] == 4
                     and transport["excluded_members_decoded_as_records"] == transport["excluded_members_written"] == 0,
                     "geometry-member-transport-replay")
        transport["admitted_member_seals"] = transport.pop("dev_member_seals")
        train_tables = tuple(e641.json_lines(area / "train.tables.jsonl", transport_lock["row_max_bytes"]))
        train_questions = tuple(e641.json_lines(area / "train.jsonl", transport_lock["row_max_bytes"]))
        dev_tables = tuple(e641.json_lines(area / "dev.tables.jsonl", transport_lock["row_max_bytes"]))
        dev_questions = tuple(e641.json_lines(area / "dev.jsonl", transport_lock["row_max_bytes"]))
        seal.require(len(dev_tables) == source.EXPECTED_DEV_TABLES and len(dev_questions) == source.EXPECTED_DEV_QUESTIONS,
                     "geometry-history-development-coverage")
        current, candidate_refs = source.project(e641, train_tables, train_questions, "train")
        historical, _ = source.project(e641, dev_tables, dev_questions, "dev")
        dev_role = graph_module.Role(source.DEV_NAME, "complete", (seal.E641_RECEIPT_SHA,), source.EXPECTED_DEV_TABLES,
                                     tuple(row.ref for row in historical), dict.fromkeys(graph_module.KINDS, "complete"))
        roles = [dev_role, *historical_roles]
        graph = graph_module.audit(current, [*historical, *test_rows], historic_components, roles,
                                   required_roles=frozenset(role.name for role in roles), candidate_refs=candidate_refs,
                                   lineage={"count-protocol-sha256": source.PROTOCOL, "member-seal-sha256": source.MEMBER_SEAL,
                                            "original-development-sha256": seal.E641_RECEIPT_SHA, **history_pins},
                                   development_role=source.DEV_NAME, test_roles=frozenset(role.name for role in historical_roles))
        database = (area / "train.db").as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(database, uri=True)) as connection:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("PRAGMA trusted_schema=OFF")
            return fixed_winner_projection.project_fixed_winners(
                train_tables, train_questions, connection, graph, capacity_bytes=capacity, transport=transport,
                programs=previous_programs(), worker_sha256=source.digest(Path(source.__file__)))


def check_layout(candidates, tokenizer):
    outcomes = []
    for case in candidates:
        try:
            paired_reader_render.qualify_pair(case.table, case.questions, case.selected_column, case.target_rows,
                                              tokenizer, typed_programs=case.typed_programs)
        except paired_reader_render.RenderStop as failed:
            outcomes.append((case.identical_question_shell, failed))
        else:
            outcomes.append((case.identical_question_shell, None))
    return paired_reader_render.summarize_capacity(outcomes)


def run(args):
    seal.signed_bytes(args.layout_protocol, PROTOCOL, 100_000)
    capacity = seal.signed_bytes(args.train_capacity, CAPACITY, 250_000)
    seal.check_output(args.output)
    tokenizer = ExactTokenizer(args.tokenizer, args.tokenizer_config)
    candidates = replay_candidates(args, capacity)
    geometry = check_layout(candidates, tokenizer)
    result = {"study": STUDY, "layout_protocol_sha256": PROTOCOL, "train_capacity_sha256": CAPACITY,
              "tokenizer_sha256": TOKENIZER, "tokenizer_config_sha256": TOKENIZER_CONFIG,
              "tokenizer_library_version": tokenizer_version, "reader_geometry": geometry,
              "official_test_members_decoded": False, "prompts_or_case_ids_exported": False,
              "model_scored": False, "role_drawn": False, "source_capacity_replayed_byte_exact": True,
              "projection_sha256": source.digest(Path(fixed_winner_projection.__file__)),
              "renderer_sha256": source.digest(Path(paired_reader_render.__file__)),
              "worker_sha256": source.digest(Path(__file__))}
    return seal.write_receipt(args.output, result)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("protocol", "layout-protocol", "member-seal", "e641-lock", "e641-receipt", "archive", "output",
                "train-capacity", "tokenizer", "tokenizer-config"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("old-table-bundle", "old-half-qualification", "old-first-capacity", "old-second-capacity"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    try:
        print(run(parser.parse_args()), flush=True)
    except seal.SealStop as failure:
        raise SystemExit(f"WikiSQL reader geometry stopped ({failure})") from None
    except (OSError, ValueError, TypeError, KeyError, e641.SourceStop, sqlite3.Error):
        raise SystemExit("WikiSQL reader geometry stopped (authority-or-exact-replay)") from None


if __name__ == "__main__":
    main()
