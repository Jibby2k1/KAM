"""Admit only a named NQ materialization and project the minimum teacher-forced targets."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess


SOURCE = "kam-nq-nuisance-source-role-materialization-v1"
TOKENS = "kam-nq-nuisance-source-token-wire-v1"
RANGES = "kam-nq-nuisance-source-range-wire-v1"
ORIENTATION = "kam-nq-nuisance-source-owner-orientation-v1"
TARGETS = "kam-nq-nuisance-weight-dose-targets-v1"
RELEASE = "kam-nq-nuisance-weight-dose-score-release-v1"
PROJECTION = "kam-nq-nuisance-weight-dose-target-projection-authority-v1"
ENGINEERING = "kam-nq-nuisance-weight-dose-engineering-v1"
ENGINEERING_KEYS = ("engineering_materialization_sha256","engineering_target_packet_sha256",
                    "engineering_source_release_sha256","jobs")
WEIGHT_TAPE = "e0ff94b28ef386fcd44aeed39c79026bbf4ae8b51c57c543211a4f54ca4f646d"
ACCOUNTS = ("joel.harley", "uf-dsi")
SLOTS = tuple((seed, route) for seed in (731201,731211,731221) for route in ("top4-odd","top4-silu"))
NATIVE_PRECISION = {"torch": "2.8.0+cu128", "cuda": "12.8",
                    "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                    "float32_matmul_precision": "highest", "matmul_allow_tf32": False}
ROLES = {"engineering": 4, "evaluation": 12}
BANDS, VIEWS, SPANS = ("2k-4k", "4k-8k"), ("I", "S", "R"), ("W", "C", "D")
HEADER = (128000, 128006, 882, 128007, 271)
TRAILER = (128009, 128006, 78191, 128007, 271)
TOKENIZER = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
PHYSICS = "644f9c5ee94f28d8f6ba810d17812b2352b10db1e0e1539978a584b771fcc096"
PROTOCOL = "b04df2ac382c821f3125f710300049425ceb947e32c59da9a339dac36a4f767f"
DIGEST = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)
LINEAGE = ("role", "protocol_sha256", "registration_sha256", "source_seal_sha256", "source_roster_sha256",
           "source_implementation_sha256", "membership_sha256", "tokenizer_sha256", "tokenizer_config_sha256")
FILES = ("worker/tokens.private.json", "worker/ranges.private.json", "owner/orientation.private.json")
ROW = {"id", "width_band", "prompt_width"}
PACKET = {"study", "role", "materialization_sha256", "wire_sha256", "ranges_sha256", "owner_orientation_sha256", "rows"}
PACKET_BINDINGS = PACKET - {"study", "rows"}
AUTHORITY_BINDINGS = PACKET_BINDINGS | {"study", "protocol_sha256", "physics_sha256", "engineering_registry"}
RELEASE_FIELDS = AUTHORITY_BINDINGS | {"target_packet_sha256", "scoring_authorized"}
PROJECTION_FIELDS = AUTHORITY_BINDINGS | {"worker_stage_sha256", "owner_target_projection_authorized"}


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def exact(value, keys):
    return type(value) is dict and value.keys() == set(keys)


def pin(value):
    return type(value) is str and DIGEST.fullmatch(value) is not None


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate sealed JSON field")
    return result


def encode(value, *, sorted_keys=True):
    return json.dumps(value, sort_keys=sorted_keys, separators=(",", ":"), allow_nan=False).encode("ascii")


def target_digest(words):
    return sha256(encode(words, sorted_keys=False)).hexdigest()


def file_digest(value):
    return sha256(encode(value) + b"\n").hexdigest()


def private_directory(path):
    info = path.stat(follow_symlinks=False)
    require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) in (0o700, 0o2700)
            and info.st_uid == os.geteuid(), "expected an owner-only directory")


def read_sealed(path, expected, limit=16 * 1024**2):
    require(pin(expected), "an independent exact digest is required")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
                and stat.S_IMODE(info.st_mode) == 0o600 and 0 < info.st_size <= limit,
                "expected one size-capped owner-only ordinary file")
        raw = stream.read(limit + 1)
    require(len(raw) == info.st_size and sha256(raw).hexdigest() == expected, "owner bytes differ from the registered seal")
    return raw


def read_json(path, expected, limit=16 * 1024**2):
    return json.loads(read_sealed(path, expected, limit), object_pairs_hook=unique)


def write_once(path, value):
    raw = encode(value) + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(raw).hexdigest()


def admit_materialization(material, role):
    require(role in ROLES and material["study"] == SOURCE and material["role"] == role
            and all(pin(material[field]) for field in LINEAGE[1:])
            and material["tokenizer_sha256"] == TOKENIZER and material["tokenizer_config_sha256"] == TOKENIZER_CONFIG,
            "wrong exact nuisance role or approved tokenizer")
    expected = 2 * ROLES[role]
    require(material["articles"] == material["exact_source_case_and_geometry_replayed"]
            == material["exact_native_donor_ranges_replayed"] == expected
            and material["articles_by_width"] == dict.fromkeys(BANDS, ROLES[role])
            and material["native_input_limit"] == 8192
            and type(material["max_native_input_length"]) is int and 4096 < material["max_native_input_length"] <= 8192
            and material["technical_violations"] == 0
            and material["only_selected_role_pointer_file_opened"] is True
            and material["all_opened_shard_ranks_inside_28_to_45"] is True
            and material["source_labels_owner_only"] is True
            and all(material[key] is False for key in ("predecessor_source_or_membership_opened", "previous_basis_data_opened",
                    "prior_outcomes_opened", "target_labels_in_worker_wire", "model_run", "scoring_authorized")),
            "unsafe source materialization, geometry or role size")
    pins = material["artifacts_sha256"]
    require(exact(pins, FILES) and len(set(pins.values())) == len(FILES) and all(pin(candidate) for candidate in pins.values()),
            "incomplete separately sealed worker and owner files")
    return pins


def validate_bindings(material, wire, ranges):
    pins = admit_materialization(material, material["role"])
    for value, study, extension in ((wire, TOKENS, set()), (ranges, RANGES, {"wire_sha256"})):
        require(exact(value, {"study", "rows", *LINEAGE} | extension) and value["study"] == study
                and all(value[name] == material[name] for name in LINEAGE)
                and type(value["rows"]) is list and len(value["rows"]) == material["articles"],
                "blinded token or range wire lost source shape and lineage")
    require(ranges["wire_sha256"] == pins[FILES[0]]
            and file_digest(wire) == pins[FILES[0]] and file_digest(ranges) == pins[FILES[1]],
            "worker wires do not retain their exact canonical source commitments")
    return pins


def exact_layout(prompt, ranges, view_roles):
    tag, width, band = (prompt[k] for k in ("id", "prompt_width", "width_band"))
    require(exact(prompt, ROW | {"views"}) and exact(ranges, ROW | {"receiver", "spans"})
            and all(prompt[key] == ranges[key] for key in ROW) and pin(tag)
            and type(width) is int and 2048 < width <= 8128 and band == BANDS[int(width > 4096)]
            and type(view_roles) is list and len(view_roles) == 3 and set(view_roles) == set(VIEWS),
            "bound opaque example, width band or exact view roles changed")
    require(type(prompt["views"]) is list and len(prompt["views"]) == 3
            and all(type(view) is list and len(view) == width
                    and tuple(view[:len(HEADER)]) == HEADER and tuple(view[-len(TRAILER):]) == TRAILER
                    and all(type(word) is int and 0 <= word < 128256 for word in view) for view in prompt["views"]),
            "the exact unpadded published input layout changed")
    receiver, raw = ranges["receiver"], ranges["spans"]
    require(type(receiver) is int and 0 <= receiver < width and type(raw) is list and len(raw) == 3
            and all(type(item) is list and len(item) == 2 and all(type(i) is int for i in item)
                    and len(HEADER) <= item[0] < item[1] <= receiver for item in raw)
            and raw == sorted(raw) and all(left[1] <= right[0] for left, right in zip(raw, raw[1:]))
            and len({end - first for first, end in raw}) == 1,
            "the equal-width pre-receiver evidence or editorial rows are missing, transposed or overlapping")
    views = dict(zip(view_roles, prompt["views"], strict=True))
    intact = views["I"]
    discovered = {}
    for name, bank in (("S", "C"), ("R", "W")):
        indices = [i for i, (a, b) in enumerate(zip(intact, views[name], strict=True)) if a != b]
        require(bool(indices), "same-role edit did not change its registered input view")
        matches = [tuple(span) for span in raw if span[0] <= indices[0] and indices[-1] < span[1]]
        require(len(matches) == 1, "same-role input edit was not contained in one registered range")
        discovered[bank], = matches
    require(discovered["W"] != discovered["C"], "witness and editorial edits share one source range")
    discovered["D"], = (tuple(span) for span in raw if tuple(span) not in discovered.values())
    start, end = discovered["D"]
    donor = intact[start:end]
    for view, bank in (("S", "C"), ("R", "W")):
        start, end = discovered[bank]
        require(intact[start:end] != donor and views[view] == intact[:start] + donor + intact[end:],
                "the registered views do not install the exact fixed same-article donor")
    return views, [name for name, _ in sorted(discovered.items(), key=lambda item: item[1])]


def validate_target(words, width):
    require(type(words) is list and 1 <= len(words) <= 32 and width + len(words) <= 8192
            and all(type(word) is int and 0 <= word < 128000 for word in words),
            "teacher-forced words must retain the complete exact target continuation")


def prepare_packet(material, material_hash, wire, ranges, orientation):
    pins = validate_bindings(material, wire, ranges)
    require(exact(orientation, {"study", "rows", "wire_sha256", "ranges_sha256", *LINEAGE})
            and orientation["study"] == ORIENTATION and all(orientation[name] == material[name] for name in LINEAGE)
            and orientation["wire_sha256"] == pins[FILES[0]] and orientation["ranges_sha256"] == pins[FILES[1]]
            and file_digest(orientation) == pins[FILES[2]]
            and type(orientation["rows"]) is list and len(orientation["rows"]) == material["articles"],
            "the owner orientation is not the exact selected role")
    result = []
    for prompt, cuts, owner in zip(wire["rows"], ranges["rows"], orientation["rows"], strict=True):
        require(exact(owner, ROW | {"view_roles", "span_roles", "target", "target_sha256"})
                and all(owner[name] == prompt[name] for name in ROW), "owner and blind article ordering or shape changed")
        _, inferred_spans = exact_layout(prompt, cuts, owner["view_roles"])
        validate_target(owner["target"], prompt["prompt_width"])
        require(owner["span_roles"] == inferred_spans and owner["target_sha256"] == target_digest(owner["target"]),
                "independent owner spans or exact answer membership differ from native words")
        result.append({"id": owner["id"], "target": owner["target"], "view_roles": owner["view_roles"]})
    packet = {"study": TARGETS, "role": material["role"], "materialization_sha256": material_hash,
              "wire_sha256": pins[FILES[0]], "ranges_sha256": pins[FILES[1]], "owner_orientation_sha256": pins[FILES[2]],
              "rows": result}
    assemble_role(material, material_hash, wire, ranges, packet)
    return packet


def assemble_role(material, material_hash, wire, ranges, packet):
    pins = validate_bindings(material, wire, ranges)
    require(exact(packet, PACKET) and packet["study"] == TARGETS and packet["role"] == material["role"]
            and pin(material_hash) and packet["materialization_sha256"] == material_hash
            and [packet[field] for field in ("wire_sha256", "ranges_sha256", "owner_orientation_sha256")]
            == [pins[name] for name in FILES] and type(packet["rows"]) is list and len(packet["rows"]) == material["articles"],
            "teacher-forced packet must be an exact separated role projection")
    rows, seen, lengths, counts = [], set(), [], Counter()
    for prompt, cuts, target in zip(wire["rows"], ranges["rows"], packet["rows"], strict=True):
        require(exact(target, {"id", "target", "view_roles"}) and target["id"] == prompt["id"] and target["id"] not in seen,
                "teacher-forced targets changed blind article order or identity")
        views, _unused = exact_layout(prompt, cuts, target["view_roles"])
        validate_target(target["target"], prompt["prompt_width"])
        lengths.append(prompt["prompt_width"]+len(target["target"])-1)
        seen.add(prompt["id"])
        counts[prompt["width_band"]] += 1
        rows.append({**{name: prompt[name] for name in ROW}, "views": views, "target": target["target"]})
    require(dict(counts) == material["articles_by_width"] and max(lengths) == material["max_native_input_length"]
            and [row["width_band"] for row in rows] == [band for band in BANDS for _ in range(ROLES[material["role"]])],
            "the exact ordered width strata and maximum native B1 input changed")
    return rows


def admit_release(release, role, material, material_hash):
    pins = admit_materialization(material, role)
    require(exact(release, RELEASE_FIELDS) and release["study"] == RELEASE and release["role"] == role
            and release["scoring_authorized"] is True and release["protocol_sha256"] == PROTOCOL
            and release["physics_sha256"] == PHYSICS and release["materialization_sha256"] == material_hash
            and [release[field] for field in ("wire_sha256", "ranges_sha256", "owner_orientation_sha256")]
            == [pins[name] for name in FILES] and pin(release["target_packet_sha256"])
            and ((role == "engineering" and release["engineering_registry"] is None)
                 or (role == "evaluation" and type(release["engineering_registry"]) is dict)),
            "this exact source, targets and independent score release are required")


def admit_engineering(registry, stage_sha, engineering_root):
    fields = set(ENGINEERING_KEYS)
    require(exact(registry, fields) and all(pin(registry[name]) for name in fields - {"jobs"})
            and type(registry["jobs"]) is list and len(registry["jobs"]) == len(SLOTS),
            "all six exact engineering receipts are necessary before the evaluation wire opens")
    jobs = registry["jobs"]
    require(all(exact(item, {"seed", "route", "job_id", "account", "execution_sha256"})
                and item["account"] in ACCOUNTS and type(item["job_id"]) is str and JOB.fullmatch(item["job_id"])
                and pin(item["execution_sha256"]) for item in jobs)
            and [(item["seed"], item["route"]) for item in jobs] == list(SLOTS)
            and len({item["job_id"] for item in jobs}) == len(jobs) and len({item["execution_sha256"] for item in jobs}) == len(jobs),
            "the registered engineering fit and route roster disagrees")
    private_directory(engineering_root)
    requested = {item["job_id"]: item["account"] for item in jobs}
    reported = {}
    scheduler = subprocess.check_output(["sacct", "-nPX", "-j", ",".join(requested),
                                         "-o", "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"], text=True)
    for line in scheduler.splitlines():
        job, state, code, account, partition, alloc = line.split("|")
        require(job not in reported and state == "COMPLETED" and code == "0:0" and partition == "hpg-rtx6000"
                and "gres/gpu=1" in alloc.split(","), "engineering scheduler has an incomplete or different native allocation")
        reported[job] = account
    require(reported == requested, "complete authenticated six-job engineering scheduler lineage is required")
    for item in jobs:
        path = engineering_root/f"engineering-{item['seed']}-{item['route']}-{item['job_id']}"
        private_directory(path)
        require({item.name for item in path.iterdir()} == {"execution.safe.json"}, "engineering may issue technical metadata only")
        receipt = read_json(path/"execution.safe.json", item["execution_sha256"], limit=128*1024)
        expected = {"study": ENGINEERING, "phase": "engineering", "articles": 8, "stage_sha256": stage_sha,
                    "protocol_sha256": PROTOCOL, "physics_receipt_sha256": PHYSICS,
                    "weight_tape_sha256": WEIGHT_TAPE, "native_precision": NATIVE_PRECISION,
                    "materialization_sha256": registry["engineering_materialization_sha256"],
                    "target_packet_sha256": registry["engineering_target_packet_sha256"],
                    "source_release_sha256": registry["engineering_source_release_sha256"],
                    "archived_weight_selected_radius": 0.05,
                    "owner_orientation_opened": False, "independent_holdout_opened": False,
                    "individual_scores_exported": False, "scores_serialized": False}
        require(all(receipt.get(k) == v for k, v in expected.items()) and
                all(receipt.get(k) == item[k] for k in ("seed", "route", "job_id", "account")),
                "one sealed engineering job has different source, runtime or physics inputs")
        counts = {"stock_parity_views": 24, "issued_weight_views": 144, "untouched_views": 0, "native_b1_count": 192,
                  "stock_up_output_and_vocab_exact": True, "frozen_model_and_routed_operands_exact": True}
        require(all(receipt["technical"].get(k) == v for k, v in counts.items()) and
                pin(receipt["technical"]["stock_vocab_words_aggregate_sha256"]),
                "engineering did not establish exact stock and every sealed edit")
    return [item["execution_sha256"] for item in jobs]


def admit_projection(authority, role, material, material_hash, physics, engineering_root):
    pins = admit_materialization(material, role)
    require(exact(authority, PROJECTION_FIELDS) and authority["study"] == PROJECTION and authority["role"] == role
            and authority["owner_target_projection_authorized"] is True and authority["protocol_sha256"] == PROTOCOL
            and authority["physics_sha256"] == PHYSICS and authority["materialization_sha256"] == material_hash
            and pin(authority["worker_stage_sha256"])
            and [authority[field] for field in ("wire_sha256", "ranges_sha256", "owner_orientation_sha256")]
            == [pins[name] for name in FILES], "the independently locked owner projection scope differs")
    require(physics["study"] == "kam-nq-evidence-specific-weight-geometry-v1" and physics["job_id"] == "54273233"
            and physics["physics_admitted"] is True and physics["private_issued_weight_sha256"] == WEIGHT_TAPE
            and physics["selected_frobenius_radius"] == 0.05 and physics["score_or_prompt_opened"] is False,
            "complete source-blind physical dose proof must precede owner projection")
    if role == "engineering":
        require(authority["engineering_registry"] is None and engineering_root is None,
                "engineering projection cannot open another score role")
    else:
        require(engineering_root is not None and type(authority["engineering_registry"]) is dict
                and authority["engineering_registry"]["engineering_materialization_sha256"] != material_hash,
                "evaluation projection requires a different source and all six independent checks")
        admit_engineering(authority["engineering_registry"], authority["worker_stage_sha256"], engineering_root)
    return pins


def main():
    parser = ArgumentParser(__doc__)
    parser.add_argument("--role", choices=tuple(ROLES), required=True)
    parser.add_argument("--materialization-root", type=Path, required=True)
    parser.add_argument("--materialization-sha256", required=True)
    parser.add_argument("--projection-authority", type=Path, required=True)
    parser.add_argument("--projection-authority-sha256", required=True)
    parser.add_argument("--physics", type=Path, required=True)
    parser.add_argument("--engineering-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        root, out = args.materialization_root.resolve(), args.out
        for directory in (args.materialization_root, root/"worker", root/"owner", out.parent):
            private_directory(directory)
        require(out.name == "targets.private.json" and not out.resolve().is_relative_to(root)
                and not os.path.lexists(out) and root.name.startswith("materialized-"),
                "the nominated score packet must be in a separate fresh owner stage")
        material = read_json(root/"materialization.safe.json", args.materialization_sha256)
        authority = read_json(args.projection_authority, args.projection_authority_sha256, limit=128*1024)
        physics = read_json(args.physics, PHYSICS)
        pins = admit_projection(authority, args.role, material, args.materialization_sha256, physics, args.engineering_root)
        wire, ranges, orientation = (read_json(root/name, pins[name]) for name in FILES)
        packet = prepare_packet(material, args.materialization_sha256, wire, ranges, orientation)
        sealed = write_once(out, packet)
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.CalledProcessError) as problem:
        raise SystemExit(f"NQ narrow target projection stopped ({type(problem).__name__}).") from None
    print(sealed, "targets.private.json")


if __name__ == "__main__":
    main()
