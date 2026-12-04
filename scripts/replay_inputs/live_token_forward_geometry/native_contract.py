"""Shared public contract for the isolated 2Wiki native score replay."""

from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile


PRECISION_SHA256 = "e585d8c98b7ad40879d6a4f84dbb493bdc9c8188d7b9d5ba0f950eb148dac9bf"
NATIVE_PROTOCOL_SHA256 = "e8a27c0e42093d696dfeedd7d97d673d6115fa0ede1ce7db1e1413176cfbfa57"
SOURCE_PROTOCOL_SHA256 = "65d0e18b928081afdbdc5f3f5a012a7cf72d4d95d08b002488d28ab047a6d6db"
RENDER_PROTOCOL_SHA256 = "76eb50ec676731e7aac79023e503abf76d4f1d795dfea2fc3dc79f3607921541"
PREFLIGHT_SHA256 = "4e1f08d1bc80796e22131684ea1d75354bb2a7ef6e667d88bd3118dd150c691e"
SELECTION_LOCK_SHA256 = "d826fb7c0a4cf3ca070ee3e02740a70746595b728d5b05d9a9d8f5f8cc0b753d"
ARCHIVED_NATIVE_REVISION = "214eb3d2ec08d4e699530f07d46cc981698c2f8f"
ARCHIVED_RUNTIME_SHA256 = "9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246"
ORIGINAL_EVALUATOR_SHA256 = "a69a38ee8a28c7df25ce3278573da085a13f1397a0979054b82d82aa511821b2"
FIT_AUTHORITY_SHA256 = "e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477"
FIT_ARCHIVE_SHA256 = "baf87f157725def78043a88f993e9ab96c8d9b68ecf4980027ba60116c2a85bf"
FIT_TRAINING_SHA256 = "adde190e5f8705324d177dff4989c542899ac4e980d7c6508f773fdb4cb0479b"
FIT_TOKEN_MANIFEST_SHA256 = "e31886416ca479b42de9ccd30ee34d30037c2045ddde3aa2d192149badf9cd90"
TOKENIZER_SHA256 = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG_SHA256 = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "uf-hpg-2024-04-19"
REFERENCE_PRECISION = {"torch": "2.8.0+cu128", "cuda": "12.8", "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                       "float32_matmul_precision": "highest", "matmul_allow_tf32": False}
SOURCE_PINS = {"native_scores.py": "b1f60e4879413c2f1a19e580ca6c6a2cbd8ac9635000a682a1f9623070e82d9b",
               "fit_probe_layout.py": "2e63e022576cdac2f1cff38f91f203c4f2b051784bc4769ed555fdef859f6131",
               "run_fit_probe.py": "34fc4f9edba6f01477f9a33a05c44eea8c052aba2e3993c17686a57d7be04c62"}
SEEDS, ARMS, AGES = (731201, 731211, 731221), ("top4-linear", "top4-silu"), (64, 128, 192, 256)
LAYERS, HEADS, TOP_K = (7, 15, 23, 31), 4, 4
COHORTS, SPANS = ("linked", "unlinked"), ("gold", "foil", "null")
HEADER, SUFFIX = [128000, 128006, 882, 128007, 271], [128009, 128006, 78191, 128007, 271]
VOCAB_SIZE, MAX_WIDTH = 128256, 4096
WIRE = "kam-2wiki-native-forward-wire-v1"
OWNER = "kam-2wiki-native-forward-owner-v1"
HANDOFF = "kam-2wiki-native-forward-handoff-v1"
WORKER = "kam-2wiki-native-forward-worker-v1"
RESULT = "kam-2wiki-native-forward-result-v1"
HEX = re.compile(r"[0-9a-f]{64}\Z")
JOB = re.compile(r"[1-9][0-9]*\Z")
EXPECTED_MAX = {"linked": 19, "unlinked": 148}
FROZEN_COUNTS = {"linked": 19, "unlinked": 148}
DRAW_COUNT, DRAW_SEED = 20_000, 901237
TARGET = .0025


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def file_kind(info, private):
    require(stat.S_ISREG(info.st_mode), "expected an ordinary sealed file")
    if private:
        require(info.st_uid == os.geteuid() and not info.st_mode & 0o077, "sealed private file custody changed")


def owner_dir(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "an owner-only ordinary directory is required")


def signed(path, pin, *, private=False, bytes_out=True):
    require(type(pin) is str and HEX.fullmatch(pin), "expected an independently supplied SHA-256")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        file_kind(os.fstat(file.fileno()), private)
        if bytes_out:
            data = file.read()
            actual = sha256(data).hexdigest()
        else:
            data = None
            actual = file_digest(file, "sha256").hexdigest()
    require(actual == pin, "a sealed input failed its SHA-256 commitment")
    return data


def read_json(path, pin, *, private=False):
    return json.loads(signed(path, pin, private=private))


def write_once(path, value):
    with NamedTemporaryFile(prefix=".native-stage-", dir=path.parent) as draft:
        draft.write(canon(value))
        draft.flush()
        os.fsync(draft.fileno())
        os.link(draft.name, path)


def check_wire(value):
    require(type(value) is dict
            and set(value) == {"study", "precision_protocol_sha256", "preflight_sha256",
                              "selection_lock_sha256", "option_tokens", "rows"}
            and value["study"] == WIRE and value["precision_protocol_sha256"] == PRECISION_SHA256
            and value["option_tokens"] == [32, 33]
            and value["selection_lock_sha256"] == SELECTION_LOCK_SHA256 and value["preflight_sha256"] == PREFLIGHT_SHA256
            and type(value["rows"]) is list and len(value["rows"]) == sum(FROZEN_COUNTS.values()),
            "the frozen blind wire shape or lineage differs")
    ids, widths = [], []
    for row in value["rows"]:
        require(type(row) is dict and set(row) == {"id", "presentations"} and type(row["id"]) is str and HEX.fullmatch(row["id"])
                and type(row["presentations"]) is list and len(row["presentations"]) == 2, "invalid opaque two-order row")
        first, second = row["presentations"]
        require(first != second, "the two held presentation token rows are identical")
        for tokens in row["presentations"]:
            require(type(tokens) is list and 2 * len(HEADER) < len(tokens) <= MAX_WIDTH
                    and tokens[:len(HEADER)] == HEADER and tokens[-len(SUFFIX):] == SUFFIX
                    and all(type(word) is int and 0 <= word < VOCAB_SIZE for word in tokens), "invalid native Llama token tape")
            widths.append(len(tokens))
        ids.append(row["id"])
    require(ids == sorted(set(ids)), "opaque wire IDs lost unique frozen order")
    return tuple(widths)


def extreme_ordinals(widths):
    require(len(widths) >= 4 and len(widths) % 2 == 0, "a two-family mirrored canary needs both orders")
    shorter = min(range(len(widths)), key=lambda i: (widths[i], i))
    longer = max((i for i in range(len(widths)) if i // 2 != shorter // 2), key=lambda i: (widths[i], -i))
    families = (shorter // 2, longer // 2)
    ordinals = tuple(2 * member + order for member in families for order in (0, 1))
    require(len({widths[i] for i in ordinals}) >= 2, "the selected canary families lack distinct widths")
    return ordinals


def fit_authority(path):
    authority = read_json(path, FIT_AUTHORITY_SHA256)
    require(authority["study"] == "kam-live-token-fit-loss-authority-v1"
            and authority["archive_sha256"] == FIT_ARCHIVE_SHA256
            and authority["training_sha256"] == FIT_TRAINING_SHA256
            and authority["token_manifest_sha256"] == FIT_TOKEN_MANIFEST_SHA256
            and set(authority["fits"]) == set(map(str, SEEDS)), "wrong independent checkpoint authority")
    require(all(set(arms) == set(ARMS) and all(set(row["checkpoints"]) == set(map(str, AGES)) for row in arms.values())
                for arms in authority["fits"].values()), "actual fit authority is incomplete")
    return authority


def check_protocol(stage, path, pin):
    require(pin == NATIVE_PROTOCOL_SHA256, "wrong frozen scored protocol")
    signed(path, pin, bytes_out=False)
    signed(stage / "TWOWIKI_SOURCE_PROTOCOL.md", SOURCE_PROTOCOL_SHA256, bytes_out=False)
    signed(stage / "TWOWIKI_RENDER_PROTOCOL.md", RENDER_PROTOCOL_SHA256, bytes_out=False)
    signed(stage / "TWOWIKI_PRECISION_PROTOCOL.md", PRECISION_SHA256, bytes_out=False)


def archived_module_files(stage):
    payload = signed(stage / "ARCHIVED_NATIVE.sha256", ARCHIVED_RUNTIME_SHA256)
    modules = {}
    for line in payload.decode("utf-8").splitlines():
        pin, relative = line.split("  ")
        require(relative.startswith("archived-native/") and Path(relative).suffix == ".py"
                and ".." not in Path(relative).parts, "invalid archived Python-only runtime manifest")
        path = stage / relative
        signed(path, pin, bytes_out=False)
        name = relative.removeprefix("archived-native/").removeprefix("scripts/")[:-3].replace("/", ".")
        name = name.removesuffix(".__init__")
        require(name not in modules, "duplicate exact native runtime module")
        modules[name] = path
    require(len(modules) == 27, "the frozen native runtime module closure is incomplete")
    return modules


def old_source_pins(paths):
    require(set(paths) == set(SOURCE_PINS), "a pinned runner dependency is missing")
    for name, path in paths.items():
        signed(Path(path), SOURCE_PINS[name], bytes_out=False)


def run_geometry(widths):
    canary = extreme_ordinals(widths)
    return {"families": len(widths) // 2, "presentations": len(widths), "total_prompt_tokens": sum(widths),
            "min_prompt_width": min(widths), "max_prompt_width": max(widths),
            "canary_min_width": min(widths[i] for i in canary), "canary_max_width": max(widths[i] for i in canary),
            "canary_presentations_per_checkpoint": len(canary),
            "plain_forwards_per_checkpoint": len(canary), "observed_forwards_per_checkpoint": len(widths) + len(canary)}


def common_receipt(seed, wire, wire_sha, protocol_sha, manifest_sha, widths):
    return {"study": WORKER, "seed": seed, "array_index": SEEDS.index(seed),
            "fit_authority_sha256": FIT_AUTHORITY_SHA256, "archive_sha256": FIT_ARCHIVE_SHA256,
            "archived_runtime_sha256": ARCHIVED_RUNTIME_SHA256, "archived_native_revision": ARCHIVED_NATIVE_REVISION,
            "original_evaluator_manifest_sha256": ORIGINAL_EVALUATOR_SHA256,
            "original_source_protocol_sha256": SOURCE_PROTOCOL_SHA256, "render_protocol_sha256": RENDER_PROTOCOL_SHA256,
            "tokenizer_sha256": TOKENIZER_SHA256, "tokenizer_config_sha256": TOKENIZER_CONFIG_SHA256,
            "precision_protocol_sha256": PRECISION_SHA256, "native_protocol_sha256": protocol_sha,
            "source_manifest_sha256": manifest_sha, "wire_sha256": wire_sha,
            "preflight_sha256": wire["preflight_sha256"], "selection_lock_sha256": wire["selection_lock_sha256"],
            "model": MODEL, "revision": REVISION, "native_precision": REFERENCE_PRECISION,
            "layers": list(LAYERS), "heads_per_layer": HEADS, "top_k": TOP_K, "option_tokens": [32, 33],
            "arms": list(ARMS), "ages": list(AGES), "geometry": run_geometry(widths),
            "checkpoint_state_words_exact": True, "every_checkpoint_width_extreme_option_words_exact": True,
            "every_checkpoint_width_extreme_observed_scores_and_top_words_repeat": True,
            "all_observed_native_legal_and_selected_words_checked": True,
            "uncached_b1": True, "owner_orientation_opened": False, "private_case_scores_exported": False}
