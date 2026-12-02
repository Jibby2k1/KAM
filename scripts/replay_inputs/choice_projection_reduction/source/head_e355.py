"""Authenticate and extract exactly one pinned BF16 output-head tensor."""

from hashlib import sha256
import json
from mmap import ACCESS_COPY, ALLOCATIONGRANULARITY, mmap
import os
from pathlib import Path
import re
import struct
import sys
from time import perf_counter


MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "uf-hpg-2024-04-19"
REGISTRY_SHA = "379f892c81f8141e230b9e8776c1a49478267e32a3de9a656c9ef4e04f126d52"
PARENT_E314_STAGE_SHA = "e9d28d2465e7b536d996164bc5908e48a8ce7fcb60c09f9ff1bb2cffb75fd2fe"
TENSOR = "lm_head.weight"
INDEX = "model.safetensors.index.json"
CONFIG = "config.json"
HEAD_SHAPE = (128256, 4096)
MAX_META_BYTES = 8 * 1024**2
MAX_SHARD_BYTES = 8 * 1024**3
HEX = re.compile(r"[0-9a-f]{64}")
SHARD = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors")


def require(condition, name):
    if not condition:
        raise ValueError(name)


def read_exact(fp, size):
    body = fp.read(size)
    require(len(body) == size, "short_pinned_file_read")
    return body


def is_sha(pin):
    return type(pin) is str and HEX.fullmatch(pin) is not None


def no_duplicates(fields):
    out = {}
    for key, val in fields:
        require(key not in out, "duplicate_JSON_object_key")
        out[key] = val
    return out


def no_constant(value):
    raise ValueError("nonstandard_JSON_numeric_constant")


def parse(raw):
    data = json.loads(raw, object_pairs_hook=no_duplicates, parse_constant=no_constant)
    require(type(data) is dict, "expected_JSON_object")
    return data


def sha_stream(fp):
    digest = sha256()
    while chunk := fp.read(8 * 1024**2):
        digest.update(chunk)
    return digest.hexdigest()


def pin_metadata(path, expected, *, cap=MAX_META_BYTES):
    require(is_sha(expected), "invalid_metadata_SHA256_pin")
    with path.open("rb") as fp:
        size = os.fstat(fp.fileno()).st_size
        require(0 < size <= cap, "metadata_size_out_of_scope")
        data = read_exact(fp, size)
        require(fp.read(1) == b"" and sha256(data).hexdigest() == expected, "pinned_metadata_SHA256_changed")
    return data


def fingerprint_map(text):
    require(type(text) is str and text, "missing_base_model_file_fingerprints")
    pins = {}
    for line in text.splitlines():
        pin, name = line.split(maxsplit=1)
        require(is_sha(pin) and name == Path(name).name and name not in pins, "invalid_base_model_file_fingerprint")
        pins[name] = pin
    require({INDEX,CONFIG,"tokenizer.json"} <= pins.keys(), "missing_base_fingerprint_metadata")
    return pins


def verify_registry(stage):
    manifest = pin_metadata(stage / "E314_STAGE.sha256", PARENT_E314_STAGE_SHA).decode("utf-8")
    registry_lines = [line for line in manifest.splitlines()
                      if line.split(maxsplit=1)[-1] == "engine/checkpoints.json"]
    require(registry_lines == [f"{REGISTRY_SHA}  engine/checkpoints.json"],
            "E314_predecessor_does_not_bind_checkpoint_registry")
    registry = parse(pin_metadata(stage / "engine" / "checkpoints.json", REGISTRY_SHA))
    models = registry.get("models")
    require(type(models) is dict and len(models) == 7, "unexpected_E314_checkpoint_roster")
    base = models.get("0-untouched-pretrained", {})
    require(base.get("model") == MODEL_ID and base.get("revision") == REVISION
            and base.get("seed") == 0 and base.get("arm") == "pretrained"
            and base.get("adapter_sha256") is None,
            "pinned_untouched_Llama_model_changed")
    return fingerprint_map(base.get("model_fingerprints"))


def indexed_owner(model_dir, pins, shape):
    config = parse(pin_metadata(model_dir / CONFIG,pins[CONFIG]))
    require(config.get("model_type") == "llama" and config.get("vocab_size") == shape[0]
            and config.get("hidden_size") == shape[1] and config.get("tie_word_embeddings") is False
            and config.get("architectures") == ["LlamaForCausalLM"],
            "frozen_Llama_lm_head_config_changed")
    index = parse(pin_metadata(model_dir / INDEX,pins[INDEX]))
    weights = index.get("weight_map")
    require(type(weights) is dict, "sharded_weight_index_lacks_weight_map")
    owner = weights.get(TENSOR)
    require(type(owner) is str and SHARD.fullmatch(owner) and is_sha(pins.get(owner)),
            "indexed_lm_head_shard_lacks_exact_publisher_pin")
    return owner


def head_region(fp, file_size, shape):
    prefix = read_exact(fp,8)
    (header_size,) = struct.unpack("<Q",prefix)
    require(0 < header_size <= MAX_META_BYTES and 8 + header_size < file_size,
            "invalid_safetensors_header_bounds")
    raw = read_exact(fp,header_size)
    require(raw[:1] == b"{", "unexpected_safetensors_header_start")
    header = parse(raw)
    item = header.get(TENSOR)
    require(type(item) is dict and set(item) == {"shape","dtype","data_offsets"}
            and item["dtype"] == "BF16" and item["shape"] == list(shape)
            and all(type(x) is int for x in item["shape"]), "incorrect_lm_head_BF16_storage_or_shape")
    require(type(item["data_offsets"]) is list and len(item["data_offsets"]) == 2
            and all(type(x) is int for x in item["data_offsets"]), "invalid_lm_head_buffer_offsets")
    a,b = item["data_offsets"]
    expected_nbytes = shape[0] * shape[1] * 2
    origin = 8 + header_size
    require(0 <= a < b <= file_size - origin and b-a == expected_nbytes and a % 2 == 0,
            "lm_head_BF16_data_interval_changed")
    # Scan other metadata only to verify no tensor alias or malformed file layout.
    ranges = []
    for name,record in header.items():
        if name == "__metadata__":
            require(type(record) is dict and all(type(k) is str and type(v) is str for k,v in record.items()),
                    "invalid_safetensors_format_metadata")
            continue
        require(type(record) is dict and type(record.get("data_offsets")) is list
                and len(record["data_offsets"]) == 2
                and all(type(q) is int for q in record["data_offsets"]),
                "invalid_owning_shard_tensor_metadata")
        lo,hi = record["data_offsets"]
        require(0 <= lo <= hi <= file_size - origin, "owning_shard_data_offsets_out_of_file")
        ranges.append((lo,hi))
    cursor = 0
    for lo,hi in sorted(ranges):
        require(lo == cursor, "owning_shard_tensor_overlap_or_hole")
        cursor = hi
    require(origin + cursor == file_size, "owning_shard_trailing_or_missing_payload")
    return origin + a,expected_nbytes,sha256(raw).hexdigest()


def _file_identity(stat):
    return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns


def load_head(torch, model_dir, pins, *, device, shape=HEAD_SHAPE):
    """Authenticate the whole owning shard and decode just the head interval."""
    require(sys.byteorder == "little", "safetensors_BF16_reader_requires_little_endian")
    owner = indexed_owner(model_dir,pins,shape)
    timing = {}
    with (model_dir / owner).open("rb") as fp:
        initial = os.fstat(fp.fileno())
        require(8 < initial.st_size <= MAX_SHARD_BYTES, "owning_shard_file_size_out_of_scope")
        begin = perf_counter()
        actual_pin = sha_stream(fp)
        require(actual_pin == pins[owner] and _file_identity(initial) == _file_identity(os.fstat(fp.fileno())),
                "complete_owning_shard_SHA256_changed")
        timing["verify_entire_owning_shard_wall_s"] = perf_counter()-begin
        fp.seek(0)
        offset,nbytes,header_pin = head_region(fp,initial.st_size,shape)
        aligned = (offset//ALLOCATIONGRANULARITY)*ALLOCATIONGRANULARITY
        begin = perf_counter()
        # ACCESS_COPY prevents writes to the base file and presents a writable view to torch.frombuffer.
        with mmap(fp.fileno(), offset-aligned+nbytes, access=ACCESS_COPY, offset=aligned) as mapped:
            alias = torch.frombuffer(mapped,dtype=torch.bfloat16,count=nbytes//2,offset=offset-aligned)
            matrix = alias.view(shape).clone() if device == "cpu" else alias.view(shape).to(device,non_blocking=False)
            del alias
        require(_file_identity(initial) == _file_identity(os.fstat(fp.fileno())),
                "owning_shard_changed_while_reading_lm_head")
        timing["map_and_materialize_head_wall_s"] = perf_counter()-begin
    require(tuple(matrix.shape) == shape and matrix.dtype == torch.bfloat16 and matrix.is_contiguous(),
            "loaded_lm_head_tensor_geometry_changed")
    return matrix, {
        "model_index_sha256":pins[INDEX], "model_configuration_sha256":pins[CONFIG],
        "owning_shard_sha256":actual_pin, "complete_owning_shard_bytes":initial.st_size,
        "owning_shard_safetensors_header_sha256":header_pin,
        "lm_head_shape":list(shape), "lm_head_storage_dtype":"BF16", "lm_head_payload_bytes":nbytes,
        "only_lm_head_tensor_payload_decoded":True,
        "whole_owning_shard_streamed_for_digest":True,
        "loader_wall":timing,
    }
