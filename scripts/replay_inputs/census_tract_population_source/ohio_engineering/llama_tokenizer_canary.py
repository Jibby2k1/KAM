"""Dry-run the exact archived Llama chat codec on invented Ohio-shaped inputs."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from ohio_projection import Tract, require
from ohio_roles import LETTERS, Tokenized, TupleCandidate, payload_words, qualify_grid, render_family, role_payload, select_ohio


STUDY = "kam-census-ohio-generated-llama-tokenizer-canary-v1"
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "uf-hpg-2024-04-19"
MODEL_RECEIPT_SHA256 = "d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab"
MODEL_CONFIG_SHA256 = "2430cee764b6530ff8673cf9ba8561e1d5a33152d503cd0de909ff5718261441"
TOKENIZER_SHA256 = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG_SHA256 = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
USER_HEAD = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
ASSISTANT_HEAD = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
USER_PREFIX = (128000, 128006, 882, 128007, 271)
ASSISTANT_SUFFIX = (128009, 128006, 78191, 128007, 271)
BOS, OPTION_IDS = 128000, (32,33,34)
VOCAB_SIZE = 128256
FAKE_SELECTION_KEY = bytes(range(32))
MAX_CANARY_WIDTH = 512


def digest(data):
    return sha256(data).hexdigest()


def verify_asset(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f"approved Llama asset hash failed: {path.name}")
    return data


def byte_prefix(text):
    return tuple(accumulate((len(char.encode("utf-8")) for char in text), initial=0))


@dataclass(frozen=True)
class EncodingAudit:
    captured: Tokenized
    offset_count: int
    multibyte_count: int


class ApprovedLlamaCodec:
    """Exact NQ-registered user turn and assistant start, with user character offsets."""

    bos_id = BOS
    option_ids = OPTION_IDS

    def __init__(self, root):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        model_root = root / "model"
        verify_asset(root / "model-sha256.txt", MODEL_RECEIPT_SHA256)
        model = json.loads(verify_asset(model_root / "config.json", MODEL_CONFIG_SHA256))
        require(model.get("model_type") == "llama" and model.get("vocab_size") == VOCAB_SIZE
                and model.get("hidden_size") == 4096 and model.get("num_hidden_layers") == 32,
                "approved Llama model configuration shape differs")
        tokenizer_bytes = verify_asset(model_root / "tokenizer.json", TOKENIZER_SHA256)
        config = json.loads(verify_asset(model_root / "tokenizer_config.json", TOKENIZER_CONFIG_SHA256))
        self.tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8", "strict"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        sandbox = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.template = sandbox.from_string(config["chat_template"])
        self.template_digest = digest(config["chat_template"].encode("utf-8"))
        self.special = {name: config[name] for name in ("bos_token", "eos_token")}
        self.declared_pretokenizer = json.loads(tokenizer_bytes)["pre_tokenizer"]
        require(all(self.raw(letter).ids == [option] for letter, option in zip(LETTERS, OPTION_IDS, strict=True)),
                "frozen Llama A/B/C token identities differ")

    def raw(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def wrap(self, text):
        require(bool(text) and text == text.strip() and "<|" not in text and "|>" not in text,
                "chat wrapper would trim the user text or parse a special marker")
        wrapped = self.template.render(messages=[{"role": "user", "content": text}],
                                       add_generation_prompt=True, **self.special)
        require(wrapped == USER_HEAD + text + ASSISTANT_HEAD, "registered chat wrapper produced different bytes")
        return wrapped

    def user_text(self, ids):
        decoded = self.tokenizer.decode(list(ids), skip_special_tokens=False)
        require(decoded.startswith(USER_HEAD) and decoded.endswith(ASSISTANT_HEAD),
                "native token sequence did not decode to the exact approved prefixes")
        return decoded[len(USER_HEAD):-len(ASSISTANT_HEAD)]

    def audit_encoding(self, text):
        wrapped = self.wrap(text)
        enc, bare = self.raw(wrapped), self.raw(text)
        ids = tuple(enc.ids)
        require(ids == (*USER_PREFIX, *bare.ids, *ASSISTANT_SUFFIX) and self.user_text(ids) == text
                and self.tokenizer.decode(enc.ids, skip_special_tokens=False) == wrapped,
                "chat wrapper altered the user token tape or exact UTF-8 roundtrip")
        start = len(USER_HEAD)
        offsets = tuple(enc.offsets[len(USER_PREFIX):-len(ASSISTANT_SUFFIX)])
        translated = tuple((lo-start, hi-start) for lo, hi in offsets)
        require(translated == tuple(bare.offsets) and len(translated) == len(bare.ids),
                "wrapped and unwrapped user character-offset tapes differ")
        raw_bytes, wrapped_bytes = text.encode("utf-8"), wrapped.encode("utf-8")
        raw_boundaries, wrapped_boundaries = byte_prefix(text), byte_prefix(wrapped)
        byte_start = len(USER_HEAD.encode("utf-8"))
        multibyte = 0
        for (lo, hi), (wlo, whi) in zip(translated, offsets, strict=True):
            require(0 <= lo < hi <= len(text), "registered user offsets do not cover a nonempty character range")
            a, b = raw_boundaries[lo], raw_boundaries[hi]
            wa, wb = wrapped_boundaries[wlo], wrapped_boundaries[whi]
            require((a+byte_start, b+byte_start) == (wa, wb)
                    and raw_bytes[a:b] == wrapped_bytes[wa:wb] == text[lo:hi].encode("utf-8"),
                    "character-offset translation lost exact UTF-8 boundaries")
            multibyte += b-a > hi-lo
        captured = Tokenized(ids, (None,)*len(USER_PREFIX) + translated + (None,)*len(ASSISTANT_SUFFIX))
        return EncodingAudit(captured, len(translated), multibyte)

    def encode(self, text):
        return self.audit_encoding(text).captured

    def continuation(self, text, letter):
        require(letter in LETTERS and len(letter) == 1, "unsupported assistant continuation")
        return tuple(self.raw(self.wrap(text) + letter).ids)


def audit_ascii_digit_inventory(codec):
    """Check the exact 1..3 digit inventory underlying the pretokenizer's number split."""
    split, bytelevel = codec.declared_pretokenizer["pretokenizers"]
    require(codec.declared_pretokenizer["type"] == "Sequence" and split["type"] == "Split"
            and split["behavior"] == "Isolated" and split["invert"] is False
            and r"\p{N}{1,3}" in split["pattern"]["Regex"] and bytelevel["type"] == "ByteLevel"
            and bytelevel["add_prefix_space"] is False and bytelevel["use_regex"] is False,
            "approved decimal pretokenizer contract differs")
    total = 0
    for width in (1,2,3):
        for value in range(10**width):
            word = f"{value:0{width}d}"
            local = codec.raw(word)
            require(len(local.ids) == 1 and local.offsets == [(0,width)]
                    and codec.tokenizer.decode(local.ids, skip_special_tokens=False) == word,
                    "an ASCII 1–3 digit chunk lacks one exact token")
            total += 1
    sizes = {}
    for width in (*range(1,10), 11):
        observed = set()
        for digit in "123456789":
            word = digit + ("00981372"*(width+1))[:width-1]
            for prefix, suffix in (("", " |"), ("Population | ", "\nNext row"), ("GEOID ", "?"), ("A. ", "")):
                info = codec.audit_encoding(prefix + word + suffix)
                lo, hi = len(prefix), len(prefix)+width
                start, end = payload_words(info.captured.offsets, (lo,hi))
                local_ids = tuple(token for lo_char in range(0,width,3) for token in codec.raw(word[lo_char:lo_char+3]).ids)
                require(info.captured.ids[start:end] == local_ids and end-start == (width+2)//3,
                        "a numeral did not preserve the exact width and fixed digit chunks")
                observed.add(end-start)
        require(len(observed) == 1, "decimal width canary yielded multiple tokenizer lengths")
        sizes[str(width)] = observed.pop()
    return {"exact_single_token_digit_chunks": total, "representative_widths_by_ascii_digits": sizes}


def invented_counties():
    values = ((1,7,9,24),(102,309,801,99),(1001,4062,9270,81),(100020003,470000009,880031990,921))
    result = []
    for local_county, population_row in enumerate(values, 991):
        county = f"39{local_county}"
        rows = []
        for local_tract, population in enumerate(population_row, 1):
            code = county + f"{local_tract:06d}"
            rows.append(Tract(county, code, "1400000US"+code, local_tract, population, population))
        result.append(tuple(rows))
    return tuple(result)


def run_generated(root):
    import jinja2
    import tokenizers

    codec = ApprovedLlamaCodec(root)
    digit_inventory = audit_ascii_digit_inventory(codec)
    unicode_probes = ("Probe café / cafe\u0301 | 東京 | 🌧️ | λ.", "Counts 099 in a São Paulo paragraph. 東京4?", "Aé中🙂B")
    unicode_reports = [codec.audit_encoding(text) for text in unicode_probes]
    require(all(item.multibyte_count > 0 for item in unicode_reports), "UTF-8 probe lacked multibyte token offsets")
    for text in unicode_probes:
        ids = codec.encode(text).ids
        require(all(codec.continuation(text, letter) == ids+(token,)
                    for letter, token in zip(LETTERS, OPTION_IDS, strict=True)), "Unicode canary answer id changed")
    fixtures = invented_counties()
    widths, receiver_positions = set(), set()
    total = 0
    for rows in fixtures:
        candidate = TupleCandidate(rows[:3], rows[3])
        for position in range(4):
            views = render_family(candidate, position, FAKE_SELECTION_KEY)
            qualified = qualify_grid(views, codec, max_tokens=MAX_CANARY_WIDTH)
            require(len(qualified) == 36 and all(view.source.foil_position != position for view in qualified),
                    "invented role lost a member or assigned its foil as target")
            widths.update(len(view.ids) for view in qualified)
            receiver_positions.update(view.preoption for view in qualified)
            total += len(qualified)
    selected = select_ohio(tuple(row for rows in fixtures for row in rows), owner_key=FAKE_SELECTION_KEY, codec=codec,
                           candidate_limit=1, max_tokens=MAX_CANARY_WIDTH, quotas=(1,1,1,1))
    wire, geometry, owner = role_payload(selected, FAKE_SELECTION_KEY, codec.option_ids)
    require(len(wire["rows"]) == len(geometry["rows"]) == len(owner["rows"]) == 144
            and len(owner["source_families"]) == 4 and selected.audit["matched_position_counts"] == [1,1,1,1]
            and Counter(row["answer_token_id"] for row in owner["rows"]) == dict.fromkeys(OPTION_IDS,48),
            "invented role assembly did not preserve exact width and answer balance")
    for bad in ("\nleading", "trailing\n", "literal <|eot_id|>"):
        try:
            codec.encode(bad)
        except ValueError:
            continue
        raise ValueError("native wrapper admitted trimmed content or prompt injection marker")
    return {
        "study": STUDY, "status": "generated_codec_and_no_write_role_assembly_passed", "model": MODEL, "revision": REVISION,
        "model_receipt_sha256": MODEL_RECEIPT_SHA256, "model_config_sha256": MODEL_CONFIG_SHA256,
        "tokenizer_sha256": TOKENIZER_SHA256, "tokenizer_config_sha256": TOKENIZER_CONFIG_SHA256,
        "chat_template_sha256": codec.template_digest,
        "runtime": {"tokenizers": tokenizers.__version__, "jinja2": jinja2.__version__},
        "implementation_sha256": digest(Path(__file__).read_bytes()),
        "role_implementation_sha256": digest(Path(__file__).with_name("ohio_roles.py").read_bytes()),
        "option_token_ids": list(OPTION_IDS), "bos_token_id": BOS, "native_chat_wrapper_exact": True,
        "native_single_token_letter_continuations": True, "utf8_byte_character_offsets_exact": True,
        "unicode_probe_count": len(unicode_reports), "multibyte_token_spans": sum(x.multibyte_count for x in unicode_reports),
        "digit_inventory": digit_inventory, "invented_families": 4, "invented_geometry_views": total,
        "generated_assembly_rows": len(wire["rows"]), "example_width_range": [min(widths),max(widths)],
        "preoption_range": [min(receiver_positions),max(receiver_positions)],
        "real_source_rows_opened": False, "model_run": False, "artifacts_written": False,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", required=True, type=Path, help="archive root with model-sha256.txt and model/ assets")
    args = parser.parse_args()
    try:
        print(json.dumps(run_generated(args.model_root), sort_keys=True, separators=(",", ":"), allow_nan=False))
    except (OSError, ImportError, ValueError, TypeError, KeyError) as error:
        sys.exit(f"Generated Llama tokenizer canary stopped: {error}")


if __name__ == "__main__":
    main()
