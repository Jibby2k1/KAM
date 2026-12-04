"""Exercise production-size owner custody with invented, exact native-tokenizer inputs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from issue_ohio_engineering import CANDIDATE_LIMIT, QUOTAS, MAX_TOKENS, materialize
from llama_tokenizer_canary import ApprovedLlamaCodec
from ohio_projection import Tract
from ohio_roles import select_ohio


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", required=True, type=Path)
    args = parser.parse_args()
    codec = ApprovedLlamaCodec(args.model_root)
    tracts = []
    for index in range(24):
        county = f"39{900 + index}"
        for i, value in enumerate((101 + index, 251 + index, 901 + index, 76), 1):
            code = f"{county}{i:06d}"
            tracts.append(Tract(county, code, "1400000US" + code, i, value, value))
    key = bytes(range(32))
    selection = select_ohio(tracts, owner_key=key, codec=codec, candidate_limit=CANDIDATE_LIMIT,
                            max_tokens=MAX_TOKENS, quotas=QUOTAS)
    with TemporaryDirectory() as tmp:
        inputs = SimpleNamespace(out=Path(tmp), job="703", stage_sha256="a"*64,
                                 protocol_sha256="b"*64, history_sha256="c"*64)
        result, digest = materialize(inputs, key, {"scope":"Ohio engineering only"}, {"generated":True},
                                     SimpleNamespace(audit={"generated":True}), selection, codec)
        assert sha256(result.read_bytes()).hexdigest() == digest
        safe = json.loads(result.read_bytes())
        assert safe["geometry_pass"] and safe["view_count"] == 864 and not safe["held_role_issued"]
        assert not any(row.code in result.read_text() for row in tracts)
        assert len(list(result.parent.rglob("*.private.json"))) == 3
        assert all(path.stat().st_mode & 0o777 == 0o600 for path in result.parent.rglob("*.json"))
    print("Verified all 864 generated native-tokenizer views and protected owner/worker separation.")


if __name__ == "__main__":
    main()
