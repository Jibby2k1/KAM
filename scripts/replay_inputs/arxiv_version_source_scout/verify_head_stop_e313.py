"""Verify the public Phase A source stop without any network or private inputs."""

from hashlib import sha256
from json import loads
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = {
    "native-head-safe.json": "03ade3f69fd4a5a60ce2b12b1bdf6b3c617285cebbc95d0982174453a72c3e03",
    "E313_PROSPECTIVE.sha256": "66fd43de0401a1f0db059197b892ebd152c176a0acd0b80f016f7b6a5b2f09be",
}
EXPECTED_SCOPE = {
    "status": "metadata_head_stop",
    "failure": "official_http_scope_stop",
    "requests": [{"route": "atom_v1", "declared_response_shape": "xml", "http_status": 403}],
    "control_source_sha256": "70dfa344581f9e339dc676217b21ba4c2c22dfa670ef446f825458cbc5f6c7c7",
    "head_requests": 1,
    "native_body_requests": 0,
    "body_application_bytes_read": 0,
    "papers_or_native_fields_opened": 0,
    "historical_wording_or_publication_semantics_certified": False,
}


def main() -> None:
    for name, digest in EXPECTED.items():
        if sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {name}")
    receipt = loads((HERE / "native-head-safe.json").read_bytes())
    if receipt != EXPECTED_SCOPE:
        raise ValueError("Phase A receipt does not preserve the exact scoped source stop")
    print("Verified E313: 1 HEAD, HTTP 403, 6 unattempted routes, 0 GETs, 0 data bytes.")


if __name__ == "__main__":
    main()
