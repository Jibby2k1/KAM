"""Acquire only the pinned author FinQA training object into owner custody."""
import hashlib
import http.client
from pathlib import Path
import os
import sys

HOST = "raw.githubusercontent.com"
PATH = "/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/train.json"
EXPECTED_BYTES = 78_216_616
EXPECTED_BLOB = "a6c2c5a60f9abe3fba5a793cc4d9e1dee2e09209"


def main():
    output = Path(sys.argv[1])
    assert output.is_absolute() and output.parent.resolve() == output.parent
    assert output.parent.is_dir() and not output.exists() and not output.is_symlink()
    connection = http.client.HTTPSConnection(HOST, timeout=45)
    try:
        connection.request("GET", PATH,
                           headers={"Accept-Encoding":"identity","User-Agent":"KAM-retrieval-research"})
        response = connection.getresponse()
        headers = response.headers
        assert response.status == 200 and len(headers.as_bytes()) <= 32 * 1024
        assert headers.get_all("Content-Encoding", []) in ([], ["identity"])
        assert not headers.get_all("Location") and not headers.get_all("Content-Range")
        assert headers.get_all("Content-Length", []) == [str(EXPECTED_BYTES)]
        body = response.read(EXPECTED_BYTES+1)
        assert len(body) == EXPECTED_BYTES
        exact = hashlib.sha1(f"blob {EXPECTED_BYTES}\0".encode() + body).hexdigest()
        assert exact == EXPECTED_BLOB
    finally:
        connection.close()
    with os.fdopen(os.open(output,os.O_WRONLY | os.O_CREAT | os.O_EXCL,0o600),"wb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    print(hashlib.sha256(body).hexdigest())


if __name__ == "__main__":
    main()
