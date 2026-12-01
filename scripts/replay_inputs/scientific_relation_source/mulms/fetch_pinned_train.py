"""Fetch only the exact author train member committed by the source protocol."""
import hashlib
import json
import os
import pathlib
import sys
import urllib.parse
import urllib.request

LOCK = "da2dbc2aefe80ba6e070d71b858f285f822f846933fc586e9e00efaf1125cdae"


class RestrictRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        allowed = parsed.hostname in {
            "huggingface.co", "cas-bridge.xethub.hf.co", "cdn-lfs.huggingface.co",
            "cdn-lfs-us-1.huggingface.co", "us.aws.cdn.hf.co",
        }
        if parsed.scheme != "https" or not allowed or parsed.username:
            raise RuntimeError("redirect outside the publisher's storage hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def main(out):
    raw_protocol = pathlib.Path(__file__).with_name("protocol.json").read_bytes()
    assert hashlib.sha256(raw_protocol).hexdigest() == LOCK
    source = json.loads(raw_protocol)["source"]
    revision, member = source["revision"], source["parquet"]
    endpoint = f"https://huggingface.co/datasets/timo-pierre-schrader/MuLMS/resolve/{revision}/{member}"
    assert out.name == "train-00000-of-00001.parquet"
    out.parent.mkdir(mode=0o700, exist_ok=True)
    request = urllib.request.Request(endpoint, headers={"User-Agent": "KAM-public-train-source-audit"})
    with urllib.request.build_opener(RestrictRedirects()).open(request, timeout=20) as response:
        expected = source["member_bytes"]
        cap = source["max_transfer_payload_bytes"]
        announced = response.headers.get("Content-Length")
        if announced is not None and int(announced) != expected:
            raise ValueError("unexpected advertised train file length")
        assert expected < cap
        raw = response.read(cap)
    if len(raw) != expected or hashlib.sha256(raw).hexdigest() != source["member_sha256"]:
        raise ValueError("train length or SHA-256 mismatch")
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode=0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
    print(f"Verified {len(raw)} training payload bytes at SHA-256 {source['member_sha256']}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
