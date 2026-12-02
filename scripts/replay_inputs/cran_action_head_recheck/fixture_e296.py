"""Exercise header framing and two-observation identity without network access."""

from email.message import Message
import json

from headers_e296 import passed, projection, qualify


REQUIRED = {"Content-Length": "2340748", "ETag": '"opaque-key"',
            "Last-Modified": "Wed, 02 Dec 2026 01:34:03 GMT"}


def make(*extra, overrides=None):
    message = Message()
    for key, value in ({**REQUIRED, **(overrides or {})}).items():
        if value is not None:
            message[key] = value
    for key, value in extra:
        message[key] = value
    return projection(message)


def observation(headers, *, status=200, exact_url=True):
    return {"status": status, "exact_url": exact_url, "header_projection": headers}


def main():
    optional = make()
    valid = observation(optional)
    typed = make(("Content-Type", "Application/Octet-Stream; param=abc"))
    assert optional["admitted"] and optional["media_type"] is None
    assert typed["admitted"] and typed["media_type"] == "application/octet-stream"
    rejected = {
        "duplicate MIME": make(("Content-Type", "application/octet-stream"), ("Content-Type", "application/octet-stream")),
        "duplicate length": make(("Content-Length", "2340748")),
        "duplicate ETag": make(("ETag", '"opaque-key"')),
        "duplicate encoding": make(("Content-Encoding", "identity"), ("Content-Encoding", "identity")),
        "invalid MIME": make(("Content-Type", "???")),
        "unlisted MIME": make(("Content-Type", "application/javascript")),
        "nonidentity": make(("Content-Encoding", "gzip")),
        "weak ETag": make(overrides={"ETag": 'W/"opaque-key"'}),
        "unbound ETag": make(overrides={"ETag": "*"}),
        "missing ETag": make(overrides={"ETag": None}),
        "length cap": make(overrides={"Content-Length": str((8 << 20) + 1)}),
        "zero length": make(overrides={"Content-Length": "0"}),
        "missing length": make(overrides={"Content-Length": None}),
        "naive modification clock": make(overrides={"Last-Modified": "Wed, 02 Dec 2026 01:34:03"}),
    }
    assert all(not headers["admitted"] for headers in rejected.values())
    assert passed(valid) and qualify([valid, valid])
    mismatches = [observation(typed), observation(optional, exact_url=False),
                  observation(optional, status=302), observation(make(overrides={"ETag": '"other-key"'}))]
    assert not qualify([valid]) and all(not qualify([valid, other]) for other in mismatches)
    print(json.dumps({"positive_header_cases": 2, "invalid_header_cases": sorted(rejected),
                      "nonqualifying_pair_controls": 5, "head_requests": 0}, sort_keys=True))


if __name__ == "__main__":
    main()
