"""Check exact public action-log response headers without reading a response body."""

from argparse import ArgumentParser
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import signal
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


HERE = Path(__file__).resolve().parent
URL = "https://www.R-project.org/nosvn/actions/actions.rds"
RESEARCH_AGENT = "KAM-CRAN-Publish-Clock/1.0 (+https://github.com/Jibby2k1/KAM)"
PROTOCOL_DIGEST = "bd050595d7e0f5c7b70ce090f50c869e55c652252d64ab5c63d4d4afbfab9a74"
PRIOR_DIGEST = "27fa6de8a4d2c067c85d4c9cfd96c988a0677ff3a768067c03af9ade0afafc60"
MEDIA_TYPES = {
    "text/plain", "application/octet-stream", "application/x-r-data", "application/x-rds",
    "application/gzip", "application/x-gzip", "application/x-xz",
}
FIELDS = ("Content-Length", "ETag", "Last-Modified", "Content-Encoding", "Content-Type")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def projection(fields):
    counts = {name: len(fields.get_all(name, [])) for name in FIELDS}
    if any(counts[n] != 1 for n in FIELDS[:3]) or any(counts[n] > 1 for n in FIELDS[3:]):
        return {"admitted": False, "reason": "missing or ambiguous representation header", "counts": counts}
    length, etag, modified = (fields[n] for n in FIELDS[:3])
    encoding = fields["Content-Encoding"] if counts["Content-Encoding"] else "identity"
    mime = fields["Content-Type"].partition(";")[0].strip().lower() if counts["Content-Type"] else None
    try:
        stamp = parsedate_to_datetime(modified)
        aware = stamp.utcoffset() is not None
    except (AttributeError, IndexError, TypeError, ValueError):
        aware = False
    size_matches = bool(re.fullmatch(r"[0-9]{1,8}", length)) and 0 < int(length) <= 8 << 20
    strong = bool(re.fullmatch(r'"[!#-~]*"', etag, flags=re.ASCII))
    if not (size_matches and strong and aware and encoding == "identity" and (mime is None or mime in MEDIA_TYPES)):
        return {"admitted": False, "reason": "representation header value failed", "counts": counts}
    return {"admitted": True, "counts": counts, "length": int(length), "etag": etag,
            "last_modified": modified, "encoding": encoding, "media_type": mime}


def qualify(observations):
    return len(observations) == 2 and observations[0] == observations[1] and passed(observations[0])


def passed(observation):
    return (observation.get("status") == 200 and observation.get("exact_url") is True
            and observation.get("header_projection", {}).get("admitted") is True)


def timeout_handler(*_):
    raise TimeoutError("HEAD wall deadline")


def request_head(timeout):
    request = Request(URL, method="HEAD", headers={
        "Accept-Encoding": "identity", "Connection": "close", "User-Agent": RESEARCH_AGENT,
    })
    client = build_opener(ProxyHandler({}), NoRedirect())
    old = signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        with client.open(request, timeout=timeout) as response:
            return {"status": response.status, "exact_url": response.geturl() == URL,
                    "header_projection": projection(response.headers)}
    except HTTPError as error:
        error.close()
        return {"status": error.code, "exact_url": False}
    except (URLError, OSError, TimeoutError) as error:
        return {"error_class": type(error).__name__}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def run(output):
    assert sha256((HERE / "PROSPECTIVE_E296.md").read_bytes()).hexdigest() == PROTOCOL_DIGEST
    assert sha256((HERE / "e295-header-stop.json").read_bytes()).hexdigest() == PRIOR_DIGEST
    assert output.parent.stat().st_mode & 0o077 == 0 and not output.exists()
    started = monotonic()
    observations = [request_head(10)]
    if passed(observations[0]):
        sleep(2)
        remaining = 28 - (monotonic() - started)
        if remaining > 0:
            observations.append(request_head(min(10, remaining)))
    result = {"study": "kam-e296-cran-exact-head-recheck-v1", "source_url": URL,
              "head_requests": len(observations), "observations": observations,
              "qualified_two_head_representation_candidate": qualify(observations),
              "body_requests": 0, "body_bytes": 0, "native_rows": 0, "qualified_cutoff_pairs": 0,
              "earlier_stop_sha256": PRIOR_DIGEST, "protocol_sha256": PROTOCOL_DIGEST}
    result_bytes = (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
    with output.open("xb") as handle:
        handle.write(result_bytes)
    print(sha256(result_bytes).hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
