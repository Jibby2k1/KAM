"""Bounded cURL capture of only the two authorized evolveQA AWS annotations."""
from argparse import ArgumentParser
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import census_e488 as census

HEADERS_BOUND = {"content-type", "content-length", "content-encoding", "etag", "location", "transfer-encoding"}
HEADER_CAP = 32_768
TOTAL_SECONDS = 50.0
TRANSFER_SECONDS = 22
CONNECT_SECONDS = 8
MIN_CURL = (8, 4, 0)
CURL = Path("/usr/bin/curl")


def cleaned_env():
    return {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}


def verify_curl():
    result = subprocess.run([str(CURL), "--disable", "--version"], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
                            env=cleaned_env(), timeout=3)
    prefix = re.match(rb"curl ([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})(?: |-|\n)", result.stdout)
    census.need(result.returncode == 0 and prefix is not None
                and tuple(map(int, prefix.groups())) >= MIN_CURL,
                "curl-8.4-or-newer-required-for-body-cap")


def command(source, body, headers):
    return [str(CURL), "--disable", "--silent", "--fail", "--http1.1", "--globoff",
            "--proto", "=https", "--proto-redir", "=https", "--noproxy", "*",
            "--request", "GET", "--retry", "0", "--max-redirs", "0",
            "--connect-timeout", str(CONNECT_SECONDS), "--max-time", str(TRANSFER_SECONDS),
            "--max-filesize", str(source.exact_bytes),
            "--header", "Accept: " + census.MEDIA, "--header", "Accept-Encoding: identity",
            "--header", "Connection: close", "--output", str(body), "--dump-header", str(headers),
            "--write-out", "%{http_code}\n%{url_effective}\n%{size_download}\n%{num_redirects}\n",
            "--url", source.url]


def parse_headers(raw, source):
    census.need(0 < len(raw) <= HEADER_CAP and raw.endswith(b"\r\n\r\n"), "bounded-response-headers")
    header_lines = raw[:-4].split(b"\r\n")
    census.need(re.fullmatch(rb"HTTP/1\.1 200(?: [ -~]*)?", header_lines[0]) is not None,
                "scope-single-http-200")
    bindings = {}
    for line in header_lines[1:]:
        match = re.fullmatch(rb"([!#$%&'*+.^_`|~0-9A-Za-z-]+):([\x09\x20-\x7e\x80-\xff]*)", line)
        census.need(match is not None, "ambiguous-response-header")
        name = match[1].decode("ascii").lower()
        if name in HEADERS_BOUND:
            census.need(name not in bindings, "duplicate-binding-header")
            bindings[name] = match[2].strip(b" \t")
    etag = re.fullmatch(rb'(?:W/)?"([0-9a-f]{64})"', bindings.get("etag", b""))
    census.need(bindings.get("content-type", b"").lower() == census.MEDIA.encode()
                and bindings.get("content-length") == str(source.exact_bytes).encode()
                and bindings.get("content-encoding", b"identity").lower() == b"identity"
                and "location" not in bindings and "transfer-encoding" not in bindings
                and etag is not None and etag[1] == source.etag.encode(),
                "publisher-head-bindings")


def read_scratch(path, cap):
    with path.open("rb") as stream:
        result = stream.read(cap + 1)
    census.need(len(result) <= cap, "curl-response-output-cap")
    return result


def one_get(source, runner=subprocess.run):
    with tempfile.TemporaryDirectory(prefix="kam-e488-wire-") as lane:
        root = Path(lane)
        body, headers = root / "payload", root / "headers"
        result = runner(command(source, body, headers), stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
                        env=cleaned_env(), timeout=TRANSFER_SECONDS + 2)
        census.need(result.returncode == 0, "curl-transfer-failed")
        expected = f"200\n{source.url}\n{source.exact_bytes}\n0\n".encode()
        census.need(result.stdout == expected, "curl-exact-url-status-length-and-redirects")
        parse_headers(read_scratch(headers, HEADER_CAP), source)
        raw = read_scratch(body, source.exact_bytes)
        census.check_body(raw, source)
    return raw


def capture(args):
    sources = census.locked_stage(args.stage_sha256)
    census.canonical_new(args.output)
    verify_curl()
    end = time.monotonic() + TOTAL_SECONDS
    raw = []
    for source in sources:
        census.need(time.monotonic() + TRANSFER_SECONDS + 2 <= end, "total-capture-wall-limit")
        raw.append(one_get(source))
    census.need(time.monotonic() <= end and sum(map(len, raw)) == census.CAP, "two-object-capture-budget")

    args.output.mkdir(mode=0o700)
    try:
        for filename, payload in zip(census.FILES, raw):
            census.write_owner(args.output / filename, payload)
        receipt = census.transport_receipt(args.stage_sha256, sources, raw)
        return census.write_owner(args.output / "transport.safe.json", census.encode(receipt))
    except BaseException:
        shutil.rmtree(args.output)
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    try:
        print(capture(parser.parse_args()))
    except census.Stop as err:
        raise SystemExit(str(err)) from None
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        raise SystemExit("exact-two-object-capture-stopped-before-safe-receipt") from None


if __name__ == "__main__":
    os.umask(0o077)
    main()
