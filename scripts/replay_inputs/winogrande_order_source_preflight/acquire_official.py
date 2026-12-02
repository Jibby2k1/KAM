"""One HEAD and one bounded GET to the checksum-pinned AI2 WinoGrande release."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

URL = "https://storage.googleapis.com/ai2-mosaic/public/winogrande/winogrande_1.1.zip"
EXPECTED_BYTES = 3_395_492
EXPECTED_HASH = "3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318"
PLAN = "d93f0d837ef43e5ba3094082d3dd73aedbc99b197ca3e3d8e52596e0d15f6fe7"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    assert sha256(Path("PROSPECTIVE_E224.md").read_bytes()).hexdigest() == PLAN
    directory = Path("official-release-v1")
    directory.mkdir(mode=0o700, exist_ok=False)
    report = {
        "source": URL, "registered_sha256": EXPECTED_HASH, "registered_bytes": EXPECTED_BYTES,
        "prospective_sha256": PLAN, "head_attempts": 1, "get_attempts": 0,
        "data_member_reads": 0, "physical_bytes_read": 0, "verified": False,
    }
    opener = build_opener(NoRedirect())
    headers = {"Accept-Encoding": "identity", "User-Agent": "KAM-research-archive-verification"}
    try:
        with opener.open(Request(URL, headers=headers, method="HEAD"), timeout=20) as response:
            report["head_status"] = response.status
            report["head_length"] = response.headers.get("Content-Length")
            if response.geturl() != URL or response.status != 200 or report["head_length"] != str(EXPECTED_BYTES):
                raise ValueError("unexpected source HEAD identity or length")
        report["get_attempts"] = 1
        with opener.open(Request(URL, headers=headers, method="GET"), timeout=30) as response:
            report["get_status"] = response.status
            report["get_length"] = response.headers.get("Content-Length")
            if response.geturl() != URL or response.status != 200 or report["get_length"] != str(EXPECTED_BYTES):
                raise ValueError("unexpected source GET identity or length")
            body = response.read(EXPECTED_BYTES + 1)
            report["physical_bytes_read"] = len(body)
        report["observed_sha256"] = sha256(body).hexdigest()
        if len(body) != EXPECTED_BYTES or report["observed_sha256"] != EXPECTED_HASH:
            raise ValueError("archive bytes differ from the published checksum")
        with (directory / "winogrande_1.1.zip").open("xb") as archive:
            archive.write(body)
        report["verified"] = True
    except (HTTPError, URLError, TimeoutError, ValueError) as error:
        report["stop_reason"] = type(error).__name__
        report["http_error_status"] = getattr(error, "code", None)
        if type(error) is ValueError:
            report["stop_detail"] = str(error)
    frozen = json.dumps(report, indent=2, sort_keys=True) + "\n"
    with (directory / "transport.json").open("x") as receipt:
        receipt.write(frozen)
    print(frozen, end="")
    if not report["verified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
