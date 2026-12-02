"""Offline direct-transport and observed CDN handoff controls."""
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import MagicMock, patch
from urllib.parse import urlsplit

from common_e325 import ROLES, digest
from fixture_e325 import CONFIG, STAGE, SYNTHETIC, Reply, stub_head
import transport_e325 as transport


def current_locator(host="us.aws.cdn.hf.co", when=None):
    if when is None:
        when = transport.utcnow() + timedelta(minutes=30)
    return (
        "https://" + host + "/xet-bridge-us/" + "e" * 24 + "/" + "c" * 64 +
        "?Policy=synthetic%3d%3D&Signature=fixture%2Bq&Key-Pair-Id=fixtureprivate&Expires=" +
        str(int(when.timestamp())) + "&Hash-Algorithm=fixtureopaque&response-content-disposition=opaque%20Q" +
        "&publisher-future-a=literal=sequence&publisher-future-b=%2f%2F&publisher-future-c=47"
    )


class VerifiedCdnTransport(TestCase):
    def test_both_named_objects_and_no_value_in_safe_output(self):
        for host in sorted(transport.CDN_HOSTS):
            with self.subTest(host=host), TemporaryDirectory() as tmp:
                parent = Path(tmp)
                head, out = parent / "head", parent / "bodies"
                head.mkdir(mode=0o700)
                out.mkdir(mode=0o700)
                route = {r: current_locator(host) + "&generate=" + r for r in ROLES}
                by_resolver = {CONFIG[r]["exact_resolver_url"]: r for r in ROLES}
                by_route = {uri: role for role, uri in route.items()}

                def query(method, uri, headers):
                    if method == "HEAD":
                        self.assertEqual(headers, {})
                        role = by_resolver[uri]
                        return stub_head(role, route[role])
                    self.assertEqual(headers, {"If-Match": "*"})
                    raw = SYNTHETIC[by_route[uri]]
                    return Reply(uri, 200, {"Content-Length": str(len(raw))}, raw)

                head_ledger, get_ledger = [], []
                head_pin = transport.head_phase(head, STAGE, CONFIG, query, head_ledger)
                cold = (head / transport.HEAD_RECEIPT).read_bytes()
                self.assertNotIn(b"fixtureprivate", cold)
                self.assertNotIn(b"publisher-future-a", cold)
                self.assertNotIn(b"Policy=", cold)
                custody = transport.load_head(head, STAGE, head_pin, CONFIG)
                objects_pin = transport.acquire_phase(out, STAGE, head_pin, custody, query, get_ledger)
                objects, report = transport.verify_acquisition(out, STAGE, objects_pin)
                self.assertEqual(report["rows_read"], 0)
                self.assertEqual(len(objects), 2)
                self.assertEqual([e["role"] for e in head_ledger], list(ROLES))
                self.assertEqual([e["role"] for e in get_ledger], list(ROLES))

    def test_cdn_invalid_name_and_target_controls(self):
        good = current_locator()
        cases = (
            good.replace("us.aws.cdn.hf.co", "us.aws.cdn.hf.co.invalid"),
            good.replace("us.aws.cdn.hf.co", "us.aws.cdn.hf.co:443"),
            good.replace("us.aws.cdn.hf.co", "fake@us.aws.cdn.hf.co"),
            good.replace("/xet-bridge-us/", "/other/"),
            good + "#",
            good + "&Policy=duplicate",
            good.replace("Policy=", "Other="),
            good.replace("Policy=", "Pol%69cy="),
            good + "&ExtraA=1&ExtraB=2&ExtraC=3",
            good + "&Empty=",
            current_locator(when=transport.utcnow() - timedelta(seconds=1)),
            current_locator(when=transport.utcnow() + timedelta(days=2)),
        )
        for bad in cases:
            with self.subTest(case=cases.index(bad)), self.assertRaises(transport.Stop):
                transport.signed_expiration(bad)

    def test_direct_client_preserves_exact_origin_wire_bytes_and_closes(self):
        locator = current_locator()
        origin = CONFIG["train"]["exact_resolver_url"]
        state = transport.OneRequest()
        target = urlsplit(locator)
        fake = MagicMock()
        reply = fake.getresponse.return_value
        with patch.object(transport, "HTTPSConnection", return_value=fake) as connect, patch.object(transport, "sleep"):
            with state("GET", locator, {"If-Match": "*"}) as raw:
                self.assertEqual(raw.geturl(), locator)
                raw.read(5)
            connect.assert_called_once()
            self.assertEqual(connect.call_args.args, (target.netloc, 443))
            self.assertEqual(fake.request.call_args.args, ("GET", target.path + "?" + target.query))
            self.assertEqual(reply.close.call_count, 1)
            self.assertEqual(fake.close.call_count, 1)
            with self.assertRaises(transport.Stop), state("HEAD", locator, {}):
                self.fail("never connects")
            with self.assertRaises(transport.Stop), state("GET", origin, {"Authorization": "synthetic"}):
                self.fail("never connects")
            connect.assert_called_once()

    def test_transfer_encoding_redirect_changed_content_each_block(self):
        uri = current_locator()
        raw = SYNTHETIC["train"]
        row = {"role": "train", "locator_kind": "single_head_signed_xet",
               "encoded_bytes": len(raw), "sha256": digest(raw)}
        for status, headers, payload in (
            (302, {"Content-Length": str(len(raw))}, raw),
            (200, {"Location": uri, "Content-Length": str(len(raw))}, raw),
            (200, {"Transfer-Encoding": "chunked", "Content-Length": str(len(raw))}, raw),
            (200, {"Content-Length": str(len(raw))}, raw[:-1]),
            (200, {"Content-Length": str(len(raw))}, b"x" * len(raw)),
        ):
            reply = Reply(uri, status, headers, payload)
            with self.subTest(status=status, headers=tuple(headers), bytes=len(payload)), self.assertRaises(transport.Stop):
                transport.fetch_object(lambda *_: reply, row, uri, [])


if __name__ == "__main__":
    main()
