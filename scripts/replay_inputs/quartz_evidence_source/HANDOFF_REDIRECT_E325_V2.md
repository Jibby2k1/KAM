# E325 single redirect-shape diagnostic

The original train resolver returned HTTP 302 and stopped at the frozen destination check. The original proposed acquisition, exact stage, source package and stop receipt remain immutable. This separate diagnostic reauthenticates them and exposes only a fixed coarse destination classification and independent metadata checks. It cannot admit data acquisition.

## Offline replay

```bash
shasum -a 256 -c SHA256SUMS
python3 -B fixture_redirect_e325.py
```

Generated fixtures check the request serialized by the standard library with a fake direct socket, server certificate and hostname settings, malformed or duplicate metadata, all four destination categories, and absence of raw URL, secret suffix or body read. No fixture contacts the publisher data resolver.

## Optional single reviewed operation

Use this one command only through separate owner-local network review.

```bash
python3 -I -B /private/tmp/kam-dec01/quartz_evidence_transfer_source/redirect-diagnostic-v2/redirect_diagnostic_e325.py
```

The fixed reservation uses one fresh `owner-run` directory and one HEAD to the same original immutable train resolver, with the original descriptive headers and 12-second budget. There is no validation HEAD, request query or credential, GET, redirect follow, alternate source, locator refresh or retry. It reads no response body. Collect only `owner-run/redirect-shape.safe.json`.

The classifier first separates the scheme, authority and path from any opaque suffix. It records at most the presence of a query delimiter and checks for a fragment delimiter. It does not interpret query keys or values, persist the Location, or commit a digest of that Location.

| Category | Fixed test |
| --- | --- |
| `same_hf_static_cache` | Exact immutable train cache route on same-host absolute HTTPS or single-slash root-relative representation. The tested unescaping applies to path separators only. |
| `registered_xet_host_path` | Original exact Xet host and path with HTTPS, no userinfo, port or fragment. This reports shape alone and does not validate signatures, credentials or expiry. |
| `official_cdn_metadata_host` | One of the four exact CDN/LFS hosts named in the publisher's official documentation with a bounded, clean path. This is a reporting category. |
| `other` | Missing, ambiguous, unsupported or nonmatching destination. Unknown strings never appear in the receipt. |

Separate observation fields report exact pinned revision match, linked size syntax and cap, declared length, and linked ETag SHA-256 shape. Where both the exact revision and a valid digest claim are present, the receipt stores a SHA-256 commitment of the normalized ASCII claim. The claim itself and the real body are unverified. A direct 200 gets its own metadata label. Other statuses stay outside the original valid status scope. The native output always records zero body bytes opened and no newly authorized transfer.

- [Original source prospect](/private/tmp/kam-dec01/quartz_evidence_transfer_source/PROSPECTIVE_QUARTZ_SOURCE.md)
- [Publisher CDN metadata table](https://huggingface.co/docs/hub/models-downloading#downloading-behind-a-proxy-or-firewall)
- [Publisher client source for relative redirect behavior](https://github.com/huggingface/huggingface_hub/blob/v0.34.0/src/huggingface_hub/file_download.py)
