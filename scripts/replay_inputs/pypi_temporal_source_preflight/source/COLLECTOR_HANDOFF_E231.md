# E231 bounded metadata collector

The collector authenticates the original protocol, source lock, and six-file offline source manifest before constructing a request. It executes two chronological rounds over the same 16 normalized project URLs on the official PyPI Simple JSON route. Every request uses the official JSON media type and identity encoding, has a 10-second socket timeout, and closes its response before waiting one second for another request. The POSIX process timer enforces the 120-second capture limit. The application reads at most 384 KiB per response and 8 MiB in total. Content-length and framing checks occur before body reads when the headers supply a length. A response at the cap with no known framing length must stop because EOF was not established within the budget.

The private result has owner-only file and directory modes. It records UTC start and completion times, attempt and byte counts, original response SHA-256, canonical snapshot SHA-256, zero retry and redirect counts, and a reason for any early stop. Status checks close HTTP error responses without reading an error page. The client makes no follow-up decision from a distribution, wheel, metadata sidecar, or redirect URL. Canonical comparison preserves all JSON values while sorting documented unordered arrays and object fields. It may accept different wire order or whitespace. The raw commitments record that distinction. Content is sealed under the capture path with no oracle evaluated.

Run the no-network fixture in the same Python environment as the previous E231 oracle, with `packaging==26.3`.

```sh
shasum -a 256 -c E231_SOURCE_PACKAGE.sha256
shasum -a 256 -c E231_COLLECTOR_PACKAGE.sha256
scratch=$(mktemp -d)
python3.11 -B fixture_collect_e231.py --output "$scratch/fixture.json"
cmp "$scratch/fixture.json" generated-collector-receipt.json
```

The next command is the single authorized capture. Use a fresh output path with an owner-only parent. On any stop keep the partial capture receipt and its physical attempt count. The offline oracle command applies only after the capture status is verified.

```sh
python3.11 -B collect_e231.py --output "$PRIVATE_CAPTURE"
pin=$(shasum -a 256 "$PRIVATE_CAPTURE/capture.json" | cut -d ' ' -f 1)
python3.11 -B oracle_e231.py --capture "$PRIVATE_CAPTURE" --capture-sha "$pin" \
  --output "$PRIVATE_AGGREGATE"
```

The oracle independently hydrates and computes the matching canonical commitment over all pairs. Raw capture bodies and per-project receipt records stay in their private path. An externally shared result can use the offline count-only source summary.
