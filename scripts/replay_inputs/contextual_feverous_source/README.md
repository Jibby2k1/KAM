# E633 development header-context census

The score-free census tests how visible labels change when all cells receive the same deterministic display-header rule. The fallback preserves existing bare-value scope on unsupported table layouts. [Prospective rule](PROSPECTIVE_E633.md)

Verify the stage with \`shasum -a 256 -c E633_STAGE.sha256\` and run \`python3.11 -B fixture_e633.py | cmp - generated.safe.json\`. The owner run accepts the immutable E626 source via --old-stage, the exact E626 aggregate via --e626-safe, and the same --validation-dir, --e622-safe, --e624-method, --e625-safe and --carrier as E626. Supply the stage digest via --stage-sha256 and a fresh owner-local --output. The raw caller credentials and publisher roles are unchanged. The only output is the aggregate JSON receipt.
