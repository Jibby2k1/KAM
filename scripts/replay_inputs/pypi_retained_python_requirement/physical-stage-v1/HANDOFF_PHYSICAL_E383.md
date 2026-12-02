# E383 first-round owner handoff

The source-only physical archive extracts under physical-stage-v1/. Check its out-of-band physical manifest digest and verify both manifests. Use local Python 3.11 with packaging 26.3.

    shasum -a 256 -c E383_PHYSICAL_STAGE.sha256
    shasum -a 256 -c E383_STAGE.sha256
    python3.11 -B fixture_e383.py
    python3.11 -B fixture_physical_e383.py
    python3.11 -B capture_e383.py plan | cmp - COMMISSIONING_PLAN.safe.json

A separately authorized owner run uses the single commissioning command below. The fresh directory must be absolute and resolve under an owner-controlled canonical parent.

    python3.11 -B capture_e383.py commissioning \
      --authorize owner-authorizes-E383-first-ten-Simple-Index-metadata-reads \
      --expected-frame-sha256 345da416ce3349097883a4619245dcd0f0c6fb60578b9b4349c2a766bccc9231 \
      --expected-physical-sha256 65c3db3d30f660d69e03390d196cd792d7c4eed894e29e72f7d43b0679a0f496 \
      --output-directory /absolute/fresh/owner-directory

The sole transferable output is commissioning.safe.json. Keep typed-projection.private.json owner-only. The directory and files are created with 0700 and 0600 modes. The positive result would be provisional first-round source capacity. The package contains no confirmation, replication or artifact download. The native path has not run in this staging work. [Frozen prospect](PROSPECTIVE_E383.md) · [First-round transport supplement](PHYSICAL_E383.md)
