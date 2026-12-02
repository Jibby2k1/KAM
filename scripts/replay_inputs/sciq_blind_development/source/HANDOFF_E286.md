# SciQ development review handoff

This protocol supplies two separately shuffled 96-view packets over the same 48 SciQ validation components and 48 unique official-training donor components. Only the two packet files and shared rubric should be released to the independent reviewers, with each reviewer receiving their own packet only. The generated terminal tests verify exact cutoff behavior and blind packet mutations. Condition maps and the original answer role stay with the custodian.

Verify both code locks using `shasum -a 256 -c E286_PREPARE.sha256` and `shasum -a 256 -c E286_TERMINAL.sha256`. Use a fresh protected output path. Each reviewer can read the rubric `REVIEW_RULES_E286.md` and only `native-review-private-v1/reviewers/reviewer-X.jsonl` for their assigned letter. Require a complete owner-local mode-0600 journal with 96 presentation numbers. Have each reviewer independently report the SHA-256 of their final journal. Neither reviewer reads the other packet, condition maps, source material, or any key before handing off.

Use `verify_packets_e286.py` with the sealed stage digest to validate both packet orders and every presented wire against the private pair plan before handing off. This checker promises no truth or judgment input. `fixture_terminal_e286.py` exercises equality at the gate, a one-pair failure, tampered maps or packets, duplicate ownership and malformed judgment files.

After receipt of both complete sealed judgments, the authorized local custodian may grade using `grade_e286.py`. The program takes the packet directory, packet receipt digest, both journal paths and separately reported SHA-256 values, the original E270 role receipt, the exact existing `validation/scorer/standard-labels.json` path, and a fresh output. The test answer role is never accepted. The script requires an owner-local release file and explicitly supplied SHA-256 for the release. Its JSON keys are listed below. Verify both submitted journal digests and roles before creating this release. Do not deliver material to HPG.

```json
{
  "study": "kam-e286-sciq-blind-development-qualification-v1",
  "stage_sha256": "<native safe receipt SHA-256>",
  "purpose": "e286-owner-local-terminal-v1",
  "authorized_validation_truth_join": true,
  "judgment_sha256": {"a": "<reported A SHA-256>", "b": "<reported B SHA-256>"},
  "role": "validation",
  "declared_independent_reviewers": true
}
```

The terminal report contains agreement and gate counts only. Both reviewers must independently support the same registered choice from the source clue and find the matched related donor insufficient and uninformative. At least 24 fully passing pairs are required. The result remains a development-only semantic feasibility check even if it passes.
