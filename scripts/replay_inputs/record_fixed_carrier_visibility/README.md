# ReCoRD fixed-carrier evidence-visibility feasibility

E245 preserves the original native cloze, full published candidate inventory and the positions of every token, including the literal answer. It toggles read access to equally sized six-key windows immediately to opposite sides of the exact same publisher answer mention. Each admissible pair protects all publisher candidate mentions and every mechanically recognized normalized literal answer occurrence. The six-token comparison is geometrically matched. The lexical source heuristic deliberately gives the proposed cue greater question overlap. A blind review is still required to establish whether the window actually supplies a contextual answer clue.

The preregistered mechanical gate passed. **142 of 2,548 queries** yielded an exact mechanically viable source layout, over **132 independent existing development components**, against a floor of 24. There were 60 CNN and 72 Daily Mail components, with 69 left-side and 63 right-side proposed cues. This uses the same author-training development roles as E238, whose 192-token two-frame construction had zero capacity. E245 estimates a different, fixed-carrier construct on reused development components. The older negative remains valid under its different source operation. Exact mechanical eligibility does not establish semantic evidence dependence, a model performance improvement, natural positional generalization or held capacity. [Publisher source and split provenance](https://sheng-z.github.io/ReCoRD-explorer/) · [Author paper](https://arxiv.org/pdf/1810.12885)

| Mechanical result | Existing development queries |
| --- | ---: |
| No strict single normalized exact publisher answer/candidate | 922 |
| Exact annotated gold-to-subword span failed | 4 |
| Reflection or complete word boundary failed | 451 |
| Proposed shape overlapped another candidate or exact literal alias | 623 |
| Neither symmetric side had a strict lexical cue lead | 406 |
| Admitted to mechanical census | 142 |
| Total | 2,548 |

The deterministic cap yields 72 development groups with two initially blinded presentation orders and no reviewer decisions yet. Each group has intact, cue-masked, sham-masked and cloze/options-only human-readable views. Group release requires both reviewers to meet the visible evidence and shortcut criteria for at least 24 cases. The review scorer authenticates both complete reviews and verifies visible, nontrivial quotes before loading the separate role key. Raw article excerpts, opaque per-case values and scorekeeper mapping stay private. Packages contain aggregate safety commitments only. No held labels or content were separately decoded in E245, no publisher development/test members were opened, and no GPUs or model runners were used.

The generated three-layer attention procedure exactly isolated mutations to either masked window across the visible scoring tail. Actual unmasked queries remained sensitive to visible candidate tokens, disabling the key mask in an intermediate layer reintroduced leakage, and changing only the no-op tag was bitwise identical. Changing future tokens held all prior logits exact. The generated CPU scope uses float64 SDPA on invented data. An explicit plus-128 suffix position-ID gap passed geometric checks. Its application to real RoPE and cached inference has not been evaluated. The preregistered overall primary effect compares the two fixed-carrier masks on the same normal source positions. No source text was moved.

## Replay

Verify `E245_RESULT_SHA256SUMS` and reconstruct the two sibling source trees described below. For the protected archive and accepted tokenizer use the exact pins from `E245_LOCK.json`. A complete native replay also requires the private E238 role projection and the referenced KAM manifest-based historical audit. These were bound before opening native development labels. They cannot be reconstructed from a new guessed corpus split or fabricated from count-only public releases.

- Provide the public E238 source bundle in a sibling directory named `native_evidence_source_e238`. Place its verified `E238_RESULT_SHA256SUMS` under the nested `public-e238` directory as referenced in the recorded original runner. This retains the exact on-disk layout and validates the inherited source authority.
- Put these E245 files in the sibling `native_evidence_visibility_e245`, keeping Python commands within that directory.
- The generated checks need local PyTorch, Tokenizers, and the exact tokenizer JSON. The native source replay needs Tokenizers and the native ZIP, private E238 role-plan source directory and exact identity receipt. The original generated runtime version and completed result are included as aggregates.

```sh
shasum -c E245_RESULT_SHA256SUMS
TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 python3 -B fixture.py \
  --tokenizer /approved/tokenizer.json --out /private/new-generated-fixture.json

TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 python3 -B diagnose.py \
  --lock-sha256 c1566bfd50c656cdd4bbbea4351109664b33b0f53b5dddd5958644fdf33da68c \
  --archive /approved/ReCoRD.zip --reference /private/original-e238-role-dir \
  --identity /approved/original-e238-identity-receipt.json --tokenizer /approved/tokenizer.json \
  --prior-reference /KAM/results/general_benchmarks_evidence_loss/qasper-selector-source-capacity.json \
  --out /private/new-e245-development
```
