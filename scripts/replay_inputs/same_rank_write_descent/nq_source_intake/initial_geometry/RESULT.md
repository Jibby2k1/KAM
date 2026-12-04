# Initial training energy concentrates in one write direction

At the common zero-correction state on the **16** Natural Questions basis-role articles, the first singular direction carries **90.19%–92.48%** of the paired cross-moment's squared energy outside the parent write span. The first four directions carry **98.04%–98.88%** across the six matched odd and SiLU cells. All 64 modes are resolved by the registered rank check. Most of the initial gradient energy still lies in a narrow part of the space. [Exact aggregate](initial-write-space-geometry.safe.json) · [Registered basis and safe job receipts](../BASIS_RESULT.md)

| Equal-rank candidate | Mean principal angle from the paired span across the six cells | Fraction of the paired complementary gradient energy captured |
| --- | ---: | ---: |
| Marginal-covector basis | 39.55°–39.80° | 90.48%–93.89% |
| Within-bin shuffled pairing | 46.39°–47.14° | 97.49%–98.39% |
| Paired basis | 0° by construction | 100% by construction |

The angle averages all 64 principal directions. Gradient energy weights each direction by its squared singular value. Given leading mass \(w_1\) and captured total fraction \(E\), the candidate preserves at least \(1-(1-E)/w_1\) of the leading direction's squared norm. The shuffled candidate's worst lower bound across the six cells exceeds **97.2%**, placing the leading direction within **9.60°** of that space. This explains why a large whole-subspace mean angle can coexist with near agreement along the direction most relevant to the recorded objective. [Derivation and three Lean-checked inequalities](formal/VERIFICATION.md)

For an ideal infinitesimal step with a fixed Frobenius radius, the maximal first-order decrease is proportional to the square root of the captured energy. This calculation belongs to the basis-design objective at the initial state. Across new families and future training steps, the relevant direction can change. The 24 fixed fits and their disjoint development scores measure those situations separately. [Figure](https://www.raulv.dev/KAM/results.html#nq-initial-write-geometry) · [Development comparison](../DEVELOPMENT_PROTOCOL.md)

The exact safe JSON SHA-256 is **4be30b960d83bc30197b389349e158cef896012a14390832507e7a09bb10571f**. It is a digest-authenticated reduction of the six original safe aggregate receipts. No underlying model tensor, source row, development score, or optimizer result enters the calculation. [Receipt reduction](collect_initial_geometry.py) · [Exact figure replay](plot_initial_geometry.py)
