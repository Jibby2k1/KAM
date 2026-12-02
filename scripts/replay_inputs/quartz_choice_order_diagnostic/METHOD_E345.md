# E345 | QuaRTz full-field answer-order diagnostic

This exploratory diagnostic explains the arithmetic of E334's already measured native and mirrored views on all 384 official development questions. It uses E334's sealed checkpoints and exact full-field predictions, joins the same official class and 41 publisher parent groups, and replays the original accuracy, class and tie counts before issuing any result. It adds no prompts, models or evaluation data. The owner command uses E334's same checked scorer path and can open gold only after authenticating the same seven completed sealed readers. No raw rows, IDs, logits or choices are exported.

## Exact identities and boundaries

Let d0 and d1 be the widened displayed A-minus-B gaps in native and mirror views, s be +1 for official A and −1 for official B, c = (d0+d1)/2, and h = s(d0−d1)/2. The true-class margins in the two aligned layouts are h+s·c and h−s·c. Pooled prediction uses h with a tie for native A. Native and mirror ties favor displayed A, which maps to different official labels. Both layouts are correct exactly when h>|c|, or when h=|c|>0 and c<0. At h=c=0 the two layouts choose opposite official labels. These comparisons use exact dyadic rationals after E334’s initial widening/subtraction. Printed continuous summaries are ordinary floats and cannot decide boundary membership.

Let P indicate pooled correctness, B simultaneous correctness and L=P−B. Then L counts pooled-correct rows lost under the two simultaneous layout requirements. Split L between strict |c|>h and boundary h=|c|. The KAM-minus-dot difference in B equals the pooled difference minus the loss difference. Native and mirror accuracy also separately equal pooled accuracy plus rescues minus spoils. A rescue is a correct single layout on a pooled-wrong item, a spoil a wrong single layout on a pooled-correct item. The same participating rows and ties are used in every accounting. These equations are checked per row and in every paired bootstrap sample.

The center measures a presentation-dependent common displayed preference for this pair of outputs. Its values can change together with the aligned evidence margin. This decomposition does not causally attribute a gain to an internal bias parameter, establish calibrated uncertainty, or separate option ordering from all field and position effects.

## Reporting

The safe result includes all rows and official A and B strata without changing any row's class on mirroring. It reports per-reader correctness, disagreement, displayed-first picks, exact ties, center losses, rescues and spoils. Paired per-seed KAM-only and dot-only correctness enumerate class-specific model transitions. Continuous summaries are means, mean absolute magnitudes and population standard deviations of c and h. Each aggregate difference uses matched checkpoint pairs with a fixed mean across the three seeds. The bootstrap uses the original 8,192 whole-parent draws and seed streams, with a descriptive crossed-seed interval. In each class, use the class count within the complete resampled parents as the denominator. Disclose any empty class draws and omit them from that class's interval only. Dispersion is recomputed inside each draw.

Run the generated-only fixture in the E334-compatible NumPy environment:

    python3.11 -B fixture_e345.py

The owner CLI requires the E334 original safe aggregate, exact local scorer stage, E314 parent stage, reader results and receipt, E338 validation views, independent order receipt, original validation Parquet, explicit authorization and a fresh aggregate destination. It validates exact inherited hashes before accessing those fixed roles. In the E334 recovery environment PyArrow is needed only inside the existing owner gold loader. No actual owner file was opened during this fixture.
