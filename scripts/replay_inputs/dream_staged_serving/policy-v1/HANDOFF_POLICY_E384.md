# E384 · Exact integer stopping policy

The runtime is integer_stop_e384.py. Its VIEW_ORDER equals the frozen E371 order 012, 120, 201, 021, 102, 210 with the letter- prefix. Every incoming triplet is already aligned to canonical candidate indices 0, 1, 2. Use BF16-decoded Python floats, and pass the exact Fraction slope and radius from the independently authenticated policy. Radius None consumes all six views. No native scores, options or fitted values are bundled here.

Start with three triplets. Call decide on that state. A tuple returns the chosen canonical index and number of views consumed. None requests the next canonical triplet. The append function mutates and returns the same state. The sixth decision is the first exact maximum of the cumulative sums. Exact score ties consistently prefer the lowest index. Radius equality only certifies a candidate against later rivals.

For Q = 2^133, finite BF16 scores are exactly integer multiples of 1/Q. The conversion checks that the float has BF16's exponent range and significand width. Store the first three integer sums S and use the centered numerator C_j = 3 S_j − sum(S) over 9Q. The normalization factor is L/(9Q) with L = max(9Q, max_j |C_j|). If N views have been consumed, multiply the E371 proxy by the positive common denominator 9Q times the slope denominator. Its integer numerator is 9 times the slope denominator times the observed sum plus (6−N) times the slope numerator times C_j. The integer certificate compares the difference of two such numerators times the radius denominator against 6 times the radius numerator times L times the slope denominator. Thus the original inequalities are unchanged, including equality with an earlier rival. Python integers handle extreme BF16 sums and large calibrated rational denominators.

The independent generated fixture checks every finite BF16 bit pattern and rejects all 256 nonfinite patterns, then compares all four stages on 8,192 generated panels to the byte-exact E371 Fraction reference. Its checks include signed zero, all stopping depths, boundary equality, extreme representable values, cancellation, large rational parameters, malformed input and the exact view request sequence. The E359 Lean source is carried byte-exact as reference provenance. Hardware replay must separately authenticate reader alignment and score fidelity.

Use Python 3.10 or later.

    shasum -a 256 -c E384_POLICY.sha256
    python3.11 -B fixture_integer_e384.py --output "$NEW_RECEIPT"
    cmp "$NEW_RECEIPT" E384_INTEGER_GENERATED.safe.json
