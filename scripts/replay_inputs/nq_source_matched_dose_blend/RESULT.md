# Endpoint-preserving interpolation makes all 16 articles feasible

On the original 16 engineering articles, binary64 interpolation with exact BF16 endpoint words raises joint feasibility from **7/16 to 16/16**. Both context bands pass at **8/8**. The original three FP32 outputs replay byte-for-byte from the same native captures. Nine articles advance under the repaired arithmetic and seven pass under both recipes. [Frozen repair comparison](PROTOCOL.md) · [Exact geometry receipt](capacity.safe.json)

| Geometry measure | Original FP32 | Endpoint-preserving blend |
| --- | ---: | ---: |
| Jointly feasible articles | 7/16 | 16/16 |
| 2K–4K articles | 4/8 | 8/8 |
| 4K–8K articles | 3/8 | 8/8 |
| Low and high selections passing their local checks | 3,040/3,072 | 3,072/3,072 |
| Full rays left without both selections | 16 | 0 |

The new recipe uses two exactly representable binary64 products and rounds their sum before conversion to BF16, with the captured word at either endpoint. All sixteen old reconstruction discrepancies remain visible in the legacy diagnostic. None leaves a candidate missing under the new recipe. The same full donor directions, two common targets, 7.5% realized dose tolerance, 0.95 cosine and three-fit intersection apply. [Verified nearest grid selection](../nq_source_matched_dose/formal/VERIFICATION.md) · [FP32 geometry result](../nq_source_matched_dose/RESULT.md)

The three native jobs in array **54180399** finished in **3m20s**, **3m21s** and **3m20s** on non-Bala RTX GPUs. CPU grade **54181063** completed in **6 seconds**. The verified aggregate SHA-256 is 5b8d5ff027b652d23b6cef19ce48ef092a14789acdeed262e74b15f849c334a6. The answer head stayed disabled. The result qualifies the geometry of the matched-dose test. Answer response remains open. [Execution](EXECUTION.md)
