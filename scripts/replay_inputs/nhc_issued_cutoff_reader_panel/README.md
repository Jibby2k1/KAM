# NOAA NHC issuer-cutoff reader panel

This artifact verifies a historical, closed-bank reader diagnostic. The exact previously qualified roster produced 64 development views from two pairs and 864 held-out views from 27 pairs in eight basin–years. Each pair contains a changed-wind storm and a stable-wind storm. Each storm contributes two issued versions for the same forecast-valid time. Exact independent lookup on displayed text agreed with the archived source labels on all 928 views. A/B counts were equal in each phase.

Header and target forecast snippets preserve the original decoded bulletin text and spacing. Both cutoffs use the same four displayed documents. A documented issuer-time cutoff, target-valid time and nominal cycle are distinct clocks. Correct support advances even when the wind payload remains unchanged. This limited comparison measures the shown historical roster and has no first-web-arrival or scientific forecasting outcome. The failed fit reserve remains excluded. Model evaluation was outside this materialization.

## Package and replay

The code and protocol were pinned before rendering the natural prompts. Two hash-seed runs produced byte-identical private blind files, truth files and a count-only receipt. The package contains no example text, row identifiers, answer labels, scores or checkpoints. It uses Python 3.11.18 and Beautiful Soup 4.15.0.

`SOURCE` is a directory containing the exact prior expansion source package's Python files, its `execution-lock.json` and `aggregate.json`, plus the private replayed `advisory-plan.json`. `CAPTURE` is the exact private expansion capture directory, including the three transport receipts and source files. See the expansion package for the original plan-generation step. Freshly captured publisher bytes are a new source input.

```sh
python -B verify_public.py
python -B materialize.py --fixture
python -B materialize.py --source "$SOURCE" --capture "$CAPTURE" --out "$PRIVATE_NEW_OUTPUT"
cmp reader-receipt.json "$PRIVATE_NEW_OUTPUT/reader-receipt.json"
```

Private outputs live under separate `blind` and `truth` directories. Each phase is an ordered list of pair envelopes with a block and 32 views. Blind views provide opaque join ID, prompt, storm slot, question, cutoff, document order, answer layout and sign alignment. Truth views provide the join ID, changed/stable source class, canonical answer sign, displayed expected letter, support document and exact wind, eligible version count, and three typed diagnostic baseline choices. A forward alignment of +1 maps a positive canonical margin to option A. Score producers need only the blind inputs. Join model scores to truth only after sealing all model outputs for the chosen configuration.

Credit NOAA, the National Weather Service and the National Hurricane Center for the original products.

- [NHC archived product source](https://www.nhc.noaa.gov/data/)
- [NHC issue and forecast valid clocks](https://www.nhc.noaa.gov/verification/verify2.shtml)
- [NWS source reuse terms](https://www.weather.gov/disclaimer)
