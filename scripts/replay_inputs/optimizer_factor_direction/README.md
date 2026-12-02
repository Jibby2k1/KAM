# Track factor alignment through the actual AdamW step

We replayed all 30 E340 fits from their original initial states and tapes on L4. Four parameter fingerprints and four archived loss and update norm records matched in each fit. At eight declared updates per fit, we compared each factor’s loss gradient against the applied auxiliary gradient, the complete objective gradient and the stored negative AdamW displacement. The final comparison includes moments and weight decay. [Frozen protocol](PROSPECTIVE_E349.md) · [Parent factor training](../factor_gradient_redistribution/README.md)

| Balanced training, both factors locally downhill | Bank | Widened dot |
| --- | ---: | ---: |
| Auxiliary gradient | 40/40 | 40/40 |
| Complete gradient | 28/40 | 29/40 |
| Actual AdamW step | 9/40 | 9/40 |

The native-teacher AdamW step points downhill for both factors on **5/40** sampled updates in either architecture. The reversed control gives **7/40** for the bank and **8/40** for widened dot. Balanced training therefore gains 10 percentage points over native in each architecture, and 5 and 2.5 points over reversed. Every registered actual displacement has a defined direction. These are repeated ages within five fits per arm. The sign is a local directional derivative on the sampled minibatch.

Generated numerical parity passed in HiPerGator job **53809844** and all 30 GPU replays completed in array **53814798**. CPU job **53814799** stopped on a missing import in its source package. The same arithmetic with its original authenticated dependency bundled succeeded as **53817290**. The [safe aggregate](aggregate-v1.safe.json.gz) has uncompressed SHA-256 1c20633af8bb5e63f6fdc0fbe7db2530f4e9c8739ccf1019f88a7c0842cdce4e. [Generated parity receipt](generated-v1.safe.json)
