# Do the same batches leave a stronger imprint early?

The flat-rate experiment found an early advantage in sensitivity, but changed blocks of different lengths with different content and unequal time for the differences to fade. Reuse the PNNL panel for a conditional mechanism test. Use 12 fresh initialization and order bundles 55501–55512 crossed with dot and radial and four training sequences. Hold every batch intact and use the flat first-pass rate throughout. No search or stopping based on results.

Each shuffled deck partitions into a target block of 128 batches, follow-up F of 384, and warmup W of 512. A and B permute the same 128 batches. Train A F W, B F W, W A F, W B F. Compare A vs B immediately at steps 128 and 640 and after exactly the same 384 subsequent updates at steps 512 and 1024. W cannot affect the earlier measurement through future training. All sequences ultimately see the same 1,024 batches. Each one-GPU job pairs both scorers.

This varies the entire incoming state, including parameters, Adam history and step counter. It does not isolate age from exposure to W, or require the logits or gradients to be equal. Scores at different ages are used only for order sensitivity. Report clean final losses for equal budgets. A larger effect does not imply higher quality.
