# Complete WinoGrande continuation evaluation

Seven frozen Llama 3 8B Instruct checkpoints score all **1,267** official labeled WinoGrande validation cases. The method fills the blank with each provided option and teacher-forces the same original suffix. The option with the higher sum of suffix log probabilities wins. All **2,534** candidate encodings pass exact prefix, suffix and decode checks. Both candidates have identical suffix token lists in every case. No score normalization by suffix length is applied.

| Score | Untouched Llama | Matched KAM | Matched dot |
| --- | ---: | ---: | ---: |
| Accuracy, original option order | 914/1,267 (72.14%) | 2,749/3,801 (72.32%) | 2,743/3,801 (72.17%) |
| Binary option NLL, nats ↓ | 0.62305 | 0.57923 | 0.56996 |
| Absolute gold-suffix NLL, nats per case ↓ | 17.67549 | 17.09089 | 17.14020 |
| Gold suffix NLL, nats per token ↓ | 3.15331 | 3.04902 | 3.05782 |

The adapter columns weight the same three fixed fit seeds equally. No exact score ties occurred, so strict accuracy agrees with canonical first-option tie breaking. KAM minus dot accuracy is **+0.16 [−0.89, +1.19] percentage points**. Each fixed pair differs by two correct decisions. Binary NLL differs by **+0.00926 [−0.00149, +0.01948]** nats and absolute gold-suffix NLL by **−0.04931 [−0.10854, +0.01281]** nats per case. The 4,096 paired draws resample **821** independent source components, retaining every group member and treating fitted seeds as fixed. The invariant lexical comparator scores **628/1,267 (49.57%)**. The result is a full labeled-validation comparison.

The earlier letter-choice protocol stopped at **112/192 (58.33%)** calibration, below its **60%** threshold. The prospective continuation protocol reaches **147/192 (76.56%)** on the same disjoint training calibration role with untouched Llama, versus **99/192 (51.56%)** invariant lexical. That enables complete validation scoring with all seven checkpoints. No calibration offsets, demonstrations, or answer-letter templates enter continuation scoring. All GPU prediction seals precede their respective CPU scorer joins, which reconcile publisher inline and sidecar labels.

| Phase | HiPerGator job | Verified status |
| --- | --- | --- |
| Untouched calibration scorer | 53757627 | Complete, 0:39 |
| Calibration authority join | 53758194 | Complete, 0:01 |
| Full checkpoint array | 53759806_0–6 | Complete, 0:28–1:03 each |
| Held authority join | 53761871 | Complete, 0:01 |

[WinoGrande paper](https://ojs.aaai.org/index.php/AAAI/article/view/6399) · [Publisher archive](https://github.com/allenai/winogrande) · [Continuation preprocessing reference](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/winogrande) · [Frozen method](source/PROSPECTIVE_E233.md) · [Earlier calibration stop](../winogrande_letter_calibration_stop/README.md)

Run `shasum -a 256 -c SHA256SUMS` and `python3.11 -B verify_aggregate.py` to verify source and aggregate receipts, recompute pooled counts and contrasts, and check the release. Recomputing bootstrap intervals requires protected case outcomes. The package carries source and aggregate evidence. The role files, original title inventory, token wires, checkpoints and score rows stay in custody.
