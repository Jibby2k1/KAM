# Correct address labels help a small language model learn

Training a memory model to find the right earlier token improved both retrieval and ordinary next-token prediction. When we bypassed memory at inference, most of the native likelihood gain remained. Address supervision appears to change what the model learns during training, as well as what it retrieves. The loss decomposition below quantifies that observation.

## Matched exposure

Each arm trains on the same 8,388,608 targets from 65,536 FineWeb-Edu documents with three paired seeds. The shared decoder starts from identical weights within each seed. The correct-label and age-shifted-label arms use the same architecture, auxiliary weight, supervised query positions, and counts of labeled candidates. Shifting the labels within age strata changes which locations get credit. The dot and widened lexical memory controls have the same parameter count as the supervised arm. The dense controls have 11.43M parameters versus 11.44M for each memory arm and process 256 or 1,023 positions.

| Model | FineWeb-Edu PPL | Books PPL | Federal Register PPL |
| --- | ---: | ---: | ---: |
| Correct address labels | **307.86** | **390.33** | **196.59** |
| Dot | 319.06 | 412.61 | 202.69 |
| Age-shifted labels | 325.43 | 413.65 | 205.34 |
| Wider lexical | 322.91 | 409.86 | 204.59 |
| Dense, 256 positions | 559.71 | 628.20 | 1,050.25 |
| Dense, 1,023 positions | 577.00 | 649.62 | 1,090.96 |

The native test contains 196,608 targets from 1,389 host groups. The opened external diagnostics contain 65,536 targets each from eight book authors and eight Federal Register issues. These texts also have exact-overlap exclusions against the enlarged training tape. The analysis uses the booked 8.39M checkpoint for all arms and averages log loss before exponentiating. The [full-context certificate](FULL_CONTEXT_AUDIT.json) scans 65,077,248 training offsets against 720,721 previously scored prefixes and finds zero exact matches. The audit's scope is exact 32-token prefixes.

Against dot on native text, correct labels lower NLL by **0.03574 nats/token** with a paired source-and-seed 95% interval of **[0.01464, 0.07176]**. Against shifted labels the reduction is **0.05550 [0.03463, 0.08460]**. Eligible retrieval recovery rises from **31.56%** for dot and **30.13%** for shifted labels to **39.02%** with correct labels. Both comparisons meet the preregistered improvement thresholds. Against wider lexical, the NLL reduction is **0.04773 [0.04246, 0.05280]** and the increase in eligible recovery is **13.32 points [12.84, 13.79]**. An eligible target has a correct value somewhere in the causal range and misses in the existing lexical bank.

## Where the likelihood gain comes from

Let (L_b) be the decoder loss with both readers bypassed, (L_l) the loss after lexical readout, and (L_f) the full model loss. The language model's memory savings are ((L_b-L_l)+(L_l-L_f)). For each pair of trained checkpoints, the difference in full loss is exactly the sum of the change in bypassed decoder loss and the changes in these two reader increments.

On native text, correct labels save **0.04475** nats/token in the bypassed decoder relative to dot. The lexical increment changes by **−0.00843** and the geometric increment by **−0.00059**, giving the net **0.03574**. The geometric increment interval includes zero. This decomposition compares frozen predictions from independently trained weights. It identifies where the final likelihood difference remains visible when readers are bypassed. It cannot isolate which training gradient or representation change caused it.

The frozen geometric reader also uses its retrieved values. Moving the same total vote from correct values to a wrong value, with the gate fixed, raises the correct-label model's native loss by **0.26112 nats per edited target**. The matched control moves that weight between wrong values. Native dot's effect is **0.31550** on its own edits. The sets of eligible edits differ by model. The interventions establish local evidence use, while the per-edit means are descriptive across models.

## Same hardware, different numbers of updates

All fits ran on the same GPU model, an RTX PRO 6000 Blackwell Server Edition. Checkpoints at the first completed update after 10 and 30 seconds use synchronized training-step time, excluding evaluation and checkpoint writing. These views are distinct from equal exposure and from an equal-FLOP comparison.

| Native checkpoint | Correct labels | Dot | Shifted labels | Wider lexical | Dense 256 | Dense 1,023 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 optimizer seconds | 660.68 | 675.66 | 659.59 | **643.05** | 972.22 | 1,043.84 |
| 30 optimizer seconds | **464.73** | 469.25 | 479.68 | 471.43 | 626.85 | 703.63 |

The complete correct-label fit averages **122.54 optimizer seconds** and peaks at **2,371 MiB** of device allocation. Dot averages **119.11 s** at **2,370 MiB**. The short and long dense arms average **45.24 and 54.72 s**, with **1,916 and 2,083 MiB**. The small decoder and data budget leave broader pretraining and model capability open. The established result concerns address supervision in this matched memory model.

The [fixed procedure](FIT.md), [scoring design](SCORE.md), [GPU qualification](QUALIFIED.json), and [fit seal](SEALED.json) document HiPerGator jobs 54414892, 54414893, 54415050, and 54415051. Run the command below to reproduce the final table and all paired final-checkpoint contrasts from anonymously indexed source groups. The full [summary](summary.json) also includes intermediate checkpoints, both optimizer-time panels, and confidence strata.

```sh
python replay_final.py final-groups.npz summary.json
```

The [classic benchmark readout](classic/RESULT.md) scores the same 18 final checkpoints on three audited, fixed task subsets. The ordinary likelihood benefit does not establish an accuracy gain on those tasks.

A [separately frozen publisher transfer](transfer/RESULT.md) scores the same final checkpoints on eight GAO oversight reports and eight USGS investigations. The standard-task readout and the publisher transfer address separate generalization questions.

A [separate four-arm gradient intervention](gradient-routes/RESULT.md) tests the training route that can generate the native bypassed-decoder benefit.
