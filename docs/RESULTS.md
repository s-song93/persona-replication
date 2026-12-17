# Reference results

Compare your rerun with these tables. They come from the original runs of November and December 2026. Run names such as
`ablate_patch_27b` are the ones used in the [replication guide](REPLICATION.md).

**Scale:** accuracy and agreement run from 0 to 1. A prediction scores 1 minus its distance from the true answer, divided by
the width of the answer scale. **Brackets** show 95% confidence intervals over participants, except for the mechanism
controls, where they show the lowest and highest of five control sets.

## How close should you get?

- **Baselines:** identical to three decimals. They involve no model.
- **Accuracy and robustness:** close, but not identical. The models sample their answers at temperature 1.0 without a fixed
  seed. Expect overall accuracy on all 2,058 people to land within about 0.004. On 300 people, two identical runs differed by
  up to 0.010. The "full minus none" differences are about as large as this noise, so a single one may come out near zero.
- **Mechanism:** nearly identical with the same software and GPU type, because nothing is sampled. The MoE model is more
  sensitive: rounding can send a token to a different expert, so small differences are normal.

**The pattern to look for:** removing the persona changes accuracy very little, and every model stays well below the 0.755 of
the median baseline.

## Experiment 1: accuracy

All 2,058 participants.

| Model | Full persona | Demographics | No persona | Full minus none [95% CI] | Full minus demographics [95% CI] |
|---|---|---|---|---|---|
| 9B | 0.668 | 0.668 | 0.665 | +0.004 [0.000, +0.007] | 0.000 [-0.003, +0.003] |
| 27B | 0.688 | 0.690 | 0.685 | +0.003 [0.000, +0.006] | -0.002 [-0.004, +0.001] |
| 35B-A3B | 0.687 | 0.683 | 0.681 | +0.006 [+0.003, +0.009] | +0.005 [+0.002, +0.008] |
| 122B-A10B | 0.693 | 0.689 | 0.684 | +0.009 [+0.007, +0.012] | +0.003 [+0.001, +0.006] |

| Baseline | Accuracy |
|---|---|
| Median of the other participants | 0.755 |
| GPT-4.1-mini, full persona (released answers) | 0.717 |
| Another participant's answer | 0.674 |
| Random answers | 0.592 |
| Human test-retest | 0.817 |

### Accuracy by task, full persona

| Task | 9B | 27B | 35B-A3B | 122B-A10B | GPT-4.1-mini | Median | Retest |
|---|---|---|---|---|---|---|---|
| WTA/WTP-Thaler | 0.633 | 0.718 | 0.751 | 0.671 | 0.797 | 0.823 | 0.892 |
| outcome bias | 0.817 | 0.791 | 0.823 | 0.840 | 0.845 | 0.846 | 0.863 |
| non-separability of risks and benefits | 0.769 | 0.784 | 0.790 | 0.789 | 0.803 | 0.820 | 0.863 |
| false consensus | 0.726 | 0.759 | 0.758 | 0.762 | 0.744 | 0.789 | 0.861 |
| myside | 0.744 | 0.739 | 0.749 | 0.756 | 0.766 | 0.791 | 0.846 |
| anchoring and adjustment | 0.643 | 0.673 | 0.634 | 0.666 | 0.630 | 0.781 | 0.842 |
| pricing | 0.534 | 0.607 | 0.540 | 0.547 | 0.671 | 0.569 | 0.839 |
| base rate | 0.795 | 0.807 | 0.792 | 0.784 | 0.793 | 0.822 | 0.835 |
| less is more | 0.701 | 0.713 | 0.720 | 0.730 | 0.757 | 0.768 | 0.831 |
| conjunction problem (Linda) | 0.719 | 0.717 | 0.728 | 0.742 | 0.761 | 0.819 | 0.824 |
| omission | 0.513 | 0.520 | 0.525 | 0.511 | 0.715 | 0.717 | 0.806 |
| framing problem | 0.605 | 0.700 | 0.669 | 0.697 | 0.701 | 0.800 | 0.803 |
| absolute vs. relative savings | 0.571 | 0.553 | 0.601 | 0.621 | 0.649 | 0.697 | 0.792 |
| sunk cost fallacy | 0.597 | 0.637 | 0.618 | 0.634 | 0.662 | 0.764 | 0.788 |
| prob matching vs. max | 0.756 | 0.760 | 0.761 | 0.762 | 0.762 | 0.762 | 0.744 |
| Allais | 0.619 | 0.626 | 0.614 | 0.635 | 0.563 | 0.633 | 0.741 |
| denominator neglect | 0.619 | 0.593 | 0.612 | 0.629 | 0.574 | 0.639 | 0.722 |

## Experiment 2: robustness

300 participants (122B-A10B: 100). "Pooled" covers 9B, 27B and 35B-A3B. Two runs of the same unedited prompt agree only this
much, because answers are sampled:

| 9B | 27B | 35B-A3B | 122B-A10B |
|---|---|---|---|
| 0.798 | 0.840 | 0.816 | 0.861 |

**Drop in agreement** (`consistency_drop`): how much an edit changes predictions beyond that run-to-run noise.

| Edit | Name in the code | 9B | 27B | 35B-A3B | 122B-A10B | Pooled [95% CI] |
|---|---|---|---|---|---|---|
| Reorder question blocks | `reorder_blocks` | -0.001 | +0.002 | 0.000 | +0.005 | 0.000 [-0.003, +0.004] |
| Reorder within blocks | `reorder_items` | -0.003 | +0.002 | -0.001 | +0.002 | -0.001 [-0.004, +0.003] |
| Add 40 irrelevant items | `irrelevant_40` | -0.006 | 0.000 | 0.000 | +0.012 | -0.002 [-0.006, +0.002] |
| Remove 10% | `remove_10` | 0.000 | +0.001 | -0.001 | +0.006 | 0.000 [-0.004, +0.003] |
| Remove 30% | `remove_30` | -0.004 | +0.005 | +0.002 | +0.005 | +0.001 [-0.003, +0.005] |
| Remove 50% | `remove_50` | -0.001 | +0.004 | +0.005 | +0.011 | +0.003 [-0.001, +0.007] |
| Randomize 10% | `random_10` | -0.001 | +0.008 | +0.004 | +0.007 | +0.004 [0.000, +0.008] |
| Randomize 30% | `random_30` | +0.002 | +0.016 | +0.010 | +0.013 | +0.009 [+0.005, +0.013] |
| Reverse 10% | `flip_10` | -0.001 | +0.003 | +0.003 | +0.009 | +0.002 [-0.002, +0.006] |
| Reverse 30% | `flip_30` | +0.002 | +0.009 | +0.005 | +0.003 | +0.005 [+0.002, +0.009] |

**Change in accuracy** (`d_accuracy`):

| Edit | Name in the code | 9B | 27B | 35B-A3B | 122B-A10B | Pooled [95% CI] |
|---|---|---|---|---|---|---|
| Reorder question blocks | `reorder_blocks` | +0.001 | 0.000 | -0.001 | -0.012 | 0.000 [-0.004, +0.003] |
| Reorder within blocks | `reorder_items` | +0.003 | 0.000 | -0.002 | -0.002 | +0.001 [-0.003, +0.004] |
| Add 40 irrelevant items | `irrelevant_40` | +0.001 | -0.001 | 0.000 | -0.001 | 0.000 [-0.003, +0.003] |
| Remove 10% | `remove_10` | -0.007 | -0.001 | -0.004 | -0.008 | -0.004 [-0.007, -0.001] |
| Remove 30% | `remove_30` | +0.006 | 0.000 | -0.006 | -0.002 | 0.000 [-0.003, +0.004] |
| Remove 50% | `remove_50` | -0.003 | +0.001 | -0.003 | +0.001 | -0.002 [-0.005, +0.002] |
| Randomize 10% | `random_10` | +0.001 | -0.007 | -0.002 | 0.000 | -0.003 [-0.006, 0.000] |
| Randomize 30% | `random_30` | -0.002 | -0.007 | -0.008 | -0.007 | -0.006 [-0.009, -0.002] |
| Reverse 10% | `flip_10` | +0.003 | -0.001 | -0.001 | -0.011 | 0.000 [-0.003, +0.004] |
| Reverse 30% | `flip_30` | -0.004 | -0.004 | -0.003 | +0.001 | -0.003 [-0.007, 0.000] |

After correction for multiple tests, the only significant effect in a single model is the drop in agreement for 27B with
30% randomized answers.

The pooled intervals are not corrected. The one for accuracy after removing 10% also excludes zero, but removing 30% or 50%
shows no such drop, so it is probably chance.

## Experiment 3: mechanism

150 participants and six tasks, one question per prompt.

### Accuracy by persona

*Own*: the person's own persona. *Stranger*: that of a randomly selected participant. *Contrast*: that of a participant who
gave a substantially different answer. *None*: no persona.

| Task | 27B: own | 27B: stranger | 27B: contrast | 27B: none | 35B-A3B: own | 35B-A3B: stranger | 35B-A3B: contrast | 35B-A3B: none |
|---|---|---|---|---|---|---|---|---|
| Allais | 0.613 | 0.653 | 0.533 | 0.647 | 0.593 | 0.653 | 0.580 | 0.553 |
| denominator neglect | 0.647 | 0.613 | 0.593 | 0.360 | 0.400 | 0.380 | 0.413 | 0.640 |
| framing | 0.664 | 0.664 | 0.643 | 0.497 | 0.660 | 0.648 | 0.647 | 0.555 |
| less is more | 0.640 | 0.648 | 0.638 | 0.623 | 0.725 | 0.712 | 0.678 | 0.562 |
| myside | 0.700 | 0.683 | 0.673 | 0.671 | 0.749 | 0.747 | 0.696 | 0.736 |
| outcome bias | 0.857 | 0.859 | 0.857 | 0.858 | 0.851 | 0.851 | 0.863 | 0.858 |
| **average** | 0.687 | 0.687 | 0.656 | 0.609 | 0.663 | 0.665 | 0.646 | 0.651 |

| Average difference [95% CI] | 27B | 35B-A3B |
|---|---|---|
| Own minus stranger | 0.000 [-0.020, +0.020] | -0.002 [-0.023, +0.019] |
| Own minus none | +0.077 [+0.047, +0.108] | +0.013 [-0.018, +0.043] |
| Stranger minus none | +0.077 [+0.047, +0.108] | +0.015 [-0.016, +0.046] |
| Own minus contrast | +0.030 [+0.011, +0.050] | +0.017 [-0.003, +0.037] |

### Interventions

- **No-persona answer:** share of predictions equal to the model's answer without a persona.
- **Gap closed:** share of the distance between the own-persona and no-persona answer distributions that is removed
  (0% = no net effect, 100% = same as no persona, negative = further away).
- **Controls:** mean [lowest, highest] of five random matched sets of the same size.

**27B.** Without an intervention, 55% of answers already equal the no-persona answer.

| Intervention | Size | No-persona answer: selected | No-persona answer: controls | Gap closed: selected | Gap closed: controls |
|---|---|---|---|---|---|
| Activation patching (`ablate_patch_27b`) | 2 blocks | 74% | 57% [54, 59] | 21% | 2% [-2, 7] |
| Activation patching (`ablate_patch_27b`) | 4 blocks | 93% | 61% [56, 68] | 38% | 6% [1, 14] |
| Activation patching (`ablate_patch_27b`) | 8 blocks | 99% | 68% [51, 77] | 52% | 12% [-21, 29] |
| Mean ablation (`ablate_mean_27b`) | 2 blocks | 56% | 56% [56, 57] | 2% | 0% [-1, 1] |
| Mean ablation (`ablate_mean_27b`) | 4 blocks | 56% | 57% [57, 58] | 3% | 1% [0, 1] |
| Mean ablation (`ablate_mean_27b`) | 8 blocks | 56% | 60% [59, 61] | 4% | 1% [-1, 2] |

**35B-A3B.** Without an intervention, 50% of answers already equal the no-persona answer.

| Intervention | Size | No-persona answer: selected | No-persona answer: controls | Gap closed: selected | Gap closed: controls |
|---|---|---|---|---|---|
| Activation patching (`ablate_patch_35b_a3b`) | 2 blocks | 73% | 49% [45, 54] | 27% | 0% [-7, 5] |
| Activation patching (`ablate_patch_35b_a3b`) | 4 blocks | 75% | 49% [44, 55] | 46% | 6% [1, 13] |
| Activation patching (`ablate_patch_35b_a3b`) | 8 blocks | 81% | 59% [43, 66] | 56% | 18% [1, 25] |
| Expert masking (`ablate_experts_35b_a3b`) | 16 experts | 47% | 48% [47, 50] | 7% | -3% [-5, -1] |
| Expert masking (`ablate_experts_35b_a3b`) | 64 experts | 47% | 49% [46, 52] | 8% | -3% [-13, 1] |
| Expert masking (`ablate_experts_35b_a3b`) | 256 experts | 46% | 47% [43, 49] | 3% | -6% [-12, 0] |

## Decoding pilot

50 participants, full persona. This pilot is why the main runs use thinking at temperature 1.0 with a presence penalty of 1.5.

| Model | Setting | Accuracy | Minus the adopted setting [95% CI] | Prompts that hit the token limit |
|---|---|---|---|---|
| 9B | Non-thinking, T=0 | 0.625 | -0.041 [-0.061, -0.021] | 0% |
| 9B | Thinking, T=0.6 | 0.668 | +0.002 [-0.018, +0.022] | 38% |
| 9B | Thinking, T=0.6, 16K thinking budget | 0.668 | +0.002 [-0.019, +0.024] | 0% |
| 9B | Thinking, T=1.0, presence penalty 1.5 (adopted) | 0.666 | - | 0% |
| 27B | Non-thinking, T=0 | 0.665 | -0.023 [-0.039, -0.006] | 0% |
| 27B | Thinking, T=0.6 | 0.698 | +0.011 [-0.007, +0.028] | 4% |
| 27B | Thinking, T=1.0, presence penalty 1.5 (adopted) | 0.687 | - | 0% |
| 35B-A3B | Thinking, T=1.0, presence penalty 1.5 (adopted) | 0.692 | - | 0% |

With the 16K thinking budget, 36% of prompts reached that budget instead of the token limit.
