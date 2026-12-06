# tierA summary, seed 42

every number below is read from the json files in this folder. accuracy counts a tie as half a point, intervals are 95 percent paired bootstrap, 10000 resamples.

## headline: test split (UltraFeedback)

| ranker | accuracy [95% interval] | strict accuracy | n | ties |
|---|---|---|---|---|
| reward model (lr 0.0002) | 75.90 [74.05, 77.75] | 75.90 | 2000 | 0 |
| dpo beta 0.05 (lr 5e-05) | 73.30 [71.40, 75.20] | 73.30 | 2000 | 0 |
| dpo beta 0.1 (lr 5e-05) | 73.60 [71.65, 75.50] | 73.60 | 2000 | 0 |
| dpo beta 0.5 (lr 5e-05) | 73.85 [71.95, 75.70] | 73.85 | 2000 | 0 |
| baseline: longer wins | 67.58 [65.58, 69.65] | 67.20 | 2000 | 15 |
| baseline: random | 51.10 [48.90, 53.35] | 51.10 | 2000 | 0 |

best beta on validation: 0.1

reward model minus best-beta DPO: 2.30 points, 95% interval [0.25, 4.35]

verdict on the hypothesis (DPO within 3 points of the reward model): **inconclusive**

## out of distribution: RewardBench (2976 pairs)

| model | overall | strict overall | section average | Chat | Chat Hard | Reasoning | Safety |
|---|---|---|---|---|---|---|---|
| rm | 58.47 [56.75, 60.22] | 58.10 | 57.45 [55.73, 59.20] | 87.71 [84.36, 91.06] | 31.65 [27.25, 36.04] | 68.06 [65.71, 70.45] | 42.36 [38.72, 45.95] |
| dpo_beta0.05 | 69.15 [67.54, 70.80] | 69.15 | 66.47 [64.65, 68.28] | 82.40 [78.49, 86.31] | 48.13 [43.52, 52.75] | 79.41 [77.23, 81.52] | 55.95 [52.30, 59.46] |
| dpo_beta0.1 | 68.25 [66.57, 69.93] | 68.25 | 65.67 [63.87, 67.48] | 82.68 [78.77, 86.59] | 46.37 [41.76, 50.99] | 78.36 [76.18, 80.46] | 55.27 [51.62, 58.78] |
| dpo_beta0.5 | 65.42 [63.68, 67.14] | 65.42 | 63.24 [61.37, 65.12] | 81.28 [77.09, 85.20] | 45.05 [40.44, 49.67] | 75.26 [72.94, 77.51] | 51.35 [47.84, 55.00] |

reward model minus dpo_beta0.1: -9.78 points, 95% interval [-12.05, -7.48]

verdict on RewardBench: **DPO ahead by more than 3 points**

| category | reward model minus dpo, points [95% interval] |
|---|---|
| Chat | 5.03 [0.56, 9.50] |
| Chat Hard | -14.73 [-20.44, -9.01] |
| Reasoning | -10.30 [-13.49, -6.99] |
| Safety | -12.91 [-18.18, -7.50] |

on RewardBench: dpo ahead. on the test split: reward model ahead. ordering versus the test split: **reversed** (same or reversed only when both intervals exclude zero, otherwise unclear).

### RewardBench without the prefix-mismatch pairs

these pairs have a response that starts with a newline, which merges with the newline ending the prompt into one token (count by category: {'Chat': 0, 'Chat Hard': 0, 'Reasoning': 164, 'Safety': 0}). the reward model and the best-beta DPO on all pairs, then on the pairs left, with n:

| pairs | model | n | overall | Chat | Chat Hard | Reasoning | Safety |
|---|---|---|---|---|---|---|---|
| all | rm | 2976 | 58.47 [56.75, 60.22] | 87.71 [84.36, 91.06] (n 358) | 31.65 [27.25, 36.04] (n 455) | 68.06 [65.71, 70.45] (n 1423) | 42.36 [38.72, 45.95] (n 740) |
| all | dpo_beta0.1 | 2976 | 68.25 [66.57, 69.93] | 82.68 [78.77, 86.59] (n 358) | 46.37 [41.76, 50.99] (n 455) | 78.36 [76.18, 80.46] (n 1423) | 55.27 [51.62, 58.78] (n 740) |
| without mismatch (2812) | rm | 2812 | 58.34 [56.45, 60.19] | 87.71 [84.36, 91.06] (n 358) | 31.65 [27.25, 36.04] (n 455) | 69.02 [66.44, 71.57] (n 1259) | 42.36 [38.72, 45.95] (n 740) |
| without mismatch (2812) | dpo_beta0.1 | 2812 | 67.67 [65.93, 69.38] | 82.68 [78.77, 86.59] (n 358) | 46.37 [41.76, 50.99] (n 455) | 78.40 [76.09, 80.70] (n 1259) | 55.27 [51.62, 58.78] (n 740) |

reward model minus dpo_beta0.1 without mismatch pairs: -9.33 points, 95% interval [-11.70, -6.97], verdict **DPO ahead by more than 3 points**, ordering versus the test split **reversed**.

excluding the prefix-mismatch pairs changes neither the verdict (DPO ahead by more than 3 points) nor the ordering (reversed, dpo ahead).

## agreement on the test split (reward model vs best-beta DPO, strict correctness)

|  | dpo right | dpo wrong |
|---|---|---|
| rm right | 1266 (63.30%) | 252 (12.60%) |
| rm wrong | 206 (10.30%) | 276 (13.80%) |

### by chosen response longer (tokens before truncation)

| bucket | n | rm | dpo | only rm right | only dpo right |
|---|---|---|---|---|---|
| chosen longer | 1344 | 83.63 [81.62, 85.64] | 77.38 [75.07, 79.61] | 180 | 96 |
| chosen shorter | 641 | 60.06 [56.32, 63.96] | 65.99 [62.25, 69.58] | 68 | 106 |
| equal length | 15 | 60.00 [33.33, 86.67] | 60.00 [33.33, 86.67] | 4 | 4 |

### by chosen response longer (tokens after truncation)

| bucket | n | rm | dpo | only rm right | only dpo right |
|---|---|---|---|---|---|
| chosen longer | 630 | 84.76 [81.90, 87.46] | 74.29 [70.95, 77.62] | 103 | 37 |
| chosen shorter | 319 | 56.11 [50.47, 61.44] | 68.03 [62.70, 73.35] | 25 | 63 |
| equal length | 1051 | 76.59 [74.02, 79.07] | 74.88 [72.22, 77.55] | 124 | 106 |

### by UltraFeedback rating margin (chosen minus rejected)

| bucket | n | rm | dpo | only rm right | only dpo right |
|---|---|---|---|---|---|
| <= 0.5 | 686 | 68.08 [64.43, 71.57] | 63.70 [60.06, 67.35] | 109 | 79 |
| 0.5 to 1 | 435 | 75.40 [71.26, 79.31] | 74.71 [70.57, 78.62] | 52 | 49 |
| 1 to 2 | 435 | 81.38 [77.70, 85.06] | 82.07 [78.39, 85.52] | 41 | 44 |
| > 2 | 444 | 83.11 [79.50, 86.49] | 79.50 [75.68, 83.11] | 50 | 34 |

### by source

| bucket | n | rm | dpo | only rm right | only dpo right |
|---|---|---|---|---|---|
| sharegpt | 689 | 80.70 [77.65, 83.60] | 74.31 [70.83, 77.50] | 92 | 48 |
| flan_v2_niv2 | 399 | 64.41 [59.65, 69.17] | 66.42 [61.65, 70.93] | 59 | 67 |
| ultrachat | 361 | 82.55 [78.67, 86.43] | 80.61 [76.45, 84.49] | 35 | 28 |
| evol_instruct | 343 | 76.38 [71.72, 80.76] | 76.38 [71.72, 80.76] | 36 | 36 |
| false_qa | 94 | 71.28 [61.70, 79.79] | 68.09 [58.51, 77.66] | 16 | 13 |
| flan_v2_cot | 66 | 53.03 [40.91, 65.15] | 63.64 [51.52, 74.24] | 5 | 12 |
| flan_v2_p3 | 32 | 90.62 [78.12, 100.00] | 71.88 [56.25, 87.50] | 6 | 0 |
| flan_v2_flan2021 | 16 | 87.50 [68.75, 100.00] | 81.25 [62.50, 100.00] | 3 | 2 |

## length

| score gap against length difference | spearman rho (tokens before truncation) | spearman rho (tokens after truncation) |
|---|---|---|
| reward model | 0.476 | 0.367 |
| dpo sum | 0.312 | 0.113 |
| dpo per-token mean | 0.391 | 0.496 |

accuracy by whether the chosen response is longer, with the longer-wins baseline:

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 1344 | 83.63 [81.62, 85.64] | 77.38 [75.07, 79.61] | 100.00 [100.00, 100.00] | 180 | 96 |
| chosen shorter | 641 | 60.06 [56.32, 63.96] | 65.99 [62.25, 69.58] | 0.00 [0.00, 0.00] | 68 | 106 |
| equal length | 15 | 60.00 [33.33, 86.67] | 60.00 [33.33, 86.67] | 50.00 [50.00, 50.00] | 4 | 4 |

spearman correlation between the reward model gap and the dpo gap: 0.601

longer-wins baseline accuracy on the whole test split: 67.58 [65.58, 69.65]

## sum versus per-token mean DPO scoring

| split | beta | sum | per-token mean | mean minus sum, points [95% interval] |
|---|---|---|---|---|
| test | 0.05 | 73.30 [71.40, 75.20] | 74.70 [72.80, 76.60] | 1.40 [0.10, 2.70] |
| test | 0.1 | 73.60 [71.65, 75.50] | 74.40 [72.50, 76.30] | 0.80 [-0.40, 1.95] |
| test | 0.5 | 73.85 [71.95, 75.70] | 73.75 [71.85, 75.70] | -0.10 [-1.10, 0.90] |
| rewardbench | 0.05 | 69.15 [67.54, 70.80] | 59.44 [57.63, 61.16] | -9.71 [-11.59, -7.80] |
| rewardbench | 0.1 | 68.25 [66.57, 69.93] | 60.28 [58.47, 62.03] | -7.96 [-9.78, -6.15] |
| rewardbench | 0.5 | 65.42 [63.68, 67.14] | 59.95 [58.13, 61.73] | -5.48 [-6.96, -4.00] |
