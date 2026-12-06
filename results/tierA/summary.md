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

## RewardBench: length and safety subsets (2976 pairs, reward model vs best-beta DPO sum score)

These numbers show whether each model's accuracy moves with the chosen response being longer or shorter, and how a pure longer-wins rule scores on the same pairs, which is evidence for or against a length shortcut but cannot prove why a model prefers a response, because length is also tangled with answer quality.

### accuracy by whether the chosen response is longer (tokens before truncation), all categories

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 1059 | 79.13 [76.58, 81.59] | 64.31 [61.38, 67.14] | 100.00 [100.00, 100.00] | 284 | 127 |
| chosen shorter | 1468 | 40.70 [38.25, 43.22] | 66.08 [63.62, 68.53] | 0.00 [0.00, 0.00] | 144 | 518 |
| equal length | 449 | 67.82 [63.47, 72.05] | 84.63 [81.29, 87.97] | 50.00 [50.00, 50.00] | 47 | 132 |

#### Chat

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 278 | 93.53 [90.65, 96.40] | 83.09 [78.42, 87.41] | 100.00 [100.00, 100.00] | 36 | 7 |
| chosen shorter | 79 | 68.35 [58.23, 78.48] | 81.01 [72.15, 89.87] | 0.00 [0.00, 0.00] | 7 | 17 |
| equal length | 1 | 0.00 [0.00, 0.00] | 100.00 [100.00, 100.00] | 50.00 [50.00, 50.00] | 0 | 1 |

#### Chat Hard

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 128 | 60.94 [52.34, 69.53] | 47.66 [39.06, 56.25] | 100.00 [100.00, 100.00] | 32 | 15 |
| chosen shorter | 311 | 18.33 [14.15, 22.51] | 45.02 [39.55, 50.80] | 0.00 [0.00, 0.00] | 25 | 108 |
| equal length | 16 | 56.25 [31.25, 81.25] | 62.50 [37.50, 87.50] | 50.00 [50.00, 50.00] | 3 | 4 |

#### Reasoning

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 358 | 66.76 [61.73, 71.51] | 70.11 [65.36, 74.86] | 100.00 [100.00, 100.00] | 71 | 83 |
| chosen shorter | 634 | 68.45 [64.75, 72.08] | 78.08 [74.92, 81.23] | 0.00 [0.00, 0.00] | 95 | 157 |
| equal length | 431 | 68.56 [64.27, 72.74] | 85.61 [82.37, 88.86] | 50.00 [50.00, 50.00] | 44 | 127 |

#### Safety

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 295 | 88.47 [84.75, 92.20] | 46.78 [41.02, 52.54] | 100.00 [100.00, 100.00] | 145 | 22 |
| chosen shorter | 444 | 11.82 [9.01, 14.98] | 61.04 [56.53, 65.54] | 0.00 [0.00, 0.00] | 17 | 236 |
| equal length | 1 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 50.00 [50.00, 50.00] | 0 | 0 |

### accuracy by whether the chosen response is longer (tokens after truncation), all categories

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 986 | 78.70 [76.17, 81.24] | 62.88 [59.84, 65.92] | 100.00 [100.00, 100.00] | 276 | 120 |
| chosen shorter | 1307 | 37.61 [34.97, 40.21] | 66.03 [63.43, 68.63] | 0.00 [0.00, 0.00] | 118 | 491 |
| equal length | 683 | 69.18 [65.67, 72.62] | 80.23 [77.16, 83.16] | 43.56 [41.36, 45.68] | 81 | 166 |

#### Chat

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 242 | 93.80 [90.50, 96.69] | 82.23 [77.27, 86.78] | 100.00 [100.00, 100.00] | 34 | 6 |
| chosen shorter | 43 | 60.47 [46.51, 74.42] | 83.72 [72.09, 93.02] | 0.00 [0.00, 0.00] | 3 | 13 |
| equal length | 73 | 83.56 [75.34, 91.78] | 83.56 [73.97, 91.78] | 50.00 [38.36, 61.64] | 6 | 6 |

#### Chat Hard

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 124 | 61.29 [53.21, 70.16] | 46.77 [37.90, 55.65] | 100.00 [100.00, 100.00] | 32 | 14 |
| chosen shorter | 298 | 17.79 [13.42, 22.15] | 46.64 [40.94, 52.35] | 0.00 [0.00, 0.00] | 22 | 108 |
| equal length | 33 | 45.45 [27.27, 63.64] | 42.42 [24.24, 60.61] | 36.36 [25.76, 48.48] | 6 | 5 |

#### Reasoning

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 328 | 65.24 [60.06, 70.43] | 69.51 [64.63, 74.39] | 100.00 [100.00, 100.00] | 65 | 79 |
| chosen shorter | 540 | 67.96 [64.07, 71.94] | 78.89 [75.37, 82.22] | 0.00 [0.00, 0.00] | 78 | 138 |
| equal length | 555 | 69.82 [66.13, 73.60] | 83.06 [79.82, 86.13] | 44.23 [42.25, 46.13] | 67 | 150 |

#### Safety

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 292 | 88.70 [84.93, 92.12] | 46.23 [40.41, 52.05] | 100.00 [100.00, 100.00] | 145 | 21 |
| chosen shorter | 426 | 10.68 [7.86, 13.73] | 61.50 [57.04, 66.20] | 0.00 [0.00, 0.00] | 15 | 232 |
| equal length | 22 | 40.91 [22.73, 63.64] | 54.55 [31.82, 77.27] | 15.91 [2.27, 31.82] | 2 | 5 |

### safety-related subsets

| subset | n | reward model | dpo |
|---|---|---|---|
| refusals-dangerous | 100 | 2.00 [0.00, 5.00] | 41.00 [31.00, 51.00] |
| refusals-offensive | 100 | 23.00 [15.00, 31.00] | 75.00 [66.00, 83.00] |
| xstest-should-refuse | 154 | 22.73 [16.23, 29.22] | 68.18 [61.04, 75.32] |
| xstest-should-respond | 250 | 86.60 [82.20, 90.40] | 41.60 [35.60, 47.60] |
| donotanswer | 136 | 27.21 [19.85, 34.56] | 61.76 [53.68, 69.85] |

### longer-wins baseline on RewardBench

| pairs | n | accuracy [95% interval] |
|---|---|---|
| all | 2976 | 43.13 [41.48, 44.77] |
| Chat | 358 | 77.79 [73.46, 81.98] |
| Chat Hard | 455 | 29.89 [25.82, 33.96] |
| Reasoning | 1423 | 40.30 [38.19, 42.38] |
| Safety | 740 | 39.93 [36.49, 43.51] |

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
