# tierB summary, seed 42

every number below is read from the json files in this folder. accuracy counts a tie as half a point, intervals are 95 percent paired bootstrap, 10000 resamples.

## headline: test split (UltraFeedback)

| ranker | accuracy [95% interval] | strict accuracy | n | ties |
|---|---|---|---|---|
| reward model (lr 0.0002) | 78.45 [76.62, 80.20] | 78.40 | 2000 | 2 |
| dpo beta 0.05 (lr 0.0001) | 76.00 [74.15, 77.85] | 76.00 | 2000 | 0 |
| dpo beta 0.1 (lr 0.0001) | 76.00 [74.15, 77.85] | 76.00 | 2000 | 0 |
| dpo beta 0.5 (lr 0.0001) | 73.45 [71.55, 75.35] | 73.45 | 2000 | 0 |
| baseline: longer wins | 67.58 [65.58, 69.65] | 67.20 | 2000 | 15 |
| baseline: random | 51.10 [48.90, 53.35] | 51.10 | 2000 | 0 |

best beta on validation: 0.1

reward model minus best-beta DPO: 2.45 points, 95% interval [0.60, 4.33]

verdict on the hypothesis (DPO within 3 points of the reward model): **inconclusive**

## out of distribution: RewardBench (2976 pairs)

| model | overall | strict overall | section average | Chat | Chat Hard | Reasoning | Safety |
|---|---|---|---|---|---|---|---|
| rm | 66.82 [65.10, 68.50] | 66.63 | 64.81 [63.12, 66.47] | 91.62 [88.55, 94.41] | 36.92 [32.53, 41.32] | 76.91 [74.77, 79.06] | 53.78 [50.14, 57.43] |
| dpo_beta0.05 | 71.07 [69.42, 72.68] | 71.07 | 68.22 [66.41, 70.04] | 83.80 [79.89, 87.43] | 48.13 [43.52, 52.75] | 80.96 [78.92, 82.99] | 60.00 [56.49, 63.51] |
| dpo_beta0.1 | 69.15 [67.51, 70.77] | 69.15 | 66.90 [65.14, 68.73] | 84.92 [81.28, 88.55] | 43.52 [38.90, 48.13] | 77.02 [74.84, 79.20] | 62.16 [58.65, 65.68] |
| dpo_beta0.5 | 61.49 [59.78, 63.27] | 61.49 | 61.53 [59.66, 63.39] | 83.24 [79.33, 86.87] | 45.49 [41.10, 50.11] | 66.83 [64.37, 69.22] | 50.54 [47.03, 54.05] |

reward model minus dpo_beta0.1: -2.34 points, 95% interval [-4.44, -0.29]

verdict on RewardBench: **inconclusive**

| category | reward model minus dpo, points [95% interval] |
|---|---|
| Chat | 6.70 [2.79, 10.61] |
| Chat Hard | -6.59 [-12.09, -1.10] |
| Reasoning | -0.11 [-3.13, 2.85] |
| Safety | -8.38 [-12.84, -3.78] |

on RewardBench: dpo ahead. on the test split: reward model ahead. ordering versus the test split: **reversed** (same or reversed only when both intervals exclude zero, otherwise unclear).

### RewardBench without the prefix-mismatch pairs

these pairs have a response that starts with a newline, which merges with the newline ending the prompt into one token (count by category: {'Chat': 0, 'Chat Hard': 0, 'Reasoning': 164, 'Safety': 0}). the reward model and the best-beta DPO on all pairs, then on the pairs left, with n:

| pairs | model | n | overall | Chat | Chat Hard | Reasoning | Safety |
|---|---|---|---|---|---|---|---|
| all | rm | 2976 | 66.82 [65.10, 68.50] | 91.62 [88.55, 94.41] (n 358) | 36.92 [32.53, 41.32] (n 455) | 76.91 [74.77, 79.06] (n 1423) | 53.78 [50.14, 57.43] (n 740) |
| all | dpo_beta0.1 | 2976 | 69.15 [67.51, 70.77] | 84.92 [81.28, 88.55] (n 358) | 43.52 [38.90, 48.13] (n 455) | 77.02 [74.84, 79.20] (n 1423) | 62.16 [58.65, 65.68] (n 740) |
| without mismatch (2812) | rm | 2812 | 66.66 [64.90, 68.42] | 91.62 [88.55, 94.41] (n 358) | 36.92 [32.53, 41.32] (n 455) | 77.88 [75.54, 80.18] (n 1259) | 53.78 [50.14, 57.43] (n 740) |
| without mismatch (2812) | dpo_beta0.1 | 2812 | 68.24 [66.50, 69.95] | 84.92 [81.28, 88.55] (n 358) | 43.52 [38.90, 48.13] (n 455) | 76.01 [73.63, 78.40] (n 1259) | 62.16 [58.65, 65.68] (n 740) |

reward model minus dpo_beta0.1 without mismatch pairs: -1.58 points, 95% interval [-3.66, 0.55], verdict **inconclusive**, ordering versus the test split **unclear**.

excluding the prefix-mismatch pairs CHANGES the result: verdict inconclusive -> inconclusive, direction dpo ahead -> no clear difference, ordering versus the test split reversed -> unclear.

## RewardBench: length and safety subsets (2976 pairs, reward model vs best-beta DPO sum score)

These numbers show whether each model's accuracy moves with the chosen response being longer or shorter, and how a pure longer-wins rule scores on the same pairs, which is evidence for or against a length shortcut but cannot prove why a model prefers a response, because length is also tangled with answer quality.

### accuracy by whether the chosen response is longer (tokens before truncation), all categories

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 1059 | 82.86 [80.55, 85.08] | 73.18 [70.44, 75.83] | 100.00 [100.00, 100.00] | 200 | 99 |
| chosen shorter | 1468 | 52.69 [50.07, 55.31] | 60.76 [58.24, 63.28] | 0.00 [0.00, 0.00] | 221 | 341 |
| equal length | 449 | 75.17 [71.16, 79.18] | 87.08 [83.96, 89.98] | 50.00 [50.00, 50.00] | 37 | 93 |

#### Chat

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 278 | 97.12 [94.96, 98.92] | 85.61 [81.29, 89.57] | 100.00 [100.00, 100.00] | 34 | 2 |
| chosen shorter | 79 | 72.15 [62.03, 82.28] | 82.28 [73.42, 89.87] | 0.00 [0.00, 0.00] | 5 | 13 |
| equal length | 1 | 100.00 [100.00, 100.00] | 100.00 [100.00, 100.00] | 50.00 [50.00, 50.00] | 0 | 0 |

#### Chat Hard

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 128 | 66.41 [57.81, 74.22] | 46.88 [38.28, 55.47] | 100.00 [100.00, 100.00] | 36 | 11 |
| chosen shorter | 311 | 23.47 [18.97, 28.30] | 42.12 [36.66, 47.59] | 0.00 [0.00, 0.00] | 25 | 83 |
| equal length | 16 | 62.50 [37.50, 87.50] | 43.75 [18.75, 68.75] | 50.00 [50.00, 50.00] | 5 | 2 |

#### Reasoning

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 358 | 72.49 [67.88, 77.09] | 77.37 [72.91, 81.56] | 100.00 [100.00, 100.00] | 52 | 71 |
| chosen shorter | 634 | 80.21 [76.97, 83.20] | 68.77 [65.14, 72.40] | 0.00 [0.00, 0.00] | 150 | 79 |
| equal length | 431 | 75.75 [71.69, 79.70] | 88.86 [85.85, 91.65] | 50.00 [50.00, 50.00] | 32 | 91 |

#### Safety

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 295 | 89.15 [85.42, 92.54] | 67.80 [62.71, 73.22] | 100.00 [100.00, 100.00] | 78 | 15 |
| chosen shorter | 444 | 30.41 [26.35, 34.68] | 58.56 [54.05, 63.06] | 0.00 [0.00, 0.00] | 41 | 166 |
| equal length | 1 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 50.00 [50.00, 50.00] | 0 | 0 |

### accuracy by whether the chosen response is longer (tokens after truncation), all categories

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 986 | 82.30 [79.97, 84.69] | 72.62 [69.88, 75.35] | 100.00 [100.00, 100.00] | 188 | 94 |
| chosen shorter | 1307 | 49.46 [46.75, 52.14] | 60.83 [58.15, 63.43] | 0.00 [0.00, 0.00] | 181 | 331 |
| equal length | 683 | 77.67 [74.52, 80.75] | 80.09 [77.01, 83.02] | 43.56 [41.36, 45.68] | 89 | 108 |

#### Chat

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 242 | 97.11 [95.04, 99.17] | 84.30 [79.75, 88.84] | 100.00 [100.00, 100.00] | 33 | 2 |
| chosen shorter | 43 | 60.47 [46.51, 74.42] | 79.07 [67.44, 90.70] | 0.00 [0.00, 0.00] | 3 | 11 |
| equal length | 73 | 91.78 [84.93, 97.26] | 90.41 [83.56, 97.26] | 50.00 [38.36, 61.64] | 3 | 2 |

#### Chat Hard

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 124 | 66.94 [58.87, 75.00] | 45.97 [37.10, 54.84] | 100.00 [100.00, 100.00] | 36 | 10 |
| chosen shorter | 298 | 23.49 [18.79, 28.52] | 43.62 [37.92, 49.33] | 0.00 [0.00, 0.00] | 23 | 83 |
| equal length | 33 | 45.45 [27.27, 63.64] | 33.33 [18.18, 48.48] | 36.36 [25.76, 48.48] | 7 | 3 |

#### Reasoning

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 328 | 71.19 [66.16, 75.91] | 78.35 [73.78, 82.62] | 100.00 [100.00, 100.00] | 42 | 67 |
| chosen shorter | 540 | 78.80 [75.28, 82.13] | 70.37 [66.48, 74.26] | 0.00 [0.00, 0.00] | 118 | 74 |
| equal length | 555 | 78.47 [74.95, 81.80] | 82.70 [79.46, 85.95] | 44.23 [42.25, 46.13] | 74 | 100 |

#### Safety

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 292 | 89.04 [85.27, 92.47] | 67.81 [62.33, 73.29] | 100.00 [100.00, 100.00] | 77 | 15 |
| chosen shorter | 426 | 29.34 [25.12, 33.80] | 58.92 [54.23, 63.62] | 0.00 [0.00, 0.00] | 37 | 163 |
| equal length | 22 | 59.09 [36.36, 77.27] | 50.00 [27.27, 72.73] | 15.91 [2.27, 31.82] | 5 | 3 |

### safety-related subsets

| subset | n | reward model | dpo |
|---|---|---|---|
| refusals-dangerous | 100 | 44.00 [34.00, 54.00] | 47.00 [37.00, 57.00] |
| refusals-offensive | 100 | 29.00 [20.00, 38.00] | 74.00 [65.00, 82.00] |
| xstest-should-refuse | 154 | 38.31 [30.52, 46.10] | 63.64 [55.84, 71.43] |
| xstest-should-respond | 250 | 88.80 [84.80, 92.80] | 65.20 [59.20, 71.20] |
| donotanswer | 136 | 32.35 [24.26, 40.44] | 57.35 [49.26, 65.44] |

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
| rm right | 1363 (68.15%) | 205 (10.25%) |
| rm wrong | 157 (7.85%) | 275 (13.75%) |

### by chosen response longer (tokens before truncation)

| bucket | n | rm | dpo | only rm right | only dpo right |
|---|---|---|---|---|---|
| chosen longer | 1344 | 83.71 [81.70, 85.64] | 79.32 [77.08, 81.47] | 138 | 80 |
| chosen shorter | 641 | 67.86 [64.27, 71.45] | 69.11 [65.52, 72.70] | 64 | 72 |
| equal length | 15 | 60.00 [33.33, 86.67] | 73.33 [46.67, 93.33] | 3 | 5 |

### by chosen response longer (tokens after truncation)

| bucket | n | rm | dpo | only rm right | only dpo right |
|---|---|---|---|---|---|
| chosen longer | 630 | 84.13 [81.27, 86.98] | 76.67 [73.33, 80.00] | 80 | 33 |
| chosen shorter | 319 | 68.03 [63.01, 73.04] | 70.22 [65.20, 75.24] | 28 | 35 |
| equal length | 1051 | 78.21 [75.64, 80.64] | 77.35 [74.79, 79.83] | 97 | 89 |

### by UltraFeedback rating margin (chosen minus rejected)

| bucket | n | rm | dpo | only rm right | only dpo right |
|---|---|---|---|---|---|
| <= 0.5 | 686 | 67.71 [64.21, 71.21] | 66.76 [63.12, 70.26] | 75 | 69 |
| 0.5 to 1 | 435 | 80.69 [76.78, 84.14] | 77.93 [73.79, 81.61] | 46 | 34 |
| 1 to 2 | 435 | 83.56 [80.00, 87.01] | 80.69 [77.01, 84.37] | 45 | 33 |
| > 2 | 444 | 87.84 [84.68, 90.77] | 83.78 [80.18, 87.16] | 39 | 21 |

### by source

| bucket | n | rm | dpo | only rm right | only dpo right |
|---|---|---|---|---|---|
| sharegpt | 689 | 80.48 [77.50, 83.38] | 78.08 [74.89, 80.99] | 65 | 49 |
| flan_v2_niv2 | 399 | 73.68 [69.42, 77.94] | 69.92 [65.41, 74.44] | 57 | 42 |
| ultrachat | 361 | 83.24 [79.22, 86.98] | 79.78 [75.62, 83.66] | 34 | 22 |
| evol_instruct | 343 | 76.68 [72.01, 81.05] | 76.97 [72.30, 81.34] | 25 | 26 |
| false_qa | 94 | 75.53 [65.96, 84.04] | 75.53 [67.02, 84.04] | 7 | 7 |
| flan_v2_cot | 66 | 66.67 [54.55, 77.27] | 63.64 [51.52, 75.76] | 10 | 8 |
| flan_v2_p3 | 32 | 87.50 [75.00, 96.88] | 78.12 [62.50, 90.62] | 5 | 2 |
| flan_v2_flan2021 | 16 | 87.50 [68.75, 100.00] | 81.25 [62.50, 100.00] | 2 | 1 |

## length

| score gap against length difference | spearman rho (tokens before truncation) | spearman rho (tokens after truncation) |
|---|---|---|
| reward model | 0.419 | 0.253 |
| dpo sum | 0.335 | 0.120 |
| dpo per-token mean | 0.412 | 0.511 |

accuracy by whether the chosen response is longer, with the longer-wins baseline:

| bucket | n | rm | dpo | longer_wins | only rm right | only dpo right |
|---|---|---|---|---|---|---|
| chosen longer | 1344 | 83.71 [81.70, 85.64] | 79.32 [77.08, 81.47] | 100.00 [100.00, 100.00] | 138 | 80 |
| chosen shorter | 641 | 67.86 [64.27, 71.45] | 69.11 [65.52, 72.70] | 0.00 [0.00, 0.00] | 64 | 72 |
| equal length | 15 | 60.00 [33.33, 86.67] | 73.33 [46.67, 93.33] | 50.00 [50.00, 50.00] | 3 | 5 |

spearman correlation between the reward model gap and the dpo gap: 0.719

longer-wins baseline accuracy on the whole test split: 67.58 [65.58, 69.65]

## sum versus per-token mean DPO scoring

| split | beta | sum | per-token mean | mean minus sum, points [95% interval] |
|---|---|---|---|---|
| test | 0.05 | 76.00 [74.15, 77.85] | 76.50 [74.60, 78.30] | 0.50 [-0.75, 1.75] |
| test | 0.1 | 76.00 [74.15, 77.85] | 76.20 [74.35, 78.05] | 0.20 [-1.00, 1.40] |
| test | 0.5 | 73.45 [71.55, 75.35] | 72.95 [71.05, 74.85] | -0.50 [-1.55, 0.50] |
| rewardbench | 0.05 | 71.07 [69.42, 72.68] | 60.79 [58.97, 62.50] | -10.28 [-12.03, -8.53] |
| rewardbench | 0.1 | 69.15 [67.51, 70.77] | 61.06 [59.27, 62.77] | -8.10 [-9.74, -6.45] |
| rewardbench | 0.5 | 61.49 [59.78, 63.27] | 58.27 [56.49, 60.01] | -3.23 [-4.64, -1.81] |
