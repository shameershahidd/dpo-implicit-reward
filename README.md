# Is DPO's hidden reward a good judge?

Does the DPO implicit reward, beta * [log pi_theta(y|x) - log pi_ref(y|x)], rank held-out preference pairs as well as an explicit reward model trained on the same data and backbone?

CIS 4930 Generative AI, University of South Florida, Fall 2026. Individual final project by Shameer Sheikh. The report has the full write-up.

## Setup

- Backbone: Qwen2.5-0.5B-Instruct, LoRA (rank 16, alpha 32, dropout 0.05, all linear projections), TRL 1.9.2.
- Data: UltraFeedback (Argilla cleaned, binarized) for training, validation and test. RewardBench (2,976 of 2,985 pairs kept) as an out-of-distribution test, never used for training or selection.
- Rankers: an explicit reward model (new scoring head, Bradley-Terry loss) and DPO at beta 0.05, 0.1 and 0.5. Both use identical text, one epoch, effective batch size 16 and seed 42.
- Two training scales: Tier A trains on 2,000 pairs, Tier B on 6,000. Validation (500 pairs) and test (2,000 pairs) are the same for both.
- Learning rates and the best beta are chosen on validation only.
- Metric: pairwise accuracy (a tie counts as half), with 95% paired bootstrap intervals (10,000 resamples).
- Hypothesis: DPO is within 3 points of the reward model. It is refuted if the reward model beats the best-beta DPO by more than 3 points, or if the ordering reverses on RewardBench.

## Headline results

Reward model minus DPO at beta 0.1 (the best beta on validation), in accuracy points with 95% intervals. Negative means DPO is ahead.

| Split | Tier A (2,000 pairs) | Tier B (6,000 pairs) |
| :--- | :--- | :--- |
| UltraFeedback test | 2.30 [0.25, 4.35] | 2.45 [0.60, 4.33] |
| RewardBench, all pairs | -9.78 [-12.05, -7.48] | -2.34 [-4.44, -0.29] |
| RewardBench, without 164 token-boundary pairs | -9.33 [-11.70, -6.97] | -1.58 [-3.66, 0.55] |

Test accuracy: reward model 75.90 (Tier A) and 78.45 (Tier B), best DPO 73.60 and 76.00.

In distribution the result is inconclusive at both scales. On RewardBench the ordering reverses clearly at 2,000 training pairs (DPO ahead), and the reversal shrinks and is not robust at 6,000 pairs. Everything uses one seed. The full tables, per-category RewardBench numbers, agreement and length analysis are in:

- results/tierA/summary.md
- results/tierB/summary.md

Figures are in figures/tierA and figures/tierB.

## Reproduce

Install:

    pip install -r requirements.txt

Quick check on a tiny subset (CPU, a few minutes):

    bash scripts/smoke_test.sh

Full runs need a GPU. We used a free Colab T4: open colab/run_on_colab.ipynb, or run directly:

    bash scripts/run_all.sh tierA
    bash scripts/run_all.sh tierB

The script skips any step already on disk, so after a disconnect just run the same command again.

Regenerate the summaries and figures from the committed per-pair scores (no GPU):

    python src/data.py --config configs/tierA.yaml
    python src/analyze.py --config configs/tierA.yaml

Use configs/tierB.yaml for Tier B.

## Layout

    configs/    smoke, tierA, tierB settings
    src/        data.py, train_rm.py, train_dpo.py, score.py, rewardbench_eval.py, select_best.py, stats.py, analyze.py
    scripts/    run_all.sh (full pipeline), smoke_test.sh, summary.py, check_b.py
    tests/      unit tests
    results/    per-run metrics and per-pair scores, summary.md and summary.json per tier
    figures/    figures per tier
    colab/      Colab launcher notebook

Trained adapter weights are not committed.

## Limitations

- One seed and one small model, so training-run variance is unknown.
- Answers are cut at 128 tokens.
- The reward model's scoring head starts from random values while DPO reuses the pretrained model's probabilities, a confound that may favor DPO.
- The DPO learning rate was tuned at beta 0.1 and reused for the other betas.
- The length findings are correlations, not tests of cause.
