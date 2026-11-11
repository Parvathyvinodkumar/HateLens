# HateLens AI - Experimental Comparison

## 1. Test-set performance

| Experiment | Accuracy | Hate Precision | Hate Recall | Hate F1 |
|---|---:|---:|---:|---:|
| A - Fine-tuned DistilBERT | 0.8320 | 0.7797 | 0.8519 | 0.8142 |
| B - Rationale-only RoBERTa | 0.7920 | 0.7121 | 0.8704 | 0.7833 |
| C - Comment-only DistilBERT | 0.7760 | 0.7600 | 0.7037 | 0.7308 |
| D - Comment + Rationale Fusion | 0.8160 | 0.7627 | 0.8333 | 0.7965 |

## 2. Best-performing experiments

- Highest test accuracy: **A - Fine-tuned DistilBERT** (0.8320).
- Highest hate-class precision/recall balance (F1): **A - Fine-tuned DistilBERT** (0.8142).
- Highest hate-class recall: **B - Rationale-only RoBERTa** (0.8704).

## 3. Fusion analysis

- Fusion versus rationale-only: +1.31 percentage points in hate-class F1.
- Fusion versus comment-only: +6.57 percentage points in hate-class F1.

The fusion model combines comment and generated-rationale representations. Its results should be interpreted as evidence of predictive complementarity under the current experimental setup, not proof that generated rationales are faithful explanations.

## 4. Pairwise F1 differences

PAIRWISE HATE-CLASS F1 DIFFERENCES
---------------------------------------------
A - Fine-tuned DistilBERT outperformed B - Rationale-only RoBERTa by 3.08 percentage points.
A - Fine-tuned DistilBERT outperformed C - Comment-only DistilBERT by 8.34 percentage points.
A - Fine-tuned DistilBERT outperformed D - Comment + Rationale Fusion by 1.77 percentage points.
B - Rationale-only RoBERTa outperformed C - Comment-only DistilBERT by 5.26 percentage points.
D - Comment + Rationale Fusion outperformed B - Rationale-only RoBERTa by 1.31 percentage points.
D - Comment + Rationale Fusion outperformed C - Comment-only DistilBERT by 6.57 percentage points.

## 5. Methodological limitations

- All experiments use the same reported test split of 125 samples.
- The ETHOS dataset contains 998 samples, so results may be sensitive to the selected split.
- The rationale branch uses model-generated pseudo-rationales; these are not human-annotated ground-truth explanations.
- The fusion classifier has a larger input representation and classifier capacity than either single-branch classifier. Therefore, the ablation is not perfectly parameter-matched.
- The reported results use one random seed and do not establish statistical significance.
- The fine-tuned DistilBERT baseline remains an important benchmark; fusion should not be claimed to outperform it.

## 6. Interpretation

The fine-tuned DistilBERT baseline achieves the strongest overall hate-class F1 in this evaluation. The fusion model outperforms both frozen single-branch experiments, suggesting that comment and rationale representations may provide complementary predictive signals. However, the fusion model does not surpass the fine-tuned baseline.

Further experiments with multiple random seeds, matched classifier capacity, and human evaluation of rationale faithfulness are required for stronger conclusions.