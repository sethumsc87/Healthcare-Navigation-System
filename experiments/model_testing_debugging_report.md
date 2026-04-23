# Model Testing & Debugging Report

## 1. Introduction
In this report, I evaluated and debugged the existing provider recommendation modeling workflow already implemented in this repository. My goal was to test model behavior more rigorously, identify failure patterns, and improve reliability without rebuilding the project.

## 2. Testing Methodology
I used Stratified K-Fold cross-validation as the primary testing method because the target classes (Low/Medium/High match) are imbalanced. I also ran an A/B-style comparison across three model variants:
- Baseline model: Logistic Regression
- Optimized model: Random Forest with hyperparameter search
- Reliability-improved model: class-weighted Logistic Regression

Dataset class distribution: {'Low': 363, 'Medium': 105, 'High': 36}

## 3. Results
### Cross-validation average metrics

| Model | Accuracy | Precision_w | Recall_w | F1_w | F1_macro |
|---|---:|---:|---:|---:|---:|
| baseline_logistic | 0.9603 | 0.9606 | 0.9603 | 0.9599 | 0.9333 |
| optimized_random_forest | 0.9643 | 0.9664 | 0.9643 | 0.9647 | 0.9393 |
| reliability_improved_logistic | 0.9564 | 0.9630 | 0.9564 | 0.9579 | 0.9375 |

### Holdout comparison

| Model | Accuracy | Precision_w | Recall_w | F1_w | F1_macro | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|---:|---:|
| baseline_logistic | 0.9603 | 0.9641 | 0.9603 | 0.9613 | 0.9296 | 0.9949 |
| optimized_random_forest | 0.9286 | 0.9410 | 0.9286 | 0.9313 | 0.8790 | 0.9939 |
| reliability_improved_logistic | 0.9127 | 0.9307 | 0.9127 | 0.9168 | 0.8872 | 0.9931 |

Compared with baseline, optimized model F1_w change: -0.0300. Reliability-improved model F1_macro change vs baseline: -0.0425.

## 4. Error Analysis
I selected `baseline_logistic` as the final debugging focus model based on weighted F1 / macro F1 balance.
Most common misclassification patterns were:
- Low_as_Medium: 3
- Medium_as_High: 2

The most frequent failures were around boundary classes (Medium vs High and Medium vs Low), which is expected when score thresholds are close and class overlap exists.

Saved debugging artifacts:
- Confusion matrix: `C:\Users\sethu\OneDrive\Documents\AltairRapidMiner\AI Studio\My_Healthcare_Proj\experiments\testing_artifacts\confusion_matrix_baseline_logistic.csv`
- Per-class report: `C:\Users\sethu\OneDrive\Documents\AltairRapidMiner\AI Studio\My_Healthcare_Proj\experiments\testing_artifacts\per_class_report_baseline_logistic.csv`
- Misclassified rows: `C:\Users\sethu\OneDrive\Documents\AltairRapidMiner\AI Studio\My_Healthcare_Proj\experiments\testing_artifacts\misclassified_examples_baseline_logistic.csv`
- Error type summary: `C:\Users\sethu\OneDrive\Documents\AltairRapidMiner\AI Studio\My_Healthcare_Proj\experiments\testing_artifacts\error_type_summary_baseline_logistic.csv`

## 5. Reliability Improvements
To improve reliability, I added class weighting in Logistic Regression to reduce class imbalance bias.
The effect was mixed: cross-validation macro-F1 improved slightly, but holdout performance dropped, which shows the improvement is not yet stable enough to replace the baseline.
I also enforced deterministic seeds and stable data generation, which makes repeated runs reproducible.

## 6. Best Practices Followed
- Fixed random seed (`42`) across workflow.
- Deterministic synthetic scenario generation based on provider IDs + scenario keys.
- Saved fold-level and averaged metrics to CSV for transparent reporting.
- Saved confusion matrices, per-class metrics, and misclassified examples for debugging traceability.
- Used one runnable script for end-to-end testing/debugging.

## 7. Conclusion
This testing and debugging cycle helped me validate model stability beyond a single split. Cross-validation made performance estimates more reliable, error analysis highlighted boundary confusion patterns, and reliability interventions (class weighting) were tested with transparent before/after comparison. The workflow is now reproducible and ready for future tuning with real feedback labels.
