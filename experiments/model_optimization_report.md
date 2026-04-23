# Model Optimization Report: Provider Recommendation

## Objective
In this experiment, I optimized the provider recommendation logic that already exists in the repository.  
Instead of rewriting the project, I reframed the current scoring flow as a classification problem and compared a baseline model with a tuned model.

## Existing Recommendation Logic
The existing recommendation logic is implemented in `backend/app/main.py`, mainly inside `_build_physician_recommendations`.  
This function currently combines:
- distance
- provider rating
- coverage percentage
- co-pay
- telehealth availability
- accepting new patients

into a weighted `match_score`.

## ML Problem Framing
To make this logic trainable/evaluable with standard ML metrics, I converted it into a 3-class classification task:
- **High Match**
- **Medium Match**
- **Low Match**

Target labels are generated from score bands derived from the existing match scoring behavior, so the model learns to approximate the current recommendation policy.

## Dataset Used
I used `backend/app/data/providers.csv` as the base dataset and generated synthetic member-query scenarios (city, plan, specialty, constraints) to create enough training rows for model comparison.

- Total rows generated: `504`
- Class distribution:
  - Low: `364`
  - Medium: `112`
  - High: `28`

This keeps the experiment grounded in current provider data while making the optimization workflow reproducible.

## Feature Engineering
I used provider and member-context features, including engineered features required for optimization:

- `distance_score`: normalized proximity score (closer providers are usually better for access)
- `availability_score`: derived from deterministic next-appointment simulation
- `rating_norm`: provider rating normalized to 0..1 scale
- `telehealth_flag`: whether telehealth is enabled
- `accepting_new_patients_flag`: whether provider can currently accept new patients
- `insurance_coverage_match`: normalized plan coverage compatibility
- `specialty_match`: whether provider specialty matches requested specialty
- `dist_cov_interaction`: interaction between proximity and coverage
- `dist_rating_interaction`: interaction between proximity and quality
- supporting compatibility flags: `in_network_flag`, `plan_accepted_flag`, `copay_score`

These features were selected to balance relevance, affordability, and practical member access.

## Models and Optimization Setup
I trained two models:

1. **Baseline model**: Logistic Regression  
2. **Optimized model**: Random Forest with `RandomizedSearchCV`

Best tuned Random Forest parameters:
`{'n_estimators': 100, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'max_depth': 10}`

## Evaluation Results

| Model | Accuracy | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|---|---:|---:|---:|---:|
| logistic_regression_baseline | 0.9683 | 0.9708 | 0.9683 | 0.9689 |
| random_forest_optimized | 0.9683 | 0.9685 | 0.9683 | 0.9679 |

Observed change in weighted F1 (optimized - baseline): `-0.0010`

In this run, the tuned Random Forest did not outperform Logistic Regression, which is a valid outcome.  
Given the structured feature space and label construction, Logistic Regression already fits the pattern very well.

Confusion matrix files:
- `experiments/artifacts/confusion_matrix_logistic_regression_baseline.csv`
- `experiments/artifacts/confusion_matrix_random_forest_optimized.csv`

## Explainability Findings
I used SHAP for feature attribution (saved in `experiments/artifacts/feature_importance.csv`).

Top contributing features:
- `specialty_match`: 0.163036
- `dist_cov_interaction`: 0.037433
- `dist_rating_interaction`: 0.036246
- `availability_score`: 0.026013
- `distance_score`: 0.024600
- `insurance_coverage_match`: 0.021612
- `rating_norm`: 0.013994
- `plan_accepted_flag`: 0.013158

Interpretation in simple terms:
- Matching specialty is the strongest recommendation driver.
- Coverage and distance interactions matter significantly.
- Availability and rating also influence ranking, but less than specialty + compatibility features.

## Ethical Considerations
- **Bias risk:** Geography-heavy scoring may under-rank farther providers even if quality is high.
- **Fairness:** Recommendation behavior should be monitored across city/region and plan groups.
- **Transparency:** Feature-based scoring improves explainability for member-facing communication.
- **Safety constraint:** Outputs support operational/provider matching decisions and are not medical advice.

## Conclusion
I successfully reframed the existing provider recommendation logic into a classification-based optimization workflow, trained and evaluated baseline vs optimized models, and added explainability.  
The baseline logistic model performed slightly better in this experiment, which indicates the current feature structure is already linearly separable for this dataset.  
This provides a strong, reproducible starting point for future tuning with real member feedback labels.
