# Final Project Submission Draft

## A. Final Consolidated Project Summary

### 1. Project Title

**Healthcare Monorepo (Next.js + FastAPI + Chroma)**

For presentation purposes, the implemented system can be described more clearly as a healthcare assistant that combines **member physician recommendation**, **policy question answering**, and **provider prep support**.

### 2. Problem Statement

This project addresses a practical healthcare and insurance problem: members and care-support teams often need help finding the most suitable provider while also understanding policy-related information such as telehealth rules, referrals, and follow-up guidance. In many real situations, this information is fragmented across provider directories, plan coverage details, and policy documents. That makes the process slow, inconsistent, and frustrating.

The main users of this system are healthcare members, support staff, and operational teams who need a simple way to identify suitable physicians and retrieve policy-grounded answers. This matters in healthcare and insurance because provider access, network coverage, out-of-pocket cost, and policy compliance directly affect patient experience and administrative efficiency. A solution that combines provider recommendation with policy retrieval is relevant because it can reduce search effort, improve consistency, and make decisions easier to explain.

### 3. Project Objective

The objective of this project was to build a healthcare assistant that can:

- recommend physicians based on practical member and insurance constraints,
- answer healthcare policy questions using indexed internal policy documents,
- provide a preparation summary for provider visits using retrieved policy context,
- test and improve the provider recommendation logic through a reproducible machine learning workflow.

This objective is consistent with the current backend, frontend, dataset, and experiment outputs already present in the repository.

### 4. Methodology

The system follows an end-to-end workflow built around the current implementation.

#### 4.1 Provider recommendation logic

The recommendation logic is implemented in the FastAPI backend. It filters providers by requested specialty and then applies practical constraints such as:

- in-network requirement,
- accepting new patients,
- telehealth requirement,
- maximum copay,
- plan acceptance.

For providers that pass the filters, the system calculates a weighted `match_score` using:

- distance from the member,
- provider rating,
- plan coverage percentage,
- copay,
- accepting new patients status,
- telehealth availability.

The recommendations are then sorted by this score and returned with details such as provider name, specialty, distance, estimated member cost, coverage, and contact information.

#### 4.2 Recommendation model framing

Instead of replacing the original logic, the experiments reused the existing scoring behavior and reframed it as a three-class classification problem:

- High Match
- Medium Match
- Low Match

This was done so the current recommendation policy could be evaluated with machine learning metrics such as accuracy, weighted F1, macro F1, ROC-AUC, confusion matrices, and per-class reports. This kept the experiments aligned with the implemented system rather than creating a completely different model.

#### 4.3 Feature engineering

The experiment workflow generated features from the provider directory and synthetic member scenarios. The key engineered features were:

- `distance_score`
- `availability_score`
- `rating_norm`
- `telehealth_flag`
- `accepting_new_patients_flag`
- `insurance_coverage_match`
- `specialty_match`
- `in_network_flag`
- `plan_accepted_flag`
- `copay_score`
- `dist_cov_interaction`
- `dist_rating_interaction`

These features were designed to reflect access, affordability, convenience, compatibility, and quality.

#### 4.4 Policy Q&A and retrieval

The project also includes a retrieval-based policy Q&A component. Policy text files are ingested from the backend documents folder into Chroma when available, with an automatic local fallback index when Chroma is not supported. When a user asks a policy question, the backend retrieves the most relevant chunks, filters them by score, and generates a short extractive answer with citations.

This part of the system also includes safety guardrails:

- a non-medical-advice disclaimer,
- emergency red-flag detection for high-risk queries.

#### 4.5 Appointment prep support

The repo includes a `/prep-pack` endpoint that creates a provider-specific preparation summary using retrieved policy context. This is implemented and can be described as appointment preparation support. However, direct appointment booking is **not implemented** in the current codebase, so that should not be claimed as a completed feature.

#### 4.6 Testing and optimization approach

The project includes two connected experiment stages:

- a model optimization workflow comparing baseline logistic regression with a tuned random forest,
- a testing and debugging workflow using stratified cross-validation, holdout evaluation, error analysis, and class-weighted reliability testing.

The testing/debugging workflow is the most complete final evaluation path in the repo, so it should be treated as the final experimental evidence for submission.

### 5. Data Analysis

#### 5.1 Data sources used

The project uses two main data sources:

- a provider directory in CSV format,
- policy text documents used for retrieval and Q&A.

The provider dataset includes fields such as provider ID, name, specialty, location, coordinates, rating, copay, network status, new-patient availability, telehealth availability, plan coverage values, and estimated visit cost.

The policy dataset consists of text files covering healthcare operational topics such as telehealth, referral policy, and a diabetes care pathway.

#### 5.2 Synthetic dataset logic

For the recommendation-model experiments, the repo generates a synthetic recommendation dataset from the real provider directory. It creates combinations of:

- city and state,
- member plan type,
- requested specialty,
- telehealth requirement,
- new-patient-only preference,
- in-network requirement.

This synthetic generation was necessary because the repo does not contain real member interaction labels. The resulting dataset stays grounded in the implemented provider directory while making model comparison possible.

#### 5.3 Dataset structure

The synthetic recommendation dataset contains **504 rows** in both experiment tracks. The exact class distribution differs slightly between the optimization run and the later testing/debugging run because the synthetic generation changed across runs:

- Earlier optimization artifacts: Low 364, Medium 112, High 28
- Later testing/debugging artifacts: Low 363, Medium 105, High 36

For the final submission, the later testing/debugging distribution should be treated as the final one because it is tied to the most complete evaluation workflow.

#### 5.4 Data quality issues

The main data-related limitations are:

- small base provider directory,
- synthetic labels rather than real user feedback labels,
- class imbalance, especially fewer High Match examples,
- evaluation results depending on generated scenarios rather than live operational traffic.

These limitations do not make the project invalid, but they should be acknowledged honestly in the final report.

#### 5.5 Preprocessing and feature engineering

The workflow preprocesses provider fields into normalized and model-ready signals. Examples include converting booleans into flags, normalizing rating and coverage scores, transforming distance into a bounded score, and building interaction features that capture combined effects such as distance plus coverage.

#### 5.6 Class imbalance

Yes, class imbalance is present. Low Match is the largest class, while High Match is the smallest. Because of this, the testing workflow used stratified cross-validation and also tested a class-weighted logistic regression model as a reliability improvement.

### 6. Results

#### 6.1 Baseline vs optimized findings

The repository shows two important result views.

From the optimization report:

- Baseline logistic regression weighted F1: **0.9689**
- Optimized random forest weighted F1: **0.9679**

This means the tuned random forest did **not** outperform the baseline in that run.

From the later testing/debugging workflow:

- Cross-validation weighted F1:
  - baseline logistic: **0.9599**
  - optimized random forest: **0.9647**
  - reliability-improved logistic: **0.9579**
- Holdout weighted F1:
  - baseline logistic: **0.9613**
  - optimized random forest: **0.9313**
  - reliability-improved logistic: **0.9168**

The most complete final evaluation selected **baseline logistic regression** as the final debugging focus model because it provided the best holdout balance between weighted F1 and macro F1.

#### 6.2 Testing and debugging findings

The testing workflow improved the project in a few important ways:

- it used stratified cross-validation instead of relying on one train/test split,
- it saved fold-level and average metrics,
- it generated confusion matrices and per-class reports,
- it captured misclassified examples and error-type summaries,
- it enforced deterministic seeds for reproducibility.

The most common baseline logistic misclassification patterns were:

- Low predicted as Medium: 3 cases
- Medium predicted as High: 2 cases

This suggests that most errors happen at class boundaries rather than from completely unreasonable predictions.

#### 6.3 Key metrics

Final holdout metrics for the selected baseline logistic model:

- Accuracy: **0.9603**
- Weighted Precision: **0.9641**
- Weighted Recall: **0.9603**
- Weighted F1: **0.9613**
- Macro F1: **0.9296**
- ROC-AUC (OvR): **0.9949**

These results show that the recommendation approximation is performing strongly on the generated evaluation set.

#### 6.4 Reliability observations

The class-weighted logistic model was tested to improve minority-class sensitivity, but its holdout performance dropped. Because of that, it should be described as a useful debugging experiment rather than the final chosen model.

A practical conclusion is that the workflow is reproducible and reasonably stable, but the next major improvement would require real feedback data instead of only synthetic labels.

#### 6.5 Explainability findings

The explainability output shows that the most influential features were:

- `specialty_match`
- `dist_cov_interaction`
- `dist_rating_interaction`
- `availability_score`
- `distance_score`
- `insurance_coverage_match`

This is a good sign because those drivers are consistent with the intended logic of the application. In simple terms, the system mainly rewards provider relevance, access, and coverage compatibility.

### 7. Deployment and Practical Use

The project is structured as a practical full-stack application:

- **Frontend:** Next.js interface for physician recommendation and policy QA
- **Backend:** FastAPI API
- **Retrieval layer:** Chroma vector store with local fallback indexing
- **Data sources:** provider CSV and local policy text files

In a real-world setting, this could be deployed as an internal healthcare support tool or a member-service assistant. A support user could search for in-network physicians, compare estimated costs, ask policy questions, and generate a prep summary before a visit. The current version is suitable as a prototype or academic demonstration, while production deployment would require stronger authentication, larger real datasets, live provider availability integration, and governance around policy updates.

### 8. Conclusion

This project successfully delivers a healthcare assistant prototype that combines provider recommendation with policy-grounded question answering and provider preparation support. The implemented system is not just a concept; it includes a working frontend, backend APIs, retrieval pipeline, provider ranking logic, and a reproducible experiment workflow.

What worked well is that the project stayed consistent across implementation and evaluation. The provider recommendation logic is explainable, the policy QA component is grounded in local source documents, and the testing/debugging workflow added useful rigor through cross-validation, holdout comparison, reproducibility controls, and saved artifacts.

The main limitations are the small provider dataset, the use of synthetic recommendation labels, the absence of real user feedback data, and the fact that direct appointment booking is not implemented. These are reasonable limitations for a college project, but they should be stated clearly.

For future improvements, the strongest next steps would be:

- collecting real user or operational feedback labels,
- expanding the provider dataset,
- improving fairness monitoring across plans and locations,
- adding better retrieval evaluation for policy QA,
- integrating real scheduling or live appointment systems,
- adding production-grade authentication, logging, and monitoring.

## Final Document Outline

1. Title Page
2. Abstract
3. Introduction
4. Problem Statement
5. Project Objectives
6. System Methodology
7. Dataset and Data Analysis
8. Modeling and Experiments
9. Testing and Debugging Findings
10. Final Results
11. Deployment and Practical Use
12. Limitations
13. Conclusion and Future Work
14. References
15. Appendix

## B. Missing Items Checklist

- [ ] Add a short abstract if your course requires one.
- [ ] Add screenshots of the frontend recommendation page and policy QA page.
- [ ] Convert key CSV artifacts into charts or tables for the final report.
- [ ] Add one architecture diagram showing frontend, backend, provider CSV, policy docs, and vector store flow.
- [ ] Decide on one final project title for the cover page and use it consistently.
- [ ] If you demonstrated `/prep-pack`, include one concrete example output in the appendix.
- [ ] If you want to mention explainability, include the feature importance table or a visual made from it.
- [ ] Clearly state that appointment booking is not implemented unless you add it before submission.
- [ ] Briefly explain the synthetic-data limitation so the evaluator understands why the experiment dataset was generated.

## Final Artifacts Already Available In The Repo

- Provider recommendation optimization report
- Model testing and debugging report
- Synthetic recommendation dataset CSV
- Model comparison table
- Feature importance / explainability CSV
- Confusion matrices for baseline and optimized models
- Cross-validation fold metrics
- Cross-validation average metrics
- Holdout comparison table
- Per-class classification reports
- Misclassified examples
- Error-type summaries
- Testing run summary JSON

## C. Final Submission Guidance

### What files and results to include

You should include these as your strongest supporting artifacts:

- `README.md`
- `experiments/model_optimization_report.md`
- `experiments/model_testing_debugging_report.md`
- `experiments/artifacts/model_comparison.csv`
- `experiments/artifacts/feature_importance.csv`
- `experiments/testing_artifacts/cv_average_metrics.csv`
- `experiments/testing_artifacts/ab_holdout_comparison.csv`
- `experiments/testing_artifacts/confusion_matrix_baseline_logistic.csv`
- `experiments/testing_artifacts/per_class_report_baseline_logistic.csv`
- screenshots of the frontend

### What visuals or diagrams are worth adding

The most useful visuals would be:

- a system architecture diagram,
- a simple workflow diagram for recommendation plus policy retrieval,
- a class distribution chart,
- a baseline vs optimized metric comparison table or bar chart,
- one confusion matrix visualization,
- a feature importance bar chart,
- one UI screenshot for physician recommendations,
- one UI screenshot for policy QA.

### What can be omitted

You do not need to overload the submission with every raw artifact. These can usually stay in the appendix or be omitted if space is limited:

- every misclassified row CSV in full,
- all fold-level metric tables,
- duplicate artifact sets from both experiment stages,
- low-level implementation details that do not support your main story,
- node_modules or setup noise.

### Suggested content for the final PDF/report

The final report should focus on:

- the healthcare problem being solved,
- the implemented architecture,
- the provider recommendation logic,
- the retrieval-based policy QA design,
- the dataset and synthetic data generation,
- model comparison and final selected model,
- testing/debugging findings,
- limitations and future scope.

### Suggested content for the demo walkthrough

For the demo, a strong sequence would be:

1. Show the project goal in one or two sentences.
2. Open the frontend and demonstrate physician recommendation with realistic filters.
3. Show how the returned recommendation explains distance, cost, coverage, and telehealth factors.
4. Ask a policy question and show citation-aware output.
5. If time allows, show the prep-pack capability.
6. End with one slide or page summarizing metrics and final conclusions.

### Suggested appendix content

The appendix can include:

- dataset schema,
- feature list,
- confusion matrix tables,
- per-class report,
- feature importance table,
- sample policy documents,
- sample API payloads and responses,
- extra debugging outputs.

## Notes For Final Submission

- Treat the **testing/debugging workflow** as the final model-validation evidence.
- Treat the **optimization workflow** as supporting experimentation and explainability evidence.
- If you present appointment support, describe it as **prep-pack support**, not full booking.
- If your instructor wants one clean product name, use the repo title on paper and describe the implemented product as a healthcare assistant for physician recommendation and policy QA.
