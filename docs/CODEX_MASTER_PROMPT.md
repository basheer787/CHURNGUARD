# CODEX MASTER PROMPT — CHURNGUARD

Act as a senior full-stack ML engineer and product designer. Work inside this repository and implement the project, not merely a plan. Preserve the chosen project and stack: ChurnGuard, Python/scikit-learn + FastAPI + React/Vite.

## Project
Build an academic prototype for a telecom retention executive / CRM analyst to assess customer churn propensity from the IBM Telco Customer Churn public dataset. It is a historical-data classification project, not a live Jio/Airtel integration, not a guaranteed future forecast, and not a consumer self-service app.

## Student-owned ML step
The student will run `notebooks/churnguard_ml.ipynb`, inspect data, complete TODOs, train/evaluate models, choose the final estimator from actual evidence and generate `models/model_pipeline.joblib`. Improve the notebook to fully meet the checklist. Do not fabricate model metrics, create a fake model artifact, or claim the notebook was executed. Backend must show model-not-ready until the real pipeline exists. Generate metadata with exact model input columns and keep notebook, API schemas and React form aligned.

## Mandatory CA4 checklist
1. Problem definition and business context.
2. Dataset source, features, target, data dictionary and limitations.
3. Data quality: shape, types, missing/invalid values, duplicates and class balance.
4. EDA: target, numeric and categorical distributions, relationships and written interpretations.
5. Stratified train/validation/test split; fixed seed; untouched test set.
6. Leakage-safe preprocessing using ColumnTransformer and sklearn Pipeline; impute missing values, parse blank TotalCharges, encode categories and scale numeric features where suitable.
7. Justified feature engineering/selection; exclude customerID; avoid target leakage.
8. DummyClassifier baseline.
9. At least four individual ML algorithms (e.g. Logistic Regression, Decision Tree, KNN, SVM).
10. At least four ensemble approaches: Random Forest mandatory; at least two boosting methods (AdaBoost and Gradient Boosting or suitable alternatives); and Voting or Stacking/Blending. Four ensemble methods total, not merely four classifiers overall.
11. Metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC; confusion matrix and ROC/PR curves where supported.
12. Stratified cross-validation.
13. GridSearchCV or RandomizedSearchCV with training-only CV/validation data.
14. Model diversity: disagreement/error overlap or complementary performance.
15. Feature importance and explainability; permutation importance and SHAP/LIME where feasible. Never fabricate attributions.
16. Error analysis including false negatives and false positives.
17. Final selection based on actual metrics, CV stability, interpretability, complexity and business trade-offs.
18. Save complete fitted preprocessing+model pipeline as models/model_pipeline.joblib and verify reload consistency.
19. FastAPI GET /health, POST /predict, POST /predict/bulk; validation and useful errors.
20. React individual form and bulk CSV upload using exact pipeline features.
21. Real frontend-to-API integration; no hardcoded prediction results.
22. Deployment where feasible; record only verified live URLs and actual deployment evidence.
23. Reproducibility, requirements, README, tests, business interpretation, ethics, privacy, fairness and limitations.

## Backend
- Load the joblib once; never train during API requests.
- `/health` returns service and model readiness.
- `/predict` validates feature names/types/categories and returns class, probability if supported, provisional risk band and transparent suggestions.
- `/predict/bulk` accepts bounded CSV, excludes Churn target and customerID from estimator input, validates columns/rows and returns row-level predictions. Add CSV export.
- Configure CORS through environment variables, no wildcard credentials.
- Typed response models, safe errors, unit/API tests. Use temporary test fixtures only in tests; do not ship fake production model.
- Add SHAP only if it works with the final fitted pipeline; otherwise explain that it is not configured.

## Unique dashboard design
Design a premium "retention intelligence command center", not a generic admin template:
- Deep midnight/navy sidebar, cool off-white canvas, white surfaces, restrained indigo/violet, teal positive states, amber warning and coral high-risk accents.
- Distinctive hero/brand treatment, strong typography, spacious card layout, responsive behavior and subtle micro-interactions.
- Overview: model readiness from API, clear empty states, no fabricated KPI cards or fake performance charts.
- Individual assessment: all exact model inputs, field validation and clear submit/loading/error states.
- Bulk assessment: CSV upload, sample template download, preflight column validation, result table, risk filter/sort, export results CSV.
- Result details: class, probability, risk band, honest limitations, optional verified explanation and rule-based suggested review actions.
- Model information page/panel: dataset provenance, model version and limitations.
- Accessible labels, keyboard focus, semantic elements, mobile responsive.
- Do not show invented customer counts, accuracy, revenue saved, ROI or churn rates. Dashboard charts only from actual API/model evidence.
- Explain that probability is an estimate, SHAP is not causation and suggested actions are not proven interventions.

## Deliverables
Complete notebook; generated model after student runs it; FastAPI backend; React frontend; tests; `.env.example`; requirements; architecture diagram; CA4 traceability matrix; deployment guide; report outline; setup/run commands.

## Work process
Inspect repo and dataset availability. If dataset is absent, do not fabricate it. Make notebook fail helpfully. Establish exact feature schema from notebook metadata. Complete frontend/backend, add tests, run tests and frontend build if environment permits. Check notebook syntax. Update docs with truthful completion states. Final response must state changed files, exact commands run, actual results, remaining student actions and next command. Never claim test pass or deployment unless actually verified.
