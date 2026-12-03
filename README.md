# ChurnGuard — Telecom Retention Intelligence

**ChurnGuard** is an AI-powered telecom customer churn prediction and retention decision-support prototype. The intended user is a telecom retention executive / CRM analyst.

## Included
- `notebooks/churnguard_ml.ipynb`: existing ML workflow and experiments.
- `models/model_pipeline.joblib`: saved Voting Classifier pipeline, including preprocessing.
- `models/model_metadata.json`: model inputs, thresholds and actual test-set metrics.
- `backend/`: FastAPI service with health, individual prediction, bulk CSV prediction and historical analytics endpoints.
- `frontend/`: responsive React + Vite dashboard with Overview, Individual Prediction, Bulk CSV Prediction, Customer Segments, Churn Analytics, Explainability, Retention Actions and Model Health pages.

## Dataset
The dashboard reads `dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv` for historical distributions. `GET /analytics` scores those same historical records using the saved model and groups the outputs by initial risk thresholds. These are in-sample model scores on historical data, not prospective predictions or live network data. Set `DATASET_PATH` if the file is stored elsewhere.

## Train your model
Windows PowerShell:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
jupyter notebook
```
Run `notebooks/churnguard_ml.ipynb` section by section. Inspect the data, complete the TODOs, compare models, choose the final model using actual validation/CV evidence, and evaluate once on the untouched test set. The notebook exports the complete preprocessing + model pipeline to `models/model_pipeline.joblib`.

The existing saved pipeline is loaded directly. The app does not retrain the model.

## Run backend
From the project root:
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
API docs: http://127.0.0.1:8000/docs

Use the values in `backend/.env.example` as shell environment variables before launch (the application does not read `.env` files automatically). The API uses the standard library to parse the multipart bulk upload, so `python-multipart` is not required. `RISK_LOW_MAX` and `RISK_MEDIUM_MAX` set the low/medium and medium/high boundaries. `CORS_ORIGINS` sets exact allowed origins, and `CORS_ORIGIN_REGEX` permits local Vite fallback ports by default.

## Run frontend
Install Node.js LTS:
```powershell
cd frontend
npm install
npm run dev
```
Set `VITE_API_BASE_URL` if your backend is not at `http://127.0.0.1:8000`.

The frontend dependencies are pinned in `frontend/package.json`. No deployment has been performed. For production, build with `npm run build`, serve the generated `frontend/dist` directory from a static host, run the FastAPI service with a production ASGI server, set `VITE_API_BASE_URL` to the deployed API address, and set `CORS_ORIGINS` to the deployed frontend origin.

### Vercel deployment setup

Deploy this repository as two Vercel projects: an API project with the repository root (`.`) as its Root Directory, and a dashboard project with `frontend` as its Root Directory. The API uses root `main.py`, `requirements.txt`, and `vercel.json`; the Vite project uses its normal build command and `dist` output. Deploy the API first, then set `VITE_API_BASE_URL` on the frontend project to the API's HTTPS origin. Set `CORS_ORIGINS` on the API project to the frontend's exact HTTPS origin. Redeploy after changing environment variables.

Bulk uploads are capped at 4 MB to fit within Vercel's function request limit. On Vercel, the retention tracker defaults to SQLite under `/tmp` so the API can start on the function's writable scratch filesystem. That storage is temporary and may reset between function instances; use a hosted persistent database before relying on outreach records. This Vercel storage mode is for a demonstration, not durable production tracking.

The frontend uses the `/analytics`, `/predict` and `/predict/bulk` API responses. Bulk input may include `customerID` for display; it must include all model feature columns and does not need the `Churn` target. The API currently permits the Vite development origins on port 5173; update the CORS allowlist in `backend/app/main.py` for a different deployment origin.

## Dashboard interpretation
- Historical churn outcome charts summarize the dataset's recorded `Churn` label.
- Historical risk distribution applies the saved pipeline to the historical records, so it is explicitly an in-sample score distribution.
- Individual and bulk pages display actual prediction API responses.
- Global feature importance is aggregated from fitted voting estimators that expose coefficients or tree importances. Individual predictions also include approximate Shapley feature contributions from the saved model, using sampled historical records as a baseline. These are model attributions, not causal effects; correlated features can share attribution.
- Retention suggestions are transparent rules based on submitted attributes. They are not proven interventions, campaign outcomes, or retention guarantees.
- Model health metrics are read from the saved metadata and represent the model's test-set evaluation: Accuracy 78.24%, churn Precision 57.18%, Recall 71.07%, F1 63.38%, ROC-AUC 84.94%, and PR-AUC 66.00%.

## API
- `GET /health` — API and model artifact readiness.
- `GET /analytics` — historical dataset distributions, in-sample model scores, fitted-estimator global importances, and saved test metrics.
- `POST /predict` — one validated customer record; returns the actual class, probability, risk band, rule-based suggestions, and approximate customer-level feature contributions from the saved model.
- `POST /predict/bulk` — multipart CSV upload with all model features; accepts optional `customerID` and optional `Churn` target, returns actual row predictions.
- `GET /retention/records` — locally saved outreach records and descriptive follow-up summaries.
- `POST /retention/records` — record an actual offer or comparison-group assignment; follow-up starts as Pending.
- `PATCH /retention/records/{id}` — enter or correct a follow-up outcome (`Pending`, `Retained`, or `Churned`).

Retention tracking is stored in `backend/data/retention_tracking.sqlite3` (override with `RETENTION_DB_PATH`). Only analyst-entered records and outcomes are summarized. An observed difference between offer and comparison groups is not proof that the offer caused the result; use consistent eligibility and random assignment for a credible evaluation. Test CSV and individual form values based on historical IBM Telco rows are in `test-data/`; those sample rows are not current customers or campaign records.

Risk bands use configurable initial thresholds (Low below 0.40, Medium 0.40 to below 0.70, High at or above 0.70 by default); they have not been optimized through a separate threshold study. Bulk uploads are limited to 4 MB by default (sized to stay below Vercel function request limits). The dataset and model are public academic prototype artifacts; do not submit production personal data without appropriate privacy and security controls.

## Tests
Install `backend/requirements.txt`, then run `python -m pytest backend/tests -q` from the project root. Tests exercise health/model loading, individual input validation and prediction, bulk CSV handling, risk bands and historical analytics. Frontend production build command: `npm run build` from `frontend/`.

## Academic integrity and limitations
Do not invent metrics, test results, customer counts, business savings, SHAP values or deployment URLs. The model estimates churn propensity from historical public data; it does not guarantee future churn or establish causation. Suggestions are illustrative rules, not proven interventions. Use anonymised/public demonstration data only. Free hosting availability and limits can change; verify before deployment.
