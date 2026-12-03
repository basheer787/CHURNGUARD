# ChurnGuard test data

These files are copied from the included public IBM Telco Customer Churn dataset. They are historical records, not current subscribers. `Churn` is the recorded historical label; a prediction is a separate estimate from the saved model. Do not interpret a prediction as a guarantee or as a measured retention outcome.

## Prediction files

- `ibm-telco-risk-cases.csv` — three records intended to exercise low, medium, and high model-risk bands. Upload this on **Bulk CSV Prediction**. These are real historical dataset rows, so the output is an actual API/model response for the submitted values, while the source records themselves remain historical.
- `ibm-telco-with-churn-target.csv` — same cases with the optional historical `Churn` column included; the prediction endpoint should accept and ignore the target.
- `ibm-telco-without-customer-id.csv` — same cases without `customerID`; IDs are optional.
- `ibm-telco-bulk-sample.csv` — first five historical dataset records, with IDs and all 19 model inputs.

To test **Individual Prediction**, enter the matching row values from `ibm-telco-risk-cases.csv`. The form requires all 19 model inputs; customer ID is optional. Submit and inspect the result returned by the configured FastAPI service. Do not expect the model prediction to equal the historical `Churn` label.

## Expected validation cases

Files under `invalid/` should be rejected by the bulk API with a readable validation error:

- `missing-feature.csv` — missing required model column.
- `unexpected-feature.csv` — unexpected column.
- `invalid-total-charges.csv` — nonnumeric `TotalCharges` value.
- `duplicate-header.csv` — duplicate CSV header.
- `empty.csv` — header only, no customer rows.
- `malformed.csv` — invalid CSV structure.
- `not-a-csv.txt` — wrong file type.

The API tests also cover oversize uploads, invalid individual form values, optional columns, model health, analytics, and retention-outreach tracking. Rejected validation cases are not prediction records. Retention outreach records are stored locally and should only be created for a real/explicit test assignment; they are not generated from these sample predictions.
