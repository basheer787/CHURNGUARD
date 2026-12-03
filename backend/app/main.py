from contextlib import asynccontextmanager
from io import BytesIO
from email.parser import BytesParser
from email.policy import default as email_policy
import pandas as pd
import re
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from .predictor import ChurnPredictor, ModelNotReady
from .schemas import CustomerInput, RetentionRecordCreate, RetentionOutcomeUpdate
from .recommendations import retention_suggestions
from .config import (MAX_UPLOAD_BYTES, DATASET_PATH, METADATA_PATH, CORS_ORIGINS, CORS_ORIGIN_REGEX,
                     RISK_LOW_MAX, RISK_MEDIUM_MAX)
from .tracking import initialize_tracking, add_record, update_outcome, list_records
import json

predictor = ChurnPredictor()

@asynccontextmanager
async def lifespan(app):
    if predictor.path.exists():
        predictor.load()
    initialize_tracking()
    yield

app = FastAPI(title="ChurnGuard API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_origin_regex=CORS_ORIGIN_REGEX,
                   allow_credentials=False, allow_methods=["GET","POST","PATCH"], allow_headers=["*"])

@app.get("/health")
def health():
    return {"status":"ok", "model_ready": predictor.pipeline is not None or predictor.path.exists()}

@app.get("/retention/records")
def get_retention_records():
    """Read locally recorded outreach and follow-up outcomes."""
    return list_records()

@app.post("/retention/records", status_code=201)
def create_retention_record(payload: RetentionRecordCreate):
    """Log an actual offer or comparison-group assignment for follow-up."""
    values = payload.model_dump()
    values = {key: value.strip() if isinstance(value, str) else value for key, value in values.items()}
    if any(not value for value in values.values()):
        raise HTTPException(status_code=422, detail="Customer ID, campaign, and action must not be blank.")
    return add_record(**values)

@app.patch("/retention/records/{record_id}")
def record_retention_outcome(record_id: int, payload: RetentionOutcomeUpdate):
    """Record a follow-up outcome supplied by the analyst."""
    record = update_outcome(record_id, payload.outcome)
    if record is None:
        raise HTTPException(status_code=404, detail="Retention record not found.")
    return record

def _feature_importance():
    """Aggregate available fitted estimator importance into source features."""
    if predictor.pipeline is None: predictor.load()
    prep = predictor.pipeline.named_steps.get("preprocess")
    model = predictor.pipeline.named_steps.get("model")
    try: names = list(prep.get_feature_names_out())
    except Exception: return []
    estimators = getattr(model, "estimators_", [model])
    vectors = []
    for est in estimators:
        est = getattr(est, "named_steps", {}).get("model", est)
        vals = getattr(est, "feature_importances_", None)
        if vals is None and hasattr(est, "coef_"): vals = abs(est.coef_).mean(axis=0)
        if vals is not None and len(vals) == len(names):
            vector = list(map(float, vals))
            total = sum(vector)
            if total > 0: vectors.append([value / total for value in vector])
    if not vectors: return []
    scores = {}
    for i, name in enumerate(names):
        source = str(name).split("__")[-1].split("_")[0]
        scores[source] = scores.get(source, 0) + sum(v[i] for v in vectors) / len(vectors)
    total = sum(scores.values()) or 1
    return [{"feature": k, "importance": v / total} for k, v in sorted(scores.items(), key=lambda x:x[1], reverse=True)[:8]]

@app.get("/analytics")
def analytics():
    """Historical dataset summaries and in-sample model scores, never live telemetry."""
    if not DATASET_PATH.exists():
        raise HTTPException(status_code=503, detail="Historical IBM Telco dataset is unavailable.")
    try:
        df = pd.read_csv(DATASET_PATH)
        y = df["Churn"].astype(str)
        features = df.drop(columns=["Churn", "customerID"], errors="ignore").copy()
        # IBM CSV encodes a few missing TotalCharges values as whitespace.
        features["TotalCharges"] = pd.to_numeric(features["TotalCharges"].astype(str).str.strip(), errors="coerce")
        _, probabilities = predictor.predict_frame(features)
        if probabilities is None: raise ValueError("The saved model does not provide probabilities.")
        scored = pd.DataFrame({"p": probabilities, "tenure": df["tenure"], "Churn": y})
        group = lambda col: [{"label":str(k), "count":int(v)} for k,v in df[col].value_counts(dropna=False).items()]
        cohorts = []
        for label, mask in [("0–12 months",df.tenure.le(12)),("13–24 months",df.tenure.between(13,24)),("25–48 months",df.tenure.between(25,48)),("49+ months",df.tenure.gt(48))]:
            part=df[mask]; cohorts.append({"label":label,"count":len(part),"churn_rate":float((part.Churn=="Yes").mean()) if len(part) else 0})
        risk = [{"label":name,"count":int(mask.sum()),"share":float(mask.mean())} for name,mask in [("High",scored.p.ge(RISK_MEDIUM_MAX)),("Medium",scored.p.ge(RISK_LOW_MAX)&scored.p.lt(RISK_MEDIUM_MAX)),("Low",scored.p.lt(RISK_LOW_MAX))]]
        subscriptions = []
        for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
            label = re.sub(r"([a-z])([A-Z])", r"\1 \2", col)
            subscriptions.extend({"label":f"{label} · {k}","count":int(v)} for k,v in df[col].value_counts().items())
        thresholds = {"low_max": RISK_LOW_MAX, "medium_max": RISK_MEDIUM_MAX}
        metrics = json.loads(METADATA_PATH.read_text(encoding="utf-8")).get("test_metrics", {}) if METADATA_PATH.exists() else {}
        return {"source":"IBM Telco Customer Churn (historical public dataset)","customers":len(df),"churn_outcomes":group("Churn"),"contract":group("Contract"),"payment":group("PaymentMethod"),"internet":group("InternetService"),"support":group("TechSupport"),"subscriptions":subscriptions,"cohorts":cohorts,"risk_scores":risk,"feature_importance":_feature_importance(),"metrics":metrics,"risk_thresholds":thresholds,"risk_note":f"Risk bands are saved-model scores across historical dataset records (in-sample), not prospective customer outcomes. Thresholds: Low <{RISK_LOW_MAX:.2f}, Medium {RISK_LOW_MAX:.2f}–<{RISK_MEDIUM_MAX:.2f}, High ≥{RISK_MEDIUM_MAX:.2f}."}
    except ModelNotReady as e: raise HTTPException(status_code=503, detail=str(e))
    except Exception as e: raise HTTPException(status_code=500, detail=f"Could not prepare historical analytics: {e}")

def risk_band(p):
    if p is None: return "Unknown"
    if p >= RISK_MEDIUM_MAX: return "High"
    if p >= RISK_LOW_MAX: return "Medium"
    return "Low"


def _customer_explanation(row):
    """Explain an individual score against a reproducible sample of IBM rows."""
    if not DATASET_PATH.exists():
        return None, "Customer-level explanation is unavailable because the historical reference dataset was not found."
    try:
        historical = pd.read_csv(DATASET_PATH)
        reference = historical.drop(columns=["Churn", "customerID"], errors="ignore").copy()
        reference["TotalCharges"] = pd.to_numeric(
            reference["TotalCharges"].astype(str).str.strip(), errors="coerce"
        )
        explanation = predictor.explain_probability(pd.DataFrame([row]), reference)
        note = (
            "Positive values raise and negative values lower the model's churn score relative to its average "
            "score on a reproducible sample of historical IBM Telco records. This is an approximate model "
            "attribution, not a cause or a guarantee; correlated features can share attribution."
        )
        return explanation, note
    except Exception:
        return None, "Prediction succeeded, but the customer-level explanation could not be calculated."

@app.post("/predict")
def predict(payload: CustomerInput):
    row = payload.model_dump()
    row.pop("customerID", None)
    try:
        pred, prob = predictor.predict_frame(pd.DataFrame([row]))
    except ModelNotReady as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))
    p = float(prob[0]) if prob is not None else None
    explanation, explanation_note = _customer_explanation(row)
    return {"prediction":str(pred[0]), "churn_probability":p, "risk_level":risk_band(p),
            "retention_suggestions":retention_suggestions(row),
            "explanation":explanation, "explanation_note":explanation_note}

@app.post("/predict/bulk")
async def predict_bulk(request: Request):
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        raise HTTPException(status_code=400, detail="Upload a CSV file as multipart form data.")
    body_chunks = bytearray()
    async for chunk in request.stream():
        body_chunks.extend(chunk)
        if len(body_chunks) > MAX_UPLOAD_BYTES + 65536:
            raise HTTPException(status_code=413, detail="CSV exceeds upload limit.")
    body = bytes(body_chunks)
    try:
        message = BytesParser(policy=email_policy).parsebytes(
            b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
        )
        upload = next((part for part in message.iter_parts() if part.get_filename()), None)
        if upload is None:
            raise ValueError("The multipart request must include a file field.")
        if not upload.get_filename().lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Upload a CSV file.")
        raw = upload.get_payload(decode=True) or b""
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="CSV exceeds upload limit.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read CSV upload: {e}")
    try:
        source = pd.read_csv(BytesIO(raw))
        if source.empty:
            raise ValueError("CSV contains no customer records.")
        if source.columns.duplicated().any():
            raise ValueError("CSV contains duplicate column names.")
        frame = source.drop(columns=["Churn"], errors="ignore").copy()
        ids = frame.pop("customerID").astype(str).tolist() if "customerID" in frame else [None]*len(frame)
        expected = list(getattr(predictor.pipeline, "feature_names_in_", [])) if predictor.pipeline is not None else []
        unexpected = [column for column in frame.columns if expected and column not in expected]
        if unexpected:
            raise ValueError(f"Unexpected CSV columns: {unexpected}. Only model features, customerID, and optional Churn are allowed.")
        frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"].astype(str).str.strip().replace("", float("nan")), errors="raise")
        pred, prob = predictor.predict_frame(frame)
    except ModelNotReady as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not process CSV: {e}")
    rows = []
    for i, value in enumerate(pred):
        p = float(prob[i]) if prob is not None else None
        rows.append({"customerID":ids[i], "prediction":str(value), "churn_probability":p,
                     "risk_level":risk_band(p), "retention_suggestions":retention_suggestions(source.iloc[i].to_dict())})
    return {"count":len(rows), "results":rows}
