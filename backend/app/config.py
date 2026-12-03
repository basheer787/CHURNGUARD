from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model_pipeline.joblib"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "4000000"))
DATASET_PATH = Path(os.getenv("DATASET_PATH", ROOT / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", ROOT / "models" / "model_metadata.json"))
CORS_ORIGINS = [origin.strip() for origin in os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",") if origin.strip()]
CORS_ORIGIN_REGEX = os.getenv(
    "CORS_ORIGIN_REGEX", r"^http://(localhost|127\.0\.0\.1):517\d+$"
)
RISK_LOW_MAX = float(os.getenv("RISK_LOW_MAX", "0.40"))
RISK_MEDIUM_MAX = float(os.getenv("RISK_MEDIUM_MAX", "0.70"))
