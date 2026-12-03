from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["No", "Yes", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["No", "Yes", "No internet service"]
    OnlineBackup: Literal["No", "Yes", "No internet service"]
    DeviceProtection: Literal["No", "Yes", "No internet service"]
    TechSupport: Literal["No", "Yes", "No internet service"]
    StreamingTV: Literal["No", "Yes", "No internet service"]
    StreamingMovies: Literal["No", "Yes", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
    customerID: str | None = None


class RetentionRecordCreate(BaseModel):
    customer_id: str = Field(min_length=1, max_length=80)
    campaign: str = Field(min_length=1, max_length=120)
    assignment_group: Literal["Offer", "Comparison"]
    action: str = Field(min_length=1, max_length=240)


class RetentionOutcomeUpdate(BaseModel):
    outcome: Literal["Pending", "Retained", "Churned"]
