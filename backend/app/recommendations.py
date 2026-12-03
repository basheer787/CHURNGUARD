def retention_suggestions(row):
    tips = []
    if row.get("Contract") == "Month-to-month":
        tips.append("Review whether a suitable longer-term contract option is available.")
    if row.get("TechSupport") == "No" and row.get("InternetService") != "No":
        tips.append("Explain available technical-support options.")
    if float(row.get("MonthlyCharges", 0) or 0) >= 75:
        tips.append("Review the plan and explain any suitable lower-cost options.")
    if int(row.get("tenure", 0) or 0) <= 6:
        tips.append("Consider additional onboarding guidance for this newer customer.")
    return tips or ["Review account context and contact history before choosing a support action."]
