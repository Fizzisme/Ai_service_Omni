import joblib
import numpy as np
from fastapi import FastAPI
import pandas as pd
app = FastAPI()

model = joblib.load("logreg.pkl")
scaler = joblib.load("fraud_scaler.pkl")
columns = joblib.load("feature_columns.pkl")
FEATURE_COLUMNS = [
    'Quantity', 'Customer Age', 'Account Age Days',
    'month', 'day', 'quarter',
    'is_weekend', 'log_transaction_amount',
    'is_night', 'high_amount', 'new_account',
    'Payment Method_bank transfer',
    'Payment Method_credit card',
    'Payment Method_debit card',
    'Product Category_electronics',
    'Product Category_health & beauty',
    'Product Category_home & garden',
    'Product Category_toys & games',
    'Device Used_mobile',
    'Device Used_tablet'
]
@app.get("/")
def root():
    return {"message": "AI running"}

@app.post("/predict")
def predict(data: dict):
    try:
        row = {col: 0 for col in FEATURE_COLUMNS}

        # ===== NUMERIC =====
        row['Quantity'] = int(data['quantity'])
        row['Customer Age'] = int(data['customer_age'])
        row['Account Age Days'] = int(data['account_age_days'])
        row['month'] = int(data['month'])
        row['day'] = int(data['day'])
        row['quarter'] = int(data['quarter'])
        row['log_transaction_amount'] = float(data['log_transaction_amount'])
        row['new_account'] = int(data['new_account'])

        # ===== BOOLEAN =====
        row['is_weekend'] = int(data['is_weekend'])
        row['is_night'] = int(data['is_night'])
        row['high_amount'] = int(data['high_amount'])

        # ===== PAYMENT METHOD =====
        pm = data['payment_method'].lower()
        key_pm = f"Payment Method_{pm}"
        if key_pm in row:
            row[key_pm] = 1

        # ===== PRODUCT CATEGORY =====
        cat = data['product_category'].lower()
        key_cat = f"Product Category_{cat}"
        if key_cat in row:
            row[key_cat] = 1

        # ===== DEVICE =====
        device = data['device_used'].lower()
        key_device = f"Device Used_{device}"
        if key_device in row:
            row[key_device] = 1
        # PC => không set gì (all 0)

        # ===== TO ARRAY =====
        X = np.array([list(row.values())])

        # ===== SCALE =====
        X = scaler.transform(X)



        # ===== PREDICT =====
        THRESHOLD = 0.675
        
        prob = model.predict_proba(X)[0][1]
        pred = 1 if prob >= THRESHOLD else 0

        if prob > 0.8:
            risk = "HIGH"
        elif prob > 0.5:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        return {
            "fraud": int(pred),
            "probability": float(prob),
            "threshold": THRESHOLD,
            "risk": risk
        }

    except Exception as e:
        return {"error": str(e)}