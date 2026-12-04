# AI-Powered Fraud Detection System for UPI Transactions

This runnable academic prototype follows the supplied presentation: transaction features → preprocessing → SMOTE → Random Forest → Flask API → Streamlit interface.

## Important notes
- The included generator creates **synthetic demonstration data**. It is not real UPI/bank data.
- The presentation's 96.13% accuracy is not guaranteed or hard-coded. Run training and report the metrics printed from your own held-out test set.
- This is not a production payment-security system. Do not use it to block or approve real transactions.
- MySQL is listed in the presentation's technology stack, but this starter uses a CSV dataset and does not require MySQL to run. A database can be added as a separate extension.

## Requirements
Recommended: Python 3.10–3.12.

## Windows setup (PowerShell)
Open a terminal in this project folder and run:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## 1. Generate demo data
```powershell
python generate_data.py
```
This creates `transactions.csv` with `amount`, `location_match`, `txn_hour`, `txn_frequency`, and `is_fraud`.

## 2. Train and evaluate
```powershell
python train_model.py
```
This creates `fraud_model.joblib` and `metrics.json`. SMOTE is applied only to the training split to avoid validation/test leakage.

## 3. Start Flask API
Open terminal 1:
```powershell
python flask_api.py
```
API runs at `http://127.0.0.1:5000`.

Test health:
```powershell
Invoke-RestMethod http://127.0.0.1:5000/health
```

Test prediction from PowerShell:
```powershell
$body = @{
  amount = 8500
  location_match = 0
  txn_hour = 2
  txn_frequency = 8
} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:5000/predict -Method Post -ContentType "application/json" -Body $body
```

## 4. Start Streamlit UI
Open terminal 2, activate the same virtual environment, then:
```powershell
streamlit run streamlit_app.py
```
Open the local URL shown by Streamlit (usually `http://localhost:8501`). Keep Flask running in terminal 1.

## Dataset format for your own data
Replace `transactions.csv` with a labelled dataset containing these exact columns:
- `amount`: numeric transaction amount
- `location_match`: 1 if usual/current location matches, otherwise 0
- `txn_hour`: integer from 0 to 23
- `txn_frequency`: transaction count in a defined recent time window
- `is_fraud`: 1 for confirmed fraud, 0 for genuine

Use appropriately consented, anonymized and legally permitted data. Do not include names, UPI IDs, phone numbers, account numbers, or other personal identifiers. Make sure labels are trustworthy and that the feature definitions are consistent.

## Project structure
```text
upi_fraud_detection_project/
├── generate_data.py
├── transactions.csv       # created by generate_data.py
├── train_model.py
├── fraud_model.joblib     # created by training
├── metrics.json           # created by training
├── flask_api.py
├── streamlit_app.py
├── requirements.txt
└── README.md
```

## Troubleshooting
- `ModuleNotFoundError`: activate the virtual environment and run `pip install -r requirements.txt`.
- `Model not found`: run `python generate_data.py`, then `python train_model.py`.
- Streamlit cannot connect: ensure Flask is running on port 5000 and the API URL in the sidebar is correct.
- SMOTE error: ensure the dataset contains both classes and enough fraud examples; the training script checks this.
