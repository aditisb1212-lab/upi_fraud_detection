"""Streamlit UI that calls the Flask prediction API."""
import requests
import streamlit as st

st.set_page_config(page_title="UPI Fraud Detection", page_icon="🛡️", layout="centered")
st.title("🛡️ AI-Powered UPI Fraud Detection")
st.caption("Demo application using a Random Forest model trained with SMOTE.")
st.warning("Educational prototype only. Do not use it to approve, block, or route real payments.")

with st.sidebar:
    st.header("API settings")
    api_url = st.text_input("Flask API URL", "http://127.0.0.1:5000").rstrip("/")
    if st.button("Check API"):
        try:
            response = requests.get(f"{api_url}/health", timeout=4)
            if response.ok and response.json().get("model_loaded"):
                st.success("Flask API and model are ready.")
            else:
                st.error(f"API response: {response.text}")
        except requests.RequestException as exc:
            st.error(f"Cannot connect to Flask: {exc}")

st.subheader("Enter transaction details")
with st.form("transaction_form"):
    amount = st.number_input("Transaction amount (₹)", min_value=1.0, value=1500.0, step=100.0)
    location_match = st.selectbox(
        "Does the transaction location match the user's usual location?",
        options=[1, 0], format_func=lambda x: "Yes — Match" if x == 1 else "No — Mismatch"
    )
    txn_hour = st.slider("Transaction hour (24-hour format)", 0, 23, 14)
    txn_frequency = st.number_input(
        "Number of transactions in the recent observation window",
        min_value=1, max_value=100, value=2, step=1
    )
    submitted = st.form_submit_button("Check Transaction", type="primary")

if submitted:
    payload = {
        "amount": amount,
        "location_match": location_match,
        "txn_hour": txn_hour,
        "txn_frequency": txn_frequency
    }
    try:
        response = requests.post(f"{api_url}/predict", json=payload, timeout=10)
        if not response.ok:
            st.error(response.json().get("error", response.text))
        else:
            result = response.json()
            st.metric("Estimated fraud probability", f"{result['fraud_probability']:.1%}")
            if result["is_fraud"] == 1:
                st.error(f"⚠️ {result['prediction']} transaction — {result['message']}")
            else:
                st.success(f"✅ {result['prediction']} transaction — {result['message']}")
            st.caption(
                f"Decision threshold: {result['threshold']:.0%}. "
                "This is a model estimate, not a definitive finding."
            )
    except requests.RequestException as exc:
        st.error(f"Could not reach Flask API. Start flask_api.py first. Details: {exc}")

st.divider()
st.caption("Synthetic/demo data and model output are for academic demonstration only.")
