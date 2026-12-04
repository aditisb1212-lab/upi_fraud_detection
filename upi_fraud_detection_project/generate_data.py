"""Generate a clearly labelled synthetic UPI-like dataset for project demonstration."""
import numpy as np
import pandas as pd

def generate_dataset(n_rows=12000, random_state=42, output_path="transactions.csv"):
    rng = np.random.default_rng(random_state)

    # Synthetic transaction attributes; these are not real customer/payment records.
    amount = np.round(rng.lognormal(mean=6.0, sigma=1.0, size=n_rows), 2)
    amount = np.clip(amount, 10, 200000)

    location_match = rng.choice([0, 1], size=n_rows, p=[0.12, 0.88])
    txn_hour = rng.integers(0, 24, size=n_rows)
    txn_frequency = rng.poisson(lam=2.5, size=n_rows) + 1

    # Create a low-prevalence fraud label with noisy, overlapping patterns.
    # Fraud likelihood rises with location mismatch, unusual hours, high amounts,
    # and unusually frequent transactions.
    unusual_hour = (txn_hour <= 4) | (txn_hour >= 23)
    high_amount = amount >= 5000
    high_frequency = txn_frequency >= 6
    location_mismatch = (location_match == 0)
    logit = (
        -6.0
        + 2.2 * location_mismatch
        + 1.8 * unusual_hour
        + 1.5 * high_amount
        + 1.7 * high_frequency
        + 1.2 * (location_mismatch & unusual_hour)
    )
    probability = 1 / (1 + np.exp(-logit))
    is_fraud = rng.binomial(1, probability)

    df = pd.DataFrame({
        "amount": amount,
        "location_match": location_match.astype(int),
        "txn_hour": txn_hour.astype(int),
        "txn_frequency": txn_frequency.astype(int),
        "is_fraud": is_fraud.astype(int),
    })
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} synthetic transactions to {output_path}")
    print("Fraud cases:", int(df["is_fraud"].sum()))
    print("IMPORTANT: This is synthetic demo data, not real UPI/bank data.")
    return df

if __name__ == "__main__":
    generate_dataset()
