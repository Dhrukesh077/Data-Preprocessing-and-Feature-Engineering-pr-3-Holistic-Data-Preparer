"""
generate_data.py
-----------------
Creates the synthetic "Customer Credit Risk" dataset for the Holistic Data
Preparer final project, split across four sources exactly as the brief
describes (Part B: Data Acquisition):

  1. CSV   -> data/transactions_main.csv        (core financial/loan fields)
  2. JSON  -> data/customer_metadata.json        (per-customer profile metadata)
  3. SQLite-> data/loan_repayment.db             (repayment_history table)
  4. "API" -> data/economic_indicators_api.json  (dummy external economic data,
                                                   served by api_mock.py)

Deliberately injects missing values, outliers, skew and category imbalance
exactly where the project brief's field table says to, so every task in
Parts C-G has real work to do.
"""

import json
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N = 2000
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Base identifiers
# ---------------------------------------------------------------------------
customer_ids = [f"CUST{str(i).zfill(5)}" for i in range(1, N + 1)]

# ---------------------------------------------------------------------------
# 2. Demographics / metadata fields (-> JSON source)
# ---------------------------------------------------------------------------
gender = RNG.choice(
    ["Male", "Female", "Other"], size=N, p=[0.55, 0.40, 0.05]
).astype(object)
gender_missing_idx = RNG.choice(N, size=int(N * 0.05), replace=False)
gender[gender_missing_idx] = None

region = RNG.choice(["North", "South", "East", "West"], size=N, p=[0.3, 0.3, 0.2, 0.2])

start_date = pd.Timestamp("2016-01-01")
end_date = pd.Timestamp("2026-08-01")
join_dates = start_date + pd.to_timedelta(
    RNG.integers(0, (end_date - start_date).days, size=N), unit="D"
)
join_dates = join_dates.strftime("%Y-%m-%d")

# ---------------------------------------------------------------------------
# 3. Core CSV fields
# ---------------------------------------------------------------------------
age = RNG.integers(18, 76, size=N).astype(float)
age_missing_idx = RNG.choice(N, size=int(N * 0.06), replace=False)
age[age_missing_idx] = np.nan

education_level = RNG.choice(
    ["Primary", "Secondary", "Graduate", "Post-Graduate"],
    size=N, p=[0.15, 0.30, 0.40, 0.15]
)

employment_type = RNG.choice(
    ["Salaried", "Self-Employed", "Unemployed"], size=N, p=[0.55, 0.30, 0.15]
).astype(object)
employment_missing_idx = RNG.choice(N, size=int(N * 0.06), replace=False)
employment_type[employment_missing_idx] = None

# annual_income: lognormal (right-skewed), some missing, some extreme outliers
annual_income = RNG.lognormal(mean=12.9, sigma=0.5, size=N)  # ~ INR 300k-700k typical
income_outlier_idx = RNG.choice(N, size=int(N * 0.015), replace=False)
annual_income[income_outlier_idx] *= RNG.uniform(8, 15, size=len(income_outlier_idx))
annual_income = np.round(annual_income, 2)
income_missing_idx = RNG.choice(N, size=int(N * 0.07), replace=False)
annual_income[income_missing_idx] = np.nan

# loan_amount: skewed, correlated loosely with income, with outliers
base_loan = RNG.lognormal(mean=11.5, sigma=0.6, size=N)
loan_amount = base_loan
loan_outlier_idx = RNG.choice(N, size=int(N * 0.02), replace=False)
loan_amount[loan_outlier_idx] *= RNG.uniform(6, 12, size=len(loan_outlier_idx))
loan_amount = np.round(loan_amount, 2)

loan_purpose = RNG.choice(
    ["Home", "Car", "Education", "Business", "Other"],
    size=N, p=[0.30, 0.20, 0.15, 0.25, 0.10]
)

# credit_score: normal-ish in [300,850], some missing, a few impossible outliers
credit_score = RNG.normal(loc=650, scale=80, size=N)
credit_score = np.clip(credit_score, 300, 850)
cs_outlier_idx = RNG.choice(N, size=int(N * 0.01), replace=False)
credit_score[cs_outlier_idx] = RNG.choice([150, 200, 900, 940], size=len(cs_outlier_idx))
credit_score = np.round(credit_score, 0)
cs_missing_idx = RNG.choice(N, size=int(N * 0.05), replace=False)
credit_score[cs_missing_idx] = np.nan

# transaction_count: last 6 months, roughly Poisson-ish, good for K-Means binning
transaction_count = RNG.poisson(lam=40, size=N) + RNG.integers(0, 20, size=N)

# spending_ratio: spending-to-income %, right-skewed, occasional near-zero values
spending_ratio = RNG.gamma(shape=2.0, scale=18.0, size=N)
spending_ratio = np.round(np.clip(spending_ratio, 0.5, None), 2)

# ---------------------------------------------------------------------------
# 4. repayment_history (-> SQL source): missed payments in last 12 months
# ---------------------------------------------------------------------------
repayment_history = RNG.poisson(lam=1.2, size=N)
rh_outlier_idx = RNG.choice(N, size=int(N * 0.015), replace=False)
repayment_history[rh_outlier_idx] = RNG.integers(9, 13, size=len(rh_outlier_idx))

# ---------------------------------------------------------------------------
# 5. default_flag target: logistic function of a few signals + noise
# ---------------------------------------------------------------------------
cs_filled = np.where(np.isnan(credit_score), 650, credit_score)
inc_filled = np.where(np.isnan(annual_income), np.nanmedian(annual_income), annual_income)
debt_to_income = loan_amount / np.clip(inc_filled, 1000, None)

z = (
    -0.010 * (cs_filled - 650)
    + 0.35 * repayment_history
    + 1.1 * np.clip(debt_to_income, 0, 5)
    + 0.02 * (spending_ratio - 40)
    - 2.3
)
prob_default = 1 / (1 + np.exp(-z))
default_flag = (RNG.uniform(size=N) < prob_default).astype(int)

# ---------------------------------------------------------------------------
# Assemble & write the 4 sources
# ---------------------------------------------------------------------------

# 1) CSV — main transactions dataset
main_df = pd.DataFrame({
    "customer_id": customer_ids,
    "age": age,
    "education_level": education_level,
    "employment_type": employment_type,
    "annual_income": annual_income,
    "loan_amount": loan_amount,
    "loan_purpose": loan_purpose,
    "credit_score": credit_score,
    "transaction_count": transaction_count,
    "spending_ratio": spending_ratio,
    "default_flag": default_flag,
})
main_df.to_csv(OUT / "transactions_main.csv", index=False)

# 2) JSON — customer metadata
metadata_records = [
    {
        "customer_id": cid,
        "gender": g,
        "region": r,
        "join_date": jd,
    }
    for cid, g, r, jd in zip(customer_ids, gender, region, join_dates)
]
with open(OUT / "customer_metadata.json", "w") as f:
    json.dump(metadata_records, f, indent=2)

# 3) SQLite — loan repayment history
conn = sqlite3.connect(OUT / "loan_repayment.db")
repay_df = pd.DataFrame({
    "customer_id": customer_ids,
    "repayment_history": repayment_history,
})
repay_df.to_sql("repayment_history", conn, if_exists="replace", index=False)
conn.commit()
conn.close()

# 4) Dummy API — external economic indicators, keyed by region
economic_indicators = {
    "North": {"unemployment_rate": 5.8, "avg_interest_rate": 9.2, "inflation_index": 112.4},
    "South": {"unemployment_rate": 4.9, "avg_interest_rate": 8.7, "inflation_index": 109.8},
    "East":  {"unemployment_rate": 6.5, "avg_interest_rate": 9.6, "inflation_index": 114.1},
    "West":  {"unemployment_rate": 5.2, "avg_interest_rate": 8.9, "inflation_index": 110.6},
}
with open(OUT / "economic_indicators_api.json", "w") as f:
    json.dump(economic_indicators, f, indent=2)

print("Generated files in", OUT)
for p in sorted(OUT.iterdir()):
    print(" -", p.name)

print("\nmain_df shape:", main_df.shape)
print("default_flag balance:\n", main_df["default_flag"].value_counts(normalize=True))
