# Holistic Data Preparer — Final Project

**Data Preprocessing and Feature Engineering | Customer Credit Risk Dataset**
Red & White Skill Education — Final Project Submission

## 📌 Project Overview

Full end-to-end preprocessing and feature-engineering pipeline on a synthetic, multi-source
Customer Credit Risk dataset (2,000 customers), preparing it for a binary classification model
that predicts `default_flag` (loan default: 0 = No, 1 = Yes).

## 📁 Repository Structure

```
├── data/
│   ├── transactions_main.csv           # Source 1: CSV — core loan/financial fields
│   ├── customer_metadata.json          # Source 2: JSON — gender, region, join_date
│   ├── loan_repayment.db               # Source 3: SQLite — repayment_history table
│   └── economic_indicators_api.json    # Source 4: dummy "API" — regional economic indicators
├── notebook/
│   └── Holistic_Data_Preparer_Final_Project.ipynb   # Full Parts A-H implementation
├── docs/
│   └── Theory_Concepts_and_Definitions.pdf           # Theory write-up with definitions
├── customer_credit_risk_FINAL_CLEANED.csv            # Final cleaned & transformed dataset
├── README.md
└── [PR_Final_YourName_GRID.mp4]        # Add your recorded walkthrough video / link here
```

## ⚙️ How to Run

1. Clone this repository and `cd` into it.
2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn scipy matplotlib seaborn
   # Optional, for the full interactive profiling report:
   pip install ydata-profiling
   ```
3. Launch Jupyter and run all cells top to bottom:
   ```bash
   jupyter notebook notebook/Holistic_Data_Preparer_Final_Project.ipynb
   ```
   The notebook regenerates `customer_credit_risk_FINAL_CLEANED.csv` when the final cell runs.

## 🧭 What's Covered (maps to the project brief)

| Part | Topic | Status |
|---|---|---|
| A | Conceptual foundation (data analysis, project planning, ML framing, tensors) | ✅ |
| B | Data acquisition from CSV + JSON + SQL + dummy API | ✅ |
| C | Data understanding (`.info()`, `.describe()`, profiling) + 7 missing-value strategies | ✅ |
| D | Outlier detection (Z-score, IQR, Percentile) + Winsorization treatment | ✅ |
| E | Mixed variables, date/time features, Ordinal/Label/One-Hot encoding, binning/binarization | ✅ |
| F | Standardization, Normalization, Min-Max, MaxAbs, Robust scaling | ✅ |
| G | FunctionTransformer, PowerTransformer (Box-Cox/Yeo-Johnson), ColumnTransformer, new features | ✅ |
| H | Final cleaned dataset + written report | ✅ |

## 📊 Final Dataset

- **Shape:** 2,000 rows × 77 columns (includes original, encoded, scaled, and transformed
  versions of each feature, for full technique comparability)
- **Missing values:** 0 in all modeling-relevant columns
- **Target:** `default_flag` (~23% positive class)

## 🎥 Video Walkthrough

_Add your Google Drive / YouTube link here before submitting, per the assignment's video
requirements (face + screen, 5–10 minutes, MP4/MOV ≤ 500MB)._

## 📄 License / Academic Note

Submitted as coursework for Red & White Skill Education's Holistic Data Preparer final project.
Dataset is synthetically generated for this assignment; no real customer data is used.

---
*"Quality is our Motto." — Red & White Skill Education*
