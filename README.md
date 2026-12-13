# Powerlifting 3rd-Attempt Failure Risk Prediction (Machine Learning)

> **Can a Machine Learning model predict whether a powerlifter will make or miss their 3rd attempt *before* they touch the bar—and recommend the optimal weight jump?**

An end-to-end **SQL + Machine Learning** project engineered from **4,086,070 real competition entries** (OpenPowerlifting, 1964–2026) into **3,538,011 strictly leakage-free 3rd attempts** (including **201,361 Australian attempts**). Trained chronologically on **2010–2022** (`1.92M` rows), tuned on **2023** (`418k` rows), and evaluated on unseen **2024–2026** competitions (`1.20M` rows).

**Start here → [Interactive ML Walkthrough Notebook (`notebooks/01_ml_attempt_risk_model.ipynb`)](notebooks/01_ml_attempt_risk_model.ipynb)** *(renders directly on GitHub with code, ROC curves, confusion matrix, TreeSHAP, and real 2025 Australian lifter predictions).*

---

## 1. The ML Problem (Input → Model → Output)

In a powerlifting meet, every lifter gets 3 attempts on Squat, Bench, and Deadlift. Right after Attempt 2, they have ~60 seconds to submit their **Attempt 3** weight:
* Call too light → leave kilos on the platform.
* Call too heavy → fail the lift and add **0 kg**.

* **Target (`y`):** `1` = Made Attempt 3, `0` = Missed Attempt 3.
* **Inputs (`X` — strictly known *before* Attempt 3):**
  1. **Attempt Risk:** Lift type, Attempts 1 & 2 weights/outcomes, jump size (`2→3 %`, `2→3 kg`), repeat-weight flag, bomb-out risk flag, and our domain-engineered **Jump Escalation Ratio (`jump_2_to_3 / jump_1_to_2`)**.
  2. **Same-Day Meet Fatigue:** Cumulative missed lifts earlier in the meet (`prior_meet_misses`) and meet stage (`Squat → Bench → Deadlift`).
  3. **Leakage-Free Career History (DuckDB SQL Window Functions):** Computed strictly over `RANGE BETWEEN INTERVAL 100 YEAR PRECEDING AND INTERVAL 1 DAY PRECEDING` so neither future meets nor same-day entries can leak (`prior_meets_count`, `prior_lift3_make_rate`, `att3_vs_prior_pr_pct`, `is_attempting_pr`).
  4. **Lifter Profile:** Sex, age, bodyweight, relative strength load (`att3 / bodyweight`), equipment (`Raw`/`Wraps`/`Equipped`), drug-tested status, and Australia flag.

---

## 2. Out-of-Time Holdout Results (2024–2026: 1,198,049 Unseen Attempts)

| Model | Val ROC-AUC (2023) | **Holdout ROC-AUC (2024–26)** | Holdout PR-AUC | Brier Score ↓ | Log Loss ↓ | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Naive Lift-Rate Prior *(Baseline)* | 0.5845 | 0.5774 | 0.6293 | 0.2384 | 0.6696 | 59.13% |
| 2. Logistic Regression *(Pipeline + OHE)* | 0.6524 | 0.6490 | 0.7087 | 0.2270 | 0.6454 | 62.64% |
| 3. Random Forest *(250k sample)* | 0.6645 | 0.6631 | 0.7232 | 0.2237 | 0.6382 | 63.38% |
| **4. LightGBM *(Full 1.92M Train)*** | **0.6727** | **0.6725** | **0.7315** | **0.2211** | **0.6322** | **64.01%** |

**Key Generalization Highlights:**
* **Near-Zero Temporal Drift:** `0.6727` Validation AUC (2023) → `0.6725` Holdout AUC (2024–2026).
* **Deadlift Reaches `0.7010` ROC-AUC (`0.2102` Brier):** By Deadlift 3, the model observes cumulative fatigue across all 8 preceding attempts (Squat 1–3, Bench 1–3, Deadlift 1–2).
* **Clean Australian Generalization (`n = 60,550` unseen AU attempts):** `0.2207` Brier score and `64.31%` accuracy (matching global performance).

![ROC Curves and Confusion Matrix](outputs/figures/fig2_roc_and_confusion_matrix.png)

![Model Progression and Calibration](outputs/figures/fig3_ml_benchmark_and_calibration.png)

---

## 3. Real 2025 Australian Lifter Predictions (Unseen Holdout)

Concrete examples of what LightGBM predicted **before** each lifter touched the bar in December 2025 Australian Raw meets ([au_2025_case_studies.csv](outputs/tables/au_2025_case_studies.csv)):

| Lifter (AU, Dec 2025) | Lift | Att 2 → Att 3 | Jump Ratio | Prior PR | **ML Predicted Make %** | Actual Outcome |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Emma Page #1 | Deadlift | 117.5 → 125.0 kg | 1.0× | 130.0 kg | **82.2%** | **Made (1)** |
| Matthew Martin | Squat | 195.0 → 200.0 kg | 0.5× | 231.3 kg | **70.4%** | **Made (1)** |
| Kylie Noonan | Deadlift | 157.5 → 165.0 kg | 0.6× | 165.0 kg | **61.4%** | **Made (1)** |
| Stephen Hoffman | Bench | 92.5 → 98.0 kg | **1.1×** | 100.0 kg | **39.0%** | **Missed (0)** |
| Dominic Jenkins | Deadlift | 275.0 → 282.5 kg | 0.5× | 245.0 kg *(+37.5 kg PR)* | **36.3%** | **Missed (0)** |

---

## 4. Domain Feature Engineering & TreeSHAP Explainability

Using lifting domain knowledge, we hypothesized that **`jump_escalation_ratio = (Att3 - Att2) / (Att2 - Att1)`** would capture risky "hero jumps." Testing it across 2.9M attempts revealed a **non-linear inverted-U**:
* **Tiny taper (`≤ 0.5×`):** Often signals Attempt 2 was already a slow RPE 9.5 grinder → lower make rate.
* **Sweet spot (`0.5×–1.0×`):** Standard confident progression → highest make rate (`69.6%` Squat, `66.4%` Deadlift, `51.2%` Bench).
* **Hero jump (`> 1.5×`):** Escalating past the 1→2 jump causes success rates to drop sharply (Bench falls **−9.4 pts** to `41.8%`).

Adding `jump_escalation_ratio` vaulted it into the **Top 8 native exact TreeSHAP features** (`mean |SHAP| = 0.0771`, outranking sex, age, bodyweight, and equipment) and let LightGBM converge **22% faster** (`550` trees vs. `708`).

![Jump Escalation Inverted-U and Recovery Penalty](outputs/figures/fig1_jump_escalation_and_risk.png)

![TreeSHAP and Expected Value Attempt Selection](outputs/figures/fig4_shap_and_attempt_ev.png)

---

## 5. Error Analysis (Where the Model Fails & Why)

Inspecting LightGBM’s highest-confidence mistakes on unseen **2025 Australian meets** ([au_2025_error_analysis.csv](outputs/tables/au_2025_error_analysis.csv)) explains the realistic ~0.67–0.70 AUC ceiling:

| Error Type | Example (AU, 2025) | Lift & Scenario | ML Prob | Actual | Why Scorecard ML Missed It |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **False Positive** | Louise Fox | Deadlift 125 kg (vs. 168 kg prior PR) | **88.9%** | **Missed (0)** | Injury comeback / grip slip / judging red light invisible in tabular data |
| **False Positive** | Miah Lawry | Deadlift 127.5 kg (0 misses, 0.75× taper) | **89.1%** | **Missed (0)** | Unobserved meet-day fatigue, bar speed (RPE), or technical fault |
| **False Negative** | Daniel Lee #14 | 58.4 kg BW pulling 235 kg (4.0× BW, 1.6× jump, 3 prior misses) | **13.9%** | **Made (1)** | Rare elite clutch PR that looks reckless on paper |
| **False Negative** | Kyohei Yasuoka | Deadlift 205 kg repeat after 4 earlier misses | **18.6%** | **Made (1)** | Rare recovery despite heavy cumulative fatigue |

Overall high-confidence error rates remain low (`0.33%` high-confidence false negatives; `2.31%` high-confidence false positives), confirming the model’s calibration is strong and the remaining uncertainty comes from unobserved physical/judging variables.

---

## 6. Project Structure & Quickstart

```text
DATA_1/
├── notebooks/
│   └── 01_ml_attempt_risk_model.ipynb  # Full visual ML walkthrough (GitHub-viewable)
├── sql/
│   ├── 01_build_schema.sql             # Normalized DuckDB warehouse (dim_meets + fact_entries)
│   └── 02_ml_feature_table.sql         # Leakage-free SQL window-function ML feature table
├── src/
│   ├── ingest.py                       # Automated OpenPowerlifting bulk CSV download
│   ├── build_db.py                     # Builds DuckDB warehouse & verifies row/split integrity
│   ├── train_models.py                 # Trains 4 models, TreeSHAP, calibration & AU case studies
│   ├── predict_attempt.py              # CLI expected-value jump optimizer (P(Make) × Δkg)
│   └── plot_figures.py                 # Generates all 4 300-DPI ML figures
├── tests/
│   └── test_pipeline.py                # 7 pytest checks (1-to-1 SQL join, zero leakage, ML sanity)
├── run_pipeline.py                     # One-command full pipeline reproduction
└── outputs/                            # Saved figures, metrics JSONs, and evaluation CSVs
```

### Reproduce End-to-End
```bash
python -m pip install -r requirements.txt
python run_pipeline.py
```

### Score Any Real 3rd-Attempt Scenario via CLI
```bash
python -m src.predict_attempt \
  --lift Bench --sex M --bw 83 \
  --att1 120 --att2 130 --att3 135 \
  --att2-made 1 --prior-pr 130 --prior-meets 3
```

### Run Automated Data-Quality & Anti-Leakage Tests
```bash
python -m pytest -v
```
Verifies exact 1-to-1 SQL join integrity (zero fan-out), physical attempt bounds, strict chronological split disjointness, zero career-history leakage for first-time lifters, holdout AUC progression across models, and monotonic jump-risk sanity.

---

*Data Source: [OpenPowerlifting](https://data.openpowerlifting.org) (public domain bulk CSV).*
