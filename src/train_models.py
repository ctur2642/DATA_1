"""Train, benchmark, calibrate, and explain 3rd-attempt success ML models.

Chronological temporal split (strictly leakage-free):
- Train: 2010-2022
- Validation: 2023 (model selection & early stopping)
- Holdout Test: 2024-2026 (global + Australian subgroup evaluation)

Models benchmarked:
1. Naive Lift-Rate Baseline (empirical prior by lift_type)
2. Logistic Regression (DATA2002 baseline with Pipeline + ColumnTransformer)
3. Random Forest Classifier (non-linear tree ensemble)
4. LightGBM Classifier (trained on full ~1.92M training set + native exact TreeSHAP)
"""

from __future__ import annotations

import json
import time
import warnings

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DB_PATH,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    TEST_START_YEAR,
    TRAIN_END_YEAR,
    TRAIN_START_YEAR,
    VAL_YEAR,
    ensure_directories,
)

NUMERIC_FEATURES = [
    "age",
    "bodyweight_kg",
    "att1_kg",
    "att2_kg",
    "att3_kg",
    "att1_made",
    "att2_made",
    "jump_1_to_2_pct",
    "jump_2_to_3_pct",
    "jump_2_to_3_kg",
    "jump_1_to_3_pct",
    "jump_escalation_ratio",
    "is_escalating_jump",
    "is_repeat_weight",
    "bomb_out_risk_flag",
    "att3_to_bw_ratio",
    "prior_meet_misses",
    "prior_lifts_completed",
    "prior_meets_count",
    "is_first_meet",
    "days_since_last_meet",
    "att3_vs_prior_pr_pct",
    "is_attempting_pr",
    "prior_lift3_make_rate",
]

CATEGORICAL_FEATURES = [
    "lift_type",
    "sex",
    "equipment_group",
    "is_tested",
    "is_australia",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _eval_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
    }


def _load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cols_sql = ", ".join(["lifter_name", "meet_date", "meet_year", "prior_lift_pr_kg", "target_made"] + ALL_FEATURES)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        print("[ml] Loading chronological splits from DuckDB ...")
        t0 = time.perf_counter()
        df_train = con.execute(
            f"SELECT {cols_sql} FROM ml_third_attempts WHERE meet_year BETWEEN {TRAIN_START_YEAR} AND {TRAIN_END_YEAR}"
        ).fetchdf()
        df_val = con.execute(
            f"SELECT {cols_sql} FROM ml_third_attempts WHERE meet_year = {VAL_YEAR}"
        ).fetchdf()
        df_test = con.execute(
            f"SELECT {cols_sql} FROM ml_third_attempts WHERE meet_year >= {TEST_START_YEAR}"
        ).fetchdf()
        print(
            f"[ml] Loaded splits in {time.perf_counter() - t0:.1f}s — "
            f"Train: {len(df_train):,}, Val: {len(df_val):,}, Test: {len(df_test):,}"
        )

        # Export domain-feature empirical curve (Jump Escalation Ratio inverted-U)
        esc_df = con.execute(
            """
            SELECT
                lift_type,
                CASE
                    WHEN jump_escalation_ratio <= 0.5 THEN '1. Conservative (<=0.5x)'
                    WHEN jump_escalation_ratio <= 1.0 THEN '2. Standard (0.5x-1.0x)'
                    WHEN jump_escalation_ratio <= 1.5 THEN '3. Escalating (1.0x-1.5x)'
                    ELSE '4. Hero Jump (>1.5x)'
                END AS jump_pattern,
                CASE
                    WHEN jump_escalation_ratio <= 0.5 THEN 1
                    WHEN jump_escalation_ratio <= 1.0 THEN 2
                    WHEN jump_escalation_ratio <= 1.5 THEN 3
                    ELSE 4
                END AS pattern_order,
                COUNT(*) AS n_attempts,
                AVG(target_made) AS make_rate
            FROM ml_third_attempts
            WHERE att2_made = 1 AND jump_escalation_ratio IS NOT NULL
            GROUP BY 1, 2, 3
            ORDER BY 1, 3
            """
        ).fetchdf()
        esc_df.to_csv(TABLES_DIR / "jump_escalation_curve.csv", index=False)
    finally:
        con.close()

    for df in (df_train, df_val, df_test):
        for c in CATEGORICAL_FEATURES:
            df[c] = df[c].astype(str)
    return df_train, df_val, df_test


def _prepare_lgb_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df[ALL_FEATURES].copy()
    for c in CATEGORICAL_FEATURES:
        out[c] = out[c].astype("category")
    for c in NUMERIC_FEATURES:
        out[c] = out[c].astype("float32")
    return out


def _generate_attempt_risk_matrix(lgb_model: lgb.LGBMClassifier) -> pd.DataFrame:
    """Simulate predicted 3rd-attempt make probabilities across jump sizes for representative Raw lifters."""
    archetypes = [
        ("Male 83kg Raw", "M", 83.0, {"Squat": 200.0, "Bench": 130.0, "Deadlift": 235.0}),
        ("Female 63kg Raw", "F", 63.0, {"Squat": 125.0, "Bench": 72.5, "Deadlift": 150.0}),
    ]
    jumps = [0.0, 0.015, 0.025, 0.04, 0.05, 0.075, 0.10, 0.125]
    rows = []

    for label, sex, bw, lift_att2 in archetypes:
        for lift_idx, lift in enumerate(["Squat", "Bench", "Deadlift"]):
            att2 = lift_att2[lift]
            att1 = round(att2 / 1.05, 1)
            jump_12_kg = att2 - att1
            for att2_made in [1, 0]:
                for jump in jumps:
                    if att2_made == 1 and jump == 0.0:
                        continue
                    att3 = round(att2 * (1.0 + jump), 1)
                    jump_23_kg = att3 - att2
                    rows.append(
                        {
                            "archetype": label,
                            "age": 25.0,
                            "bodyweight_kg": bw,
                            "att1_kg": att1,
                            "att2_kg": att2,
                            "att3_kg": att3,
                            "att1_made": 1,
                            "att2_made": att2_made,
                            "jump_1_to_2_pct": jump_12_kg / att1,
                            "jump_2_to_3_pct": jump,
                            "jump_2_to_3_kg": jump_23_kg,
                            "jump_1_to_3_pct": (att3 - att1) / att1,
                            "jump_escalation_ratio": min(jump_23_kg / jump_12_kg, 5.0) if jump_12_kg > 0 else np.nan,
                            "is_escalating_jump": 1 if jump_23_kg > jump_12_kg else 0,
                            "is_repeat_weight": 1 if jump == 0.0 else 0,
                            "bomb_out_risk_flag": 0,
                            "att3_to_bw_ratio": att3 / bw,
                            "prior_meet_misses": 0 if att2_made == 1 else 1,
                            "prior_lifts_completed": lift_idx,
                            "prior_meets_count": 3,
                            "is_first_meet": 0,
                            "days_since_last_meet": 180.0,
                            "att3_vs_prior_pr_pct": jump,
                            "is_attempting_pr": 1 if jump > 0 else 0,
                            "prior_lift3_make_rate": 0.60,
                            "lift_type": lift,
                            "sex": sex,
                            "equipment_group": "Raw",
                            "is_tested": "True",
                            "is_australia": "True",
                        }
                    )

    sim_df = pd.DataFrame(rows)
    X_sim = _prepare_lgb_df(sim_df)
    sim_df["pred_make_prob"] = lgb_model.predict_proba(X_sim)[:, 1]
    keep_cols = ["archetype", "lift_type", "att2_made", "jump_2_to_3_pct", "att2_kg", "att3_kg", "pred_make_prob"]
    return sim_df[keep_cols]


def train_and_evaluate() -> dict:
    """Train all 4 benchmark models, evaluate on 2024-2026 holdout, and export metrics/SHAP/tables."""
    ensure_directories()
    df_train, df_val, df_test = _load_splits()

    y_train = df_train["target_made"].to_numpy()
    y_val = df_val["target_made"].to_numpy()
    y_test = df_test["target_made"].to_numpy()

    model_results: dict[str, dict] = {}
    test_probs: dict[str, np.ndarray] = {}

    # 1. Baseline: Lift-Specific Historical Make Rate
    lift_priors = df_train.groupby("lift_type")["target_made"].mean().to_dict()
    p_val_base = df_val["lift_type"].map(lift_priors).to_numpy()
    p_test_base = df_test["lift_type"].map(lift_priors).to_numpy()
    model_results["1_Naive_Lift_Prior"] = {
        "val_2023": _eval_probs(y_val, p_val_base),
        "test_2024_2026": _eval_probs(y_test, p_test_base),
    }
    test_probs["Naive_Prior"] = p_test_base
    print("[ml] 1. Naive Prior  | Test ROC-AUC:", model_results["1_Naive_Lift_Prior"]["test_2024_2026"]["roc_auc"])

    # 2. Logistic Regression (DATA2002 baseline)
    t0 = time.perf_counter()
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    lr_pipe = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=300, solver="lbfgs")),
        ]
    )
    tr_lr = df_train.sample(n=min(len(df_train), 500_000), random_state=RANDOM_STATE)
    lr_pipe.fit(tr_lr[ALL_FEATURES], tr_lr["target_made"].to_numpy())
    p_val_lr = lr_pipe.predict_proba(df_val[ALL_FEATURES])[:, 1]
    p_test_lr = lr_pipe.predict_proba(df_test[ALL_FEATURES])[:, 1]
    model_results["2_Logistic_Regression"] = {
        "train_rows": int(len(tr_lr)),
        "fit_seconds": round(time.perf_counter() - t0, 1),
        "val_2023": _eval_probs(y_val, p_val_lr),
        "test_2024_2026": _eval_probs(y_test, p_test_lr),
    }
    test_probs["Logistic_Regression"] = p_test_lr
    print(
        f"[ml] 2. Logistic Reg | Test ROC-AUC: {model_results['2_Logistic_Regression']['test_2024_2026']['roc_auc']} "
        f"({model_results['2_Logistic_Regression']['fit_seconds']}s)"
    )

    feat_names_lr = lr_pipe.named_steps["prep"].get_feature_names_out()
    coefs_lr = lr_pipe.named_steps["clf"].coef_[0]
    lr_coef_df = (
        pd.DataFrame(
            {
                "feature": feat_names_lr,
                "log_odds_coef": coefs_lr,
                "odds_ratio": np.exp(coefs_lr),
                "abs_coef": np.abs(coefs_lr),
            }
        )
        .sort_values("abs_coef", ascending=False)
        .drop(columns=["abs_coef"])
    )
    lr_coef_df.to_csv(TABLES_DIR / "logistic_regression_coefficients.csv", index=False)

    # 3. Random Forest Classifier
    t0 = time.perf_counter()
    tr_rf = df_train.sample(n=min(len(df_train), 250_000), random_state=RANDOM_STATE)
    rf_pipe = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=14,
                    min_samples_leaf=50,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    rf_pipe.fit(tr_rf[ALL_FEATURES], tr_rf["target_made"].to_numpy())
    p_val_rf = rf_pipe.predict_proba(df_val[ALL_FEATURES])[:, 1]
    p_test_rf = rf_pipe.predict_proba(df_test[ALL_FEATURES])[:, 1]
    model_results["3_Random_Forest"] = {
        "train_rows": int(len(tr_rf)),
        "fit_seconds": round(time.perf_counter() - t0, 1),
        "val_2023": _eval_probs(y_val, p_val_rf),
        "test_2024_2026": _eval_probs(y_test, p_test_rf),
    }
    test_probs["Random_Forest"] = p_test_rf
    print(
        f"[ml] 3. Random Forest| Test ROC-AUC: {model_results['3_Random_Forest']['test_2024_2026']['roc_auc']} "
        f"({model_results['3_Random_Forest']['fit_seconds']}s)"
    )

    # 4. LightGBM Classifier (Full ~1.92M Train Set + Val Early Stopping)
    t0 = time.perf_counter()
    X_train_lgb = _prepare_lgb_df(df_train)
    X_val_lgb = _prepare_lgb_df(df_val)
    X_test_lgb = _prepare_lgb_df(df_test)

    lgb_model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lgb_model.fit(
            X_train_lgb,
            y_train,
            eval_set=[(X_val_lgb, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
    p_val_lgb = lgb_model.predict_proba(X_val_lgb)[:, 1]
    p_test_lgb = lgb_model.predict_proba(X_test_lgb)[:, 1]
    model_results["4_LightGBM_Full"] = {
        "train_rows": int(len(df_train)),
        "best_iteration": int(lgb_model.best_iteration_),
        "fit_seconds": round(time.perf_counter() - t0, 1),
        "val_2023": _eval_probs(y_val, p_val_lgb),
        "test_2024_2026": _eval_probs(y_test, p_test_lgb),
    }
    test_probs["LightGBM"] = p_test_lgb
    print(
        f"[ml] 4. LightGBM Full| Test ROC-AUC: {model_results['4_LightGBM_Full']['test_2024_2026']['roc_auc']} "
        f"(best_iter={lgb_model.best_iteration_}, {model_results['4_LightGBM_Full']['fit_seconds']}s)"
    )

    joblib.dump(lgb_model, MODELS_DIR / "lgbm_attempt3_model.joblib")

    # 5. Native Exact TreeSHAP Global Importances (25k Holdout Sample)
    print("[ml] Computing native exact TreeSHAP values on 25,000 holdout test rows ...")
    shap_sample = X_test_lgb.sample(n=min(len(X_test_lgb), 25_000), random_state=RANDOM_STATE)
    shap_contribs = lgb_model.booster_.predict(shap_sample, pred_contrib=True)
    shap_vals = shap_contribs[:, :-1]
    shap_df = (
        pd.DataFrame(
            {
                "feature": ALL_FEATURES,
                "mean_abs_shap": np.mean(np.abs(shap_vals), axis=0),
                "mean_shap": np.mean(shap_vals, axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_df.to_csv(TABLES_DIR / "shap_feature_importance.csv", index=False)

    # 6. Confusion Matrix & ROC Curves on Holdout
    cm = confusion_matrix(y_test, (p_test_lgb >= 0.5).astype(int))
    pd.DataFrame(cm, index=["Actual_Missed_0", "Actual_Made_1"], columns=["Pred_Missed_0", "Pred_Made_1"]).to_csv(
        TABLES_DIR / "confusion_matrix_holdout.csv"
    )

    roc_rows = []
    for label, probs in [
        ("Naive Prior", p_test_base),
        ("Logistic Regression", p_test_lr),
        ("Random Forest", p_test_rf),
        ("LightGBM", p_test_lgb),
    ]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        # Downsample cleanly to 200 evenly spaced points for lightweight plotting
        idx = np.linspace(0, len(fpr) - 1, 200, dtype=int)
        for f_v, t_v in zip(fpr[idx], tpr[idx]):
            roc_rows.append({"model": label, "fpr": float(f_v), "tpr": float(t_v)})
    pd.DataFrame(roc_rows).to_csv(TABLES_DIR / "roc_curves_holdout.csv", index=False)

    # 7. Real 2025 Australian Holdout Case Studies (Concrete Proof for Employers!)
    au_2025 = df_test[
        (df_test["is_australia"] == "True")
        & (df_test["meet_year"] == 2025)
        & (df_test["equipment_group"] == "Raw")
        & (df_test["prior_meets_count"] >= 2)
    ].copy()
    au_2025["pred_make_prob"] = p_test_lgb[au_2025.index]
    au_2025["pred_label"] = (au_2025["pred_make_prob"] >= 0.5).astype(int)
    au_2025["correct"] = (au_2025["pred_label"] == au_2025["target_made"]).astype(int)
    # Save a diverse sample of recent Dec 2025 Australian lifters across Squat, Bench, Deadlift
    case_studies = (
        au_2025.sort_values("meet_date", ascending=False)
        .groupby("lift_type", group_keys=False)
        .head(6)[
            [
                "lifter_name",
                "meet_date",
                "lift_type",
                "sex",
                "bodyweight_kg",
                "att1_kg",
                "att2_kg",
                "att2_made",
                "att3_kg",
                "jump_2_to_3_pct",
                "jump_escalation_ratio",
                "prior_meets_count",
                "prior_lift_pr_kg",
                "pred_make_prob",
                "target_made",
                "correct",
            ]
        ]
    )
    case_studies.to_csv(TABLES_DIR / "au_2025_case_studies.csv", index=False)

    # 8. Subgroup Holdout Evaluation
    slice_rows = []
    slices = [
        ("Overall Holdout (2024-2026)", np.ones(len(df_test), dtype=bool)),
        ("Australia Holdout (2024-2026)", df_test["is_australia"] == "True"),
        ("Global ex-Australia", df_test["is_australia"] == "False"),
        ("Squat 3rd Attempts", df_test["lift_type"] == "Squat"),
        ("Bench 3rd Attempts", df_test["lift_type"] == "Bench"),
        ("Deadlift 3rd Attempts", df_test["lift_type"] == "Deadlift"),
        ("Made Attempt 2", df_test["att2_made"] == 1),
        ("Missed Attempt 2", df_test["att2_made"] == 0),
        ("Escalating Jump (2->3 > 1->2)", df_test["is_escalating_jump"] == 1),
        ("First-Time Competitors", df_test["is_first_meet"] == 1),
        ("Experienced Lifters (1+ Prior Meets)", df_test["is_first_meet"] == 0),
    ]
    for name, mask in slices:
        m = np.asarray(mask, dtype=bool)
        metrics = _eval_probs(y_test[m], p_test_lgb[m])
        metrics["slice"] = name
        metrics["n_rows"] = int(m.sum())
        metrics["actual_make_rate"] = round(float(y_test[m].mean()), 4)
        metrics["mean_pred_prob"] = round(float(p_test_lgb[m].mean()), 4)
        slice_rows.append(metrics)

    slice_df = pd.DataFrame(slice_rows)[
        ["slice", "n_rows", "actual_make_rate", "mean_pred_prob", "roc_auc", "pr_auc", "brier_score", "log_loss", "accuracy"]
    ]
    slice_df.to_csv(TABLES_DIR / "test_slice_metrics.csv", index=False)

    # 9. Calibration Curve Data (10 quantile bins)
    cal_rows = []
    for label, probs in [("Logistic Regression", p_test_lr), ("LightGBM", p_test_lgb)]:
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
        for b_idx, (mp, fp) in enumerate(zip(mean_pred, frac_pos), start=1):
            cal_rows.append({"model": label, "bin": b_idx, "mean_pred_prob": mp, "empirical_make_rate": fp})
    pd.DataFrame(cal_rows).to_csv(TABLES_DIR / "calibration_curve.csv", index=False)

    # 10. Error Analysis & Practical Attempt Risk Matrix
    df_err = df_test[["lift_type", "att2_made", "jump_2_to_3_pct", "is_escalating_jump", "target_made"]].copy()
    df_err["pred_prob"] = p_test_lgb
    df_err["abs_error"] = np.abs(df_err["target_made"] - df_err["pred_prob"])

    error_summary = {
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "high_conf_false_negatives_rate": round(
            float(((df_err["pred_prob"] <= 0.25) & (df_err["target_made"] == 1)).mean()), 4
        ),
        "high_conf_false_positives_rate": round(
            float(((df_err["pred_prob"] >= 0.75) & (df_err["target_made"] == 0)).mean()), 4
        ),
        "mean_abs_error_by_lift": {
            k: round(float(v), 4) for k, v in df_err.groupby("lift_type")["abs_error"].mean().items()
        },
        "calibration_gap_overall": round(float(p_test_lgb.mean() - y_test.mean()), 4),
    }

    risk_matrix_df = _generate_attempt_risk_matrix(lgb_model)
    risk_matrix_df.to_csv(TABLES_DIR / "attempt_risk_matrix.csv", index=False)

    bench_rows = []
    for m_name, res in model_results.items():
        row = {"model": m_name}
        row.update({f"val_{k}": v for k, v in res["val_2023"].items()})
        row.update({f"test_{k}": v for k, v in res["test_2024_2026"].items()})
        bench_rows.append(row)
    pd.DataFrame(bench_rows).to_csv(TABLES_DIR / "model_benchmark.csv", index=False)

    summary = {
        "split_sizes": {
            "train_2010_2022": int(len(df_train)),
            "val_2023": int(len(df_val)),
            "test_2024_2026": int(len(df_test)),
            "test_australia_2024_2026": int((df_test["is_australia"] == "True").sum()),
        },
        "models": model_results,
        "top_10_shap_features": shap_df.head(10).to_dict(orient="records"),
        "error_analysis": error_summary,
    }
    (METRICS_DIR / "ml_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n[ml] Holdout Model Benchmark (2024-2026):")
    print(pd.DataFrame(bench_rows)[["model", "test_roc_auc", "test_pr_auc", "test_brier_score", "test_log_loss", "test_accuracy"]].to_string(index=False))
    print("\n[ml] Top 10 Native TreeSHAP Features:")
    print(shap_df.head(10).to_string(index=False))
    return summary


if __name__ == "__main__":
    train_and_evaluate()
