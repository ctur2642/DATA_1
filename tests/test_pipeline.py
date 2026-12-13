"""Automated data-quality, SQL integrity, anti-leakage, and ML sanity tests."""

from __future__ import annotations

import json

import duckdb
import pytest

from src.config import DB_PATH, METRICS_DIR, MODELS_DIR, TEST_START_YEAR, TRAIN_END_YEAR, VAL_YEAR
from src.predict_attempt import score_scenarios


@pytest.fixture(scope="module")
def db_con():
    assert DB_PATH.exists(), f"DuckDB warehouse missing at {DB_PATH}"
    con = duckdb.connect(str(DB_PATH), read_only=True)
    yield con
    con.close()


def test_warehouse_has_expected_scale(db_con):
    n_entries, n_meets, n_ml = db_con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM fact_entries),
            (SELECT COUNT(*) FROM dim_meets),
            (SELECT COUNT(*) FROM ml_third_attempts)
        """
    ).fetchone()
    assert n_entries > 3_500_000, f"Unexpectedly small fact_entries: {n_entries}"
    assert n_meets > 50_000, f"Unexpectedly small dim_meets: {n_meets}"
    assert n_ml > 3_000_000, f"Unexpectedly small ml_third_attempts: {n_ml}"


def test_no_duplicate_entry_ids_after_meet_join(db_con):
    """Ensures 1-to-1 join integrity between staging rows and dim_meets (zero fan-out)."""
    total, distinct_ids = db_con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT entry_id) FROM fact_entries"
    ).fetchone()
    assert total == distinct_ids, f"Join fan-out detected: {total} rows vs {distinct_ids} unique entry_ids"


def test_ml_physical_rules_and_bounds(db_con):
    violations = db_con.execute(
        """
        SELECT COUNT(*)
        FROM ml_third_attempts
        WHERE att2_kg < att1_kg
           OR att3_kg < att2_kg
           OR jump_2_to_3_pct < 0
           OR jump_2_to_3_pct > 0.500001
           OR target_made NOT IN (0, 1)
           OR bodyweight_kg < 30
        """
    ).fetchone()[0]
    assert violations == 0, f"Found {violations} physical/domain rule violations in ml_third_attempts"


def test_zero_temporal_leakage_in_career_history(db_con):
    """First-time lifters must never have prior PRs, prior make rates, or prior meet days populated."""
    leaked = db_con.execute(
        """
        SELECT COUNT(*)
        FROM ml_third_attempts
        WHERE is_first_meet = 1
          AND (prior_meets_count != 0
               OR prior_lift_pr_kg IS NOT NULL
               OR prior_lift3_make_rate IS NOT NULL
               OR days_since_last_meet IS NOT NULL)
        """
    ).fetchone()[0]
    assert leaked == 0, f"Found {leaked} leakage rows where first-time lifters had prior history!"


def test_chronological_splits_strictly_disjoint(db_con):
    max_train, min_val, max_val, min_test = db_con.execute(
        f"""
        SELECT
            MAX(meet_date) FILTER (WHERE meet_year <= {TRAIN_END_YEAR}),
            MIN(meet_date) FILTER (WHERE meet_year = {VAL_YEAR}),
            MAX(meet_date) FILTER (WHERE meet_year = {VAL_YEAR}),
            MIN(meet_date) FILTER (WHERE meet_year >= {TEST_START_YEAR})
        FROM ml_third_attempts
        """
    ).fetchone()
    assert max_train < min_val <= max_val < min_test


def test_ml_beats_naive_baseline_on_holdout():
    metrics = json.loads((METRICS_DIR / "ml_metrics.json").read_text(encoding="utf-8"))
    naive_auc = metrics["models"]["1_Naive_Lift_Prior"]["test_2024_2026"]["roc_auc"]
    lr_auc = metrics["models"]["2_Logistic_Regression"]["test_2024_2026"]["roc_auc"]
    rf_auc = metrics["models"]["3_Random_Forest"]["test_2024_2026"]["roc_auc"]
    lgb_auc = metrics["models"]["4_LightGBM_Full"]["test_2024_2026"]["roc_auc"]
    assert lgb_auc > rf_auc > lr_auc > naive_auc + 0.05


def test_inference_monotonic_risk_sanity():
    """Calling a much heavier 3rd-attempt jump must yield a strictly lower predicted make probability."""
    assert (MODELS_DIR / "lgbm_attempt3_model.joblib").exists()
    base = dict(
        lift_type="Bench",
        sex="M",
        bodyweight_kg=83.0,
        att1_kg=120.0,
        att2_kg=130.0,
        att3_kg=132.5,
        att1_made=1,
        att2_made=1,
        age=24.0,
        equipment_group="Raw",
        is_tested=True,
        is_australia=True,
        prior_meet_misses=0,
        prior_meets_count=3,
        prior_lift_pr_kg=130.0,
        prior_lift3_make_rate=0.60,
        days_since_last_meet=180.0,
    )
    df = score_scenarios(base, [2.5, 15.0])
    p_small = df.loc[df["jump_kg"] == 2.5, "pred_make_prob_pct"].iloc[0]
    p_huge = df.loc[df["jump_kg"] == 15.0, "pred_make_prob_pct"].iloc[0]
    assert p_small > p_huge + 20.0, f"Expected much higher make prob for +2.5kg ({p_small}%) vs +15kg ({p_huge}%)"
