"""CLI inference & expected-value jump optimizer using the trained LightGBM 3rd-attempt model.

Example:
    python -m src.predict_attempt --lift Bench --sex M --bw 83 --att1 120 --att2 130 --att3 135 --att2-made 1 --prior-pr 132.5 --prior-meets 3
"""

from __future__ import annotations

import argparse

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.train_models import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _build_feature_row(
    *,
    lift_type: str,
    sex: str,
    bodyweight_kg: float,
    att1_kg: float,
    att2_kg: float,
    att3_kg: float,
    att1_made: int,
    att2_made: int,
    age: float,
    equipment_group: str,
    is_tested: bool,
    is_australia: bool,
    prior_meet_misses: int,
    prior_meets_count: int,
    prior_lift_pr_kg: float | None,
    prior_lift3_make_rate: float | None,
    days_since_last_meet: float | None,
) -> dict:
    lift_order = {"Squat": 0, "Bench": 1, "Deadlift": 2}
    jump_12_kg = att2_kg - att1_kg
    jump_23_kg = att3_kg - att2_kg
    jump_12 = jump_12_kg / att1_kg
    jump_23 = jump_23_kg / att2_kg
    jump_13 = (att3_kg - att1_kg) / att1_kg
    jump_esc = min(jump_23_kg / jump_12_kg, 5.0) if jump_12_kg > 0 else None
    is_esc = 1 if (jump_12_kg > 0 and jump_23_kg > jump_12_kg) else 0
    pr_pct = (att3_kg - prior_lift_pr_kg) / prior_lift_pr_kg if prior_lift_pr_kg and prior_lift_pr_kg > 0 else None
    is_pr = (1 if att3_kg > prior_lift_pr_kg else 0) if prior_lift_pr_kg and prior_lift_pr_kg > 0 else None

    return {
        "age": age,
        "bodyweight_kg": bodyweight_kg,
        "att1_kg": att1_kg,
        "att2_kg": att2_kg,
        "att3_kg": att3_kg,
        "att1_made": att1_made,
        "att2_made": att2_made,
        "jump_1_to_2_pct": jump_12,
        "jump_2_to_3_pct": jump_23,
        "jump_2_to_3_kg": jump_23_kg,
        "jump_1_to_3_pct": jump_13,
        "jump_escalation_ratio": jump_esc,
        "is_escalating_jump": is_esc,
        "is_repeat_weight": 1 if abs(att3_kg - att2_kg) < 0.01 else 0,
        "bomb_out_risk_flag": 1 if (att1_made == 0 and att2_made == 0) else 0,
        "att3_to_bw_ratio": att3_kg / bodyweight_kg,
        "prior_meet_misses": prior_meet_misses,
        "prior_lifts_completed": lift_order[lift_type],
        "prior_meets_count": prior_meets_count,
        "is_first_meet": 1 if prior_meets_count == 0 else 0,
        "days_since_last_meet": days_since_last_meet if prior_meets_count > 0 else None,
        "att3_vs_prior_pr_pct": pr_pct,
        "is_attempting_pr": is_pr,
        "prior_lift3_make_rate": prior_lift3_make_rate if prior_meets_count > 0 else None,
        "lift_type": lift_type,
        "sex": sex,
        "equipment_group": equipment_group,
        "is_tested": str(is_tested),
        "is_australia": str(is_australia),
    }


def score_scenarios(base_kwargs: dict, candidate_jumps_kg: list[float]) -> pd.DataFrame:
    """Evaluate predicted make probability and expected kg added across candidate 3rd-attempt weights."""
    model_path = MODELS_DIR / "lgbm_attempt3_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run `python -m src.train_models` first.")
    model = joblib.load(model_path)

    rows = []
    att2 = base_kwargs["att2_kg"]
    att1 = base_kwargs["att1_kg"]
    best_secured = att2 if base_kwargs["att2_made"] == 1 else (att1 if base_kwargs["att1_made"] == 1 else 0.0)

    for jump_kg in candidate_jumps_kg:
        kw = dict(base_kwargs)
        kw["att3_kg"] = att2 + jump_kg
        rows.append(_build_feature_row(**kw))

    df = pd.DataFrame(rows)
    X = df[ALL_FEATURES].copy()
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype("category")
    for c in NUMERIC_FEATURES:
        X[c] = X[c].astype("float32")

    probs = model.predict_proba(X)[:, 1]
    out = pd.DataFrame(
        {
            "att3_kg": df["att3_kg"],
            "jump_kg": df["jump_2_to_3_kg"],
            "jump_pct": (df["jump_2_to_3_pct"] * 100).round(2),
            "pred_make_prob_pct": (probs * 100).round(1),
            "expected_kg_gain": ((df["att3_kg"] - best_secured) * probs).round(2),
        }
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score 3rd-attempt success probability & expected kg gain.")
    parser.add_argument("--lift", choices=["Squat", "Bench", "Deadlift"], required=True)
    parser.add_argument("--sex", choices=["M", "F"], default="M")
    parser.add_argument("--bw", type=float, required=True, help="Bodyweight in kg")
    parser.add_argument("--att1", type=float, required=True, help="Attempt 1 weight (kg)")
    parser.add_argument("--att2", type=float, required=True, help="Attempt 2 weight (kg)")
    parser.add_argument("--att3", type=float, required=True, help="Target Attempt 3 weight (kg)")
    parser.add_argument("--att1-made", type=int, choices=[0, 1], default=1)
    parser.add_argument("--att2-made", type=int, choices=[0, 1], default=1)
    parser.add_argument("--age", type=float, default=24.0)
    parser.add_argument("--equipment", choices=["Raw", "Wraps", "Equipped"], default="Raw")
    parser.add_argument("--tested", action="store_true", default=True)
    parser.add_argument("--australia", action="store_true", default=True)
    parser.add_argument("--prior-misses", type=int, default=0, help="Total missed attempts earlier in meet")
    parser.add_argument("--prior-meets", type=int, default=2)
    parser.add_argument("--prior-pr", type=float, default=None)
    args = parser.parse_args()

    base_kw = dict(
        lift_type=args.lift,
        sex=args.sex,
        bodyweight_kg=args.bw,
        att1_kg=args.att1,
        att2_kg=args.att2,
        att3_kg=args.att3,
        att1_made=args.att1_made,
        att2_made=args.att2_made,
        age=args.age,
        equipment_group=args.equipment,
        is_tested=args.tested,
        is_australia=args.australia,
        prior_meet_misses=args.prior_misses + (1 - args.att1_made) + (1 - args.att2_made),
        prior_meets_count=args.prior_meets,
        prior_lift_pr_kg=args.prior_pr,
        prior_lift3_make_rate=0.60 if args.prior_meets > 0 else None,
        days_since_last_meet=180.0 if args.prior_meets > 0 else None,
    )

    requested_jump = args.att3 - args.att2
    candidate_jumps = sorted(set([0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, requested_jump]))
    candidate_jumps = [j for j in candidate_jumps if j >= 0.0]

    table = score_scenarios(base_kw, candidate_jumps)
    print(f"\n=== 3rd-Attempt Risk & Expected-Value Ladder ({args.lift}, {args.sex}, {args.bw}kg {args.equipment}) ===")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
