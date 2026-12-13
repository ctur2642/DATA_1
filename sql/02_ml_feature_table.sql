-- 02_ml_feature_table.sql
-- Builds a strictly leakage-free ML modeling table for 3rd-attempt success prediction.
-- Every career history feature uses RANGE BETWEEN INTERVAL 100 YEAR PRECEDING AND INTERVAL 1 DAY PRECEDING
-- so future meets AND same-day entries can NEVER leak into the prediction.

CREATE OR REPLACE TABLE ml_third_attempts AS
WITH sbd_history AS (
    -- Deduplicate to at most one career snapshot per lifter-date to avoid multi-division double counting
    SELECT
        lifter_name,
        meet_date,
        MAX(best3_squat_kg) AS day_best_sq,
        MAX(best3_bench_kg) AS day_best_bp,
        MAX(best3_deadlift_kg) AS day_best_dl,
        AVG(CASE WHEN squat3_kg > 0 THEN 1.0 WHEN squat3_kg < 0 THEN 0.0 END) AS day_sq3_made,
        AVG(CASE WHEN bench3_kg > 0 THEN 1.0 WHEN bench3_kg < 0 THEN 0.0 END) AS day_bp3_made,
        AVG(CASE WHEN deadlift3_kg > 0 THEN 1.0 WHEN deadlift3_kg < 0 THEN 0.0 END) AS day_dl3_made
    FROM fact_entries
    WHERE event = 'SBD'
      AND sex IN ('M', 'F')
    GROUP BY lifter_name, meet_date
),
lifter_prior_stats AS (
    SELECT
        lifter_name,
        meet_date,
        COUNT(*) OVER w_prior AS prior_meets_count,
        MAX(day_best_sq) OVER w_prior AS prior_sq_pr_kg,
        MAX(day_best_bp) OVER w_prior AS prior_bp_pr_kg,
        MAX(day_best_dl) OVER w_prior AS prior_dl_pr_kg,
        AVG(day_sq3_made) OVER w_prior AS prior_sq3_make_rate,
        AVG(day_bp3_made) OVER w_prior AS prior_bp3_make_rate,
        AVG(day_dl3_made) OVER w_prior AS prior_dl3_make_rate,
        DATEDIFF('day', MAX(meet_date) OVER w_prior, meet_date) AS days_since_last_meet
    FROM sbd_history
    WINDOW w_prior AS (
        PARTITION BY lifter_name
        ORDER BY meet_date
        RANGE BETWEEN INTERVAL 100 YEAR PRECEDING AND INTERVAL 1 DAY PRECEDING
    )
),
sbd_enriched AS (
    SELECT
        f.entry_id,
        f.meet_id,
        f.lifter_name,
        f.meet_date,
        f.meet_year,
        f.sex,
        f.equipment_group,
        f.is_tested,
        f.is_australia,
        f.age,
        f.bodyweight_kg,
        f.squat1_kg, f.squat2_kg, f.squat3_kg,
        f.bench1_kg, f.bench2_kg, f.bench3_kg,
        f.deadlift1_kg, f.deadlift2_kg, f.deadlift3_kg,
        COALESCE(p.prior_meets_count, 0) AS prior_meets_count,
        CASE WHEN COALESCE(p.prior_meets_count, 0) = 0 THEN 1 ELSE 0 END AS is_first_meet,
        p.days_since_last_meet,
        p.prior_sq_pr_kg,
        p.prior_bp_pr_kg,
        p.prior_dl_pr_kg,
        p.prior_sq3_make_rate,
        p.prior_bp3_make_rate,
        p.prior_dl3_make_rate,
        (CASE WHEN f.squat1_kg < 0 THEN 1 ELSE 0 END
         + CASE WHEN f.squat2_kg < 0 THEN 1 ELSE 0 END
         + CASE WHEN f.squat3_kg < 0 THEN 1 ELSE 0 END) AS squat_total_misses,
        (CASE WHEN f.bench1_kg < 0 THEN 1 ELSE 0 END
         + CASE WHEN f.bench2_kg < 0 THEN 1 ELSE 0 END
         + CASE WHEN f.bench3_kg < 0 THEN 1 ELSE 0 END) AS bench_total_misses
    FROM fact_entries f
    LEFT JOIN lifter_prior_stats p
      ON f.lifter_name = p.lifter_name
     AND f.meet_date = p.meet_date
    WHERE f.event = 'SBD'
      AND f.sex IN ('M', 'F')
      AND f.equipment_group IN ('Raw', 'Wraps', 'Equipped')
      AND f.meet_year BETWEEN 2010 AND 2026
      AND f.bodyweight_kg BETWEEN 30 AND 250
),
unpivoted AS (
    -- 1. Squat 3rd attempts
    SELECT
        entry_id, meet_id, lifter_name, meet_date, meet_year,
        'Squat' AS lift_type,
        sex, equipment_group, is_tested, is_australia, age, bodyweight_kg,
        ABS(squat1_kg) AS att1_kg,
        ABS(squat2_kg) AS att2_kg,
        ABS(squat3_kg) AS att3_kg,
        CASE WHEN squat1_kg > 0 THEN 1 ELSE 0 END AS att1_made,
        CASE WHEN squat2_kg > 0 THEN 1 ELSE 0 END AS att2_made,
        CASE WHEN squat3_kg > 0 THEN 1 ELSE 0 END AS target_made,
        (CASE WHEN squat1_kg < 0 THEN 1 ELSE 0 END + CASE WHEN squat2_kg < 0 THEN 1 ELSE 0 END) AS prior_meet_misses,
        0 AS prior_lifts_completed,
        prior_meets_count, is_first_meet, days_since_last_meet,
        prior_sq_pr_kg AS prior_lift_pr_kg,
        prior_sq3_make_rate AS prior_lift3_make_rate
    FROM sbd_enriched
    WHERE squat1_kg IS NOT NULL AND squat1_kg != 0
      AND squat2_kg IS NOT NULL AND squat2_kg != 0
      AND squat3_kg IS NOT NULL AND squat3_kg != 0

    UNION ALL

    -- 2. Bench 3rd attempts (knows Squat outcomes + Bench 1 & 2)
    SELECT
        entry_id, meet_id, lifter_name, meet_date, meet_year,
        'Bench' AS lift_type,
        sex, equipment_group, is_tested, is_australia, age, bodyweight_kg,
        ABS(bench1_kg) AS att1_kg,
        ABS(bench2_kg) AS att2_kg,
        ABS(bench3_kg) AS att3_kg,
        CASE WHEN bench1_kg > 0 THEN 1 ELSE 0 END AS att1_made,
        CASE WHEN bench2_kg > 0 THEN 1 ELSE 0 END AS att2_made,
        CASE WHEN bench3_kg > 0 THEN 1 ELSE 0 END AS target_made,
        (squat_total_misses
         + CASE WHEN bench1_kg < 0 THEN 1 ELSE 0 END
         + CASE WHEN bench2_kg < 0 THEN 1 ELSE 0 END) AS prior_meet_misses,
        1 AS prior_lifts_completed,
        prior_meets_count, is_first_meet, days_since_last_meet,
        prior_bp_pr_kg AS prior_lift_pr_kg,
        prior_bp3_make_rate AS prior_lift3_make_rate
    FROM sbd_enriched
    WHERE bench1_kg IS NOT NULL AND bench1_kg != 0
      AND bench2_kg IS NOT NULL AND bench2_kg != 0
      AND bench3_kg IS NOT NULL AND bench3_kg != 0

    UNION ALL

    -- 3. Deadlift 3rd attempts (knows Squat + Bench outcomes + Deadlift 1 & 2)
    SELECT
        entry_id, meet_id, lifter_name, meet_date, meet_year,
        'Deadlift' AS lift_type,
        sex, equipment_group, is_tested, is_australia, age, bodyweight_kg,
        ABS(deadlift1_kg) AS att1_kg,
        ABS(deadlift2_kg) AS att2_kg,
        ABS(deadlift3_kg) AS att3_kg,
        CASE WHEN deadlift1_kg > 0 THEN 1 ELSE 0 END AS att1_made,
        CASE WHEN deadlift2_kg > 0 THEN 1 ELSE 0 END AS att2_made,
        CASE WHEN deadlift3_kg > 0 THEN 1 ELSE 0 END AS target_made,
        (squat_total_misses + bench_total_misses
         + CASE WHEN deadlift1_kg < 0 THEN 1 ELSE 0 END
         + CASE WHEN deadlift2_kg < 0 THEN 1 ELSE 0 END) AS prior_meet_misses,
        2 AS prior_lifts_completed,
        prior_meets_count, is_first_meet, days_since_last_meet,
        prior_dl_pr_kg AS prior_lift_pr_kg,
        prior_dl3_make_rate AS prior_lift3_make_rate
    FROM sbd_enriched
    WHERE deadlift1_kg IS NOT NULL AND deadlift1_kg != 0
      AND deadlift2_kg IS NOT NULL AND deadlift2_kg != 0
      AND deadlift3_kg IS NOT NULL AND deadlift3_kg != 0
)
SELECT
    *,
    (att2_kg - att1_kg) AS jump_1_to_2_kg,
    (att2_kg - att1_kg) / NULLIF(att1_kg, 0) AS jump_1_to_2_pct,
    (att3_kg - att2_kg) AS jump_2_to_3_kg,
    (att3_kg - att2_kg) / NULLIF(att2_kg, 0) AS jump_2_to_3_pct,
    (att3_kg - att1_kg) / NULLIF(att1_kg, 0) AS jump_1_to_3_pct,
    -- Domain-engineered feature: Jump Escalation Ratio (Attempt 2->3 jump vs Attempt 1->2 jump)
    CASE
        WHEN (att2_kg - att1_kg) > 0
        THEN LEAST((att3_kg - att2_kg) / (att2_kg - att1_kg), 5.0)
        ELSE NULL
    END AS jump_escalation_ratio,
    CASE
        WHEN (att2_kg - att1_kg) > 0 AND (att3_kg - att2_kg) > (att2_kg - att1_kg) THEN 1
        ELSE 0
    END AS is_escalating_jump,
    CASE WHEN ABS(att3_kg - att2_kg) < 0.01 THEN 1 ELSE 0 END AS is_repeat_weight,
    CASE WHEN att1_made = 0 AND att2_made = 0 THEN 1 ELSE 0 END AS bomb_out_risk_flag,
    att3_kg / NULLIF(bodyweight_kg, 0) AS att3_to_bw_ratio,
    CASE
        WHEN prior_lift_pr_kg IS NOT NULL AND prior_lift_pr_kg > 0
        THEN (att3_kg - prior_lift_pr_kg) / prior_lift_pr_kg
        ELSE NULL
    END AS att3_vs_prior_pr_pct,
    CASE
        WHEN prior_lift_pr_kg IS NOT NULL AND att3_kg > prior_lift_pr_kg THEN 1
        WHEN prior_lift_pr_kg IS NOT NULL THEN 0
        ELSE NULL
    END AS is_attempting_pr
FROM unpivoted
WHERE att1_kg BETWEEN 15 AND 600
  AND att2_kg BETWEEN 15 AND 600
  AND att3_kg BETWEEN 15 AND 600
  AND att2_kg >= att1_kg
  AND att3_kg >= att2_kg
  AND (att3_kg - att2_kg) / NULLIF(att2_kg, 0) <= 0.50
  AND (att2_kg - att1_kg) / NULLIF(att1_kg, 0) <= 0.50;
