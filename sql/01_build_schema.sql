-- 01_build_schema.sql
-- Builds clean relational tables in DuckDB from the raw OpenPowerlifting CSV.
-- Demonstrates normalized schema design (ISYS2120): dim_meets + fact_entries.

CREATE OR REPLACE TABLE staging_raw AS
SELECT
    ROW_NUMBER() OVER () AS entry_id,
    TRIM(Name) AS lifter_name,
    Sex AS sex,
    Event AS event,
    Equipment AS equipment,
    CASE
        WHEN Equipment = 'Raw' THEN 'Raw'
        WHEN Equipment = 'Wraps' THEN 'Wraps'
        WHEN Equipment IN ('Single-ply', 'Multi-ply', 'Unlimited') THEN 'Equipped'
        ELSE 'Other'
    END AS equipment_group,
    Age AS age,
    AgeClass AS age_class,
    Division AS division,
    BodyweightKg AS bodyweight_kg,
    WeightClassKg AS weight_class_kg,
    Squat1Kg AS squat1_kg,
    Squat2Kg AS squat2_kg,
    Squat3Kg AS squat3_kg,
    Best3SquatKg AS best3_squat_kg,
    Bench1Kg AS bench1_kg,
    Bench2Kg AS bench2_kg,
    Bench3Kg AS bench3_kg,
    Best3BenchKg AS best3_bench_kg,
    Deadlift1Kg AS deadlift1_kg,
    Deadlift2Kg AS deadlift2_kg,
    Deadlift3Kg AS deadlift3_kg,
    Best3DeadliftKg AS best3_deadlift_kg,
    TotalKg AS total_kg,
    Place AS place,
    Dots AS dots,
    Goodlift AS goodlift,
    COALESCE(Tested, FALSE) AS is_tested,
    Country AS lifter_country,
    Federation AS federation,
    ParentFederation AS parent_federation,
    Date AS meet_date,
    EXTRACT(YEAR FROM Date)::INTEGER AS meet_year,
    MeetCountry AS meet_country,
    MeetState AS meet_state,
    MeetTown AS meet_town,
    MeetName AS meet_name,
    COALESCE(Sanctioned, TRUE) AS is_sanctioned,
    (MeetCountry = 'Australia' OR Country = 'Australia') AS is_australia,
    (MeetCountry = 'Australia' AND MeetState = 'NSW') AS is_nsw
FROM read_csv_auto('__CSV_PATH__', sample_size=100000)
WHERE Date IS NOT NULL
  AND EXTRACT(YEAR FROM Date) BETWEEN 1964 AND 2026
  AND Name IS NOT NULL;

-- Normalized meet dimension table
CREATE OR REPLACE TABLE dim_meets AS
SELECT
    ROW_NUMBER() OVER (ORDER BY meet_date, federation, meet_name, meet_country, meet_state) AS meet_id,
    meet_date,
    meet_year,
    federation,
    parent_federation,
    meet_country,
    meet_state,
    meet_town,
    meet_name,
    COUNT(*) AS total_entries
FROM staging_raw
GROUP BY
    meet_date, meet_year, federation, parent_federation,
    meet_country, meet_state, meet_town, meet_name;

-- Clean fact table linked to dim_meets
CREATE OR REPLACE TABLE fact_entries AS
SELECT
    s.entry_id,
    m.meet_id,
    s.lifter_name,
    s.sex,
    s.event,
    s.equipment,
    s.equipment_group,
    s.age,
    s.age_class,
    s.division,
    s.bodyweight_kg,
    s.weight_class_kg,
    s.squat1_kg,
    s.squat2_kg,
    s.squat3_kg,
    s.best3_squat_kg,
    s.bench1_kg,
    s.bench2_kg,
    s.bench3_kg,
    s.best3_bench_kg,
    s.deadlift1_kg,
    s.deadlift2_kg,
    s.deadlift3_kg,
    s.best3_deadlift_kg,
    s.total_kg,
    s.place,
    s.dots,
    s.goodlift,
    s.is_tested,
    s.lifter_country,
    s.federation,
    s.meet_date,
    s.meet_year,
    s.meet_country,
    s.meet_state,
    s.is_australia,
    s.is_nsw
FROM staging_raw s
JOIN dim_meets m
  ON s.meet_date = m.meet_date
 AND COALESCE(s.federation, '') = COALESCE(m.federation, '')
 AND COALESCE(s.parent_federation, '') = COALESCE(m.parent_federation, '')
 AND COALESCE(s.meet_name, '') = COALESCE(m.meet_name, '')
 AND COALESCE(s.meet_country, '') = COALESCE(m.meet_country, '')
 AND COALESCE(s.meet_state, '') = COALESCE(m.meet_state, '')
 AND COALESCE(s.meet_town, '') = COALESCE(m.meet_town, '');

DROP TABLE staging_raw;
