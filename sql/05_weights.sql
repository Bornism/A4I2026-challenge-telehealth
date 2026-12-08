-- A4I 2026 Telehealth Equity — Mississippi, Track 1

-- ---------------------------------------------------------------------
-- 5. Standardized weights (direction). Positive = raises the gap (worse checkups).
-- ---------------------------------------------------------------------
SELECT processed_input, ROUND(weight, 4) AS weight
FROM ML.WEIGHTS(MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model`,
                STRUCT(true AS standardize))
ORDER BY ABS(weight) DESC;

-- 5b. Category weights for rural_urban_context
SELECT w.processed_input, cw.category, ROUND(cw.weight, 4) AS weight
FROM ML.WEIGHTS(MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model`,
                STRUCT(true AS standardize)) AS w,
     UNNEST(w.category_weights) AS cw
WHERE w.processed_input = 'rural_urban_context';
