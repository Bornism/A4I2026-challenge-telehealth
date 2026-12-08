-- A4I 2026 Telehealth Equity — POOLED six-state experiment (a4i_telehealth_all)
-- Purpose: does 428 tracts give a more stable / better model than Mississippi alone,
--          and do the counterintuitive signs hold across states?
-- The production model the agent uses stays in a4i_telehealth (Mississippi).
--
-- Run the whole script at once (nothing highlighted). Steps:
--   1. Feature view in a4i_telehealth_all (same logic as the MS view)
--   2. 5-fold CV for LINEAR_REG and BOOSTED_TREE, out-of-fold predictions saved to a table
--   3. CV scores overall and per state (compare MS row to MS-only CV mean R^2 = 0.21)
--   4. Final pooled LINEAR_REG trained on all 428 tracts + global explain + weights
--   5. Per-state sign diagnostic
-- Expect ~5–10 minutes (the 5 boosted-tree folds are the slow part).
--
-- Design choice: state_code is NOT a feature. The target is already centered on each
-- state's own mean, so state-level offsets are removed by construction.

DECLARE k INT64 DEFAULT 0;   -- fold counter (BigQuery requires DECLARE at the top)

-- =====================================================================
-- 1. Pooled feature view (identical to MS view, different dataset)
-- =====================================================================
CREATE OR REPLACE VIEW `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.v_tract_training_features` AS
WITH clinic_dist AS (
  SELECT
    a.census_tract_geoid,
    ROUND(MIN(IF(f.is_statutory_safety_net_clinic,
                 ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom), NULL)) / 1000.0, 2)
      AS nearest_safety_net_km,
    COUNTIF(f.is_statutory_safety_net_clinic
            AND ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom) <= 25000)
      AS safety_net_within_25km
  FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.acs_income_and_device_ownership` AS a
  INNER JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.active_health_facilities_registry` AS f
    ON a.state_code = f.state_code
  GROUP BY 1
),
closure_dist AS (
  SELECT
    a.census_tract_geoid,
    ROUND(MIN(ST_DISTANCE(ST_CENTROID(a.tract_geom), c.closure_geom)) / 1000.0, 2)
      AS nearest_closure_km,
    COUNTIF(ST_DISTANCE(ST_CENTROID(a.tract_geom), c.closure_geom) <= 25000)
      AS closures_within_25km
  FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.acs_income_and_device_ownership` AS a
  LEFT JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.historical_facility_closures_10yr` AS c
    ON a.state_code = c.state_code
  GROUP BY 1
)
SELECT
  u.census_tract_geoid,
  u.state_code,
  a.county_fips,
  b.rural_urban_context,
  u.checkup_gap_pct_pts,
  ROUND(SAFE_DIVIDE(b.unserved_bsl_under_25_3_count, b.total_bsl_locations), 4) AS unserved_bsl_share,
  ROUND(SAFE_DIVIDE(a.hh_no_internet_access_count, a.total_households), 4) AS no_internet_share,
  ROUND(SAFE_DIVIDE(a.hh_cellular_data_only_count, a.total_households), 4) AS cellular_only_share,
  ROUND(SAFE_DIVIDE(a.hh_no_computing_device_count, a.total_households), 4) AS no_device_share,
  ROUND(SAFE_DIVIDE(a.hh_no_vehicle_count, a.total_households), 4) AS no_vehicle_share,
  a.poverty_rate,
  u.uninsured_adults_pct,
  d.nearest_safety_net_km,
  d.safety_net_within_25km,
  cl.nearest_closure_km,
  cl.closures_within_25km
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.cdc_tract_health_utilization` AS u
INNER JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.acs_income_and_device_ownership` AS a USING (census_tract_geoid)
INNER JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.fcc_broadband_coverage_by_tract` AS b USING (census_tract_geoid)
INNER JOIN clinic_dist AS d USING (census_tract_geoid)
LEFT JOIN closure_dist AS cl USING (census_tract_geoid);


-- =====================================================================
-- 2. 5-fold CV, both model families; save out-of-fold predictions
--    Same hash-based folds as the MS-only CV, so MS tracts land in the same folds.
-- =====================================================================
CREATE OR REPLACE TABLE `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.pooled_oof_predictions` (
  family STRING, fold INT64, census_tract_geoid STRING, state_code STRING,
  rural_urban_context STRING, actual FLOAT64, predicted FLOAT64
);

FOR fam IN (
  SELECT 'linear' AS name,
         "model_type = 'LINEAR_REG', l2_reg = 0.5" AS opts
  UNION ALL
  SELECT 'bt',
         "model_type = 'BOOSTED_TREE_REGRESSOR', max_tree_depth = 3, max_iterations = 50, learn_rate = 0.1, subsample = 0.8, l2_reg = 1.0"
)
DO
    SET k = 0;
    WHILE k < 5 DO
      EXECUTE IMMEDIATE FORMAT("""
        CREATE OR REPLACE MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.cv_%s_fold%d`
        OPTIONS (%s,
                 input_label_cols = ['checkup_gap_pct_pts'],
                 data_split_method = 'CUSTOM',
                 data_split_col = 'is_eval') AS
        SELECT * EXCEPT (census_tract_geoid, state_code, county_fips,
                         safety_net_within_25km, closures_within_25km),
               MOD(ABS(FARM_FINGERPRINT(census_tract_geoid)), 5) = %d AS is_eval
        FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.v_tract_training_features`
      """, fam.name, k, fam.opts, k);

      EXECUTE IMMEDIATE FORMAT("""
        INSERT INTO `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.pooled_oof_predictions`
        SELECT '%s', %d, census_tract_geoid, state_code, rural_urban_context,
               checkup_gap_pct_pts, predicted_checkup_gap_pct_pts
        FROM ML.PREDICT(
          MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.cv_%s_fold%d`,
          (SELECT * FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.v_tract_training_features`
           WHERE MOD(ABS(FARM_FINGERPRINT(census_tract_geoid)), 5) = %d))
      """, fam.name, k, fam.name, k, k);

      SET k = k + 1;
    END WHILE;
END FOR;


-- =====================================================================
-- 3. CV scores: overall and per state (out-of-fold, so every tract is scored
--    by a model that never saw it). Per-state R^2 is relative to that state's mean.
--    Compare the MS rows to the MS-only 5-fold mean R^2 of 0.21.
-- =====================================================================
WITH o AS (
  SELECT *,
         AVG(actual) OVER (PARTITION BY family) AS mean_all,
         AVG(actual) OVER (PARTITION BY family, state_code) AS mean_state
  FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.pooled_oof_predictions`
)
SELECT family, 'ALL STATES' AS scope, COUNT(*) AS tracts,
       ROUND(1 - SUM(POW(actual - predicted, 2)) / SUM(POW(actual - mean_all, 2)), 3) AS cv_r2,
       ROUND(AVG(ABS(actual - predicted)), 3) AS cv_mae_pts
FROM o GROUP BY family
UNION ALL
SELECT family, state_code, COUNT(*),
       ROUND(1 - SUM(POW(actual - predicted, 2)) / SUM(POW(actual - mean_state, 2)), 3),
       ROUND(AVG(ABS(actual - predicted)), 3)
FROM o GROUP BY family, state_code
ORDER BY family, scope;


-- =====================================================================
-- 4. Final pooled LINEAR_REG on all 428 tracts (CV above already measured it),
--    then global importance and signed weights.
-- =====================================================================
CREATE OR REPLACE MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.checkup_gap_model_pooled`
OPTIONS (
  model_type = 'LINEAR_REG',
  input_label_cols = ['checkup_gap_pct_pts'],
  l2_reg = 0.5,
  data_split_method = 'NO_SPLIT',
  enable_global_explain = TRUE
) AS
SELECT * EXCEPT (census_tract_geoid, state_code, county_fips,
                 safety_net_within_25km, closures_within_25km)
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.v_tract_training_features`;

SELECT *
FROM ML.GLOBAL_EXPLAIN(MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.checkup_gap_model_pooled`)
ORDER BY attribution DESC;

-- Positive weight = raises the gap (worse checkups). Compare signs to the MS model.
SELECT processed_input, ROUND(weight, 4) AS weight
FROM ML.WEIGHTS(MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.checkup_gap_model_pooled`,
                STRUCT(true AS standardize))
ORDER BY ABS(weight) DESC;


-- =====================================================================
-- 5. Per-state sign diagnostic: is "poorer tract = more checkups" universal?
-- =====================================================================
SELECT state_code, COUNT(*) AS tracts,
       ROUND(CORR(checkup_gap_pct_pts, poverty_rate), 2)       AS r_poverty,
       ROUND(CORR(checkup_gap_pct_pts, no_device_share), 2)    AS r_no_device,
       ROUND(CORR(checkup_gap_pct_pts, unserved_bsl_share), 2) AS r_unserved,
       ROUND(CORR(checkup_gap_pct_pts, uninsured_adults_pct), 2) AS r_uninsured,
       ROUND(CORR(checkup_gap_pct_pts, nearest_closure_km), 2) AS r_closure_km
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.v_tract_training_features`
GROUP BY ROLLUP(state_code)
ORDER BY state_code;
