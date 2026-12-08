-- A4I 2026 Telehealth Equity — SOUTHEAST regional model (AL + GA + MS, 165 tracts)
-- Why: per-state correlations showed AL, GA and MS share the same pattern (poverty,
-- no-device and unserved broadband all go with SMALLER checkup gaps), while CA/NY/TX
-- run the opposite way on uninsurance and poverty. Pooling all six mixed opposite
-- relationships; pooling these three adds data without that problem.
--
-- Uses the six-state tables already loaded in a4i_telehealth_all.
-- Run the whole script at once (nothing highlighted). ~3–6 minutes.
--   1. Southeast feature view
--   2. 5-fold CV (linear + boosted tree), out-of-fold predictions saved
--   3. CV scores overall and per state  -> compare MS row to MS-only mean R^2 0.21
--   4. Final southeast LINEAR_REG on all 165 tracts + global explain + weights
--   5. Agent handoff: ML.EXPLAIN_PREDICT for Mississippi tracts only

DECLARE k INT64 DEFAULT 0;   -- fold counter (BigQuery requires DECLARE at the top)

-- =====================================================================
-- 1. Southeast feature view (same features as the MS view)
-- =====================================================================
CREATE OR REPLACE VIEW `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.v_tract_training_features_se` AS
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
LEFT JOIN closure_dist AS cl USING (census_tract_geoid)
WHERE u.state_code IN ('AL', 'GA', 'MS');


-- =====================================================================
-- 2. 5-fold CV, same hash folds as before (MS tracts land in the same folds)
-- =====================================================================
CREATE OR REPLACE TABLE `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.se_oof_predictions` (
  family STRING, fold INT64, census_tract_geoid STRING, state_code STRING,
  rural_urban_context STRING, actual FLOAT64, predicted FLOAT64
);

FOR fam IN (
  SELECT 'linear' AS name,
         "model_type = 'LINEAR_REG', l2_reg = 0.5" AS opts
  UNION ALL
  SELECT 'bt',
         "model_type = 'BOOSTED_TREE_REGRESSOR', max_tree_depth = 2, max_iterations = 30, learn_rate = 0.1, subsample = 0.8, l2_reg = 1.0"
)
DO
    SET k = 0;
    WHILE k < 5 DO
      EXECUTE IMMEDIATE FORMAT("""
        CREATE OR REPLACE MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.se_cv_%s_fold%d`
        OPTIONS (%s,
                 input_label_cols = ['checkup_gap_pct_pts'],
                 data_split_method = 'CUSTOM',
                 data_split_col = 'is_eval') AS
        SELECT * EXCEPT (census_tract_geoid, state_code, county_fips,
                         safety_net_within_25km, closures_within_25km),
               MOD(ABS(FARM_FINGERPRINT(census_tract_geoid)), 5) = %d AS is_eval
        FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.v_tract_training_features_se`
      """, fam.name, k, fam.opts, k);

      EXECUTE IMMEDIATE FORMAT("""
        INSERT INTO `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.se_oof_predictions`
        SELECT '%s', %d, census_tract_geoid, state_code, rural_urban_context,
               checkup_gap_pct_pts, predicted_checkup_gap_pct_pts
        FROM ML.PREDICT(
          MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.se_cv_%s_fold%d`,
          (SELECT * FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.v_tract_training_features_se`
           WHERE MOD(ABS(FARM_FINGERPRINT(census_tract_geoid)), 5) = %d))
      """, fam.name, k, fam.name, k, k);

      SET k = k + 1;
    END WHILE;
END FOR;


-- =====================================================================
-- 3. CV scores (out-of-fold). Per-state R^2 is relative to that state's mean.
--    Decision: if linear's MS cv_r2 > 0.21, the agent uses the southeast model.
-- =====================================================================
WITH o AS (
  SELECT *,
         AVG(actual) OVER (PARTITION BY family) AS mean_all,
         AVG(actual) OVER (PARTITION BY family, state_code) AS mean_state
  FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.se_oof_predictions`
)
SELECT family, 'ALL (AL+GA+MS)' AS scope, COUNT(*) AS tracts,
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
-- 4. Final southeast LINEAR_REG on all 165 tracts (CV above measured it)
-- =====================================================================
CREATE OR REPLACE MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.checkup_gap_model_se`
OPTIONS (
  model_type = 'LINEAR_REG',
  input_label_cols = ['checkup_gap_pct_pts'],
  l2_reg = 0.5,
  data_split_method = 'NO_SPLIT',
  enable_global_explain = TRUE
) AS
SELECT * EXCEPT (census_tract_geoid, state_code, county_fips,
                 safety_net_within_25km, closures_within_25km)
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.v_tract_training_features_se`;

SELECT *
FROM ML.GLOBAL_EXPLAIN(MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.checkup_gap_model_se`)
ORDER BY attribution DESC;

-- Positive weight = raises the gap (worse checkups)
SELECT processed_input, ROUND(weight, 4) AS weight
FROM ML.WEIGHTS(MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.checkup_gap_model_se`, STRUCT(true AS standardize))
ORDER BY ABS(weight) DESC;


-- =====================================================================
-- 5. AGENT HANDOFF: per-tract explanations for MISSISSIPPI tracts only.
--    The custom tool should treat only POSITIVE attributions as fundable barriers.
-- =====================================================================
SELECT
  e.census_tract_geoid,
  e.county_fips,
  e.rural_urban_context,
  ROUND(e.checkup_gap_pct_pts, 2)           AS actual_gap_pts,
  ROUND(e.predicted_checkup_gap_pct_pts, 2) AS predicted_gap_pts,
  e.top_feature_attributions,
  e.unserved_bsl_share, e.no_internet_share, e.cellular_only_share,
  e.no_device_share, e.no_vehicle_share,
  e.nearest_safety_net_km, e.safety_net_within_25km,
  e.nearest_closure_km, e.closures_within_25km,
  u.diabetes_pct, u.hypertension_pct
FROM ML.EXPLAIN_PREDICT(
  MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.checkup_gap_model_se`,
  (SELECT * FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.v_tract_training_features_se` WHERE state_code = 'MS'),
  STRUCT(3 AS top_k_features)
) AS e
JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth_all.cdc_tract_health_utilization` AS u USING (census_tract_geoid)
ORDER BY predicted_gap_pts DESC;
