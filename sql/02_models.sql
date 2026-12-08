-- A4I 2026 Telehealth Equity — Mississippi, Track 1

-- ---------------------------------------------------------------------
-- 2a. Primary model: LINEAR_REG (shipped)
--     Fixed 20% holdout by tract ID so both models are scored on the same tracts.
-- ---------------------------------------------------------------------
CREATE OR REPLACE MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model`
OPTIONS (
  model_type = 'LINEAR_REG',
  input_label_cols = ['checkup_gap_pct_pts'],
  l2_reg = 0.5,
  enable_global_explain = TRUE,
  data_split_method = 'CUSTOM',
  data_split_col = 'is_eval'
) AS
SELECT * EXCEPT (census_tract_geoid, state_code, county_fips,
                 safety_net_within_25km, closures_within_25km),
       MOD(ABS(FARM_FINGERPRINT(census_tract_geoid)), 5) = 0 AS is_eval
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.v_tract_training_features`;


-- ---------------------------------------------------------------------
-- 2b. Comparator: heavily regularized boosted tree (XGBoost) — lost, R^2 0.07
-- ---------------------------------------------------------------------
CREATE OR REPLACE MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model_bt`
OPTIONS (
  model_type = 'BOOSTED_TREE_REGRESSOR',
  input_label_cols = ['checkup_gap_pct_pts'],
  max_tree_depth = 2,
  max_iterations = 25,
  subsample = 0.8,
  l2_reg = 2.0,
  enable_global_explain = TRUE,
  data_split_method = 'CUSTOM',
  data_split_col = 'is_eval'
) AS
SELECT * EXCEPT (census_tract_geoid, state_code, county_fips,
                 safety_net_within_25km, closures_within_25km),
       MOD(ABS(FARM_FINGERPRINT(census_tract_geoid)), 5) = 0 AS is_eval
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.v_tract_training_features`;


-- 2c. Holdout size (report alongside R^2)
SELECT COUNTIF(MOD(ABS(FARM_FINGERPRINT(census_tract_geoid)), 5) = 0) AS eval_rows,
       COUNT(*) AS total
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.v_tract_training_features`;
