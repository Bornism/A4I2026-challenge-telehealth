-- A4I 2026 Telehealth Equity — Mississippi, Track 1

-- ---------------------------------------------------------------------
-- 3. Compare models on the holdout
--    Result: LINEAR_REG R^2 0.538, MAE 0.617 | BOOSTED_TREE R^2 0.065, MAE 0.870
-- ---------------------------------------------------------------------
SELECT 'LINEAR_REG' AS model_family, *
FROM ML.EVALUATE(MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model`)
UNION ALL
SELECT 'BOOSTED_TREE_REGRESSOR' AS model_family, *
FROM ML.EVALUATE(MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model_bt`);
