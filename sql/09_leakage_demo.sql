-- A4I 2026 Telehealth Equity — Mississippi, Track 1

-- ---------------------------------------------------------------------
-- 9. Deck demo ONLY: deliberately leaky model (expect R^2 ~ 1.0)
--    Shows what we avoided. Never use for allocation.
-- ---------------------------------------------------------------------
CREATE OR REPLACE MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.leaky_demo_model`
OPTIONS (model_type = 'LINEAR_REG', input_label_cols = ['checkup_gap_pct_pts']) AS
SELECT checkup_gap_pct_pts, routine_checkup_within_1yr_pct, state_mean_checkup_pct
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.cdc_tract_health_utilization`;

SELECT * FROM ML.EVALUATE(MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.leaky_demo_model`);
