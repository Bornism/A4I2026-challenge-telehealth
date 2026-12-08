-- A4I 2026 Telehealth Equity — Mississippi, Track 1

-- ---------------------------------------------------------------------
-- 6. Diagnostic: why do barriers LOWER the predicted gap?
--    Compares rural vs urban averages and correlations (ROLLUP row = all MS).
-- ---------------------------------------------------------------------
SELECT rural_urban_context, COUNT(*) AS tracts,
       ROUND(AVG(checkup_gap_pct_pts), 2) AS avg_gap,
       ROUND(CORR(checkup_gap_pct_pts, poverty_rate), 2) AS r_poverty,
       ROUND(CORR(checkup_gap_pct_pts, no_device_share), 2) AS r_no_device,
       ROUND(CORR(checkup_gap_pct_pts, nearest_closure_km), 2) AS r_closure_km
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.v_tract_training_features`
GROUP BY ROLLUP(rural_urban_context);
