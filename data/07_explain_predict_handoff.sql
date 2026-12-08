-- A4I 2026 Telehealth Equity — Mississippi, Track 1

-- ---------------------------------------------------------------------
-- 7. AGENT HANDOFF: per-tract ML.EXPLAIN_PREDICT with closure + chronic context
--    The custom tool should treat only POSITIVE attributions as fundable barriers.
-- ---------------------------------------------------------------------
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
  MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model`,
  (SELECT * FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.v_tract_training_features`),
  STRUCT(3 AS top_k_features)
) AS e
JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.cdc_tract_health_utilization` AS u
  USING (census_tract_geoid)
ORDER BY predicted_gap_pts DESC;
