-- A4I 2026 Telehealth Equity — Mississippi, Track 1

-- ---------------------------------------------------------------------
-- 1. Leakage-free, race-free feature view
--    Excluded: routine_checkup_within_1yr_pct, state_mean_checkup_pct (leakage),
--              satellite_only_bsl_count (exact duplicate of unserved), all audit_*.
--    county_fips and the *_within_25km counts stay in the view for context
--    but are excluded from the models below.
-- ---------------------------------------------------------------------
CREATE OR REPLACE VIEW `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.v_tract_training_features` AS
WITH clinic_dist AS (
  SELECT
    a.census_tract_geoid,
    ROUND(MIN(ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom)) / 1000.0, 2)
      AS nearest_active_clinic_km,
    ROUND(MIN(IF(f.is_statutory_safety_net_clinic,
                 ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom), NULL)) / 1000.0, 2)
      AS nearest_safety_net_km,
    COUNTIF(f.is_statutory_safety_net_clinic
            AND ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom) <= 25000)
      AS safety_net_within_25km
  FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.acs_income_and_device_ownership` AS a
  INNER JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.active_health_facilities_registry` AS f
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
  FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.acs_income_and_device_ownership` AS a
  LEFT JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.historical_facility_closures_10yr` AS c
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
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.cdc_tract_health_utilization` AS u
INNER JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.acs_income_and_device_ownership` AS a USING (census_tract_geoid)
INNER JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.fcc_broadband_coverage_by_tract` AS b USING (census_tract_geoid)
INNER JOIN clinic_dist AS d USING (census_tract_geoid)
LEFT JOIN closure_dist AS cl USING (census_tract_geoid);
