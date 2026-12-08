-- A4I 2026 Telehealth Equity — Mississippi, Track 1

-- ---------------------------------------------------------------------
-- 8. Nearest closure details per tract (name, type, year) for the agent
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.tract_closure_context` AS
SELECT a.census_tract_geoid,
       c.facility_name AS nearest_closure_name,
       c.prior_facility_type, c.closure_year, c.city,
       ROUND(ST_DISTANCE(ST_CENTROID(a.tract_geom), c.closure_geom) / 1000, 1) AS closure_km
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.acs_income_and_device_ownership` a
JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.historical_facility_closures_10yr` c USING (state_code)
QUALIFY ROW_NUMBER() OVER (PARTITION BY a.census_tract_geoid
                           ORDER BY ST_DISTANCE(ST_CENTROID(a.tract_geom), c.closure_geom)) = 1;

-- 8b. Which closure types exist (for the hospital-vs-clinic flag)
SELECT prior_facility_type, COUNT(*) AS closures
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.historical_facility_closures_10yr`
GROUP BY 1;
