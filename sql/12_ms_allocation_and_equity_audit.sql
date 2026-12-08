-- A4I 2026 Telehealth Equity — Mississippi, Track 1
-- Allocation table + Equity Audit, using the FINAL model a4i_telehealth.checkup_gap_model
--
-- Run each numbered block on its own (they are separate queries, not one script).
--   0. Confirm a4i_telehealth holds Mississippi only (it was overwritten earlier)
--   1. Build ms_tract_allocation: ML.EXPLAIN_PREDICT + closure exposure + intervention rules
--   2. Look at the ranked plan
--   3. Equity Audit: top-15 priority tracts vs all Mississippi (audit_* joined AFTER modeling)
--   4. Equity Audit by intervention type (who gets physical vs digital help?)
--   5. Residuals: tracts doing much worse than the model expects (limitations slide)
--
-- Design (say this in the deck):
--   * Priority is NOT predicted gap alone. In MS, the poorest, most offline Delta tracts
--     report the HIGHEST checkup rates, so ranking by gap sends every dollar to Hinds County.
--   * priority_score = 0.4 closure exposure + 0.4 digital barriers + 0.2 actual checkup gap
--     (all as within-Mississippi percentile ranks, 0–1). Weights are a stated policy choice.
--   * barriers_present = the barriers a tract actually has (top third of MS); these drive
--     the intervention. model_drivers = ML.EXPLAIN_PREDICT attributions with direction,
--     showing whether each barrier shows up in this tract's checkup rate (mostly it does not).
--   * Tracts with a real gap the model cannot explain get a field assessment, not "monitor".
--   * The table is a snapshot for the front end and audit. The agent's custom tool should run
--     block 1's SELECT live so it calls ML.EXPLAIN_PREDICT during the conversation.


-- =====================================================================
-- 0. Sanity check: expect one row, MS, 65 tracts
-- =====================================================================
SELECT state_code, COUNT(*) AS tracts
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.cdc_tract_health_utilization`
GROUP BY 1;


-- =====================================================================
-- 1. Allocation table
-- =====================================================================
CREATE OR REPLACE TABLE `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.ms_tract_allocation` AS
WITH explained AS (
  SELECT *
  FROM ML.EXPLAIN_PREDICT(
    MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model`,
    (SELECT * FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.v_tract_training_features`),
    STRUCT(10 AS top_k_features)          -- all features, so we can pick the top POSITIVE ones
  )
),
nearest_closure AS (
  SELECT a.census_tract_geoid,
         c.facility_name       AS nearest_closure_name,
         c.prior_facility_type AS nearest_closure_type,
         c.closure_year        AS nearest_closure_year,
         c.city                AS nearest_closure_city
  FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.acs_income_and_device_ownership` a
  JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.historical_facility_closures_10yr` c
    USING (state_code)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY a.census_tract_geoid
                             ORDER BY ST_DISTANCE(ST_CENTROID(a.tract_geom), c.closure_geom)) = 1
),
ranked AS (
  SELECT
    e.*,
    u.diabetes_pct,
    u.hypertension_pct,
    nc.nearest_closure_name, nc.nearest_closure_type, nc.nearest_closure_year, nc.nearest_closure_city,
    PERCENT_RANK() OVER (ORDER BY e.unserved_bsl_share)     AS pr_unserved,
    PERCENT_RANK() OVER (ORDER BY e.no_internet_share)      AS pr_no_internet,
    PERCENT_RANK() OVER (ORDER BY e.no_device_share)        AS pr_no_device,
    PERCENT_RANK() OVER (ORDER BY e.cellular_only_share)    AS pr_cellular_only,
    PERCENT_RANK() OVER (ORDER BY e.no_vehicle_share)       AS pr_no_vehicle,
    PERCENT_RANK() OVER (ORDER BY e.poverty_rate)           AS pr_poverty,
    PERCENT_RANK() OVER (ORDER BY e.uninsured_adults_pct)   AS pr_uninsured,
    PERCENT_RANK() OVER (ORDER BY e.nearest_safety_net_km)  AS pr_far_from_care,
    PERCENT_RANK() OVER (ORDER BY e.nearest_closure_km DESC) AS pr_near_closure,
    PERCENT_RANK() OVER (ORDER BY u.diabetes_pct)           AS pr_diabetes,
    PERCENT_RANK() OVER (ORDER BY e.checkup_gap_pct_pts)    AS pr_actual_gap
  FROM explained e
  JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.cdc_tract_health_utilization` u
    USING (census_tract_geoid)
  LEFT JOIN nearest_closure nc USING (census_tract_geoid)
),
scored AS (
  SELECT
    *,
    (pr_near_closure + pr_diabetes + pr_no_vehicle + pr_far_from_care) / 4 AS closure_exposure_score,
    (pr_unserved + pr_no_internet + pr_no_device) / 3                      AS digital_barrier_score,
    -- Barriers this tract actually HAS (top third of Mississippi). This drives the intervention.
    ARRAY(
      SELECT b.name FROM UNNEST([
        STRUCT('unserved broadband' AS name, pr_unserved AS pr),
        ('no home internet', pr_no_internet),
        ('no computing device', pr_no_device),
        ('no vehicle', pr_no_vehicle),
        ('far from safety-net care', pr_far_from_care),
        ('uninsured', pr_uninsured),
        ('poverty', pr_poverty),
        ('high diabetes', pr_diabetes)
      ]) AS b
      WHERE b.pr >= 0.67
      ORDER BY b.pr DESC
    ) AS barriers_present,
    -- What the model says moves THIS tract's predicted checkup gap, with direction.
    -- NOTE: most barrier features have NEGATIVE weights in MS, so a positive attribution
    -- usually means the tract has LESS of that barrier than average. Never read these as
    -- "fundable drivers"; read them as "does this barrier show up in checkup rates here?"
    ARRAY(
      SELECT AS STRUCT feature, ROUND(attribution, 3) AS attribution,
             IF(attribution > 0, 'raises predicted gap', 'lowers predicted gap') AS effect
      FROM UNNEST(top_feature_attributions)
      WHERE feature != 'rural_urban_context'
      ORDER BY ABS(attribution) DESC
      LIMIT 3
    ) AS model_drivers
  FROM ranked
),
planned AS (
  SELECT
    *,
    CASE
      WHEN (closures_within_25km > 0 OR safety_net_within_25km = 0)
           AND (pr_unserved >= 0.67 OR pr_no_internet >= 0.67)
           AND pr_no_device >= 0.5
        THEN 'Mobile clinic van + wireline subsidy (double-jeopardy desert)'
      WHEN safety_net_within_25km = 0
        THEN 'Mobile clinic van (no safety-net clinic within 25 km)'
      WHEN pr_no_device >= 0.67 AND pr_unserved < 0.67 AND pr_cellular_only >= 0.33
        THEN 'Cellular tablet kit'
      WHEN nearest_safety_net_km <= 10
           AND (pr_no_vehicle >= 0.67 OR pr_uninsured >= 0.67 OR pr_poverty >= 0.67)
        THEN 'Telehealth kiosk at nearest FQHC/library'
      WHEN pr_unserved >= 0.67
        THEN 'Wireline broadband subsidy'
      WHEN (checkup_gap_pct_pts - predicted_checkup_gap_pct_pts) > 2
        THEN 'Field assessment (real gap the model cannot explain)'
      ELSE 'No priority intervention (monitor)'
    END AS recommended_intervention
  FROM scored
)
SELECT
  census_tract_geoid,
  county_fips,
  rural_urban_context,
  ROUND(checkup_gap_pct_pts, 2)                                  AS actual_gap_pts,
  ROUND(predicted_checkup_gap_pct_pts, 2)                        AS predicted_gap_pts,
  ROUND(checkup_gap_pct_pts - predicted_checkup_gap_pct_pts, 2)  AS residual_pts,
  ROUND(0.4 * closure_exposure_score + 0.4 * digital_barrier_score + 0.2 * pr_actual_gap, 3)
                                                                 AS priority_score,
  ROUND(closure_exposure_score, 3)                               AS closure_exposure_score,
  ROUND(digital_barrier_score, 3)                                AS digital_barrier_score,
  barriers_present,
  model_drivers,
  recommended_intervention,
  -- Hospital closure OR inpatient reduction within 25 km, and households lack cars:
  -- telehealth cannot replace emergency/inpatient care here.
  (nearest_closure_type LIKE '%Hospital%' AND nearest_closure_km <= 25 AND pr_no_vehicle >= 0.5)
                                                                 AS hospital_closure_flag,
  (checkup_gap_pct_pts - predicted_checkup_gap_pct_pts) > 2      AS human_review_flag,
  nearest_closure_name, nearest_closure_type, nearest_closure_year, nearest_closure_city,
  nearest_closure_km, closures_within_25km,
  nearest_safety_net_km, safety_net_within_25km,
  unserved_bsl_share, no_internet_share, cellular_only_share, no_device_share,
  no_vehicle_share, poverty_rate, uninsured_adults_pct, diabetes_pct, hypertension_pct
FROM planned;


-- =====================================================================
-- 2. The ranked plan
-- =====================================================================
SELECT
  RANK() OVER (ORDER BY priority_score DESC) AS priority_rank,
  census_tract_geoid, county_fips, rural_urban_context,
  priority_score, actual_gap_pts, predicted_gap_pts,
  recommended_intervention, hospital_closure_flag, human_review_flag,
  ARRAY_TO_STRING(barriers_present, ', ') AS barriers_present,
  ARRAY_TO_STRING(ARRAY(SELECT CONCAT(feature, ' (', IF(attribution > 0, '+', ''), CAST(attribution AS STRING), ')')
                        FROM UNNEST(model_drivers)), ', ') AS model_drivers,
  nearest_closure_name, nearest_closure_km, nearest_safety_net_km
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.ms_tract_allocation`
ORDER BY priority_rank;


-- =====================================================================
-- 3. Equity Audit: top-15 priority tracts vs all Mississippi
--    audit_* columns are joined only here, after modeling and allocation.
-- =====================================================================
WITH plan AS (
  SELECT t.*, a.audit_black_share, a.audit_hispanic_share, a.audit_white_share,
         a.audit_asian_share, a.audit_indigenous_share,
         RANK() OVER (ORDER BY t.priority_score DESC) AS priority_rank
  FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.ms_tract_allocation` t
  JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.acs_income_and_device_ownership` a
    USING (census_tract_geoid)
),
grp AS (
  SELECT 'Top 15 priority' AS cohort, * FROM plan WHERE priority_rank <= 15
  UNION ALL
  SELECT 'All Mississippi', * FROM plan
)
SELECT
  cohort,
  COUNT(*) AS tracts,
  ROUND(100 * COUNTIF(rural_urban_context = 'Rural') / COUNT(*), 1) AS rural_pct,
  ROUND(100 * AVG(poverty_rate), 1)           AS avg_poverty_pct,
  ROUND(100 * AVG(no_vehicle_share), 1)       AS avg_no_vehicle_pct,
  ROUND(100 * AVG(no_internet_share), 1)      AS avg_no_internet_pct,
  ROUND(100 * AVG(audit_black_share), 1)      AS black_pct,
  ROUND(100 * AVG(audit_white_share), 1)      AS white_pct,
  ROUND(100 * AVG(audit_hispanic_share), 1)   AS hispanic_pct,
  ROUND(AVG(actual_gap_pts), 2)               AS avg_actual_gap_pts,
  COUNTIF(closures_within_25km > 0)           AS tracts_near_closure
FROM grp
GROUP BY cohort
ORDER BY cohort DESC;


-- =====================================================================
-- 4. Equity Audit by intervention: are some communities steered to
--    digital-only help while others get physical care?
-- =====================================================================
SELECT
  t.recommended_intervention,
  COUNT(*) AS tracts,
  ROUND(100 * COUNTIF(t.rural_urban_context = 'Rural') / COUNT(*), 1) AS rural_pct,
  ROUND(100 * AVG(a.audit_black_share), 1)  AS black_pct,
  ROUND(100 * AVG(a.audit_white_share), 1)  AS white_pct,
  ROUND(100 * AVG(t.poverty_rate), 1)       AS avg_poverty_pct,
  ROUND(100 * AVG(t.no_vehicle_share), 1)   AS avg_no_vehicle_pct
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.ms_tract_allocation` t
JOIN `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.acs_income_and_device_ownership` a
  USING (census_tract_geoid)
GROUP BY 1
ORDER BY tracts DESC;


-- =====================================================================
-- 5. Residuals: where reality is much worse than the model expects
-- =====================================================================
SELECT census_tract_geoid, county_fips, rural_urban_context,
       actual_gap_pts, predicted_gap_pts, residual_pts,
       recommended_intervention, nearest_safety_net_km, nearest_closure_km
FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.ms_tract_allocation`
ORDER BY residual_pts DESC
LIMIT 8;
