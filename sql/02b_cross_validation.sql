-- A4I 2026 Telehealth Equity — Mississippi, Track 1
-- 5-fold cross-validation of the LINEAR_REG model.
-- Trains checkup_gap_cv_fold0 … fold4, each holding out a different ~20% of tracts,
-- then scores each fold on its own holdout rows (passed explicitly, so no cache/split surprises).
-- Run the whole script at once (nothing highlighted). Takes ~1–2 minutes.

DECLARE k INT64 DEFAULT 0;

WHILE k < 5 DO
  EXECUTE IMMEDIATE FORMAT("""
    CREATE OR REPLACE MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_cv_fold%d`
    OPTIONS (
      model_type = 'LINEAR_REG',
      input_label_cols = ['checkup_gap_pct_pts'],
      l2_reg = 0.5,
      data_split_method = 'CUSTOM',
      data_split_col = 'is_eval'
    ) AS
    SELECT * EXCEPT (census_tract_geoid, state_code, county_fips,
                     safety_net_within_25km, closures_within_25km),
           MOD(ABS(FARM_FINGERPRINT(census_tract_geoid)), 5) = %d AS is_eval
    FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.v_tract_training_features`
  """, k, k);
  SET k = k + 1;
END WHILE;

-- Score every fold on its own held-out tracts, plus the cross-fold mean.
WITH folds AS (
  SELECT 0 AS fold, MOD(ABS(FARM_FINGERPRINT(census_tract_geoid)), 5) AS f, *
  FROM `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.v_tract_training_features`
),
cv AS (
  SELECT '0' AS fold, r2_score, mean_absolute_error FROM ML.EVALUATE(
    MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_cv_fold0`,
    (SELECT * EXCEPT (fold, f) FROM folds WHERE f = 0))
  UNION ALL
  SELECT '1', r2_score, mean_absolute_error FROM ML.EVALUATE(
    MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_cv_fold1`,
    (SELECT * EXCEPT (fold, f) FROM folds WHERE f = 1))
  UNION ALL
  SELECT '2', r2_score, mean_absolute_error FROM ML.EVALUATE(
    MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_cv_fold2`,
    (SELECT * EXCEPT (fold, f) FROM folds WHERE f = 2))
  UNION ALL
  SELECT '3', r2_score, mean_absolute_error FROM ML.EVALUATE(
    MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_cv_fold3`,
    (SELECT * EXCEPT (fold, f) FROM folds WHERE f = 3))
  UNION ALL
  SELECT '4', r2_score, mean_absolute_error FROM ML.EVALUATE(
    MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_cv_fold4`,
    (SELECT * EXCEPT (fold, f) FROM folds WHERE f = 4))
),
sizes AS (
  SELECT CAST(f AS STRING) AS fold, COUNT(*) AS holdout_tracts FROM folds GROUP BY 1
)
SELECT cv.fold, s.holdout_tracts,
       ROUND(cv.r2_score, 3) AS r2_score,
       ROUND(cv.mean_absolute_error, 3) AS mae_pts
FROM cv JOIN sizes s USING (fold)
UNION ALL
SELECT 'MEAN', SUM(s.holdout_tracts),
       ROUND(AVG(cv.r2_score), 3),
       ROUND(AVG(cv.mean_absolute_error), 3)
FROM cv JOIN sizes s USING (fold)
ORDER BY fold;
