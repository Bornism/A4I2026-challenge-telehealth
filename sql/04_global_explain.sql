-- A4I 2026 Telehealth Equity — Mississippi, Track 1

-- ---------------------------------------------------------------------
-- 4. Global feature importance (magnitude only, no direction)
-- ---------------------------------------------------------------------
SELECT *
FROM ML.GLOBAL_EXPLAIN(MODEL `qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model`)
ORDER BY attribution DESC;
