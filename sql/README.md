# Data lane SQL: Mississippi, Track 1 (after a facility closure)

All BigQuery SQL behind the model and allocation plan, numbered in run order.
Project `qwiklabs-gcp-00-a985f8f0e84d`, dataset `a4i_telehealth` (Mississippi only).

| File | What it does |
|---|---|
| `01_feature_view.sql` | Leakage-free, race-free feature view `v_tract_training_features` |
| `02_models.sql` | Final `LINEAR_REG` (`checkup_gap_model`) + boosted-tree comparator, fixed 20% holdout |
| `02b_cross_validation.sql` | 5-fold cross-validation of the linear model |
| `03_evaluate_models.sql` | `ML.EVALUATE` for both models |
| `04_global_explain.sql` | `ML.GLOBAL_EXPLAIN` feature importance |
| `05_weights.sql` | `ML.WEIGHTS` (signed, standardized) |
| `06_sign_diagnostic.sql` | Rural vs urban correlations: why barriers *lower* the predicted gap |
| `07_explain_predict_handoff.sql` | Raw `ML.EXPLAIN_PREDICT` per tract |
| `08_closure_context.sql` | Nearest closure per tract + closure types |
| `09_leakage_demo.sql` | Deliberately leaky model (R² = 1.0) to show what we avoided |
| `10_pooled_six_state_models.sql` | Experiment: pool all 6 states (dataset `a4i_telehealth_all`) |
| `11_southeast_models.sql` | Experiment: pool AL + GA + MS |
| `12_ms_allocation_and_equity_audit.sql` | **Final plan** `ms_tract_allocation` + Equity Audit + residuals |

## Modeling decisions

**Target.** `checkup_gap_pct_pts` = state mean checkup rate minus the tract's rate (positive = worse).

**Excluded from features.**
- `routine_checkup_within_1yr_pct`, `state_mean_checkup_pct`: they define the target (leakage). The leaky demo scores R² = 1.0.
- `satellite_only_bsl_count`: identical to `unserved_bsl_under_25_3_count` on every row.
- All `audit_*` columns: joined only after allocation, for the Equity Audit.
- `county_fips` and the `*_within_25km` counts: geographic proxy / duplicate of the `_km` distances.

**Model choice.** `LINEAR_REG` (l2 = 0.5) on Mississippi's 65 tracts.
- 5-fold CV R² = **0.21** (range 0.06–0.54). The first single holdout (0.54, 8 tracts) was a lucky split.
- Boosted tree lost (R² 0.07). Too little data for trees.
- Pooling all six states brought in relationships that run the opposite way in Mississippi (uninsurance raises the gap in CA/NY/TX, lowers it in MS).
- Pooling AL + GA + MS over-weighted the rural/urban split (R² 0.01 on MS tracts). Both pooled models rejected.

**Key finding.** In Mississippi, poverty, no internet, no device and unserved broadband go with *higher* checkup rates, within rural and within urban tracts. Older rural Delta populations keep getting checkups, and CDC PLACES tract estimates partly reflect population makeup. Ranking by predicted checkup gap would send every dollar to Hinds County.

**Allocation (`ms_tract_allocation`).**
- `priority_score` = 0.4 closure exposure + 0.4 digital barriers + 0.2 actual checkup gap, all as within-Mississippi percentile ranks. The weights are a stated policy choice.
- `barriers_present` = barriers the tract actually has (top third of MS). This drives `recommended_intervention`.
- `model_drivers` = `ML.EXPLAIN_PREDICT` attributions with sign. They show whether a barrier shows up in the tract's checkup rate (mostly it doesn't).
- Rules: double-jeopardy desert gets a van + wireline subsidy; no safety-net clinic within 25 km gets a van; device gap with coverage gets a tablet kit; clinic within 10 km plus car/insurance/poverty barriers gets a kiosk; unserved broadband gets a wireline subsidy; a large unexplained gap gets a field assessment.
- `hospital_closure_flag`: hospital closure or inpatient reduction within 25 km and households without cars. Telehealth cannot replace emergency or inpatient care there.

**Equity Audit (top 15 vs all MS).** 100% vs 72% rural · poverty 40.3% vs 31.2% · no car 19.5% vs 12.7% · no internet 26.5% vs 16.0% · Black 80.2% vs 76.7%.

## Data caveats
- FCC broadband counts are **modeled**, not raw FCC filings.
- CDC PLACES tract rates are model-based small-area estimates from BRFSS.
- Distances are straight-line from tract centroids, not drive time.
- 16 of 18 MS closures are FQHCs from deactivated NPPES records (a deactivation is usually, not always, a closure). Greenwood Leflore Hospital is an inpatient *service reduction*; Quitman County Hospital is a true closure.
- The plan addresses access, not insurance coverage. Some Hinds tracts with large gaps sit near clinics with good connectivity.
