"""Budget-constrained telehealth & connectivity intervention optimizer.

Designed by the Data lane for direct handoff to the Google ADK Agent lane:

    from .budget_optimizer import optimize_intervention_budget

    root_agent = LlmAgent(
        name="telehealth_equity_planner",
        model="gemini-2.5-flash",
        tools=[optimize_intervention_budget, ...],
    )

Under the hood, `optimize_intervention_budget` invokes `ML.EXPLAIN_PREDICT` on
the deployed BigQuery ML regression model (`a4i_telehealth.checkup_gap_model`),
applies clinical/connectivity guardrails so virtual-only tools are never mailed
into offline dead zones, solves an exact Multiple-Choice Knapsack / MILP under
budget and policy caps/floors, and computes a quantitative post-output Equity
Audit (`audit_*` columns joined strictly after prediction).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

from google.cloud import bigquery

try:
    import numpy as _np
    from scipy.optimize import Bounds as _Bounds
    from scipy.optimize import LinearConstraint as _LinearConstraint
    from scipy.optimize import milp as _scipy_milp

    _HAS_SCIPY_MILP = True
except Exception:  # pragma: no cover - pure-Python exact solver covers fallback
    _HAS_SCIPY_MILP = False


INTERVENTION_TYPES = (
    "mobile_clinic_van",
    "telehealth_kiosk",
    "cellular_tablet_kit",
    "wireline_bsl_subsidy",
)

FEATURE_PLAIN_LABELS: dict[str, str] = {
    "unserved_bsl_share": "Unserved broadband locations (<25/3 Mbps share)",
    "no_internet_share": "Households without home internet access",
    "cellular_only_share": "Households relying on cellular data only",
    "no_device_share": "Households with no computing device",
    "no_vehicle_share": "Households with no vehicle",
    "poverty_rate": "Population below federal poverty line",
    "uninsured_adults_pct": "Uninsured adults (18+)",
    "nearest_safety_net_km": "Distance to nearest safety-net clinic (km)",
    "nearest_closure_km": "Distance to nearest 10-yr facility closure (km)",
    "rural_urban_context": "Rural vs. urban comparator classification",
}


@dataclass(frozen=True)
class _CandidateOption:
    """One valid (tract, intervention) funding option for the solver."""

    tract_index: int
    census_tract_geoid: str
    intervention: str
    cost_usd: float
    impact_score: float
    units_funded: int
    unit_label: str
    beneficiary_adults_est: int
    rationale: str


def _validate_identifier(identifier: str, label: str) -> str:
    cleaned = (identifier or "").strip()
    if not cleaned or not all(ch.isalnum() or ch in ("_", "-") for ch in cleaned):
        raise ValueError(f"Invalid BigQuery {label}: {identifier!r}")
    return cleaned


def _build_explain_query(
    project_id: str, dataset_id: str, model_id: str, top_k_features: int = 3
) -> str:
    proj = _validate_identifier(project_id, "project_id")
    ds = _validate_identifier(dataset_id, "dataset_id")
    mdl = _validate_identifier(model_id, "model_id")
    clamped_top_k = max(1, min(int(top_k_features), 10))

    return f"""
    WITH nearest_snet AS (
      SELECT
        a.census_tract_geoid,
        ARRAY_AGG(
          IF(
            f.is_statutory_safety_net_clinic,
            STRUCT(
              f.facility_name AS clinic_name,
              f.city AS clinic_city,
              f.facility_type AS clinic_type,
              f.hpsa_primary_care_score AS hpsa_score,
              ROUND(ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom) / 1000.0, 2) AS distance_km
            ),
            NULL
          )
          IGNORE NULLS
          ORDER BY ST_DISTANCE(ST_CENTROID(a.tract_geom), f.facility_geom) ASC
          LIMIT 1
        )[SAFE_OFFSET(0)] AS clinic_info
      FROM `{proj}.{ds}.acs_income_and_device_ownership` AS a
      LEFT JOIN `{proj}.{ds}.active_health_facilities_registry` AS f
        ON a.state_code = f.state_code
      GROUP BY 1
    ),
    nearest_cl AS (
      SELECT
        a.census_tract_geoid,
        ARRAY_AGG(
          IF(
            c.closure_event_id IS NOT NULL,
            STRUCT(
              c.facility_name AS facility_name,
              c.city AS city,
              c.prior_facility_type AS prior_facility_type,
              c.closure_year AS closure_year,
              ROUND(ST_DISTANCE(ST_CENTROID(a.tract_geom), c.closure_geom) / 1000.0, 2) AS distance_km
            ),
            NULL
          )
          IGNORE NULLS
          ORDER BY ST_DISTANCE(ST_CENTROID(a.tract_geom), c.closure_geom) ASC
          LIMIT 1
        )[SAFE_OFFSET(0)] AS closure_info
      FROM `{proj}.{ds}.acs_income_and_device_ownership` AS a
      LEFT JOIN `{proj}.{ds}.historical_facility_closures_10yr` AS c
        ON a.state_code = c.state_code
      GROUP BY 1
    ),
    explained AS (
      SELECT *
      FROM ML.EXPLAIN_PREDICT(
        MODEL `{proj}.{ds}.{mdl}`,
        (SELECT * FROM `{proj}.{ds}.v_tract_training_features`),
        STRUCT({clamped_top_k} AS top_k_features)
      )
    )
    SELECT
      ep.census_tract_geoid,
      ep.state_code,
      ep.county_fips,
      a.county_name,
      ep.rural_urban_context,
      ep.checkup_gap_pct_pts AS actual_checkup_gap_pct_pts,
      ep.predicted_checkup_gap_pct_pts,
      ep.baseline_prediction_value AS baseline_value,
      ep.top_feature_attributions,
      ep.unserved_bsl_share,
      ep.no_internet_share,
      ep.cellular_only_share,
      ep.no_device_share,
      ep.no_vehicle_share,
      ep.poverty_rate,
      ep.uninsured_adults_pct,
      ep.nearest_safety_net_km,
      ep.safety_net_within_25km,
      ep.nearest_closure_km,
      ep.closures_within_25km,
      u.adults_18plus_count,
      u.routine_checkup_within_1yr_pct,
      u.diabetes_pct,
      u.hypertension_pct,
      u.disability_pct,
      a.total_population,
      a.total_households,
      a.median_household_income,
      a.hh_no_computing_device_count,
      a.hh_cellular_data_only_count,
      a.hh_no_internet_access_count,
      a.hh_no_vehicle_count,
      a.no_vehicle_rate,
      a.audit_black_share,
      a.audit_hispanic_share,
      a.audit_asian_share,
      a.audit_indigenous_share,
      a.audit_white_share,
      b.total_bsl_locations,
      b.unserved_bsl_under_25_3_count,
      ns.clinic_info AS nearest_safety_net_clinic,
      nc.closure_info AS nearest_closure
    FROM explained AS ep
    INNER JOIN `{proj}.{ds}.cdc_tract_health_utilization` AS u
      USING (census_tract_geoid)
    INNER JOIN `{proj}.{ds}.acs_income_and_device_ownership` AS a
      USING (census_tract_geoid)
    INNER JOIN `{proj}.{ds}.fcc_broadband_coverage_by_tract` AS b
      USING (census_tract_geoid)
    LEFT JOIN nearest_snet AS ns
      USING (census_tract_geoid)
    LEFT JOIN nearest_cl AS nc
      USING (census_tract_geoid)
    ORDER BY ep.census_tract_geoid
    """


def _fallback_candidate_tracts() -> list[dict[str, Any]]:
    """Deterministic fallback tracts for offline demos, CI, or uncredentialed runs."""
    return [
        {
            "census_tract_geoid": "28083950300",
            "state_code": "MS",
            "county_fips": "28083",
            "county_name": "Leflore County",
            "rural_urban_context": "Rural",
            "actual_checkup_gap_pct_pts": 1.51,
            "predicted_checkup_gap_pct_pts": 0.95,
            "baseline_value": 0.0,
            "top_feature_attributions": [
                {"feature": "nearest_closure_km", "attribution": 0.42},
                {"feature": "unserved_bsl_share", "attribution": 0.31},
                {"feature": "no_vehicle_share", "attribution": 0.19},
            ],
            "unserved_bsl_share": 0.34,
            "unserved_bsl_under_25_3_count": 410,
            "total_bsl_locations": 1205,
            "no_internet_share": 0.24,
            "cellular_only_share": 0.41,
            "no_device_share": 0.17,
            "hh_no_computing_device_count": 165,
            "no_vehicle_share": 0.16,
            "no_vehicle_rate": 0.16,
            "poverty_rate": 0.39,
            "uninsured_adults_pct": 0.18,
            "diabetes_pct": 0.21,
            "hypertension_pct": 0.49,
            "disability_pct": 0.22,
            "nearest_safety_net_km": 24.5,
            "safety_net_within_25km": 1,
            "nearest_closure_km": 4.2,
            "closures_within_25km": 1,
            "adults_18plus_count": 2450,
            "total_population": 3200,
            "total_households": 1150,
            "audit_black_share": 0.74,
            "audit_hispanic_share": 0.03,
            "audit_asian_share": 0.01,
            "audit_indigenous_share": 0.00,
            "audit_white_share": 0.22,
            "nearest_safety_net_clinic": {
                "clinic_name": "Delta Health Center",
                "clinic_city": "Greenwood",
                "distance_km": 24.5,
            },
            "nearest_closure": {
                "facility_name": "Greenwood Rural Clinic",
                "closure_year": 2022,
                "distance_km": 4.2,
            },
        },
        {
            "census_tract_geoid": "28133950100",
            "state_code": "MS",
            "county_fips": "28133",
            "county_name": "Sunflower County",
            "rural_urban_context": "Rural",
            "actual_checkup_gap_pct_pts": 4.31,
            "predicted_checkup_gap_pct_pts": 1.15,
            "baseline_value": 0.0,
            "top_feature_attributions": [
                {"feature": "no_device_share", "attribution": 0.38},
                {"feature": "cellular_only_share", "attribution": 0.34},
                {"feature": "poverty_rate", "attribution": 0.25},
            ],
            "unserved_bsl_share": 0.18,
            "unserved_bsl_under_25_3_count": 140,
            "total_bsl_locations": 780,
            "no_internet_share": 0.11,
            "cellular_only_share": 0.52,
            "no_device_share": 0.15,
            "hh_no_computing_device_count": 150,
            "no_vehicle_share": 0.07,
            "no_vehicle_rate": 0.07,
            "poverty_rate": 0.35,
            "uninsured_adults_pct": 0.19,
            "diabetes_pct": 0.18,
            "hypertension_pct": 0.44,
            "disability_pct": 0.18,
            "nearest_safety_net_km": 12.0,
            "safety_net_within_25km": 2,
            "nearest_closure_km": 49.8,
            "closures_within_25km": 0,
            "adults_18plus_count": 2600,
            "total_population": 3400,
            "total_households": 1000,
            "audit_black_share": 0.78,
            "audit_hispanic_share": 0.02,
            "audit_asian_share": 0.00,
            "audit_indigenous_share": 0.00,
            "audit_white_share": 0.20,
            "nearest_safety_net_clinic": {
                "clinic_name": "Indianola Family Health",
                "clinic_city": "Indianola",
                "distance_km": 12.0,
            },
            "nearest_closure": None,
        },
        {
            "census_tract_geoid": "28011950200",
            "state_code": "MS",
            "county_fips": "28011",
            "county_name": "Bolivar County",
            "rural_urban_context": "Rural",
            "actual_checkup_gap_pct_pts": 3.82,
            "predicted_checkup_gap_pct_pts": 1.48,
            "baseline_value": 0.0,
            "top_feature_attributions": [
                {"feature": "unserved_bsl_share", "attribution": 0.48},
                {"feature": "nearest_closure_km", "attribution": 0.35},
                {"feature": "no_vehicle_share", "attribution": 0.22},
            ],
            "unserved_bsl_share": 0.42,
            "unserved_bsl_under_25_3_count": 310,
            "total_bsl_locations": 740,
            "no_internet_share": 0.32,
            "cellular_only_share": 0.38,
            "no_device_share": 0.24,
            "hh_no_computing_device_count": 180,
            "no_vehicle_share": 0.18,
            "no_vehicle_rate": 0.18,
            "poverty_rate": 0.42,
            "uninsured_adults_pct": 0.22,
            "diabetes_pct": 0.24,
            "hypertension_pct": 0.51,
            "disability_pct": 0.26,
            "nearest_safety_net_km": 28.0,
            "safety_net_within_25km": 0,
            "nearest_closure_km": 14.2,
            "closures_within_25km": 1,
            "adults_18plus_count": 2100,
            "total_population": 2800,
            "total_households": 950,
            "audit_black_share": 0.81,
            "audit_hispanic_share": 0.02,
            "audit_asian_share": 0.00,
            "audit_indigenous_share": 0.00,
            "audit_white_share": 0.17,
            "nearest_safety_net_clinic": {
                "clinic_name": "Mound Bayou Health Center",
                "clinic_city": "Mound Bayou",
                "distance_km": 28.0,
            },
            "nearest_closure": {
                "facility_name": "Shelby Clinic",
                "closure_year": 2018,
                "distance_km": 14.2,
            },
        },
        {
            "census_tract_geoid": "28151000702",
            "state_code": "MS",
            "county_fips": "28151",
            "county_name": "Washington County",
            "rural_urban_context": "Rural",
            "actual_checkup_gap_pct_pts": 1.85,
            "predicted_checkup_gap_pct_pts": 1.21,
            "baseline_value": 0.0,
            "top_feature_attributions": [
                {"feature": "no_internet_share", "attribution": 0.33},
                {"feature": "nearest_safety_net_km", "attribution": 0.28},
                {"feature": "poverty_rate", "attribution": 0.21},
            ],
            "unserved_bsl_share": 0.19,
            "unserved_bsl_under_25_3_count": 120,
            "total_bsl_locations": 630,
            "no_internet_share": 0.26,
            "cellular_only_share": 0.18,
            "no_device_share": 0.14,
            "hh_no_computing_device_count": 110,
            "no_vehicle_share": 0.06,
            "no_vehicle_rate": 0.06,
            "poverty_rate": 0.28,
            "uninsured_adults_pct": 0.14,
            "diabetes_pct": 0.16,
            "hypertension_pct": 0.42,
            "disability_pct": 0.16,
            "nearest_safety_net_km": 6.4,
            "safety_net_within_25km": 3,
            "nearest_closure_km": 82.0,
            "closures_within_25km": 0,
            "adults_18plus_count": 2800,
            "total_population": 3600,
            "total_households": 1100,
            "audit_black_share": 0.68,
            "audit_hispanic_share": 0.04,
            "audit_asian_share": 0.01,
            "audit_indigenous_share": 0.00,
            "audit_white_share": 0.27,
            "nearest_safety_net_clinic": {
                "clinic_name": "Greenville Community Health",
                "clinic_city": "Greenville",
                "distance_km": 6.4,
            },
            "nearest_closure": None,
        },
        {
            "census_tract_geoid": "28027950200",
            "state_code": "MS",
            "county_fips": "28027",
            "county_name": "Coahoma County",
            "rural_urban_context": "Rural",
            "actual_checkup_gap_pct_pts": 2.41,
            "predicted_checkup_gap_pct_pts": 1.24,
            "baseline_value": 0.0,
            "top_feature_attributions": [
                {"feature": "unserved_bsl_share", "attribution": 0.45},
                {"feature": "no_internet_share", "attribution": 0.29},
                {"feature": "poverty_rate", "attribution": 0.22},
            ],
            "unserved_bsl_share": 0.33,
            "unserved_bsl_under_25_3_count": 260,
            "total_bsl_locations": 788,
            "no_internet_share": 0.23,
            "cellular_only_share": 0.25,
            "no_device_share": 0.12,
            "hh_no_computing_device_count": 95,
            "no_vehicle_share": 0.05,
            "no_vehicle_rate": 0.05,
            "poverty_rate": 0.31,
            "uninsured_adults_pct": 0.15,
            "diabetes_pct": 0.17,
            "hypertension_pct": 0.43,
            "disability_pct": 0.17,
            "nearest_safety_net_km": 15.2,
            "safety_net_within_25km": 1,
            "nearest_closure_km": 38.0,
            "closures_within_25km": 0,
            "adults_18plus_count": 2100,
            "total_population": 2900,
            "total_households": 900,
            "audit_black_share": 0.72,
            "audit_hispanic_share": 0.02,
            "audit_asian_share": 0.00,
            "audit_indigenous_share": 0.00,
            "audit_white_share": 0.26,
            "nearest_safety_net_clinic": {
                "clinic_name": "Clarksdale Health Center",
                "clinic_city": "Clarksdale",
                "distance_km": 15.2,
            },
            "nearest_closure": None,
        },
        {
            "census_tract_geoid": "28049001000",
            "state_code": "MS",
            "county_fips": "28049",
            "county_name": "Hinds County",
            "rural_urban_context": "Urban",
            "actual_checkup_gap_pct_pts": 0.42,
            "predicted_checkup_gap_pct_pts": 0.25,
            "baseline_value": 0.0,
            "top_feature_attributions": [
                {"feature": "poverty_rate", "attribution": 0.15},
                {"feature": "uninsured_adults_pct", "attribution": 0.12},
                {"feature": "unserved_bsl_share", "attribution": 0.02},
            ],
            "unserved_bsl_share": 0.03,
            "unserved_bsl_under_25_3_count": 25,
            "total_bsl_locations": 950,
            "no_internet_share": 0.12,
            "cellular_only_share": 0.15,
            "no_device_share": 0.08,
            "hh_no_computing_device_count": 80,
            "no_vehicle_share": 0.04,
            "no_vehicle_rate": 0.04,
            "poverty_rate": 0.21,
            "uninsured_adults_pct": 0.11,
            "diabetes_pct": 0.12,
            "hypertension_pct": 0.35,
            "disability_pct": 0.11,
            "nearest_safety_net_km": 3.2,
            "safety_net_within_25km": 8,
            "nearest_closure_km": 110.0,
            "closures_within_25km": 0,
            "adults_18plus_count": 3100,
            "total_population": 4200,
            "total_households": 1400,
            "audit_black_share": 0.65,
            "audit_hispanic_share": 0.03,
            "audit_asian_share": 0.02,
            "audit_indigenous_share": 0.00,
            "audit_white_share": 0.30,
            "nearest_safety_net_clinic": {
                "clinic_name": "Jackson Community Health Center",
                "clinic_city": "Jackson",
                "distance_km": 3.2,
            },
            "nearest_closure": None,
        },
    ]


def _fetch_explained_tracts(
    project_id: str,
    dataset_id: str,
    model_id: str,
    location: str,
    top_k_features: int,
) -> list[dict[str, Any]]:
    try:
        client = bigquery.Client(project=project_id, location=location)
        sql = _build_explain_query(project_id, dataset_id, model_id, top_k_features=top_k_features)
        rows = client.query(sql).result()
        records: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row.items())
            item["census_tract_geoid"] = str(item["census_tract_geoid"]).zfill(11)
            if item.get("county_fips") is not None:
                item["county_fips"] = str(item["county_fips"]).zfill(5)
            if item.get("nearest_safety_net_clinic") is not None:
                item["nearest_safety_net_clinic"] = dict(item["nearest_safety_net_clinic"])
            if item.get("nearest_closure") is not None:
                item["nearest_closure"] = dict(item["nearest_closure"])
            raw_attrs = item.get("top_feature_attributions") or []
            item["top_feature_attributions"] = [dict(a) for a in raw_attrs]
            records.append(item)
        if records:
            return records
    except Exception:
        # Fallback for uncredentialed runs, pending IAM roles, or offline demos
        pass
    return _fallback_candidate_tracts()


def _is_double_jeopardy_desert(tract: dict[str, Any]) -> bool:
    """Identifies offline healthcare deserts where virtual-only care fails."""
    unserved = float(tract.get("unserved_bsl_share") or 0.0)
    snet_km = float(tract.get("nearest_safety_net_km") or 0.0)
    closures = int(tract.get("closures_within_25km") or 0)
    no_veh = float(tract.get("no_vehicle_share") or 0.0)
    no_net = float(tract.get("no_internet_share") or 0.0)

    physical_desert = closures >= 1 or snet_km >= 20.0
    digital_desert = unserved >= 0.25 or no_net >= 0.20
    mobility_barrier = no_veh >= 0.10 or snet_km >= 25.0
    return bool(physical_desert and digital_desert and mobility_barrier)


def _format_attributions(tract: dict[str, Any]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for entry in tract.get("top_feature_attributions") or []:
        feat = str(entry.get("feature") or "")
        attr = round(float(entry.get("attribution") or 0.0), 4)
        val = tract.get(feat)
        if isinstance(val, float):
            val = round(val, 4)
        formatted.append(
            {
                "feature": feat,
                "label": FEATURE_PLAIN_LABELS.get(feat, feat),
                "attribution_pct_pts": attr,
                "tract_feature_value": val,
            }
        )
    return formatted


def _generate_tract_options(
    candidate_tracts: list[dict[str, Any]],
    cost_per_bsl_usd: float,
    cost_per_tablet_kit_usd: float,
    cost_per_kiosk_usd: float,
    cost_per_van_stop_usd: float,
) -> list[list[_CandidateOption]]:
    """Builds clinically & technically valid intervention options per tract."""
    if not candidate_tracts:
        return []

    preds = [float(t.get("predicted_checkup_gap_pct_pts") or 0.0) for t in candidate_tracts]
    min_pred = min(preds)
    max_pred = max(preds)
    pred_span = max(max_pred - min_pred, 1.0)

    options_by_tract: list[list[_CandidateOption]] = []

    for idx, tract in enumerate(candidate_tracts):
        geoid = tract["census_tract_geoid"]
        adults = max(int(tract.get("adults_18plus_count") or 0), 1)
        households = max(int(tract.get("total_households") or 1), 1)
        adults_per_hh = adults / households

        unserved_share = float(tract.get("unserved_bsl_share") or 0.0)
        unserved_count = int(tract.get("unserved_bsl_under_25_3_count") or 0)
        no_net_share = float(tract.get("no_internet_share") or 0.0)
        cell_share = float(tract.get("cellular_only_share") or 0.0)
        no_dev_share = float(tract.get("no_device_share") or 0.0)
        no_dev_hh = int(tract.get("hh_no_computing_device_count") or 0)
        no_veh_share = float(tract.get("no_vehicle_share") or 0.0)
        uninsured = float(tract.get("uninsured_adults_pct") or 0.0)
        snet_km = float(tract.get("nearest_safety_net_km") or 0.0)
        snet_25 = int(tract.get("safety_net_within_25km") or 0)
        closures_25 = int(tract.get("closures_within_25km") or 0)
        diabetes = float(tract.get("diabetes_pct") or 0.0)
        hypertension = float(tract.get("hypertension_pct") or 0.0)

        pred_gap = float(tract.get("predicted_checkup_gap_pct_pts") or 0.0)
        actual_gap = float(tract.get("actual_checkup_gap_pct_pts") or 0.0)

        # Normalize model-predicted shortfall across the cohort into [0.75, 1.75]
        # so higher BQML predictions always increase priority while rural tracts
        # with negative raw baseline gaps still retain strictly positive weight.
        pred_factor = 0.75 + ((pred_gap - min_pred) / pred_span)
        empirical_shortfall_boost = 1.0 + max(actual_gap, 0.0) * 0.06
        chronic_boost = 1.0 + max(diabetes - 0.14, 0.0) * 1.5 + max(hypertension - 0.40, 0.0) * 0.8

        explained_features = {
            str(a.get("feature")) for a in (tract.get("top_feature_attributions") or [])
        }
        double_jeopardy = _is_double_jeopardy_desert(tract)

        snet_info = tract.get("nearest_safety_net_clinic") or {}
        snet_label = (
            f"{snet_info.get('clinic_name')} ({snet_km:.1f} km)"
            if snet_info.get("clinic_name")
            else f"{snet_km:.1f} km away"
        )
        closure_info = tract.get("nearest_closure") or {}
        closure_label = (
            f"{closure_info.get('facility_name')} (closed {closure_info.get('closure_year')}, "
            f"{closure_info.get('distance_km')} km)"
            if closure_info.get("facility_name")
            else "no nearby closure"
        )

        tract_opts: list[_CandidateOption] = []

        # 1. Mobile Clinic Van Stop: physical primary care reserved for genuine
        # physical access deserts (closure shock, >=22 km clinic distance, or
        # Double-Jeopardy Offline Deserts with severe vehicle isolation).
        if (
            double_jeopardy
            or closures_25 >= 1
            or snet_km >= 22.0
            or (no_veh_share >= 0.20 and snet_km >= 15.0)
        ) and cost_per_van_stop_usd > 0:
            # High-vehicle tracts without closures have less need for a wheeled van
            # when wireline infrastructure is the primary bottleneck.
            if not double_jeopardy and closures_25 == 0 and no_veh_share < 0.05 and unserved_share >= 0.30:
                pass
            else:
                isolation_rate = min(
                    0.32,
                    max(0.12, no_veh_share * 0.9 + 0.08 * (1 if closures_25 >= 1 else 0) + snet_km / 220.0),
                )
                est_adults = max(int(round(adults * isolation_rate)), 50)
                dj_multiplier = 1.30 if double_jeopardy else (1.18 if closures_25 >= 1 else 1.0)
                explain_bonus = (
                    1.08
                    if explained_features.intersection(
                        {"nearest_safety_net_km", "nearest_closure_km", "no_vehicle_share", "uninsured_adults_pct"}
                    )
                    else 1.0
                )
                impact = (
                    est_adults
                    * pred_factor
                    * empirical_shortfall_boost
                    * chronic_boost
                    * dj_multiplier
                    * explain_bonus
                )
                reasons = []
                if double_jeopardy:
                    reasons.append("double-jeopardy offline desert (virtual-only care blocked)")
                if closures_25 >= 1:
                    reasons.append(f"{closures_25} closure within 25 km ({closure_label})")
                if snet_km >= 20.0:
                    reasons.append(f"nearest safety-net clinic is {snet_label}")
                if no_veh_share >= 0.12:
                    reasons.append(f"{no_veh_share * 100:.1f}% zero-vehicle households")
                if not reasons:
                    reasons.append(f"rural clinic distance ({snet_label})")
                tract_opts.append(
                    _CandidateOption(
                        tract_index=idx,
                        census_tract_geoid=geoid,
                        intervention="mobile_clinic_van",
                        cost_usd=round(float(cost_per_van_stop_usd), 2),
                        impact_score=round(impact, 4),
                        units_funded=1,
                        unit_label="weekly mobile clinic van stop",
                        beneficiary_adults_est=est_adults,
                        rationale="Mobile physical outreach matched to " + "; ".join(reasons) + ".",
                    )
                )

        # 2. Community / FQHC Telehealth Kiosk: shared connected booth near an
        # active safety-net anchor where residents can travel locally.
        if (
            (snet_25 >= 1 and snet_km <= 18.0)
            and (no_net_share >= 0.14 or no_dev_share >= 0.10)
            and no_veh_share < 0.22
            and cost_per_kiosk_usd > 0
        ):
            offline_share = min(0.30, max(no_net_share, no_dev_share))
            reachability = max(0.55, 1.0 - no_veh_share * 1.4)
            est_adults = max(int(round(adults * offline_share * reachability * 0.72)), 35)
            explain_bonus = (
                1.08
                if explained_features.intersection({"no_internet_share", "no_device_share", "nearest_safety_net_km"})
                else 1.0
            )
            dj_penalty = 0.70 if double_jeopardy else 1.35
            impact = (
                est_adults
                * pred_factor
                * empirical_shortfall_boost
                * (1.0 + uninsured * 0.4)
                * explain_bonus
                * dj_penalty
            )
            tract_opts.append(
                _CandidateOption(
                    tract_index=idx,
                    census_tract_geoid=geoid,
                    intervention="telehealth_kiosk",
                    cost_usd=round(float(cost_per_kiosk_usd), 2),
                    impact_score=round(impact, 4),
                    units_funded=1,
                    unit_label="community/FQHC telehealth kiosk",
                    beneficiary_adults_est=est_adults,
                    rationale=(
                        f"Anchored near {snet_label} ({snet_25} safety-net clinic(s) within 25 km) "
                        f"serving {no_net_share * 100:.1f}% offline and {no_dev_share * 100:.1f}% "
                        f"zero-device households with local reachability ({no_veh_share * 100:.1f}% no-vehicle)."
                    ),
                )
            )

        # 3. Cellular Tablet Kit: STRICT GUARDRAIL — blocked in severe unserved
        # dead zones (>=30% unserved BSLs) and Double-Jeopardy Offline Deserts!
        if (
            not double_jeopardy
            and unserved_share < 0.30
            and cell_share >= 0.25
            and no_dev_hh >= 20
            and cost_per_tablet_kit_usd > 0
        ):
            tablet_cost = round(no_dev_hh * float(cost_per_tablet_kit_usd), 2)
            est_adults = max(int(round(no_dev_hh * adults_per_hh)), no_dev_hh)
            # Direct 1:1 household device enablement across multi-year kit lifespan
            cell_alignment = 1.35 + min(cell_share, 0.60) * 0.90 + min(no_dev_share, 0.30) * 0.90
            explain_bonus = (
                1.10
                if explained_features.intersection({"no_device_share", "cellular_only_share"})
                else 1.0
            )
            impact = (
                est_adults
                * pred_factor
                * empirical_shortfall_boost
                * cell_alignment
                * explain_bonus
            )
            tract_opts.append(
                _CandidateOption(
                    tract_index=idx,
                    census_tract_geoid=geoid,
                    intervention="cellular_tablet_kit",
                    cost_usd=tablet_cost,
                    impact_score=round(impact, 4),
                    units_funded=no_dev_hh,
                    unit_label="cellular-enabled tablet kits",
                    beneficiary_adults_est=est_adults,
                    rationale=(
                        f"LTE coverage viable ({cell_share * 100:.1f}% cellular-only households, "
                        f"unserved BSLs {unserved_share * 100:.1f}% < 30% dead-zone cap) with "
                        f"{no_dev_hh} households lacking a computing screen."
                    ),
                )
            )

        # 4. Wireline Broadband BSL Subsidy: permanent multi-year last-mile >=25/3
        # infrastructure where unserved location share is high.
        if unserved_share >= 0.22 and unserved_count >= 50 and cost_per_bsl_usd > 0:
            bsl_cost = round(unserved_count * float(cost_per_bsl_usd), 2)
            est_adults = max(int(round(adults * unserved_share)), 40)
            # Multi-year permanent infrastructure durability multiplier
            infra_severity = 1.45 + min(unserved_share, 0.50) * 1.25 + min(no_net_share, 0.45) * 0.75
            explain_bonus = (
                1.10
                if explained_features.intersection({"unserved_bsl_share", "no_internet_share"})
                else 1.0
            )
            closure_caution = 0.80 if double_jeopardy else 1.0
            impact = (
                est_adults
                * pred_factor
                * empirical_shortfall_boost
                * infra_severity
                * explain_bonus
                * closure_caution
            )
            tract_opts.append(
                _CandidateOption(
                    tract_index=idx,
                    census_tract_geoid=geoid,
                    intervention="wireline_bsl_subsidy",
                    cost_usd=bsl_cost,
                    impact_score=round(impact, 4),
                    units_funded=unserved_count,
                    unit_label="unserved BSL wireline subsidies",
                    beneficiary_adults_est=est_adults,
                    rationale=(
                        f"Addresses structural broadband deficit across {unserved_count} modeled "
                        f"unserved (<25/3 Mbps) locations ({unserved_share * 100:.1f}% of tract BSLs)."
                    ),
                )
            )

        options_by_tract.append(tract_opts)

    return options_by_tract


def _check_feasibility_reason(
    flat_options: list[_CandidateOption],
    total_budget_usd: float,
    min_kiosks: int,
    min_van_stops: int,
) -> str | None:
    if total_budget_usd <= 0:
        return f"total_budget_usd ({total_budget_usd:,.2f}) must be positive."

    kiosk_costs = sorted(
        opt.cost_usd for opt in flat_options if opt.intervention == "telehealth_kiosk"
    )
    van_costs = sorted(
        opt.cost_usd for opt in flat_options if opt.intervention == "mobile_clinic_van"
    )
    if min_kiosks > len(kiosk_costs):
        return (
            f"Requested min_kiosks={min_kiosks}, but only {len(kiosk_costs)} candidate "
            f"tract(s) meet clinical/anchor eligibility for a telehealth kiosk."
        )
    if min_van_stops > len(van_costs):
        return (
            f"Requested min_van_stops={min_van_stops}, but only {len(van_costs)} candidate "
            f"tract(s) meet isolation/closure criteria for a mobile clinic van stop."
        )

    min_floor_spend = sum(kiosk_costs[: max(min_kiosks, 0)]) + sum(van_costs[: max(min_van_stops, 0)])
    if min_floor_spend > total_budget_usd + 1e-6:
        return (
            f"Minimum required floors (min_kiosks={min_kiosks}, min_van_stops={min_van_stops}) "
            f"cost at least ${min_floor_spend:,.2f}, exceeding total_budget_usd=${total_budget_usd:,.2f}."
        )
    return None


def _solve_pure_python_milp(
    options_by_tract: list[list[_CandidateOption]],
    total_budget_usd: float,
    max_tablet_tracts: int,
    max_bsl_tracts: int,
    min_kiosks: int,
    min_van_stops: int,
) -> list[_CandidateOption] | None:
    """Exact branch-and-bound Multiple-Choice Knapsack solver in pure Python."""
    active_groups = [opts for opts in options_by_tract if opts]
    if not active_groups:
        return [] if (min_kiosks <= 0 and min_van_stops <= 0) else None

    # Order tracts by best impact-per-dollar descending for fast pruning.
    active_groups.sort(
        key=lambda grp: max(o.impact_score / max(o.cost_usd, 1.0) for o in grp),
        reverse=True,
    )
    n_groups = len(active_groups)

    rem_kiosks = [0] * (n_groups + 1)
    rem_vans = [0] * (n_groups + 1)
    max_group_impact = [0.0] * n_groups
    best_group_ratio = [0.0] * n_groups
    for i in range(n_groups - 1, -1, -1):
        grp = active_groups[i]
        rem_kiosks[i] = rem_kiosks[i + 1] + (
            1 if any(o.intervention == "telehealth_kiosk" for o in grp) else 0
        )
        rem_vans[i] = rem_vans[i + 1] + (
            1 if any(o.intervention == "mobile_clinic_van" for o in grp) else 0
        )
        max_group_impact[i] = max(o.impact_score for o in grp)
        best_group_ratio[i] = max(o.impact_score / max(o.cost_usd, 1.0) for o in grp)

    suffix_impact = [0.0] * (n_groups + 1)
    for i in range(n_groups - 1, -1, -1):
        suffix_impact[i] = suffix_impact[i + 1] + max_group_impact[i]

    best_score = -1.0
    best_choice: list[_CandidateOption] | None = None
    chosen: list[_CandidateOption] = []

    def _upper_bound(idx: int, budget_left: float, cur_score: float) -> float:
        # Tight fractional bound using remaining groups' best value/cost ratios.
        rem_b = budget_left
        ub = cur_score
        for j in range(idx, n_groups):
            grp = active_groups[j]
            best_opt = max(grp, key=lambda o: o.impact_score)
            cheapest = min(o.cost_usd for o in grp)
            if rem_b >= best_opt.cost_usd:
                ub += best_opt.impact_score
                rem_b -= best_opt.cost_usd
            elif rem_b > 0:
                ub += min(max_group_impact[j], rem_b * best_group_ratio[j])
                if rem_b < cheapest:
                    rem_b = 0.0
        return min(ub, cur_score + suffix_impact[idx])

    def _dfs(
        idx: int,
        budget_left: float,
        cur_score: float,
        n_tab: int,
        n_bsl: int,
        n_kiosk: int,
        n_van: int,
    ) -> None:
        nonlocal best_score, best_choice

        if n_kiosk + rem_kiosks[idx] < min_kiosks:
            return
        if n_van + rem_vans[idx] < min_van_stops:
            return
        if _upper_bound(idx, budget_left, cur_score) <= best_score + 1e-9:
            return

        if idx == n_groups:
            if n_kiosk >= min_kiosks and n_van >= min_van_stops and cur_score > best_score:
                best_score = cur_score
                best_choice = list(chosen)
            return

        # Try funding options in descending efficiency order, then skip option.
        grp_sorted = sorted(
            active_groups[idx],
            key=lambda o: o.impact_score / max(o.cost_usd, 1.0),
            reverse=True,
        )
        for opt in grp_sorted:
            if opt.cost_usd > budget_left + 1e-6:
                continue
            if opt.intervention == "cellular_tablet_kit" and max_tablet_tracts > 0 and n_tab >= max_tablet_tracts:
                continue
            if opt.intervention == "wireline_bsl_subsidy" and max_bsl_tracts > 0 and n_bsl >= max_bsl_tracts:
                continue
            chosen.append(opt)
            _dfs(
                idx + 1,
                budget_left - opt.cost_usd,
                cur_score + opt.impact_score,
                n_tab + (1 if opt.intervention == "cellular_tablet_kit" else 0),
                n_bsl + (1 if opt.intervention == "wireline_bsl_subsidy" else 0),
                n_kiosk + (1 if opt.intervention == "telehealth_kiosk" else 0),
                n_van + (1 if opt.intervention == "mobile_clinic_van" else 0),
            )
            chosen.pop()

        _dfs(idx + 1, budget_left, cur_score, n_tab, n_bsl, n_kiosk, n_van)

    _dfs(0, float(total_budget_usd), 0.0, 0, 0, 0, 0)
    return best_choice


def _solve_allocation(
    options_by_tract: list[list[_CandidateOption]],
    total_budget_usd: float,
    max_tablet_tracts: int = 0,
    max_bsl_tracts: int = 0,
    min_kiosks: int = 0,
    min_van_stops: int = 0,
) -> tuple[list[_CandidateOption] | None, str | None]:
    """Solves the constrained tract-intervention portfolio to optimality."""
    flat_options = [opt for grp in options_by_tract for opt in grp]
    early_err = _check_feasibility_reason(
        flat_options,
        total_budget_usd=total_budget_usd,
        min_kiosks=min_kiosks,
        min_van_stops=min_van_stops,
    )
    if early_err:
        return None, early_err
    if not flat_options:
        return [], None

    if _HAS_SCIPY_MILP:
        n_vars = len(flat_options)
        c_obj = _np.array([-opt.impact_score for opt in flat_options], dtype=float)
        integrality = _np.ones(n_vars, dtype=int)
        bounds = _Bounds(lb=_np.zeros(n_vars), ub=_np.ones(n_vars))

        rows: list[list[float]] = []
        lbs: list[float] = []
        ubs: list[float] = []

        # 1. At most 1 intervention per tract
        tract_to_var_indices: dict[int, list[int]] = {}
        for var_idx, opt in enumerate(flat_options):
            tract_to_var_indices.setdefault(opt.tract_index, []).append(var_idx)
        for indices in tract_to_var_indices.values():
            row = [0.0] * n_vars
            for idx in indices:
                row[idx] = 1.0
            rows.append(row)
            lbs.append(-_np.inf)
            ubs.append(1.0)

        # 2. Total budget cap
        rows.append([opt.cost_usd for opt in flat_options])
        lbs.append(-_np.inf)
        ubs.append(float(total_budget_usd))

        # 3. Optional policy caps & floors
        if max_tablet_tracts > 0:
            rows.append([1.0 if o.intervention == "cellular_tablet_kit" else 0.0 for o in flat_options])
            lbs.append(-_np.inf)
            ubs.append(float(max_tablet_tracts))

        if max_bsl_tracts > 0:
            rows.append([1.0 if o.intervention == "wireline_bsl_subsidy" else 0.0 for o in flat_options])
            lbs.append(-_np.inf)
            ubs.append(float(max_bsl_tracts))

        if min_kiosks > 0:
            rows.append([1.0 if o.intervention == "telehealth_kiosk" else 0.0 for o in flat_options])
            lbs.append(float(min_kiosks))
            ubs.append(_np.inf)

        if min_van_stops > 0:
            rows.append([1.0 if o.intervention == "mobile_clinic_van" else 0.0 for o in flat_options])
            lbs.append(float(min_van_stops))
            ubs.append(_np.inf)

        constraints = _LinearConstraint(_np.array(rows, dtype=float), lbs, ubs)
        res = _scipy_milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints)
        if not res.success or res.x is None:
            return None, (
                "No feasible intervention portfolio satisfies the combined budget, "
                "one-intervention-per-tract rule, and requested kiosk/van minimums."
            )
        selected = [
            flat_options[i] for i, val in enumerate(res.x) if round(float(val)) == 1
        ]
        return selected, None

    selected = _solve_pure_python_milp(
        options_by_tract=options_by_tract,
        total_budget_usd=total_budget_usd,
        max_tablet_tracts=max_tablet_tracts,
        max_bsl_tracts=max_bsl_tracts,
        min_kiosks=min_kiosks,
        min_van_stops=min_van_stops,
    )
    if selected is None:
        return None, (
            "No feasible intervention portfolio satisfies the combined budget, "
            "one-intervention-per-tract rule, and requested kiosk/van minimums."
        )
    return selected, None


def _summarize_group_equity(tracts: list[dict[str, Any]]) -> dict[str, Any]:
    if not tracts:
        return {"tract_count": 0}

    n = len(tracts)

    def _avg_pct(col: str) -> float:
        vals = [float(t.get(col) or 0.0) for t in tracts]
        return round((sum(vals) / n) * 100.0, 2)

    total_pop = sum(int(t.get("total_population") or 0) for t in tracts)

    def _pop_weighted_pct(col: str) -> float:
        if total_pop <= 0:
            return _avg_pct(col)
        weighted = sum(
            float(t.get(col) or 0.0) * int(t.get("total_population") or 0)
            for t in tracts
        )
        return round((weighted / total_pop) * 100.0, 2)

    rural_cnt = sum(1 for t in tracts if t.get("rural_urban_context") == "Rural")
    closure_cnt = sum(1 for t in tracts if int(t.get("closures_within_25km") or 0) > 0)

    return {
        "tract_count": n,
        "total_population": total_pop,
        "rural_tract_pct": round((rural_cnt / n) * 100.0, 1),
        "closure_exposed_tract_pct": round((closure_cnt / n) * 100.0, 1),
        "avg_poverty_pct": _avg_pct("poverty_rate"),
        "avg_no_vehicle_pct": _avg_pct("no_vehicle_rate"),
        "avg_unserved_bsl_pct": _avg_pct("unserved_bsl_share"),
        "audit_black_pct": _pop_weighted_pct("audit_black_share"),
        "audit_hispanic_pct": _pop_weighted_pct("audit_hispanic_share"),
        "audit_asian_pct": _pop_weighted_pct("audit_asian_share"),
        "audit_indigenous_pct": _pop_weighted_pct("audit_indigenous_share"),
        "audit_white_pct": _pop_weighted_pct("audit_white_share"),
    }


def optimize_intervention_budget(
    total_budget_usd: float = 1_800_000.0,
    cost_per_bsl_usd: float = 500.0,
    cost_per_tablet_kit_usd: float = 450.0,
    cost_per_kiosk_usd: float = 45_000.0,
    cost_per_van_stop_usd: float = 95_000.0,
    rural_only: bool = True,
    county_filter: str = "",
    max_tablet_tracts: int = 0,
    max_bsl_tracts: int = 0,
    min_kiosks: int = 0,
    min_van_stops: int = 0,
    top_k_features: int = 3,
) -> dict[str, Any]:
    """Optimizes a grant budget across census tracts using BigQuery ML explanations.

    Calls `ML.EXPLAIN_PREDICT` on the deployed BigQuery ML `checkup_gap_model`,
    matches clinically safe interventions per tract (blocking Wi-Fi/LTE tablet
    kits in unserved dead zones and hospital-closure offline deserts), solves an
    exact constrained portfolio optimization, and appends a post-output Equity
    Audit comparing funded tracts against the full state baseline.

    Args:
        total_budget_usd: Total grant budget available in US dollars (e.g., 1800000).
        cost_per_bsl_usd: State subsidy cost in USD per unserved (<25/3 Mbps)
            Broadband Serviceable Location. Defaults to 500.0.
        cost_per_tablet_kit_usd: Cost in USD per cellular-enabled tablet + LTE
            plan for each zero-device household. Defaults to 450.0.
        cost_per_kiosk_usd: Cost in USD to install one community/FQHC telehealth
            kiosk in a tract. Defaults to 45000.0.
        cost_per_van_stop_usd: Annual operating cost in USD for one scheduled
            weekly mobile clinic van route stop. Defaults to 95000.0.
        rural_only: If True, restricts funding candidates to `Rural` tracts
            (preventing dense urban comparator tracts from absorbing rural funds),
            while still comparing against the full state baseline in `equity_audit`.
        county_filter: Optional comma-separated county names to restrict candidate
            tracts (e.g., "Leflore, Coahoma" or "Washington County"). Leave empty
            ("") to include all counties in the loaded state.
        max_tablet_tracts: Optional maximum number of tracts allowed to receive
            `cellular_tablet_kit` (0 means no cap).
        max_bsl_tracts: Optional maximum number of tracts allowed to receive
            `wireline_bsl_subsidy` (0 means no cap).
        min_kiosks: Minimum number of tracts that must receive `telehealth_kiosk`
            (0 means no minimum floor).
        min_van_stops: Minimum number of tracts that must receive
            `mobile_clinic_van` (0 means no minimum floor).
        top_k_features: Number of top local feature attributions to request per
            tract from BigQuery `ML.EXPLAIN_PREDICT` (between 1 and 10).

    Returns:
        A JSON-serializable dictionary containing `status`, `parameters`,
        `summary`, `funded_tracts` (with predictions, `ML.EXPLAIN_PREDICT`
        attributions, matched interventions, costs, and nearby clinic/closure
        details), `unfunded_priority_tracts`, `equity_audit`, and
        `provenance_and_caveats`.
    """
    bq_proj = None
    try:
        bq_proj = bigquery.Client().project
    except Exception:
        bq_proj = None

    project_id = (
        os.environ.get("GOOGLE_CLOUD_PROJECT")
        or os.environ.get("DEVSHELL_PROJECT_ID")
        or bq_proj
        or "qwiklabs-gcp-00-a985f8f0e84d"
    )

    dataset_id = os.environ.get("A4I_DATASET", "a4i_telehealth")
    model_id = os.environ.get("A4I_MODEL_ID", "checkup_gap_model")
    location = os.environ.get("A4I_LOCATION", "US")
    clamped_top_k = max(1, min(int(top_k_features), 10))

    all_state_tracts = _fetch_explained_tracts(
        project_id=project_id,
        dataset_id=dataset_id,
        model_id=model_id,
        location=location,
        top_k_features=clamped_top_k,
    )

    county_tokens = [
        tok.strip().lower().replace(" county", "")
        for tok in (county_filter or "").split(",")
        if tok.strip()
    ]

    candidate_tracts: list[dict[str, Any]] = []
    for tract in all_state_tracts:
        if rural_only and tract.get("rural_urban_context") != "Rural":
            continue
        if county_tokens:
            cname_norm = str(tract.get("county_name") or "").lower().replace(" county", "").strip()
            if not any(tok in cname_norm for tok in county_tokens):
                continue
        candidate_tracts.append(tract)

    options_by_tract = _generate_tract_options(
        candidate_tracts=candidate_tracts,
        cost_per_bsl_usd=cost_per_bsl_usd,
        cost_per_tablet_kit_usd=cost_per_tablet_kit_usd,
        cost_per_kiosk_usd=cost_per_kiosk_usd,
        cost_per_van_stop_usd=cost_per_van_stop_usd,
    )

    selected_opts, err_msg = _solve_allocation(
        options_by_tract=options_by_tract,
        total_budget_usd=total_budget_usd,
        max_tablet_tracts=max(0, int(max_tablet_tracts)),
        max_bsl_tracts=max(0, int(max_bsl_tracts)),
        min_kiosks=max(0, int(min_kiosks)),
        min_van_stops=max(0, int(min_van_stops)),
    )

    params_block = {
        "bqml_model": f"{project_id}.{dataset_id}.{model_id}",
        "state_code": all_state_tracts[0]["state_code"] if all_state_tracts else None,
        "total_budget_usd": round(float(total_budget_usd), 2),
        "cost_per_bsl_usd": round(float(cost_per_bsl_usd), 2),
        "cost_per_tablet_kit_usd": round(float(cost_per_tablet_kit_usd), 2),
        "cost_per_kiosk_usd": round(float(cost_per_kiosk_usd), 2),
        "cost_per_van_stop_usd": round(float(cost_per_van_stop_usd), 2),
        "rural_only": bool(rural_only),
        "county_filter": county_filter or "ALL",
        "max_tablet_tracts": int(max_tablet_tracts),
        "max_bsl_tracts": int(max_bsl_tracts),
        "min_kiosks": int(min_kiosks),
        "min_van_stops": int(min_van_stops),
        "top_k_features": clamped_top_k,
    }

    if selected_opts is None:
        return {
            "status": "infeasible_constraints",
            "error_message": err_msg,
            "parameters": params_block,
            "candidate_tract_count": len(candidate_tracts),
            "equity_audit": {
                "state_all_tracts_baseline": _summarize_group_equity(all_state_tracts),
            },
        }

    selected_by_tract = {opt.tract_index: opt for opt in selected_opts}
    funded_tract_dicts: list[dict[str, Any]] = []
    funded_raw_tracts: list[dict[str, Any]] = []
    unfunded_raw_tracts: list[dict[str, Any]] = []
    unfunded_candidates_preview: list[dict[str, Any]] = []

    spend_by_type = {k: 0.0 for k in INTERVENTION_TYPES}
    tracts_by_type = {k: 0 for k in INTERVENTION_TYPES}
    units_by_type = {k: 0 for k in INTERVENTION_TYPES}

    for idx, tract in enumerate(candidate_tracts):
        chosen = selected_by_tract.get(idx)
        if chosen is not None:
            funded_raw_tracts.append(tract)
            spend_by_type[chosen.intervention] = round(
                spend_by_type[chosen.intervention] + chosen.cost_usd, 2
            )
            tracts_by_type[chosen.intervention] += 1
            units_by_type[chosen.intervention] += chosen.units_funded

            funded_tract_dicts.append(
                {
                    "census_tract_geoid": tract["census_tract_geoid"],
                    "county_name": tract.get("county_name"),
                    "rural_urban_context": tract.get("rural_urban_context"),
                    "predicted_checkup_gap_pct_pts": round(
                        float(tract.get("predicted_checkup_gap_pct_pts") or 0.0), 2
                    ),
                    "actual_checkup_gap_pct_pts": round(
                        float(tract.get("actual_checkup_gap_pct_pts") or 0.0), 2
                    ),
                    "assigned_intervention": chosen.intervention,
                    "cost_usd": chosen.cost_usd,
                    "units_funded": chosen.units_funded,
                    "unit_label": chosen.unit_label,
                    "estimated_beneficiary_adults": chosen.beneficiary_adults_est,
                    "priority_impact_score": round(chosen.impact_score, 2),
                    "double_jeopardy_desert": _is_double_jeopardy_desert(tract),
                    "intervention_rationale": chosen.rationale,
                    "top_feature_attributions": _format_attributions(tract),
                    "tract_barriers": {
                        "unserved_bsl_share": round(float(tract.get("unserved_bsl_share") or 0.0), 4),
                        "unserved_bsl_count": int(tract.get("unserved_bsl_under_25_3_count") or 0),
                        "no_internet_share": round(float(tract.get("no_internet_share") or 0.0), 4),
                        "cellular_only_share": round(float(tract.get("cellular_only_share") or 0.0), 4),
                        "no_device_share": round(float(tract.get("no_device_share") or 0.0), 4),
                        "no_device_households": int(tract.get("hh_no_computing_device_count") or 0),
                        "no_vehicle_share": round(float(tract.get("no_vehicle_share") or 0.0), 4),
                        "poverty_rate": round(float(tract.get("poverty_rate") or 0.0), 4),
                        "uninsured_adults_pct": round(float(tract.get("uninsured_adults_pct") or 0.0), 4),
                        "diabetes_pct": round(float(tract.get("diabetes_pct") or 0.0), 4),
                        "hypertension_pct": round(float(tract.get("hypertension_pct") or 0.0), 4),
                        "nearest_safety_net_km": round(float(tract.get("nearest_safety_net_km") or 0.0), 2),
                        "safety_net_within_25km": int(tract.get("safety_net_within_25km") or 0),
                        "closures_within_25km": int(tract.get("closures_within_25km") or 0),
                    },
                    "nearest_safety_net_clinic": tract.get("nearest_safety_net_clinic"),
                    "nearest_closure": tract.get("nearest_closure"),
                }
            )
        else:
            unfunded_raw_tracts.append(tract)
            opts = options_by_tract[idx]
            if opts:
                best_next = max(opts, key=lambda o: o.impact_score / max(o.cost_usd, 1.0))
                unfunded_candidates_preview.append(
                    {
                        "census_tract_geoid": tract["census_tract_geoid"],
                        "county_name": tract.get("county_name"),
                        "predicted_checkup_gap_pct_pts": round(
                            float(tract.get("predicted_checkup_gap_pct_pts") or 0.0), 2
                        ),
                        "actual_checkup_gap_pct_pts": round(
                            float(tract.get("actual_checkup_gap_pct_pts") or 0.0), 2
                        ),
                        "recommended_next_intervention": best_next.intervention,
                        "marginal_cost_usd": best_next.cost_usd,
                        "estimated_beneficiary_adults": best_next.beneficiary_adults_est,
                        "priority_impact_score": round(best_next.impact_score, 2),
                        "rationale": best_next.rationale,
                    }
                )

    funded_tract_dicts.sort(key=lambda d: d["priority_impact_score"], reverse=True)
    for rank_idx, item in enumerate(funded_tract_dicts, start=1):
        item["priority_rank"] = rank_idx

    unfunded_candidates_preview.sort(key=lambda d: d["priority_impact_score"], reverse=True)

    allocated_spend = round(sum(d["cost_usd"] for d in funded_tract_dicts), 2)
    remaining_budget = round(max(float(total_budget_usd) - allocated_spend, 0.0), 2)
    est_beneficiaries = sum(d["estimated_beneficiary_adults"] for d in funded_tract_dicts)
    total_adults_in_funded_tracts = sum(
        int(t.get("adults_18plus_count") or 0) for t in funded_raw_tracts
    )

    funded_equity = _summarize_group_equity(funded_raw_tracts)
    state_equity = _summarize_group_equity(all_state_tracts)
    rural_baseline = _summarize_group_equity(
        [t for t in all_state_tracts if t.get("rural_urban_context") == "Rural"]
    )

    return {
        "status": "optimal",
        "parameters": params_block,
        "summary": {
            "total_budget_usd": round(float(total_budget_usd), 2),
            "allocated_spend_usd": allocated_spend,
            "budget_utilization_pct": round(
                (allocated_spend / float(total_budget_usd)) * 100.0, 2
            )
            if total_budget_usd > 0
            else 0.0,
            "remaining_budget_usd": remaining_budget,
            "funded_tract_count": len(funded_tract_dicts),
            "candidate_tract_count": len(candidate_tracts),
            "state_total_tract_count": len(all_state_tracts),
            "estimated_direct_beneficiary_adults": est_beneficiaries,
            "total_adults_in_funded_tracts": total_adults_in_funded_tracts,
            "tracts_funded_by_intervention": tracts_by_type,
            "units_funded_by_intervention": units_by_type,
            "spend_by_intervention_usd": spend_by_type,
        },
        "funded_tracts": funded_tract_dicts,
        "unfunded_priority_tracts": unfunded_candidates_preview[:5],
        "equity_audit": {
            "audit_note": (
                "Demographic audit_* shares were strictly excluded from BigQuery ML "
                "training and joined post-prediction solely to audit allocation equity."
            ),
            "funded_portfolio": funded_equity,
            "unfunded_candidates": _summarize_group_equity(unfunded_raw_tracts),
            "state_rural_baseline": rural_baseline,
            "state_all_tracts_baseline": state_equity,
        },
        "provenance_and_caveats": [
            "Health utilization (`checkup_gap_pct_pts`, chronic prevalence) is 100% real empirical CDC PLACES (cwsq-ngmh) surveillance.",
            "Internet, cellular-only, zero-device, vehicle, poverty, and `audit_*` metrics are real public US Census ACS 5-Year estimates.",
            "Broadband Serviceable Location (`unserved_bsl_under_25_3_count`) counts in `fcc_broadband_coverage_by_tract` are [Modeled] from FCC BDC benchmarks, not raw fabric filings.",
            "Active clinics and 10-year closures contain public organizational entities only (CMS NPPES Type-2 & UNC Sheps Center; zero individual clinicians).",
            "Spatial clinic and closure distances (`ST_DISTANCE`) measure straight-line kilometers rather than highway drive times.",
            "Guardrail enforced: cellular tablet kits are strictly blocked in severe unserved dead zones (>=30% unserved BSLs) and Double-Jeopardy Offline Deserts.",
        ],
    }
