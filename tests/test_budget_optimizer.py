"""Unit, ADK declaration, and BigQuery integration tests for budget_optimizer."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from agent.budget_optimizer import (
    _build_explain_query,
    _generate_tract_options,
    _is_double_jeopardy_desert,
    _solve_allocation,
    _solve_pure_python_milp,
    optimize_intervention_budget,
)


def _sample_tracts() -> list[dict]:
    """Representative rural & urban tracts covering all 4 barrier profiles."""
    return [
        # 0: Double-Jeopardy Offline Desert (closure + high unserved + zero-vehicle)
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
        # 1: Cellular-viable, screen-deprived tract (ideal for cellular_tablet_kit)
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
        # 2: Clinic-adjacent offline hub (ideal for telehealth_kiosk)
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
        # 3: High unserved wireline tract without closure/vehicle crisis (wireline_bsl_subsidy)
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
            "no_device_share": 0.07,
            "hh_no_computing_device_count": 45,
            "no_vehicle_share": 0.03,
            "no_vehicle_rate": 0.03,
            "poverty_rate": 0.22,
            "uninsured_adults_pct": 0.12,
            "diabetes_pct": 0.15,
            "hypertension_pct": 0.41,
            "disability_pct": 0.15,
            "nearest_safety_net_km": 14.2,
            "safety_net_within_25km": 2,
            "nearest_closure_km": 42.3,
            "closures_within_25km": 0,
            "adults_18plus_count": 2300,
            "total_population": 2950,
            "total_households": 920,
            "audit_black_share": 0.65,
            "audit_hispanic_share": 0.02,
            "audit_asian_share": 0.01,
            "audit_indigenous_share": 0.00,
            "audit_white_share": 0.32,
            "nearest_safety_net_clinic": {
                "clinic_name": "Aaron E. Henry Community Health",
                "clinic_city": "Clarksdale",
                "distance_km": 14.2,
            },
            "nearest_closure": None,
        },
        # 4: Urban Comparator tract (excluded from rural funding when rural_only=True, kept in state audit)
        {
            "census_tract_geoid": "01073000100",
            "state_code": "MS",
            "county_fips": "28049",
            "county_name": "Hinds County",
            "rural_urban_context": "Urban Comparator",
            "actual_checkup_gap_pct_pts": 3.91,
            "predicted_checkup_gap_pct_pts": 1.82,
            "baseline_value": 0.0,
            "top_feature_attributions": [
                {"feature": "uninsured_adults_pct", "attribution": 0.30},
            ],
            "unserved_bsl_share": 0.08,
            "unserved_bsl_under_25_3_count": 90,
            "total_bsl_locations": 1125,
            "no_internet_share": 0.06,
            "cellular_only_share": 0.28,
            "no_device_share": 0.08,
            "hh_no_computing_device_count": 85,
            "no_vehicle_share": 0.08,
            "no_vehicle_rate": 0.08,
            "poverty_rate": 0.24,
            "uninsured_adults_pct": 0.16,
            "diabetes_pct": 0.14,
            "hypertension_pct": 0.38,
            "disability_pct": 0.14,
            "nearest_safety_net_km": 3.1,
            "safety_net_within_25km": 8,
            "nearest_closure_km": 95.0,
            "closures_within_25km": 0,
            "adults_18plus_count": 3100,
            "total_population": 4000,
            "total_households": 1400,
            "audit_black_share": 0.70,
            "audit_hispanic_share": 0.03,
            "audit_asian_share": 0.02,
            "audit_indigenous_share": 0.00,
            "audit_white_share": 0.25,
            "nearest_safety_net_clinic": None,
            "nearest_closure": None,
        },
    ]


class BudgetOptimizerTests(unittest.TestCase):
    def test_double_jeopardy_and_dead_zone_block_tablets(self) -> None:
        tracts = _sample_tracts()[:4]
        self.assertTrue(_is_double_jeopardy_desert(tracts[0]))
        self.assertFalse(_is_double_jeopardy_desert(tracts[1]))

        opts = _generate_tract_options(
            candidate_tracts=tracts,
            cost_per_bsl_usd=500.0,
            cost_per_tablet_kit_usd=450.0,
            cost_per_kiosk_usd=45_000.0,
            cost_per_van_stop_usd=95_000.0,
        )
        # Tract 0 (Double-Jeopardy) and Tract 3 (33% unserved >= 30%) must NEVER get tablets
        t0_types = {o.intervention for o in opts[0]}
        t1_types = {o.intervention for o in opts[1]}
        t3_types = {o.intervention for o in opts[3]}

        self.assertNotIn("cellular_tablet_kit", t0_types)
        self.assertIn("mobile_clinic_van", t0_types)
        self.assertIn("cellular_tablet_kit", t1_types)
        self.assertNotIn("cellular_tablet_kit", t3_types)
        self.assertIn("wireline_bsl_subsidy", t3_types)

    def test_scipy_and_pure_python_solvers_match_to_optimality(self) -> None:
        tracts = _sample_tracts()[:4]
        opts = _generate_tract_options(
            candidate_tracts=tracts,
            cost_per_bsl_usd=500.0,
            cost_per_tablet_kit_usd=450.0,
            cost_per_kiosk_usd=45_000.0,
            cost_per_van_stop_usd=95_000.0,
        )
        budget = 260_000.0
        sol_main, err = _solve_allocation(
            opts,
            total_budget_usd=budget,
            max_tablet_tracts=1,
            min_kiosks=1,
            min_van_stops=1,
        )
        self.assertIsNone(err)
        self.assertIsNotNone(sol_main)

        sol_py = _solve_pure_python_milp(
            opts,
            total_budget_usd=budget,
            max_tablet_tracts=1,
            max_bsl_tracts=0,
            min_kiosks=1,
            min_van_stops=1,
        )
        self.assertIsNotNone(sol_py)

        score_main = sum(o.impact_score for o in sol_main)
        score_py = sum(o.impact_score for o in sol_py)
        self.assertAlmostEqual(score_main, score_py, places=3)
        self.assertLessEqual(sum(o.cost_usd for o in sol_main), budget + 1e-6)

    def test_end_to_end_with_mocked_bigquery_and_infeasible_floor(self) -> None:
        with patch("agent.budget_optimizer._fetch_explained_tracts", return_value=_sample_tracts()):
            os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "qwiklabs-gcp-00-a985f8f0e84d")
            plan = optimize_intervention_budget(
                total_budget_usd=350_000.0,
                rural_only=True,
                min_kiosks=1,
                min_van_stops=1,
            )
            self.assertEqual(plan["status"], "optimal")
            self.assertEqual(plan["summary"]["candidate_tract_count"], 4)
            self.assertEqual(plan["summary"]["state_total_tract_count"], 5)
            self.assertLessEqual(plan["summary"]["allocated_spend_usd"], 350_000.0)
            # Confirm JSON-serializable for ADK tool response
            serialized = json.dumps(plan)
            self.assertIn("equity_audit", serialized)
            for t in plan["funded_tracts"]:
                self.assertEqual(len(t["census_tract_geoid"]), 11)
                self.assertEqual(t["rural_urban_context"], "Rural")

            infeasible = optimize_intervention_budget(
                total_budget_usd=50_000.0,
                min_van_stops=2,
            )
            self.assertEqual(infeasible["status"], "infeasible_constraints")
            self.assertIn("error_message", infeasible)

    def test_adk_function_tool_declaration_schema(self) -> None:
        from google.adk.tools import FunctionTool

        tool = FunctionTool(optimize_intervention_budget)
        decl = tool._get_declaration()
        self.assertEqual(decl.name, "optimize_intervention_budget")
        props = (
            decl.parameters.properties
            if decl.parameters is not None
            else decl.parameters_json_schema["properties"]
        )
        for expected_param in (
            "total_budget_usd",
            "cost_per_bsl_usd",
            "cost_per_tablet_kit_usd",
            "cost_per_kiosk_usd",
            "cost_per_van_stop_usd",
            "rural_only",
            "county_filter",
            "max_tablet_tracts",
            "min_kiosks",
            "min_van_stops",
        ):
            self.assertIn(expected_param, props)

    def test_sql_query_builder_references_ml_explain_predict(self) -> None:
        sql = _build_explain_query(
            "qwiklabs-gcp-00-a985f8f0e84d", "a4i_telehealth", "checkup_gap_model", top_k_features=4
        )
        self.assertIn("ML.EXPLAIN_PREDICT", sql)
        self.assertIn("`qwiklabs-gcp-00-a985f8f0e84d.a4i_telehealth.checkup_gap_model`", sql)
        self.assertIn("STRUCT(4 AS top_k_features)", sql)
        self.assertNotIn("@top_k", sql)


if __name__ == "__main__":
    unittest.main()
