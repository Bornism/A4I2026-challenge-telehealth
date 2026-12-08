"""
Unit tests for data_client data loading and fallback mechanisms.
"""
import unittest
import pandas as pd
from app import data_client


class TestDataClient(unittest.TestCase):
    def test_get_data_source_status(self):
        status = data_client.get_data_source_status()
        self.assertIn("is_live", status)
        self.assertIn("source", status)

    def test_get_tracts_df_schema(self):
        df = data_client.get_tracts_df()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertFalse(df.empty)
        required_cols = [
            "census_tract_geoid", "county_name", "rural_urban_context",
            "lat", "lon", "predicted_checkup_gap_pct_pts",
            "assigned_intervention", "triage_reason", "top_drivers"
        ]
        for col in required_cols:
            self.assertIn(col, df.columns, f"Missing required column: {col}")

    def test_get_closures_df_schema(self):
        df = data_client.get_closures_df()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertFalse(df.empty)
        for col in ["name", "lat", "lon"]:
            self.assertIn(col, df.columns)

    def test_get_safety_nets_df_schema(self):
        df = data_client.get_safety_nets_df()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertFalse(df.empty)
        for col in ["name", "lat", "lon"]:
            self.assertIn(col, df.columns)

    def test_get_model_evaluation_metrics(self):
        metrics = data_client.get_model_evaluation_metrics()
        self.assertIn("r2_score", metrics)
        self.assertIn("mean_absolute_error", metrics)
        self.assertIn("root_mean_squared_error", metrics)
        self.assertGreater(metrics["r2_score"], 0.0)

    def test_get_model_weights_df(self):
        weights = data_client.get_model_weights_df()
        self.assertIsInstance(weights, pd.DataFrame)
        self.assertFalse(weights.empty)
        for col in ["feature", "coefficient", "impact_direction"]:
            self.assertIn(col, weights.columns)


if __name__ == "__main__":
    unittest.main()
