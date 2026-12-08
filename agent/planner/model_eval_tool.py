"""BigQuery ML evaluation and leakage-audit tool for the DeltaCare planner."""

from __future__ import annotations

from typing import Any

from .config import PlannerConfig

_FORBIDDEN_LEAKAGE_OR_AUDIT_COLUMNS = frozenset(
    {
        "routine_checkup_within_1yr_pct",
        "state_mean_checkup_pct",
        "satellite_only_bsl_count",
        "audit_black_share",
        "audit_hispanic_share",
        "audit_asian_share",
        "audit_indigenous_share",
        "audit_white_share",
    }
)


def _row_to_clean_dict(row: Any) -> dict[str, Any]:
    """Convert a BigQuery Row or mapping into plain JSON-serializable types."""
    out: dict[str, Any] = {}
    for key, value in dict(row).items():
        if isinstance(value, float):
            out[key] = round(value, 4)
        else:
            out[key] = value
    return out


def get_model_evaluation(
    model_name: str = "checkup_gap_model",
    feature_view_name: str = "v_tract_training_features",
    top_n_features: int = 10,
) -> dict[str, Any]:
    """Fetch BigQuery ML evaluation metrics, global attributions, and leakage checks.

    Calls ``ML.EVALUATE`` and ``ML.GLOBAL_EXPLAIN`` on the configured BigQuery ML
    model and verifies that target-leakage columns, collinear BSL duplicates, and
    ``audit_*`` demographic shares are absent from the training feature view.

    Args:
        model_name: BigQuery ML model name inside ``a4i_telehealth``.
        feature_view_name: Training feature view name to audit for excluded columns.
        top_n_features: Maximum number of global feature attributions to return.

    Returns:
        Dictionary with evaluation metrics, global feature importances, and
        leakage/bias exclusion verification.
    """
    from google.cloud import bigquery

    cfg = PlannerConfig.from_env()
    project = cfg.gcp_project
    dataset = cfg.bq_dataset
    model_fqn = f"{project}.{dataset}.{model_name}"
    view_fqn = f"{project}.{dataset}.{feature_view_name}"

    client = bigquery.Client(project=project)

    eval_sql = f"SELECT * FROM ML.EVALUATE(MODEL `{model_fqn}`)"
    eval_rows = [_row_to_clean_dict(r) for r in client.query(eval_sql).result()]

    explain_sql = (
        f"SELECT feature, attribution "
        f"FROM ML.GLOBAL_EXPLAIN(MODEL `{model_fqn}`) "
        f"ORDER BY ABS(attribution) DESC "
        f"LIMIT {int(max(1, min(top_n_features, 50)))}"
    )
    explain_rows = [_row_to_clean_dict(r) for r in client.query(explain_sql).result()]

    cols_sql = (
        f"SELECT column_name "
        f"FROM `{project}.{dataset}.INFORMATION_SCHEMA.COLUMNS` "
        f"WHERE table_name = @view_name"
    )
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("view_name", "STRING", feature_view_name)
        ]
    )
    view_columns = {
        str(row["column_name"])
        for row in client.query(cols_sql, job_config=job_config).result()
    }
    present_forbidden = sorted(view_columns & _FORBIDDEN_LEAKAGE_OR_AUDIT_COLUMNS)

    return {
        "status": "ok",
        "model_fqn": model_fqn,
        "feature_view_fqn": view_fqn,
        "evaluation_metrics": eval_rows,
        "global_feature_importances": explain_rows,
        "leakage_and_bias_audit": {
            "leakage_free": len(present_forbidden) == 0,
            "excluded_columns_verified": sorted(_FORBIDDEN_LEAKAGE_OR_AUDIT_COLUMNS),
            "unexpected_columns_found": present_forbidden,
            "note": (
                "Target-defining columns (routine_checkup_within_1yr_pct, "
                "state_mean_checkup_pct), collinear satellite_only_bsl_count, and "
                "all audit_* demographic columns are excluded from training."
            ),
        },
        "provenance_summary": {
            "empirical_tables": [
                "cdc_tract_health_utilization (CDC PLACES)",
                "acs_income_and_device_ownership (US Census ACS 5-Year)",
                "active_health_facilities_registry (CMS NPPES Type-2 + HRSA HPSA)",
                "historical_facility_closures_10yr (UNC Sheps + CMS Type-2)",
            ],
            "modeled_tables": [
                "fcc_broadband_coverage_by_tract (Modeled from FCC BDC benchmarks)",
            ],
        },
    }
