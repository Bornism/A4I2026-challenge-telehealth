import os
import google.auth
import google.auth.transport.requests
try:
    from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
    from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
except (ImportError, ModuleNotFoundError):
    StreamableHTTPConnectionParams = None
    McpToolset = None

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "qwiklabs-gcp-00-a985f8f0e84d")
DS = f"{PROJECT}.a4i_telehealth"

READ_ONLY_TOOLS = [
    "list_dataset_ids", "get_dataset_info", "list_table_ids",
    "get_table_info", "execute_sql_readonly",
]

_creds = None

def _auth_headers(_ctx=None):
    global _creds
    if _creds is None:
        _creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    if not _creds.valid:
        _creds.refresh(google.auth.transport.requests.Request())
    return {"Authorization": f"Bearer {_creds.token}", "x-goog-user-project": PROJECT}

def bigquery_mcp_toolset():
    if McpToolset is None or StreamableHTTPConnectionParams is None:
        return None
    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="https://bigquery.googleapis.com/mcp", timeout=30.0
        ),
        header_provider=_auth_headers,
        tool_filter=READ_ONLY_TOOLS,
    )

BIGQUERY_MCP_GUIDANCE = f"""
## BigQuery MCP tools (Google-managed server)
Use them for schema questions, lookups of a tract/county/clinic/closure, and
explaining the model's main factors for one or a few specific tracts.
Project `{PROJECT}`, dataset `a4i_telehealth`. Use get_table_info if unsure of
column names. To explain a tract's checkup gap, run with execute_sql_readonly:

SELECT census_tract_geoid, ROUND(checkup_gap_pct_pts,2) AS actual_gap,
       ROUND(predicted_checkup_gap_pct_pts,2) AS predicted_gap, top_feature_attributions
FROM ML.EXPLAIN_PREDICT(
  MODEL `{DS}.checkup_gap_model`,
  (SELECT * FROM `{DS}.v_tract_training_features`
   WHERE CAST(census_tract_geoid AS STRING) = '<TRACT_ID>'),
  STRUCT(5 AS top_k_features))

Only run SELECT queries, add LIMIT 50 to table queries, and show the SQL you ran.
"""