import os
import streamlit as st
import pandas as pd
from google.cloud import bigquery

# Page config
st.set_page_config(
    page_title="DeltaCare: MS Facility Closure Triage",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom header styling
st.title("🏥 DeltaCare: Mississippi Facility Closure Triage")
st.caption("A4I 2026 Telehealth Challenge | Cloud Run Hosted Service")

# Sidebar
with st.sidebar:
    st.header("📍 Focus: Mississippi (MS)")
    st.markdown("""
    **Track:** 🏥 After a facility closure  
    **Target Area:** Mississippi Delta & Hinds  
    **Counties:** Leflore, Coahoma, Bolivar, Washington, Sunflower + *Hinds*  
    **Closures Tracked:** 18 rural hospitals & clinics (10-yr)
    """)
    st.divider()
    
    st.subheader("Cloud Run Environment")
    gcp_project = os.environ.get("GOOGLE_CLOUD_PROJECT", os.environ.get("GCP_PROJECT", "qwiklabs-gcp-00-a985f8f0e84d"))
    port = os.environ.get("PORT", "8080")
    st.code(f"Project: {gcp_project}\nPort: {port}", language="yaml")
    
    st.divider()
    st.info("System Status: Online & Ready for ADK + BigQuery ML integration.")

# Main content overview
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(label="Target State", value="Mississippi (28)")
with col2:
    st.metric(label="Census Tracts", value="65", help="47 Rural + 18 Urban comparator tracts")
with col3:
    st.metric(label="10-Yr Closures", value="18", delta="High Risk", delta_color="inverse")
with col4:
    st.metric(label="Safety-Net Clinics", value="54", help="Statutory FQHCs / RHCs")

st.markdown("---")

# Service Health & Connectivity Check
st.subheader("🔌 Service Connectivity & Health Check")

tab1, tab2, tab3 = st.tabs(["BigQuery Connection", "Triage Scenario Preview", "Architecture Overview"])

with tab1:
    st.write("Checking connection to BigQuery dataset `a4i_telehealth`...")
    try:
        client = bigquery.Client(project=gcp_project)
        dataset_ref = f"{gcp_project}.a4i_telehealth"
        tables = list(client.list_tables(dataset_ref))
        if tables:
            st.success(f"Connected to BigQuery dataset `{dataset_ref}`! Found {len(tables)} tables.")
            table_names = [t.table_id for t in tables]
            st.json(table_names)
        else:
            st.info(f"Connected to BigQuery, but dataset `{dataset_ref}` has no tables yet. Run `bash scripts/load.sh MS` to populate.")
    except Exception as e:
        st.warning(f"BigQuery notice: {e}")
        st.caption("Once data is loaded into `a4i_telehealth`, the tables and BQML models will automatically appear here.")

with tab2:
    st.write("### 🧭 Facility Closure Triage Matrix Preview")
    st.markdown("""
    When a rural facility closes, nearby tracts face **Double Jeopardy** if physical care is lost and digital access is broken.
    
    | Triage Tier | Condition | Recommended Intervention |
    |---|---|---|
    | 🚐 **Tier 1: High Double-Jeopardy** | High checkup gap + Unserved BSL + Low vehicle ownership | **Mobile Health Clinic Van** |
    | 🏛️ **Tier 2: Community Anchor** | High checkup gap + Close to FQHC/Public Library | **Fixed Telehealth Kiosk** |
    | 📱 **Tier 3: Device Gap** | Cellular coverage present + High `no_device_share` | **Cellular Tablet Lending Kit** |
    | 🌐 **Tier 4: Infrastructure Desert** | Unserved wireline broadband (`<25/3 Mbps`) | **Broadband Infrastructure Subsidy** |
    """)

with tab3:
    st.write("### 🏗️ Live Cloud Run Architecture")
    st.markdown("""
    * **Frontend & Dashboards:** Streamlit (Python) on Google Cloud Run
    * **Agent Framework:** ADK (Agent Development Kit) in Python
    * **Model Inference & Drivers:** BigQuery ML (`ML.EXPLAIN_PREDICT` on `checkup_gap_model`)
    * **Spatial Analysis:** BigQuery Native GIS (`ST_DISTANCE` from 18 Mississippi closure centroids)
    """)

st.markdown("---")
st.subheader("💬 ADK Planning Agent (Live Preview)")
user_query = st.chat_input("Ask a planning question (e.g., 'Which Sunflower County tracts need a mobile van?')")
if user_query:
    with st.chat_message("user"):
        st.write(user_query)
    with st.chat_message("assistant"):
        st.write(f"**Hello from Cloud Run!** Received query: *\"{user_query}\"*. The ADK agent integration with BigQuery ML `ML.EXPLAIN_PREDICT` will plug in here next.")
