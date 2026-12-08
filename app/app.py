import os
import streamlit as st
import pandas as pd
import pydeck as pdk

from mock_data import get_tracts_df, get_closures_df, get_safety_nets_df

# Page configuration
st.set_page_config(
    page_title="DeltaCare: MS Facility Closure Triage",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load data
tracts_df = get_tracts_df()
closures_df = get_closures_df()
safety_nets_df = get_safety_nets_df()

# Color mapping for interventions (RGBA)
INTERVENTION_COLORS = {
    "Mobile Health Clinic Van": [234, 88, 12, 210],       # Orange
    "Fixed Telehealth Kiosk": [37, 99, 235, 210],         # Blue
    "Cellular Tablet Lending Kit": [147, 51, 234, 210],   # Purple
    "Wireline Broadband Subsidy": [13, 148, 136, 210],    # Teal
}

# --- SIDEBAR: CONTROLS & SCENARIO SIMULATOR ---
with st.sidebar:
    st.header("⚙️ Scenario Controls")
    st.markdown("**State:** Mississippi (`MS`, FIPS `28`)")
    
    # County Filter
    all_counties = sorted(tracts_df["county_name"].unique())
    selected_counties = st.multiselect(
        "Filter by County",
        options=all_counties,
        default=all_counties,
        help="Delta target counties + Hinds urban comparator"
    )
    
    # Closure Impact Radius Slider
    st.subheader("🏥 Closure Impact Threshold")
    closure_radius_km = st.slider(
        "Max Distance to Closed Facility (km)",
        min_value=5,
        max_value=35,
        value=25,
        step=5,
        help="Identifies tracts situated within the shock zone of a closed hospital or clinic."
    )
    
    # Intervention Type Filter
    all_interventions = list(INTERVENTION_COLORS.keys())
    selected_interventions = st.multiselect(
        "Intervention Types",
        options=all_interventions,
        default=all_interventions
    )
    
    st.divider()
    
    # Grant Budget Simulator
    st.subheader("💰 Grant Budget Simulator")
    total_budget = st.number_input(
        "Total Available Budget ($)",
        min_value=100000,
        max_value=10000000,
        value=1800000,
        step=50000,
        help="Simulate allocating regional digital-equity and rural-health grant dollars."
    )
    
    with st.expander("Unit Cost Assumptions", expanded=False):
        cost_van = st.number_input("Mobile Health Van ($/unit)", value=250000, step=25000)
        cost_kiosk = st.number_input("Telehealth Kiosk ($/site)", value=50000, step=5000)
        cost_tablet = st.number_input("Cellular Tablet Kit ($/kit)", value=1000, step=100)
        cost_wireline = st.number_input("Broadband Subsidy ($/tract)", value=50000, step=5000)

    UNIT_COSTS = {
        "Mobile Health Clinic Van": cost_van,
        "Fixed Telehealth Kiosk": cost_kiosk,
        "Cellular Tablet Lending Kit": cost_tablet * 25,  # e.g., 25-pack per tract
        "Wireline Broadband Subsidy": cost_wireline,
    }

# --- FILTERING LOGIC ---
filtered_tracts = tracts_df[
    (tracts_df["county_name"].isin(selected_counties)) &
    (tracts_df["assigned_intervention"].isin(selected_interventions)) &
    (tracts_df["nearest_closure_km"] <= closure_radius_km)
].copy()

# Add color RGBA column for Pydeck
filtered_tracts["color"] = filtered_tracts["assigned_intervention"].map(INTERVENTION_COLORS)
filtered_tracts["radius"] = filtered_tracts["predicted_checkup_gap_pct_pts"] * 300

# Budget calculations
total_allocated = sum(
    UNIT_COSTS.get(row["assigned_intervention"], 0)
    for _, row in filtered_tracts.iterrows()
)
remaining_budget = total_budget - total_allocated
budget_pct = (total_allocated / total_budget) * 100 if total_budget > 0 else 0

# --- MAIN CONTENT AREA ---
st.title("🏥 DeltaCare: Mississippi Facility Closure Triage")
st.caption("A4I 2026 Telehealth Challenge | Spatial Triage & Budget Allocation Simulation")

# KPI Summary Row
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric(
        label="Prioritized Tracts",
        value=f"{len(filtered_tracts)} of {len(tracts_df)}",
        help="Tracts meeting current county, distance, and intervention filters"
    )
with kpi2:
    double_jeopardy_count = len(filtered_tracts[filtered_tracts["assigned_intervention"] == "Mobile Health Clinic Van"])
    st.metric(
        label="🚐 Double-Jeopardy Deserts",
        value=double_jeopardy_count,
        delta="Requires Mobile Vans" if double_jeopardy_count > 0 else "None",
        delta_color="off"
    )
with kpi3:
    st.metric(
        label="Closure Zone Radius",
        value=f"≤ {closure_radius_km} km",
        help="Evaluating tracts within proximity of 18 historical Mississippi closures"
    )
with kpi4:
    delta_label = f"{budget_pct:.1f}% of grant"
    st.metric(
        label="Remaining Budget",
        value=f"${remaining_budget:,.0f}",
        delta=delta_label,
        delta_color="normal" if remaining_budget >= 0 else "inverse"
    )

st.markdown("---")

# --- SPATIAL PYDECK MAP ---
st.subheader("🗺️ Spatial Triage & Facility Closure Shock Map")

# Pydeck Layers
# Layer 1: Closed facilities (Red pins with halo)
closure_layer = pdk.Layer(
    "ScatterplotLayer",
    data=closures_df,
    get_position=["lon", "lat"],
    get_radius=2200,
    get_fill_color=[220, 38, 38, 220],  # Bright red
    get_line_color=[255, 255, 255],
    line_width_min_pixels=1.5,
    pickable=True,
    auto_highlight=True,
)

# Layer 2: Dynamic Closure Impact Buffers
closure_buffer_layer = pdk.Layer(
    "ScatterplotLayer",
    data=closures_df,
    get_position=["lon", "lat"],
    get_radius=closure_radius_km * 1000,
    get_fill_color=[239, 68, 68, 18],   # Semi-transparent red wash
    get_line_color=[239, 68, 68, 80],
    line_width_min_pixels=1,
    pickable=False,
)

# Layer 3: Active Safety Net Clinics (Green pins)
safety_net_layer = pdk.Layer(
    "ScatterplotLayer",
    data=safety_nets_df,
    get_position=["lon", "lat"],
    get_radius=1800,
    get_fill_color=[34, 197, 94, 220],  # Vibrant Green
    get_line_color=[255, 255, 255],
    line_width_min_pixels=1.5,
    pickable=True,
    auto_highlight=True,
)

# Layer 4: Filtered Census Tracts
tract_layer = pdk.Layer(
    "ScatterplotLayer",
    data=filtered_tracts,
    get_position=["lon", "lat"],
    get_radius="radius",
    get_fill_color="color",
    get_line_color=[255, 255, 255],
    line_width_min_pixels=1,
    pickable=True,
    auto_highlight=True,
)

# Mississippi Delta Viewport
initial_view_state = pdk.ViewState(
    latitude=33.50,
    longitude=-90.55,
    zoom=7.8,
    pitch=25,
)

# Custom Tooltip
tooltip = {
    "html": """
    <div style="font-family: sans-serif; font-size: 12px; padding: 4px;">
        <b>{name}</b>
        <b>Tract:</b> {census_tract_geoid}<br/>
        <b>County:</b> {county_name} ({rural_urban})<br/>
        <b>Predicted Gap:</b> +{predicted_checkup_gap_pct_pts}% pts<br/>
        <b>Nearest Closure:</b> {nearest_closure_km} km<br/>
        <b>Intervention:</b> {assigned_intervention}<br/>
        <b>Rationale:</b> {triage_reason}
    </div>
    """,
    "style": {
        "backgroundColor": "#1e293b",
        "color": "#f8fafc",
        "borderRadius": "6px",
        "boxShadow": "0 4px 6px -1px rgba(0,0,0,0.3)"
    }
}

r = pdk.Deck(
    layers=[closure_buffer_layer, closure_layer, safety_net_layer, tract_layer],
    initial_view_state=initial_view_state,
    tooltip=tooltip,
    map_provider="carto",
    map_style=pdk.map_styles.CARTO_ROAD,
)

st.pydeck_chart(r)

# Map Legend
st.markdown("""
<div style="display: flex; gap: 20px; flex-wrap: wrap; background-color: #f1f5f9; padding: 10px 16px; border-radius: 8px; font-size: 13px;">
    <span>🔴 <b>Closed Facility (10-Yr)</b></span>
    <span>🟢 <b>Active Safety-Net (FQHC)</b></span>
    <span style="color: #ea580c;">🟧 <b>Mobile Health Clinic Van</b></span>
    <span style="color: #2563eb;">🟦 <b>Fixed Telehealth Kiosk</b></span>
    <span style="color: #9333ea;">🟪 <b>Cellular Tablet Lending Kit</b></span>
    <span style="color: #0d9488;">🟩 <b>Wireline Broadband Subsidy</b></span>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# --- INSPECTION TABLE ---
st.subheader("📋 Prioritized Census Tracts & Attributions")
if not filtered_tracts.empty:
    display_df = filtered_tracts[[
        "census_tract_geoid", "county_name", "rural_urban",
        "predicted_checkup_gap_pct_pts", "nearest_closure_km",
        "assigned_intervention", "triage_reason", "top_drivers"
    ]].rename(columns={
        "census_tract_geoid": "Tract GEOID",
        "county_name": "County",
        "rural_urban": "Context",
        "predicted_checkup_gap_pct_pts": "Predicted Gap (pts)",
        "nearest_closure_km": "Closure Dist (km)",
        "assigned_intervention": "Assigned Intervention",
        "triage_reason": "Triage Rationale",
        "top_drivers": "Top ML Drivers (ML.EXPLAIN_PREDICT)"
    })
    
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Predicted Gap (pts)": st.column_config.ProgressColumn(
                "Predicted Gap (pts)",
                format="+%.1f pts",
                min_value=0.0,
                max_value=6.0,
            ),
            "Closure Dist (km)": st.column_config.NumberColumn(
                "Closure Dist (km)",
                format="%.1f km",
            ),
        }
    )
else:
    st.warning("No tracts match the selected filter combination. Adjust the sidebar sliders or filters above.")
