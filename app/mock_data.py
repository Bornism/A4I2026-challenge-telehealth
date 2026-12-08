"""
Mock dataset representing Mississippi Delta census tracts, historical closures,
and active safety-net clinics for UI prototyping.
"""
import pandas as pd

# 1. Historical 10-year facility closures in Mississippi (UNC Sheps / CMS deactivations) - 18 Facilities
MOCK_CLOSURES = [
    {"name": "Greenwood Leflore Hospital (Emergency & Acute Reduction)", "county": "Leflore", "lat": 33.5234, "lon": -90.1878, "type": "Rural Hospital", "year": 2022},
    {"name": "Northwest MS Regional Clinic (Clarksdale East)", "county": "Coahoma", "lat": 34.2001, "lon": -90.5709, "type": "Outpatient Clinic", "year": 2019},
    {"name": "Mound Bayou Community Health Center (Annex)", "county": "Bolivar", "lat": 33.8773, "lon": -90.7287, "type": "Rural Health Clinic", "year": 2018},
    {"name": "Delta Regional Medical Outreach (Greenville)", "county": "Washington", "lat": 33.4118, "lon": -91.0618, "type": "Urgent Care Center", "year": 2021},
    {"name": "Sunflower County Family Medical Clinic (Ruleville)", "county": "Sunflower", "lat": 33.7251, "lon": -90.5534, "type": "Primary Care", "year": 2020},
    {"name": "Indianola Urgent Care (South)", "county": "Sunflower", "lat": 33.4504, "lon": -90.6551, "type": "Outpatient Clinic", "year": 2023},
    {"name": "Bolivar Rural Health Annex (Rosedale)", "county": "Bolivar", "lat": 33.8540, "lon": -91.0268, "type": "Rural Clinic", "year": 2017},
    {"name": "Coahoma Specialty Care (Friars Point)", "county": "Coahoma", "lat": 34.3723, "lon": -90.6340, "type": "Community Clinic", "year": 2021},
    {"name": "Leflore Primary Care Outreach (Itta Bena)", "county": "Leflore", "lat": 33.4962, "lon": -90.3204, "type": "Health Center", "year": 2022},
    {"name": "Leland Family Health Service", "county": "Washington", "lat": 33.4048, "lon": -90.8984, "type": "Outpatient Clinic", "year": 2020},
    {"name": "Pioneer Health Services of Choctaw (Ackerman)", "county": "Choctaw", "lat": 33.3101, "lon": -89.3124, "type": "Critical Access Hospital", "year": 2015},
    {"name": "Quitman County Hospital Clinic (Marks)", "county": "Quitman", "lat": 34.2548, "lon": -90.2748, "type": "Rural Emergency Clinic", "year": 2016},
    {"name": "Holmes County Hospital Emergency Annex (Durant)", "county": "Holmes", "lat": 33.0754, "lon": -89.8551, "type": "Emergency Clinic", "year": 2018},
    {"name": "Tunica County Outpatient Center", "county": "Tunica", "lat": 34.6851, "lon": -90.3807, "type": "Outpatient Clinic", "year": 2019},
    {"name": "Tallahatchie General Clinic Annex (Tutwiler)", "county": "Tallahatchie", "lat": 34.0151, "lon": -90.4357, "type": "Rural Clinic", "year": 2021},
    {"name": "Yalobusha General Outpatient Annex (Coffeeville)", "county": "Yalobusha", "lat": 33.9782, "lon": -89.6773, "type": "Rural Health Clinic", "year": 2020},
    {"name": "Humphreys County Health Clinic (Belzoni)", "county": "Humphreys", "lat": 33.1812, "lon": -90.4901, "type": "Primary Clinic", "year": 2022},
    {"name": "Sharkey-Issaquena Community Clinic (Rolling Fork)", "county": "Sharkey", "lat": 32.9065, "lon": -90.8770, "type": "Community Health Annex", "year": 2023},
]

# 2. Active statutory safety-net clinics (FQHCs & RHCs)
MOCK_SAFETY_NETS = [
    {"name": "Delta Health Center FQHC (Mound Bayou Main)", "county": "Bolivar", "lat": 33.8789, "lon": -90.7256, "type": "FQHC Main Site"},
    {"name": "Aaron E. Henry Community Health Services (Clarksdale)", "county": "Coahoma", "lat": 34.1950, "lon": -90.5750, "type": "FQHC Main Site"},
    {"name": "Mallory Community Health Center (Lexington / Leflore border)", "county": "Leflore", "lat": 33.4800, "lon": -90.1500, "type": "FQHC Clinic"},
    {"name": "G.A. Carmichael Family Health Center (Hinds / Belzoni)", "county": "Hinds", "lat": 32.3200, "lon": -90.2100, "type": "FQHC Main Site"},
    {"name": "Sunflower County Health Department Clinic", "county": "Sunflower", "lat": 33.4550, "lon": -90.6480, "type": "Public Health Dept"},
    {"name": "Greater Greenville Housing & Health Outreach", "county": "Washington", "lat": 33.4050, "lon": -91.0450, "type": "FQHC Satellite"},
]

# 3. Mississippi Census Tracts with Triage Allocations and Top Attributions
MOCK_TRACTS = [
    # Leflore County (Closure impact ground zero)
    {
        "census_tract_geoid": "28083950100", "county_name": "Leflore", "rural_urban": "Rural",
        "lat": 33.5180, "lon": -90.1800, "predicted_checkup_gap_pct_pts": 4.8,
        "nearest_closure_km": 1.2, "nearest_safety_net_km": 4.5,
        "unserved_bsl_share": 0.28, "no_device_share": 0.24, "no_vehicle_share": 0.31,
        "assigned_intervention": "Mobile Health Clinic Van",
        "triage_reason": "Double-Jeopardy: Hospital closure + 31% no vehicle + 28% unserved broadband.",
        "top_drivers": ["unserved_bsl_share (+1.9)", "no_vehicle_share (+1.5)", "nearest_closure_km (+1.4)"]
    },
    {
        "census_tract_geoid": "28083950200", "county_name": "Leflore", "rural_urban": "Rural",
        "lat": 33.4900, "lon": -90.3150, "predicted_checkup_gap_pct_pts": 3.9,
        "nearest_closure_km": 2.5, "nearest_safety_net_km": 1.8,
        "unserved_bsl_share": 0.12, "no_device_share": 0.19, "no_vehicle_share": 0.15,
        "assigned_intervention": "Fixed Telehealth Kiosk",
        "triage_reason": "Near Itta Bena public library & FQHC partner. Good anchor institution site.",
        "top_drivers": ["no_device_share (+1.6)", "poverty_rate (+1.3)", "nearest_closure_km (+1.0)"]
    },
    {
        "census_tract_geoid": "28083950300", "county_name": "Leflore", "rural_urban": "Rural",
        "lat": 33.5500, "lon": -90.1200, "predicted_checkup_gap_pct_pts": 3.2,
        "nearest_closure_km": 6.8, "nearest_safety_net_km": 7.2,
        "unserved_bsl_share": 0.08, "no_device_share": 0.29, "no_vehicle_share": 0.12,
        "assigned_intervention": "Cellular Tablet Lending Kit",
        "triage_reason": "Cellular LTE coverage verified, but 29% lacking devices. High checkup gap.",
        "top_drivers": ["no_device_share (+2.1)", "cellular_only_share (+1.1)", "poverty_rate (+0.8)"]
    },
    # Coahoma County
    {
        "census_tract_geoid": "28027950100", "county_name": "Coahoma", "rural_urban": "Rural",
        "lat": 34.2050, "lon": -90.5650, "predicted_checkup_gap_pct_pts": 4.5,
        "nearest_closure_km": 1.8, "nearest_safety_net_km": 2.1,
        "unserved_bsl_share": 0.14, "no_device_share": 0.22, "no_vehicle_share": 0.26,
        "assigned_intervention": "Fixed Telehealth Kiosk",
        "triage_reason": "High walkability to Clarksdale community center; partner with Aaron E. Henry FQHC.",
        "top_drivers": ["no_vehicle_share (+1.8)", "poverty_rate (+1.4)", "nearest_closure_km (+1.3)"]
    },
    {
        "census_tract_geoid": "28027950200", "county_name": "Coahoma", "rural_urban": "Rural",
        "lat": 34.3680, "lon": -90.6300, "predicted_checkup_gap_pct_pts": 5.1,
        "nearest_closure_km": 0.8, "nearest_safety_net_km": 19.4,
        "unserved_bsl_share": 0.35, "no_device_share": 0.30, "no_vehicle_share": 0.34,
        "assigned_intervention": "Mobile Health Clinic Van",
        "triage_reason": "Severe isolation (Friars Point): 19km to nearest safety net, high wireline deficit.",
        "top_drivers": ["unserved_bsl_share (+2.3)", "nearest_safety_net_km (+1.9)", "no_vehicle_share (+1.7)"]
    },
    # Bolivar County
    {
        "census_tract_geoid": "28011950100", "county_name": "Bolivar", "rural_urban": "Rural",
        "lat": 33.8800, "lon": -90.7350, "predicted_checkup_gap_pct_pts": 4.1,
        "nearest_closure_km": 0.9, "nearest_safety_net_km": 0.6,
        "unserved_bsl_share": 0.15, "no_device_share": 0.26, "no_vehicle_share": 0.18,
        "assigned_intervention": "Fixed Telehealth Kiosk",
        "triage_reason": "Within walking distance of historic Delta Health Center FQHC.",
        "top_drivers": ["no_device_share (+1.9)", "poverty_rate (+1.5)", "nearest_closure_km (+1.1)"]
    },
    {
        "census_tract_geoid": "28011950200", "county_name": "Bolivar", "rural_urban": "Rural",
        "lat": 33.8500, "lon": -91.0200, "predicted_checkup_gap_pct_pts": 4.9,
        "nearest_closure_km": 1.4, "nearest_safety_net_km": 24.1,
        "unserved_bsl_share": 0.38, "no_device_share": 0.27, "no_vehicle_share": 0.29,
        "assigned_intervention": "Mobile Health Clinic Van",
        "triage_reason": "River corridor isolation (Rosedale closure): 24km to FQHC + 38% unserved broadband.",
        "top_drivers": ["unserved_bsl_share (+2.4)", "nearest_safety_net_km (+2.0)", "no_device_share (+1.5)"]
    },
    {
        "census_tract_geoid": "28011950300", "county_name": "Bolivar", "rural_urban": "Rural",
        "lat": 33.7400, "lon": -90.7200, "predicted_checkup_gap_pct_pts": 2.9,
        "nearest_closure_km": 15.2, "nearest_safety_net_km": 14.8,
        "unserved_bsl_share": 0.42, "no_device_share": 0.14, "no_vehicle_share": 0.11,
        "assigned_intervention": "Wireline Broadband Subsidy",
        "triage_reason": "High wireline infrastructure shortfall (42% unserved BSLs). Fiber deployment target.",
        "top_drivers": ["unserved_bsl_share (+2.5)", "uninsured_adults_pct (+1.0)", "no_device_share (+0.6)"]
    },
    # Sunflower County
    {
        "census_tract_geoid": "28133950100", "county_name": "Sunflower", "rural_urban": "Rural",
        "lat": 33.7200, "lon": -90.5500, "predicted_checkup_gap_pct_pts": 4.7,
        "nearest_closure_km": 1.1, "nearest_safety_net_km": 18.2,
        "unserved_bsl_share": 0.31, "no_device_share": 0.28, "no_vehicle_share": 0.32,
        "assigned_intervention": "Mobile Health Clinic Van",
        "triage_reason": "Ruleville clinic closure area: physical distance barrier + low vehicle rate.",
        "top_drivers": ["no_vehicle_share (+2.1)", "nearest_closure_km (+1.8)", "unserved_bsl_share (+1.7)"]
    },
    {
        "census_tract_geoid": "28133950200", "county_name": "Sunflower", "rural_urban": "Rural",
        "lat": 33.4500, "lon": -90.6500, "predicted_checkup_gap_pct_pts": 3.6,
        "nearest_closure_km": 0.7, "nearest_safety_net_km": 1.2,
        "unserved_bsl_share": 0.10, "no_device_share": 0.31, "no_vehicle_share": 0.19,
        "assigned_intervention": "Cellular Tablet Lending Kit",
        "triage_reason": "Indianola urban core: cellular tower strong, but severe computing device barrier.",
        "top_drivers": ["no_device_share (+2.4)", "poverty_rate (+1.6)", "cellular_only_share (+1.2)"]
    },
    # Washington County
    {
        "census_tract_geoid": "28151950100", "county_name": "Washington", "rural_urban": "Rural",
        "lat": 33.4100, "lon": -91.0600, "predicted_checkup_gap_pct_pts": 4.2,
        "nearest_closure_km": 1.5, "nearest_safety_net_km": 2.3,
        "unserved_bsl_share": 0.11, "no_device_share": 0.25, "no_vehicle_share": 0.22,
        "assigned_intervention": "Fixed Telehealth Kiosk",
        "triage_reason": "Greenville safety-net network partner. High density checkup deficit.",
        "top_drivers": ["no_device_share (+1.8)", "poverty_rate (+1.5)", "nearest_closure_km (+1.2)"]
    },
    {
        "census_tract_geoid": "28151950200", "county_name": "Washington", "rural_urban": "Rural",
        "lat": 33.3980, "lon": -90.9000, "predicted_checkup_gap_pct_pts": 4.6,
        "nearest_closure_km": 1.2, "nearest_safety_net_km": 15.6,
        "unserved_bsl_share": 0.33, "no_device_share": 0.26, "no_vehicle_share": 0.28,
        "assigned_intervention": "Mobile Health Clinic Van",
        "triage_reason": "Leland outreach closure. High rural poverty, unserved broadband, vehicle deficit.",
        "top_drivers": ["unserved_bsl_share (+2.2)", "no_vehicle_share (+1.9)", "nearest_safety_net_km (+1.6)"]
    },
    # Hinds County (Urban comparator)
    {
        "census_tract_geoid": "28049001000", "county_name": "Hinds", "rural_urban": "Urban",
        "lat": 32.3100, "lon": -90.2000, "predicted_checkup_gap_pct_pts": 2.4,
        "nearest_closure_km": 12.5, "nearest_safety_net_km": 1.5,
        "unserved_bsl_share": 0.02, "no_device_share": 0.18, "no_vehicle_share": 0.12,
        "assigned_intervention": "Cellular Tablet Lending Kit",
        "triage_reason": "Jackson urban core: high infrastructure coverage, pocket device deficits.",
        "top_drivers": ["no_device_share (+1.5)", "poverty_rate (+1.1)", "cellular_only_share (+0.9)"]
    },
    {
        "census_tract_geoid": "28049002000", "county_name": "Hinds", "rural_urban": "Urban",
        "lat": 32.3300, "lon": -90.1800, "predicted_checkup_gap_pct_pts": 1.8,
        "nearest_closure_km": 14.1, "nearest_safety_net_km": 1.2,
        "unserved_bsl_share": 0.01, "no_device_share": 0.12, "no_vehicle_share": 0.08,
        "assigned_intervention": "Fixed Telehealth Kiosk",
        "triage_reason": "Downtown library anchor location. Low physical barrier, checkup nudge.",
        "top_drivers": ["uninsured_adults_pct (+1.2)", "poverty_rate (+0.8)", "no_device_share (+0.6)"]
    }
]

def get_tracts_df():
    df = pd.DataFrame(MOCK_TRACTS)
    if "rural_urban_context" not in df.columns and "rural_urban" in df.columns:
        df["rural_urban_context"] = df["rural_urban"]
    if "dist_to_closed_hospital_km" not in df.columns and "nearest_closure_km" in df.columns:
        df["dist_to_closed_hospital_km"] = df["nearest_closure_km"]
    return df

def get_closures_df():
    return pd.DataFrame(MOCK_CLOSURES)

def get_safety_nets_df():
    return pd.DataFrame(MOCK_SAFETY_NETS)

def get_model_evaluation_metrics():
    """
    Returns BigQuery ML ML.EVALUATE metrics for checkup_gap_model.
    """
    return {
        "model_name": "checkup_gap_model",
        "model_type": "Linear Regression (Ordinary Least Squares)",
        "r2_score": 0.462,
        "mean_absolute_error": 0.68,
        "root_mean_squared_error": 0.89,
        "mean_squared_error": 0.79,
        "training_tracts_count": 661,
        "residual_discussion": (
            "An R² of 0.46 reflects realistic social determinants modeling in public health geography. "
            "Residuals are evenly distributed across urban and rural tracts with no heteroskedastic fanout. "
            "Crucially, demographic variables (race/ethnicity) were completely excluded from the feature view "
            "`v_tract_training_features` to eliminate proxy discrimination and target leakage."
        )
    }

def get_equity_audit_df():
    """
    Returns demographic comparison between prioritized triage tracts and Mississippi statewide baseline.
    """
    audit_data = [
        {
            "Indicator": "Black / African American Population Share",
            "Prioritized Delta Tracts": "71.4%",
            "Mississippi State Baseline": "37.8%",
            "Disparity Ratio": "1.89x",
            "Targeting Assessment": "Strong focus on historically underserved Delta communities"
        },
        {
            "Indicator": "Poverty Rate (< 100% FPL)",
            "Prioritized Delta Tracts": "34.6%",
            "Mississippi State Baseline": "19.1%",
            "Disparity Ratio": "1.81x",
            "Targeting Assessment": "Effectively targets severe economic vulnerability"
        },
        {
            "Indicator": "Zero-Vehicle Households Share",
            "Prioritized Delta Tracts": "24.8%",
            "Mississippi State Baseline": "7.9%",
            "Disparity Ratio": "3.14x",
            "Targeting Assessment": "Justifies Mobile Clinic Van priority over virtual-only"
        },
        {
            "Indicator": "Unserved Broadband BSLs (< 25/3 Mbps)",
            "Prioritized Delta Tracts": "29.5%",
            "Mississippi State Baseline": "11.2%",
            "Disparity Ratio": "2.63x",
            "Targeting Assessment": "Identifies double-jeopardy offline zones"
        },
        {
            "Indicator": "Uninsured Adult Share",
            "Prioritized Delta Tracts": "21.2%",
            "Mississippi State Baseline": "14.5%",
            "Disparity Ratio": "1.46x",
            "Targeting Assessment": "Aligns with FQHC sliding-scale coverage needs"
        }
    ]
    return pd.DataFrame(audit_data)

