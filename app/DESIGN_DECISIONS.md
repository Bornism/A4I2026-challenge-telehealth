# DeltaCare UI: Design Decisions, Architecture & Iteration Log

This document tracks the technical and domain design decisions made during the development of the **DeltaCare** UI for the **"🏥 After a facility closure"** track (Mississippi).

---

## 1. Domain Context & Track Strategy

* **Target Geography:** Mississippi Delta (FIPS `28`)
  * Rural Counties: *Bolivar, Coahoma, Leflore, Sunflower, Washington*
  * Urban Comparator County: *Hinds (Jackson)*
* **The Core Problem:** Mississippi carries **18 documented 10-year facility closures** (the highest density in the challenge pack). When a rural hospital or clinic closes, surrounding tracts face loss of physical primary and emergency care.
* **The "Double-Jeopardy" Anti-Pattern:**
  * Recommending video telehealth visits into tracts where the hospital closed **and** where wireline broadband/computing devices are missing leads to failed interventions.
  * **Our Triage Rulebook:**
    1. 🚐 **Mobile Health Clinic Van:** Tracts near a closure with high checkup gap, low vehicle ownership, and high unserved broadband (Double-Jeopardy offline deserts).
    2. 🏛️ **Fixed Telehealth Kiosk:** Tracts near active statutory safety nets (FQHCs) or community anchor institutions (public libraries).
    3. 📱 **Cellular Tablet Lending Kit:** Tracts with adequate cellular infrastructure but high device-deficit rates (`no_device_share`).
    4. 🌐 **Wireline Broadband Subsidy:** Tracts where the primary bottleneck is unserved BSLs (`<25/3 Mbps`) rather than device access.

---

## 2. Architecture Decisions

### Decision 1: Streamlit on Google Cloud Run
* **Why:** Speed of development in pure Python, native WebGL map embedding via Pydeck, and rich interactive widgets (`st.slider`, `st.chat_message`, `st.column_config`).
* **Cloud Run Configuration:**
  * Containerized with `python:3.11-slim`.
  * Port dynamically mapped via `--server.port=${PORT:-8080}` and bound to `0.0.0.0`.
  * Disabled CORS and XSRF flags (`--server.enableCORS=false --server.enableXsrfProtection=false`) for Cloud Run proxy compatibility.
  * Recommended production setting: `--min-instances=1` to eliminate cold starts for judge evaluations.

### Decision 2: Spatial Visualization with Pydeck
* **Why:** 
  1. Native GPU-accelerated rendering in Streamlit (`st.pydeck_chart`).
  2. Free, high-performance basemaps with zero dependency on private Mapbox API tokens.
  3. Seamless multi-layer composability (closed facilities, dynamic buffer rings, active safety nets, and color-coded tracts).
* **Basemap Configuration Note:**
  * By default, Pydeck delegates tile fetching to Mapbox GL JS if `map_provider` is unset. Because there is no Mapbox token, Mapbox requests fail with 401 Unauthorized, causing layers to render over a blank canvas.
  * Explicitly setting `map_provider="carto"` and `map_style=pdk.map_styles.CARTO_ROAD` directs Deck.gl to fetch vector tiles directly from CARTO's CDN (`voyager-gl-style/style.json`), displaying roads, towns, and Mississippi terrain cleanly without authentication.


### Decision 3: Decoupled UI Prototyping (Mocked Schema First)
* **Why:** In accordance with the challenge guidelines (*"Do not wait for a working agent. Mock the response schema now, build against it, and swap in the live endpoint once the agent lane deploys"*), we created `app/mock_data.py`.
* **ADK Agent Integration Readiness:** Kept aligned with the Option A (In-Process Unified Container) architecture, with a pluggable adapter so the UI never needs refactoring when the ADK agent and `ML.EXPLAIN_PREDICT` query are connected.

---

## 3. UI Layer & Component Breakdown

```
app/
├── app.py                # Main Streamlit dashboard (Sidebar + Pydeck + Inspection Table)
├── mock_data.py          # Realistic MS Delta closure coordinates, safety nets, & tract triage
├── requirements.txt      # streamlit, pandas, pyarrow, google-cloud-bigquery, pydeck
├── Dockerfile            # Cloud Run container definition
├── DESIGN_DECISIONS.md   # Architectural decisions & changelog (this file)
└── .dockerignore         # Docker build exclusions
```

### Color Palette for Interventions (Pydeck RGBA):
* 🔴 **Closed Facilities:** `[220, 38, 38, 220]` (Red)
* ⭕ **Closure Buffer Zone:** `[239, 68, 68, 18]` (Semi-transparent Red wash)
* 🟢 **Active Safety Net (FQHC):** `[34, 197, 94, 220]` (Green)
* 🟧 **Mobile Health Clinic Van:** `[234, 88, 12, 210]` (Orange)
* 🟦 **Fixed Telehealth Kiosk:** `[37, 99, 235, 210]` (Blue)
* 🟪 **Cellular Tablet Lending Kit:** `[147, 51, 234, 210]` (Purple)
* 🟩 **Wireline Broadband Subsidy:** `[13, 148, 136, 210]` (Teal)

---

## 4. Iteration Log

### [Step 1] - Initial Scaffold, Sidebar Controls & Pydeck Map
* **Status:** Implemented & Staged
* **Added:**
  * Initial Cloud Run deployment verification (`HTTP 200 OK`).
  * SSH Git remote authentication on branch `feature/ui`.
  * `app/mock_data.py` containing realistic Mississippi Delta coordinates and facility closures.
  * Sidebar Controls:
    * County multi-select (Bolivar, Coahoma, Leflore, Sunflower, Washington, Hinds).
    * Dynamic Closure Radius Slider ($5\text{ km} - 35\text{ km}$).
    * Intervention category toggle.
    * Grant Budget Simulator (\$1.8M total grant with real-time remaining budget calculations).
  * 4-Layer Pydeck Map with custom hover tooltips showing tract GEOIDs, predicted checkup gaps, and local barrier drivers.
  * Interactive inspection table with `ProgressColumn` formatting.

### [Step 2] - Planned Next
* **Focus:** Conversational ADK Planning Agent Interface with interactive quick-prompt chips and structured explanation cards (`ML.EXPLAIN_PREDICT` driver waterfall).

---

## 5. CI/CD Architecture (GitHub Actions & Cloud Run)

* **Workflow File:** `.github/workflows/ui-ci-cd.yml`
* **Trigger Conditions:**
  * **CI (`validate`):** Triggers only on Pull Requests targeting `main` affecting `app/**`, `scripts/**`, or workflow files (validates syntax, requirements, and test Docker build).
  * **CD (`deploy`):** Triggers on merges/pushes to `main` — bypasses redundant CI validation and goes straight to Cloud Run deployment.
  * **Manual Trigger (`workflow_dispatch`):** Allows manual execution from the GitHub Actions UI on any branch (including `feature/ui`) to verify deployment on demand.
* **Scope Isolation:**
  * Uses `context: app` and `--source app`, ensuring root datasets, Jupyter notebooks, and other lanes are completely excluded from the web container build.
* **Authentication:**
  * Authenticates via `google-github-actions/auth@v2` using GitHub Secret `GCP_SA_KEY`.



