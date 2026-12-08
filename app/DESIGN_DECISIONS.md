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

### 1.2 Core Product & Feature Strategy (Verified & Aligned with Codebase)

1. **Sidebar Controls & Scenario Simulator**
   * **County Filter:** Sorted multi-select covering the 5 Mississippi Delta target counties (*Bolivar, Coahoma, Leflore, Sunflower, Washington*) plus *Hinds* as the urban comparator.
   * **Closure Impact Radius:** Slider ($5\text{ km} - 35\text{ km}$, step $5\text{ km}$, default $25\text{ km}$) to dynamically filter tracts within the proximity shock zone of Mississippi's 18 historical rural hospital & clinic closures.
   * **Grant Budget Simulator:** \$1.8M default grant ceiling (\$100k to \$10M range) with real-time remaining budget calculations and configurable unit cost assumptions across all 4 tiers:
     * Mobile Health Van: \$250,000 / unit
     * Fixed Telehealth Kiosk: \$50,000 / site
     * Cellular Tablet Lending Kit: \$1,000 / kit (\$25,000 per 25-kit pack per tract)
     * Wireline Broadband Subsidy: \$50,000 / tract (BEAD last-mile match)

2. **Triage Allocation Matrix & Pydeck Map (Interactive Table & Distribution)**
   * **Verified per-tract schema (`mock_data.py`):**
     * `census_tract_geoid`: 11-digit census tract GEOID.
     * `county_name`: Target Mississippi county.
     * `rural_urban`: Context classification (`Rural` vs `Urban`).
     * `predicted_checkup_gap_pct_pts`: Model predicted checkup gap (percentage points above baseline).
     * `nearest_closure_km`: Spatial distance to nearest closed facility (incorporating hospitals and outpatient clinics).
     * `nearest_safety_net_km`: Distance to nearest active FQHC / RHC clinical anchor.
     * `top_drivers`: Array of top 3 barrier drivers with attribution weights (simulating BigQuery `ML.EXPLAIN_PREDICT`).
     * `assigned_intervention`: One of 4 triage tiers (*Mobile Health Clinic Van, Fixed Telehealth Kiosk, Cellular Tablet Lending Kit, Wireline Broadband Subsidy*).
     * `triage_reason`: Clinical and infrastructural rationale for the assignment.
     * `lat`, `lon`: Coordinates for GPU-accelerated spatial rendering.
   * **4-Layer Pydeck WebGL Map:**
     * Layer 1: Closed facilities (Red pins with halo).
     * Layer 2: Dynamic closure shock buffer rings (Transparent red wash scaling with slider radius).
     * Layer 3: Active safety-net clinics (Green pins representing FQHCs).
     * Layer 4: Prioritized census tracts (Color-coded by intervention, radius scaled to predicted checkup gap).
     * Basemap: Carto Road tiles (`CARTO_ROAD`) providing authentication-free, high-resolution vector terrain.
   * **Summary KPI Cards:** Real-time metrics for Prioritized Tracts, Double-Jeopardy Deserts count, Closure Radius, and Remaining Grant Budget.
   * **Inspection Table:** Interactive `st.dataframe` with `st.column_config.ProgressColumn` for checkup gaps and formatted distance indicators.

3. **Conversational ADK Agent Placeholder (Single-Service Build-Once Runner)**
   * **Single-Service Architecture:** In-process unified container with `@st.cache_resource` guaranteeing that `TriageAgentRunner` and `InMemorySessionService` are instantiated **exactly once** at container boot.
   * **Session Isolation:** Per-browser scoping via `st.session_state.session_id` (`uuid4`) and a **"🔄 Reset"** button to clear turn history on demand.
   * **Streamlit Chat UI:** `st.chat_message` multi-turn feed with collapsible `st.status("🧠 Agent Reasoning & BigQuery ML Pipeline")` reasoning streams.
   * **Pre-set Prompt Chips:**
     * 🚐 *"Why does Bolivar Tract 28011950200 get a mobile van instead of tablet kits?"*
     * 🏥 *"Which tracts within 25km of Greenwood Leflore Hospital face double jeopardy?"*
     * 📋 *"Draft the executive grant board packet."*
     * 💰 *"Generate regional resource allocation brief for $1.8M grant"*
   * **Structured Attribution Cards:** Renders individual tract cards with GEOID, county, predicted gap, assigned intervention, and top 3 positive barrier driver pills (`unserved_bsl_share`, `no_vehicle_share`, `nearest_closure_km`).
   * **Grant Board Justification Memo:** Full formatted markdown memorandum with executive problem statement, fiscal allocation table, FQHC partner alignment, and one-click `st.download_button` exporting `DeltaCare_Mississippi_Board_Memo.md`.

4. **Model Health & Post-Output Equity Audit Tab**
   * **Model Transparency (`ML.EVALUATE`):**
     * Empirical metrics: $R^2 = 0.462$, MAE = 0.68 pts, RMSE = 0.89 pts across 661 Mississippi census tracts.
     * Honest residual discussion explaining why $R^2 = 0.46$ reflects genuine predictive strength on social determinants of health while strictly avoiding target leakage.
   * **Post-Output Demographic Equity Audit Table:**
     * 5 vulnerability indicators comparing Prioritized Delta Tracts vs. Mississippi Statewide Baseline:
       * Black / African American Share: **71.4%** vs **37.8%** (1.89x disparity ratio)
       * Poverty Rate (< 100% FPL): **34.6%** vs **19.1%** (1.81x disparity ratio)
       * Zero-Vehicle Households: **24.8%** vs **7.9%** (3.14x disparity ratio)
       * Unserved Broadband BSLs: **29.5%** vs **11.2%** (2.63x disparity ratio)
       * Uninsured Adults: **21.2%** vs **14.5%** (1.46x disparity ratio)
   * **Statutory Audit Guarantee:** Documents that protected demographic variables were excluded from model training features (`v_tract_training_features`), proving that physical access and infrastructure triage naturally directs 71.4% of resources to historically underserved Delta communities without demographic proxy leakage.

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

### Decision 4: Single-Service In-Process Setup (Build-Once Runner & Session Service)
* **Why:** In multi-tier cloud deployments, running the UI and the agent as separate Cloud Run services introduces CORS configuration overhead, inter-service network latency, and double IAM authentication. 
* **Implementation:**
  * **Option A Unified Container:** Streamlit and the ADK Agent run in the same single Cloud Run container.
  * **Build-Once Pattern (`@st.cache_resource`):** In Streamlit, scripts rerun from top to bottom on every user interaction. To prevent rebuilding the `TriageAgentRunner` and `InMemorySessionService` on every turn, `get_agent_service()` uses `@st.cache_resource`. This guarantees that the runner, models, and session store are initialized once at container boot.
  * **Session Isolation:** Each client browser session is tagged with `st.session_state.session_id` (`uuid4`). Turns are scoped per session in `InMemorySessionService`, and users can click "🔄 Reset" to clear their conversation history without restarting the process runner.

---

## 3. UI Layer & Component Breakdown

```
app/
├── app.py                # Main Streamlit dashboard (Sidebar + Pydeck + Inspection Table + ADK Agent Tab)
├── agent_client.py       # Single-service Runner, InMemorySessionService & @st.cache_resource factory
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

### [Step 2] - Conversational ADK Planning Agent Interface
* **Status:** Implemented & Verified
* **Added:**
  * **Unified Tabbed Interface:** Split the dashboard cleanly into `🗺️ Spatial Triage & Simulator` and `🤖 ADK Planning Agent & Board Memo`.
  * **`app/agent_client.py`:** Created a pluggable agent client adapter that returns domain-accurate responses for the Mississippi Delta and connects seamlessly to the live ADK backend once ready.
  * **Quick-Prompt Action Chips:** One-click scenarios for:
    * 🚐 *Double-Jeopardy Deserts* (triaging mobile clinic vans for tracts with hospital loss, zero wireline, and low vehicle ownership).
    * 🏥 *Leflore County Closure Shock* (deep dive on the 2022 Greenwood Leflore Hospital reduction).
    * 💰 *$1.8M Allocation Brief* (multi-tier budget distribution across 14 candidate tracts).
    * 📝 *Draft State Board Memo* (full formal grant memo for board review).
  * **Interactive Conversation Feed:** Uses `st.chat_message` with collapsible `st.status` reasoning streams.
  * **Structured `ML.EXPLAIN_PREDICT` Attribution Cards:** Displays census tract metrics, predicted checkup shortfall, positive barrier weights (e.g., `unserved_bsl_share`, `no_vehicle_share`, `nearest_closure_km`), and actionable clinical recommendations.
  * **State Board Justification Memo Generator & Markdown Export:** Formal grant allocation brief complete with executive problem statement, fiscal summary table, FQHC partner alignment, and one-click `.md` download button.

### [Step 3] - Conversational ADK Agent Placeholder (Single-Service Build-Once Runner)
* **Status:** Implemented & Verified
* **Added:**
  * **Standalone Mockup Architecture:** Implemented `TriageAgentRunner` as a pure-Python in-process mock of the Root Agent Orchestrator. Completely decoupled from external live Google ADK / Gemini API keys and BigQuery network calls to ensure zero-latency, deterministic execution for hackathon judges and local testing.
  * **Build-Once Pattern (`@st.cache_resource`):** Instantiates `TriageAgentRunner` and `InMemorySessionService` **once per container lifecycle** via `get_agent_service()`. Survives all Streamlit script reruns without rebuilding.
  * **Session Isolation & Reset:** Isolates conversation turns per browser via `st.session_state.session_id` (`uuid4`) and provides a **"🔄 Reset"** button to restart user turns without clearing process cache.
  * **Multi-Agent Orchestration Trace:** Explicitly renders multi-subagent execution steps in `st.status("🧠 Agent Reasoning & Sub-Agent Orchestration Pipeline")`:
    * `🤖 Root Agent: Parsing user intent and scoping geographic constraints...`
    * `📊 Sub-Agent [BQ ML Specialist]: Running ML.EXPLAIN_PREDICT on checkup_gap_model...`
    * `🏥 Sub-Agent [Safety-Net Specialist]: Evaluating distance to statutory FQHCs...`
    * `📝 Sub-Agent [Policy & Memo Drafter]: Applying clinical guardrails & synthesizing grant allocation...`
  * **Scenario & County Routing:**
    * 🚐 Bolivar Tract `28011950200` (Mobile Van vs Tablet Kits rationale).
    * 🏥 Greenwood Leflore Hospital 25km Double-Jeopardy Shock Zone.
    * 📋 Executive Grant Board Memorandum with one-click `.md` download.
    * 💰 \$1.8M Regional Resource Allocation Plan across all 4 tiers.
    * 🏛️ Dynamic County Routing: Responds with tract attributions and clinical plans for *Sunflower, Coahoma, Washington, Leflore, Bolivar*, and *Hinds* comparator.
    * 🌐 Intelligent fallback for arbitrary policy and triage questions.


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

---

## 6. Agent Lane Integration: Root Agent & Sub-Agent Architecture

### 6.1 Agent Lane Architectural Concept
* **Root Orchestrator Pattern:** The agent lane implements a single top-level **Root Agent** acting as the central entry point.
* **Specialized Sub-Agents:** The Root Agent delegates specific analytical and clinical tasks to domain sub-agents:
  1. **BigQuery ML Attribution Sub-Agent:** Executes `ML.EXPLAIN_PREDICT` queries on `checkup_gap_model` to extract local barrier feature weights (`unserved_bsl_share`, `nearest_closure_km`, `no_vehicle_share`, etc.).
  2. **Clinical Safety-Net Sub-Agent:** Evaluates nearby FQHCs (e.g., Delta Health Center, Aaron E. Henry CHC, Mallory CHC) and active facilities to identify anchor clinic partnerships.
  3. **Policy & Allocation Sub-Agent:** Balances capital allocations against the $1.8M budget ceiling, enforcing the 4-tier triage matrix, and drafting the state board justification memorandum.
* **UI Connection:** The UI connects **exclusively to the Root Agent**. The UI never calls sub-agents directly.

### 6.2 Comparison: Current UI Mock vs. Live Multi-Agent Setup

| Aspect | Current UI Adapter (`agent_client.py`) | Agent Lane Multi-Agent Target | Architectural Alignment Status |
|---|---|---|---|
| **Entry Point** | `TriageAgentRunner.run(session_id, prompt)` | `RootAgent.chat()` / `runner.run()` | ✅ **Aligned:** UI already talks to a single entry point. |
| **Execution** | Deterministic mock rule engine returning pre-packaged Mississippi Delta responses. | Multi-agent autonomous workflow with LLM reasoning and real BigQuery SQL execution. | ⚠️ **Consideration:** Multi-agent chains take 10–25s vs instant mock. |
| **Intermediate Steps** | Hardcoded list of `thinking` strings. | Dynamic tool execution events and sub-agent handoffs. | ⚠️ **Fuzzy Area:** Sub-agent traces must be captured as milestones. |
| **Output Contract** | Structured dictionary containing `narrative`, `thinking`, `cards`, and `board_memo`. | Natural language narrative + tool call artifacts. | ⚠️ **Fuzzy Area:** Root Agent must emit a structured contract for cards and memo. |

### 6.3 Surfaced Considerations & "Fuzzy" Architectural Areas

#### 1. Output Schema Contract (The "Don't Break the UI" Boundary)
* **Risk:** If the Root Agent returns only unformatted natural language text, the UI cannot extract the structured attribution cards (GEOIDs, gap points, driver pills) or the downloadable board memo.
* **Resolution:** The Root Agent must return a structured response (e.g., via Pydantic or structured tool output) matching:
  ```json
  {
    "narrative": "Plain English summary...",
    "thinking": ["Step 1: Queried BQ...", "Step 2: Delegated to SafetyNetAgent..."],
    "cards": [
      {
        "geoid": "28083950100",
        "county": "Leflore",
        "gap_pts": 4.8,
        "intervention": "Mobile Health Clinic Van",
        "drivers": [{"feature": "unserved_bsl_share", "weight": "+1.9 pts", "detail": "28% unserved"}]
      }
    ],
    "board_memo": "# Markdown formatted board brief..."
  }
  ```

#### 2. Turn Latency & Progress Visibility
* **Risk:** A multi-agent hierarchy involving 3 sub-agents and BigQuery queries can take 15–30 seconds. A blank spinner degrades the evaluation experience.
* **Resolution:** The Root Agent should stream or yield intermediate milestone messages (e.g., *"Root Agent spawned BQ Specialist...", "Extracted attributions for 14 tracts...", "Drafting memo with Policy Agent..."*). The UI's `st.status("🧠 Agent Reasoning & Pipeline")` will display these milestones live.

#### 3. Single-Service Memory & Concurrency on Cloud Run
* **Risk:** Running Streamlit, Google Antigravity SDK, and BigQuery clients in a single Cloud Run container could experience memory pressure if multiple sub-agents instantiate separate LLM contexts concurrently.
* **Resolution:** 
  * Cloud Run service should be allocated at least **2 GiB RAM / 1 vCPU**.
  * Keep `min-instances=1` to prevent cold starts during live judge evaluations.

#### 4. Session State Isolation
* **Risk:** In multi-agent frameworks, child sub-agents can accidentally leak conversation state across turns if session IDs are not strictly propagated down the hierarchy.
* **Resolution:** The `session_id` generated by Streamlit (`st.session_state.session_id`) must be passed into the Root Agent, and the Root Agent must scope sub-agent execution contexts to that same `session_id`.

---

## 7. Main Planner Agent Merge & Step 1/2 Synchronization

### 7.1 Remote Branch Merge
* Merged `origin/feature/main-planner-agent` (commit `cb48a28`) into `feature/ui`.
* Merged package `agent/planner/` containing:
  * `agent.py`: `build_planner_agent()` factory with Root Agent definition and default tool wiring.
  * `runner.py`: `PlannerSessionRunner` providing in-process session tracking and `PlannerTurnResult` extraction.
  * `memo_tool.py`: `format_grant_board_memo()` producing deterministic markdown memoranda conforming to MS Track 1 rubric.
  * `prompts.py`: Mississippi Track 1 system instructions and guardrails (e.g., Double-Jeopardy desert protections, attribution paradox handling).
  * `config.py`: `PlannerConfig` for environment-backed dataset and model configuration.
  * `tests/test_planner_agent.py`: 14 comprehensive unit test suites.
* Resolved test compatibility in `tests/test_planner_agent.py` ensuring Pydantic validation passes under ADK 2.x for `LlmAgent` and callable tools.

### 7.2 Step 1 Updates (Sidebar Controls & Spatial Simulator)
* **18 Historical Facility Closures:** Expanded `MOCK_CLOSURES` in `app/mock_data.py` to encompass all 18 historical hospital and clinic closures across Mississippi (CMS NPPES Type-2 / UNC Sheps Center 10-year records).
* **Slider Context:** Updated closure impact radius slider (5–35 km) to explicitly reference the 18 historical facilities.
* **Schema Conformance:** Verified and aligned per-tract dataset and UI inspection table to exact schema:
  * `census_tract_geoid`, `county_name`, `rural_urban_context`, `predicted_checkup_gap_pct_pts`, `dist_to_closed_hospital_km`, `nearest_safety_net_km`, `top_drivers`, `assigned_intervention`, `triage_reason`.

### 7.3 Step 2 Updates (Conversational ADK Planning Agent Interface)
* **Canonical Board Memo Tool Integration:** Connected `format_grant_board_memo` from `agent.planner.memo_tool` to generate the official grant board memorandum directly from allocation JSON payloads.
* **Live Dashboard Context Sync:** Captured Step 1 sidebar parameters (`selected_counties`, `closure_radius_km`, `total_budget_usd`, `selected_interventions`) as `ui_context` and passed them into `runner.run(...)`.
* **UI Context Badge & Reasoning Trace:** Rendered an active context status chip in Tab 2 and injected `🌐 Dashboard Context: [...]` into the multi-agent reasoning trace.
* **Dual Execution Bridge:** `TriageAgentRunner` checks for `GEMINI_API_KEY` and calls `PlannerSessionRunner` when live credentials exist, falling back seamlessly to the multi-agent mockup when credentials are unset.




