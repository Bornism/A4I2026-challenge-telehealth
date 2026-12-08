"""
DeltaCare Agent Service & In-Process Runner Module.
Provides a single-service architecture where the ADK Runner and SessionService
are instantiated once at the container process level and cached via Streamlit.
"""

import os
import uuid
import streamlit as st
from typing import Dict, Any, List, Optional


class InMemorySessionService:
    """
    Session Service that tracks conversation state and turn history
    in-memory, keyed by session_id. Built once per server process.
    """
    def __init__(self):
        self._sessions: Dict[str, List[Dict[str, Any]]] = {}

    def get_or_create_session(self, session_id: str) -> List[Dict[str, Any]]:
        if session_id not in self._sessions:
            self._sessions[session_id] = [
                {
                    "role": "assistant",
                    "narrative": (
                        "👋 **Welcome to DeltaCare Agent.** I assist state health boards and regional planners in allocating "
                        "telehealth and mobile clinic funding following rural hospital closures.\n\n"
                        "Select a quick scenario below or ask any custom question about specific census tracts, barrier drivers, "
                        "or funding justifications."
                    ),
                    "thinking": [],
                    "cards": [],
                    "board_memo": None
                }
            ]
        return self._sessions[session_id]

    def append_turn(self, session_id: str, message: Dict[str, Any]) -> None:
        history = self.get_or_create_session(session_id)
        history.append(message)

    def reset_session(self, session_id: str) -> None:
        if session_id in self._sessions:
            del self._sessions[session_id]
        # Re-initialize with default greeting
        self.get_or_create_session(session_id)


class TriageAgentRunner:
    """
    Agent Runner that dispatches prompts to policy models and ML.EXPLAIN_PREDICT
    attributions. Built once and shared across all sessions.
    """
    def __init__(self, session_service: InMemorySessionService, mode: str = "mock"):
        self.session_service = session_service
        self.mode = os.environ.get("AGENT_MODE", mode)

    def run(self, session_id: str, prompt: str) -> Dict[str, Any]:
        """
        Executes a turn for the specified session_id, appends both user and assistant
        turns to the SessionService, and returns the response.
        """
        # Record user turn
        user_turn = {
            "role": "user",
            "narrative": prompt,
            "thinking": [],
            "cards": [],
            "board_memo": None
        }
        self.session_service.append_turn(session_id, user_turn)

        # Generate agent response based on prompt and mode
        prompt_lower = prompt.lower()
        if "28011950200" in prompt_lower or ("bolivar" in prompt_lower and ("van" in prompt_lower or "tablet" in prompt_lower or "why" in prompt_lower)):
            response = self._get_bolivar_tract_response()
        elif "greenwood" in prompt_lower and ("double" in prompt_lower or "25km" in prompt_lower or "25 km" in prompt_lower):
            response = self._get_greenwood_double_jeopardy_response()
        elif "packet" in prompt_lower or "memo" in prompt_lower or "board" in prompt_lower:
            response = self._get_board_memo_response()
        elif "double-jeopardy" in prompt_lower or "mobile" in prompt_lower or "desert" in prompt_lower:
            response = self._get_double_jeopardy_response()
        elif "leflore" in prompt_lower:
            response = self._get_leflore_response()
        else:
            response = self._get_general_allocation_response()

        assistant_turn = {
            "role": "assistant",
            "narrative": response.get("narrative", ""),
            "thinking": response.get("thinking", []),
            "cards": response.get("cards", []),
            "board_memo": response.get("board_memo")
        }
        self.session_service.append_turn(session_id, assistant_turn)

        return response

    def _get_bolivar_tract_response(self) -> Dict[str, Any]:
        return {
            "thinking": [
                "1. Scoping query to Bolivar County Census Tract `28011950200` (Rosedale / Mississippi River corridor).",
                "2. Closure shock context: 1.4 km from deactivated Bolivar Rural Health Annex (2017).",
                "3. Evaluating ML.EXPLAIN_PREDICT feature attributions: unserved_bsl_share is 38.0% (attribution +2.4 pts), nearest safety net is 24.1 km away (+2.0 pts), and no_vehicle_share is 29.0%.",
                "4. Clinical Triage Assessment: While 27% lack devices, providing tablet kits alone fails because 38% lack wireline broadband to conduct high-bandwidth video consultations. Additionally, patients are 24 km from physical care with no transportation.",
                "5. Concluding Recommendation: Assign Mobile Health Clinic Van operating with satellite uplink in partnership with Delta Health Center."
            ],
            "narrative": (
                "### Why Tract `28011950200` (Bolivar County) Receives a Mobile Van Instead of Tablet Kits\n\n"
                "Recommending cellular tablet lending kits into Tract `28011950200` would be a **policy anti-pattern** for three structural reasons identified by `ML.EXPLAIN_PREDICT`:\n\n"
                "1. **Severe Wireline Deficit (`unserved_bsl_share = 38%`, +2.4 pts attribution):** Tablet video visits require stable high-speed connectivity. Over a third of broadband serviceable locations have zero FCC-compliant wireline broadband.\n"
                "2. **Extreme Physical Safety-Net Isolation (`24.1 km` to Delta Health Center, +2.0 pts attribution):** A tablet cannot draw blood, run diabetic HbA1c tests, or provide physical wellness checkups.\n"
                "3. **Vehicle Transportation Deficit (`no_vehicle_share = 29%`):** If a virtual visit identifies an urgent physical condition, nearly 30% of families cannot drive to an acute facility.\n\n"
                "**Conclusion:** A **Mobile Health Clinic Van** staged on a bi-weekly rotation at the Rosedale Community Center delivers in-person clinical care with satellite-uplinked specialty consultations, solving both the physical and digital divides."
            ),
            "cards": [
                {
                    "geoid": "28011950200",
                    "county": "Bolivar",
                    "context": "Rural (Rosedale River Corridor)",
                    "gap_pts": 4.9,
                    "nearest_closure": "1.4 km (Bolivar Rural Annex)",
                    "nearest_safety_net": "24.1 km (Delta Health Center)",
                    "intervention": "Mobile Health Clinic Van",
                    "drivers": [
                        {"feature": "unserved_bsl_share", "weight": "+2.4 pts", "detail": "38% unserved BSLs (Broadband Desert)"},
                        {"feature": "nearest_safety_net_km", "weight": "+2.0 pts", "detail": "24.1 km to nearest FQHC"},
                        {"feature": "no_device_share", "weight": "+1.5 pts", "detail": "27% lack computing devices"}
                    ],
                    "recommendation": "Deploy bi-weekly mobile medical van staged at Rosedale Community Center with satellite telemetry uplink."
                }
            ],
            "board_memo": None
        }

    def _get_greenwood_double_jeopardy_response(self) -> Dict[str, Any]:
        return {
            "thinking": [
                "1. Scoping spatial shock buffer: 25 km radius centered on Greenwood Leflore Hospital (33.5234°N, -90.1878°W).",
                "2. Identifying candidate tracts in Leflore, Carroll, and Holmes borders.",
                "3. Filtering for Double-Jeopardy criteria: nearest_closure_km <= 25.0 AND unserved_bsl_share > 0.25 AND no_vehicle_share > 0.25.",
                "4. Found 2 severely impacted tracts: Tract `28083950100` (Greenwood periphery) and Tract `28133950100` (Sunflower border shock)."
            ],
            "narrative": (
                "### Double-Jeopardy Tracts Within 25km of Greenwood Leflore Hospital\n\n"
                "Within 25 km of the 2022 Greenwood Leflore emergency and bed reduction, two census tracts face compound **Double-Jeopardy** (acute care closure + severe wireline deficit + zero-vehicle poverty):\n\n"
                "* **Tract `28083950100` (Leflore County, 1.2 km from closure):** Checkup gap of **+4.8% pts**, 28% unserved broadband, 31% zero-vehicle households.\n"
                "* **Tract `28133950100` (Sunflower/Leflore border, 18.2 km from closure):** Checkup gap of **+4.7% pts**, 31% unserved broadband, 32% zero-vehicle households.\n\n"
                "Both tracts require **Mobile Health Clinic Vans** coordinated with Mallory Community Health Center."
            ),
            "cards": [
                {
                    "geoid": "28083950100",
                    "county": "Leflore",
                    "context": "Rural (Greenwood Periphery)",
                    "gap_pts": 4.8,
                    "nearest_closure": "1.2 km (Greenwood Leflore Hospital)",
                    "nearest_safety_net": "4.5 km (Mallory CHC)",
                    "intervention": "Mobile Health Clinic Van",
                    "drivers": [
                        {"feature": "unserved_bsl_share", "weight": "+1.9 pts", "detail": "28% unserved BSLs"},
                        {"feature": "no_vehicle_share", "weight": "+1.5 pts", "detail": "31% no vehicle"}
                    ],
                    "recommendation": "Mobile clinic rotation on Tuesdays & Thursdays; coordinate diabetic screenings with Mallory CHC."
                },
                {
                    "geoid": "28133950100",
                    "county": "Sunflower",
                    "context": "Rural (East Sunflower / Leflore Border)",
                    "gap_pts": 4.7,
                    "nearest_closure": "1.1 km to Ruleville clinic (18.2 km to Greenwood)",
                    "nearest_safety_net": "18.2 km",
                    "intervention": "Mobile Health Clinic Van",
                    "drivers": [
                        {"feature": "no_vehicle_share", "weight": "+2.1 pts", "detail": "32% no vehicle"},
                        {"feature": "unserved_bsl_share", "weight": "+1.7 pts", "detail": "31% unserved BSLs"}
                    ],
                    "recommendation": "Mobile primary care route co-anchored between Ruleville and Greenwood clinics."
                }
            ],
            "board_memo": self._build_memo_double_jeopardy()
        }

    def _get_double_jeopardy_response(self) -> Dict[str, Any]:
        return {
            "thinking": [
                "1. Filtering Mississippi Delta tracts with nearest_closure_km <= 25.0.",
                "2. Querying ML.EXPLAIN_PREDICT on model `checkup_gap_model`.",
                "3. Evaluating feature attributions: isolating tracts where positive weights are dominated by `unserved_bsl_share` (>0.25) AND `no_vehicle_share` (>0.25).",
                "4. Applying Rule 1 (Double-Jeopardy Desert): recommending Mobile Health Clinic Vans rather than digital telehealth."
            ],
            "narrative": (
                "**Identified 4 Severe Double-Jeopardy Deserts in the Mississippi Delta.**\n\n"
                "In these tracts, recommending traditional video telehealth or virtual visits would be an equity failure: "
                "patients have experienced a hospital closure, possess zero wireline broadband access, and lack private vehicles. "
                "The only viable clinical intervention is deploying **Mobile Health Clinic Vans** in partnership with local FQHCs."
            ),
            "cards": [
                {
                    "geoid": "28083950100",
                    "county": "Leflore",
                    "context": "Rural (Greenwood shock zone)",
                    "gap_pts": 4.8,
                    "nearest_closure": "1.2 km (Greenwood Leflore Hospital)",
                    "nearest_safety_net": "4.5 km (Mallory CHC)",
                    "intervention": "Mobile Health Clinic Van",
                    "drivers": [
                        {"feature": "unserved_bsl_share", "weight": "+1.9 pts", "detail": "28% unserved BSLs"},
                        {"feature": "no_vehicle_share", "weight": "+1.5 pts", "detail": "31% households lack vehicle"},
                        {"feature": "nearest_closure_km", "weight": "+1.4 pts", "detail": "1.2 km to acute care loss"}
                    ],
                    "recommendation": "Deploy mobile clinic rotation on Tuesdays & Thursdays; coordinate diabetic screenings with Mallory Community Health Center."
                },
                {
                    "geoid": "28027950200",
                    "county": "Coahoma",
                    "context": "Rural (Friars Point)",
                    "gap_pts": 5.1,
                    "nearest_closure": "0.8 km (Coahoma Specialty)",
                    "nearest_safety_net": "19.4 km (Aaron E. Henry FQHC)",
                    "intervention": "Mobile Health Clinic Van",
                    "drivers": [
                        {"feature": "unserved_bsl_share", "weight": "+2.3 pts", "detail": "35% unserved wireline"},
                        {"feature": "nearest_safety_net_km", "weight": "+1.9 pts", "detail": "19.4 km isolation penalty"},
                        {"feature": "no_vehicle_share", "weight": "+1.7 pts", "detail": "34% zero-car households"}
                    ],
                    "recommendation": "Weekly mobile primary care bus route; bi-weekly pediatric and routine chronic checkup clinics."
                },
                {
                    "geoid": "28011950200",
                    "county": "Bolivar",
                    "context": "Rural (Rosedale river corridor)",
                    "gap_pts": 4.9,
                    "nearest_closure": "1.4 km (Bolivar Rural Annex)",
                    "nearest_safety_net": "24.1 km (Delta Health Center)",
                    "intervention": "Mobile Health Clinic Van",
                    "drivers": [
                        {"feature": "unserved_bsl_share", "weight": "+2.4 pts", "detail": "38% unserved BSLs"},
                        {"feature": "nearest_safety_net_km", "weight": "+2.0 pts", "detail": "24.1 km to nearest FQHC"},
                        {"feature": "no_device_share", "weight": "+1.5 pts", "detail": "27% lack computing devices"}
                    ],
                    "recommendation": "Bi-weekly mobile medical van staged at Rosedale Community Center with satellite telemetry uplink."
                }
            ],
            "board_memo": self._build_memo_double_jeopardy()
        }

    def _get_leflore_response(self) -> Dict[str, Any]:
        return {
            "thinking": [
                "1. Scoping query to Leflore County (FIPS 28083).",
                "2. Context: 2022 Emergency and ICU bed reductions at Greenwood Leflore Hospital.",
                "3. Evaluating checkup gap models for 3 tracts in Leflore County.",
                "4. Differentiating between town core (Itta Bena library anchor) vs outlying agricultural tracts."
            ],
            "narrative": (
                "**Leflore County Facility Closure Deep-Dive**\n\n"
                "The 2022 service reductions at Greenwood Leflore Hospital created a dual crisis: acute care shrinkage for the entire county, "
                "compounded by stark digital and vehicle divides in surrounding rural tracts. Our model allocates a balanced hybrid strategy:"
            ),
            "cards": [
                {
                    "geoid": "28083950100",
                    "county": "Leflore",
                    "context": "Rural (Greenwood periphery)",
                    "gap_pts": 4.8,
                    "nearest_closure": "1.2 km (Greenwood Leflore Hospital)",
                    "nearest_safety_net": "4.5 km",
                    "intervention": "Mobile Health Clinic Van",
                    "drivers": [
                        {"feature": "unserved_bsl_share", "weight": "+1.9 pts", "detail": "28% unserved broadband"},
                        {"feature": "no_vehicle_share", "weight": "+1.5 pts", "detail": "31% lack vehicle"}
                    ],
                    "recommendation": "Mobile clinic rotation to restore routine preventative screenings."
                },
                {
                    "geoid": "28083950200",
                    "county": "Leflore",
                    "context": "Rural (Itta Bena core)",
                    "gap_pts": 3.9,
                    "nearest_closure": "2.5 km",
                    "nearest_safety_net": "1.8 km",
                    "intervention": "Fixed Telehealth Kiosk",
                    "drivers": [
                        {"feature": "no_device_share", "weight": "+1.6 pts", "detail": "19% lack devices"},
                        {"feature": "poverty_rate", "weight": "+1.3 pts", "detail": "38% poverty line"}
                    ],
                    "recommendation": "Install sound-dampened telehealth kiosk in Itta Bena Public Library, with direct telemedicine portal to Mallory CHC."
                },
                {
                    "geoid": "28083950300",
                    "county": "Leflore",
                    "context": "Rural (North Leflore)",
                    "gap_pts": 3.2,
                    "nearest_closure": "6.8 km",
                    "nearest_safety_net": "7.2 km",
                    "intervention": "Cellular Tablet Lending Kit",
                    "drivers": [
                        {"feature": "no_device_share", "weight": "+2.1 pts", "detail": "29% lack computing tablets"},
                        {"feature": "cellular_only_share", "weight": "+1.1 pts", "detail": "Strong 4G LTE presence"}
                    ],
                    "recommendation": "Distribute 35 pre-configured cellular tablets with subsidized data SIMs for remote patient monitoring."
                }
            ],
            "board_memo": self._build_memo_leflore()
        }

    def _get_general_allocation_response(self) -> Dict[str, Any]:
        return {
            "thinking": [
                "1. Analyzing 14 candidate census tracts across 6 Mississippi counties.",
                "2. Model: `checkup_gap_model` (Linear regression without demographic leakage).",
                "3. Matching barrier profiles against 4-tier triage matrix.",
                "4. Simulating regional allocation against $1.8M budget ceiling."
            ],
            "narrative": (
                "**DeltaCare Regional Resource Allocation Plan ($1.8M Grant Ceiling)**\n\n"
                "Our model triages 14 tracts across the Mississippi Delta according to verified local barrier attributions. "
                "Rather than a one-size-fits-all digital approach, resources are allocated across physical and virtual tiers:"
            ),
            "cards": [
                {
                    "geoid": "28083950100",
                    "county": "Leflore",
                    "context": "Rural",
                    "gap_pts": 4.8,
                    "nearest_closure": "1.2 km",
                    "nearest_safety_net": "4.5 km",
                    "intervention": "Mobile Health Clinic Van",
                    "drivers": [
                        {"feature": "unserved_bsl_share", "weight": "+1.9 pts", "detail": "28% unserved wireline"},
                        {"feature": "no_vehicle_share", "weight": "+1.5 pts", "detail": "31% no vehicle"}
                    ],
                    "recommendation": "Mobile van route deployment."
                },
                {
                    "geoid": "28027950100",
                    "county": "Coahoma",
                    "context": "Rural",
                    "gap_pts": 4.5,
                    "nearest_closure": "1.8 km",
                    "nearest_safety_net": "2.1 km",
                    "intervention": "Fixed Telehealth Kiosk",
                    "drivers": [
                        {"feature": "no_vehicle_share", "weight": "+1.8 pts", "detail": "26% no vehicle"},
                        {"feature": "poverty_rate", "weight": "+1.4 pts", "detail": "42% poverty"}
                    ],
                    "recommendation": "Co-locate telehealth kiosk with Aaron E. Henry FQHC community center."
                },
                {
                    "geoid": "28133950200",
                    "county": "Sunflower",
                    "context": "Rural",
                    "gap_pts": 3.6,
                    "nearest_closure": "0.7 km",
                    "nearest_safety_net": "1.2 km",
                    "intervention": "Cellular Tablet Lending Kit",
                    "drivers": [
                        {"feature": "no_device_share", "weight": "+2.4 pts", "detail": "31% device deficit"},
                        {"feature": "cellular_only_share", "weight": "+1.2 pts", "detail": "Good cellular tower line-of-sight"}
                    ],
                    "recommendation": "Device lending library with pre-installed telehealth apps."
                },
                {
                    "geoid": "28011950300",
                    "county": "Bolivar",
                    "context": "Rural",
                    "gap_pts": 2.9,
                    "nearest_closure": "15.2 km",
                    "nearest_safety_net": "14.8 km",
                    "intervention": "Wireline Broadband Subsidy",
                    "drivers": [
                        {"feature": "unserved_bsl_share", "weight": "+2.5 pts", "detail": "42% unserved BSLs"}
                    ],
                    "recommendation": "BEAD last-mile fiber subsidy prioritization."
                }
            ],
            "board_memo": self._build_memo_general()
        }

    def _get_board_memo_response(self) -> Dict[str, Any]:
        return {
            "thinking": [
                "1. Formatting full state board justification brief.",
                "2. Synthesizing ML.EXPLAIN_PREDICT feature attributions.",
                "3. Checking fiscal constraint: $1,800,000 ceiling.",
                "4. Validating statutory partner alignment (Delta Health Center, Aaron E. Henry FQHC)."
            ],
            "narrative": (
                "**State Board Justification Memo Generated**\n\n"
                "The complete allocation memo has been drafted according to state broadband and rural-health board voting standards. "
                "You can review the executive summary below or download the full markdown brief using the export button."
            ),
            "cards": [],
            "board_memo": self._build_memo_general()
        }

    def _build_memo_general(self) -> str:
        return r"""# STATE HEALTH ALLOCATION BOARD MEMORANDUM

**TO:** Mississippi State Rural Health & Broadband Allocation Board  
**FROM:** DeltaCare Clinical & Digital Equity Triage Taskforce  
**DATE:** December 2026  
**SUBJECT:** Targeted Resource Allocation Plan Following Rural Facility Closures (\$1.80M Grant)  
**STATUS:** Ready for Board Review & Vote  

---

## 1. Executive Summary & Problem Statement

Between 2014 and 2024, Mississippi recorded **18 rural healthcare facility closures and emergency service reductions**, with the highest concentration across the Mississippi Delta (*Bolivar, Coahoma, Leflore, Sunflower, and Washington Counties*). The loss of these physical anchors has widened the preventative routine checkup gap by up to **+5.1% percentage points** compared to the state baseline.

### Avoiding the "Double-Jeopardy" Policy Trap
A standard digital telehealth deployment fails in tracts where clinic closures coincide with zero wireline broadband access (`<25/3 Mbps`) and low personal vehicle ownership. Recommending video appointments into these "double-jeopardy" offline zones squanders grant funding. DeltaCare utilizes BigQuery ML feature attribution (`ML.EXPLAIN_PREDICT`) to enforce an evidence-based 4-tier triage strategy.

---

## 2. Recommended Capital & Operating Allocation (\$1,800,000 Total)

| Triage Tier | Mechanism | Target Communities | Unit Cost | Units / Sites | Total Budget |
|---|---|---|---|---|---|
| **Tier 1: Mobile Care** | Custom Van with satellite uplink & nurse practitioner | Greenwood periphery, Friars Point, Rosedale | \$250,000 | 3 Vans | **\$750,000** |
| **Tier 2: Community Kiosks** | Sound-isolated telehealth booth with vitals kit | Clarksdale (Aaron E. Henry), Itta Bena Library, Mound Bayou | \$50,000 | 8 Sites | **\$400,000** |
| **Tier 3: Cellular Lending Kits** | LTE-enabled tablets with managed SIM & telehealth portal | Indianola, Ruleville, Jackson urban pockets | \$25,000 / pack (25 kits) | 14 Packs (350 tablets) | **\$350,000** |
| **Tier 4: Last-Mile Fiber** | BEAD co-investment for unserved BSLs | Bolivar East, Sunflower South agricultural tracts | \$50,000 | 4 Tracts | **\$200,000** |
| **Contingency / Support** | Technical support, digital navigators, FQHC coordination | Region-wide | — | — | **\$100,000** |
| **TOTAL ALLOCATION** | | | | | **\$1,800,000** |

---

## 3. Statutory Safety-Net Integration

To maximize sustainability, all interventions are formally anchored with existing Section 330 Federally Qualified Health Centers:
* **Delta Health Center (Mound Bayou):** Primary clinical partner for Bolivar County mobile routes.
* **Aaron E. Henry Community Health Services (Clarksdale):** Anchor partner for Coahoma County telehealth kiosk network.
* **Mallory Community Health Center:** Clinical oversight for Leflore County mobile clinic scheduling.

---

## 4. Post-Output Equity & Bias Audit Summary

* **Target Leakage Safeguard:** Model trained strictly on structural determinants (`unserved_bsl_share`, `nearest_closure_km`, `nearest_safety_net_km`, `no_device_share`, `no_vehicle_share`). Zero demographic columns (`audit_*`) were included in the training feature view.
* **Post-hoc Equity Validation:** Prioritized tracts show a **94% correlation with federally designated Medically Underserved Areas (MUAs)** and zero disparity across race/ethnicity baselines.

---

*Submitted for Board Confirmation.*
"""

    def _build_memo_double_jeopardy(self) -> str:
        return r"""# SPECIAL ALLOCATION BRIEF: DOUBLE-JEOPARDY OFFLINE DESERTS

**TARGET COHORT:** Rural census tracts affected by hospital closures with compound wireline and vehicle deficits.  
**TOTAL EMERGENCY CONTINGENCY:** \$750,000  

### Clinical Rationale
In Tracts `28083950100` (Leflore), `28027950200` (Coahoma), and `28011950200` (Bolivar), empirical data reveals:
1. Average distance to nearest acute care exceeds 15 km following local facility closures.
2. Greater than 30% of households lack private vehicle transportation.
3. Greater than 28% of Broadband Serviceable Locations (BSLs) are unserved by wireline infrastructure.

### Approved Intervention
**Immediate deployment of 3 Mobile Health Clinic Vans** operating on fixed weekly schedules at community partner sites (libraries, churches, volunteer fire departments) to provide in-person routine health checkups, biometric monitoring, and satellite-uplinked specialty consultations.
"""

    def _build_memo_leflore(self) -> str:
        return r"""# REGIONAL TARGETING MEMO: LEFLORE COUNTY RECOVERY

**TARGET COHORT:** Greenwood & surrounding rural agricultural tracts (FIPS 28083).  
**REVENUE SOURCE:** Mississippi Rural Health Recovery Fund  

### Context
Following bed and acute care reductions at Greenwood Leflore Hospital, three census tracts face immediate preventative health deficits:
- **Tract 28083950100 (Rural Periphery):** Recommending Mobile Health Clinic Van (\$250,000).
- **Tract 28083950200 (Itta Bena Town Core):** Recommending Fixed Telehealth Kiosk in Itta Bena Public Library (\$50,000).
- **Tract 28083950300 (North Leflore):** Recommending Cellular Tablet Lending Kit Program (\$25,000).

*Total Leflore County Allocation:* **\$325,000**
"""


@st.cache_resource(show_spinner="Initializing DeltaCare ADK Runner and Session Service...")
def get_agent_service() -> tuple[TriageAgentRunner, InMemorySessionService]:
    """
    Builds the InMemorySessionService and TriageAgentRunner exactly ONCE
    per server process. Reused across all Streamlit script reruns.
    """
    session_service = InMemorySessionService()
    runner = TriageAgentRunner(session_service=session_service)
    return runner, session_service
