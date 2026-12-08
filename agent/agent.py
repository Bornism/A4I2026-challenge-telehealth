"""Minimal root agent for testing `optimize_intervention_budget` in ADK Dev UI."""

from google.adk.agents import LlmAgent

from .budget_optimizer import optimize_intervention_budget

root_agent = LlmAgent(
    name="telehealth_budget_tester",
    model="gemini-2.5-flash",
    description=(
        "Test agent exposing the Data team's BigQuery ML-backed "
        "optimize_intervention_budget tool."
    ),
    instruction=(
        "You are a rural telehealth and broadband grant planning assistant. "
        "Whenever the user asks to allocate a budget, compare scenarios, or inspect "
        "tract priorities, call `optimize_intervention_budget` with their requested "
        "budget, unit costs, county filters, or intervention caps/floors. "
        "Summarize the funded tracts, spend by intervention, top ML.EXPLAIN_PREDICT "
        "barrier drivers, the post-output Equity Audit, and data provenance caveats."
    ),
    tools=[optimize_intervention_budget],
)
