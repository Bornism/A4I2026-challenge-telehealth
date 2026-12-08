"""Pluggable registries for subagents and tools attached to the main planner.

Teammates building additional subagents or the Google-managed MCP toolset can
register them here without modifying the core orchestrator or Streamlit bridge.
"""

from __future__ import annotations

from typing import Any


def get_default_sub_agents() -> list[Any]:
    """Return subagents wired into the main planner by default."""
    from ..sub_agents.budget_optimizer_agent import budget_optimizer_agent

    return [
        budget_optimizer_agent,
        # TODO(teammates): Register additional specialized subagents here.
    ]


def get_default_tools() -> list[Any]:
    """Return tools and MCP toolsets attached directly to the main planner."""
    from ..bigquery_mcp import bigquery_mcp_toolset
    from .memo_tool import format_grant_board_memo
    from .model_eval_tool import get_model_evaluation

    tools: list[Any] = [
        format_grant_board_memo,
        get_model_evaluation,
    ]
    mcp_tools = bigquery_mcp_toolset()
    if mcp_tools is not None:
        tools.append(mcp_tools)
    return tools
