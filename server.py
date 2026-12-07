"""CLI entry point coordinating MCP connections and the Gemini agent."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

import guardrails
from agent import CausalityAgent
from mcp_client import MCPClientManager

def _build_mcp_server_configs() -> list[dict[str, Any]]:
    configs = [dict(config) for config in MCPClientManager.load_server_configs()]

    local_statistics = {
        "name": "statistics",
        "transport": "streamable_http",
        "url": "http://localhost:8001/mcp",
    }
    local_pubmed = {
        "name": "pubmed",
        "transport": "streamable_http",
        "url": "http://localhost:8002/mcp",
    }

    if not configs:
        configs.append(local_statistics)
    has_pubmed_config = any(config.get("name") == "pubmed" for config in configs)
    if not has_pubmed_config:
        configs.insert(0, local_pubmed)
    return configs


# Exit code when the agent read no PubMed paper and its verdict was set to insufficient evidence,
# or when PubMed was unavailable at startup and the question was not run (1 is an agent crash,
# such as a Gemini error).
EXIT_NO_PAPERS = 2
PUBMED_TOOLS = ("search_pubmed", "get_abstracts")
PUBMED_DOWN_MESSAGE = (
    "PubMed is unavailable ({0}), so the question was not sent to the model: without papers the "
    "verdict could only be insufficient evidence, and the run would still use about 7 Gemini calls. "
    "Start PubMed with `docker compose up --wait`, or rerun with --allow-no-pubmed for a "
    "dataset-only answer."
)


def _missing_pubmed_tools(manager: MCPClientManager) -> list[str]:
    names = [tool["name"] for tool in manager.get_available_tools()]
    return [
        wanted for wanted in PUBMED_TOOLS
        if not any(CausalityAgent._matches_tool_name(name, wanted) for name in names)
    ]


async def run_question(
    question: str, backup: bool = False, allow_no_pubmed: bool = False
) -> tuple[str, bool]:
    """Return the answer and whether it rests on no PubMed paper.

    If the PubMed tools are missing after connecting, stop before the first model call (unless
    allow_no_pubmed is set) and return a message saying why. Questions the guardrails refuse are
    still passed to the agent, which refuses them without calling the model.
    """
    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")
    manager = MCPClientManager(server_configs=_build_mcp_server_configs())
    agent: CausalityAgent | None = None
    try:
        print("Connecting to MCP servers...", flush=True)
        connected_servers = await manager.connect()
        print(
            "MCP servers connected: {0}".format(
                ", ".join(connected_servers) if connected_servers else "none"
            ),
            flush=True,
        )
        missing = _missing_pubmed_tools(manager)
        if missing and not allow_no_pubmed and not guardrails.check_input(question).blocked:
            reasons = [f for f in manager.connection_failures if "pubmed" in f.lower()]
            reason = "; ".join(reasons) or "tools not found: " + ", ".join(missing)
            print("PubMed check: {0}; not running the question.".format(reason), flush=True)
            return PUBMED_DOWN_MESSAGE.format(reason), True
        agent = CausalityAgent(manager, backup=backup)
        answer = await agent.run_agent(question)
        return answer, agent.no_papers_read
    finally:
        try:
            if agent is not None:
                await agent.close()
        finally:
            await manager.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a causal claim with Gemini and MCP tools.")
    parser.add_argument("question", help="The causal research question to evaluate")
    parser.add_argument(
        "--backup",
        action="store_true",
        help="use the backup model (BACKUP_MODEL through Ollama) instead of Gemini",
    )
    parser.add_argument(
        "--allow-no-pubmed",
        action="store_true",
        help="run even if PubMed is unavailable (the verdict will be insufficient evidence, exit code 2)",
    )
    args = parser.parse_args()
    answer, no_papers_read = asyncio.run(
        run_question(args.question, backup=args.backup, allow_no_pubmed=args.allow_no_pubmed)
    )
    print(answer)
    if no_papers_read:
        print("Exiting with code {0}: no PubMed paper was read.".format(EXIT_NO_PAPERS), file=sys.stderr)
        sys.exit(EXIT_NO_PAPERS)


if __name__ == "__main__":
    main()
