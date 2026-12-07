"""CLI entry point coordinating MCP connections and the Gemini agent."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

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


# Exit code when the agent read no PubMed paper and its verdict was set to insufficient evidence
# (1 is an agent crash, such as a Gemini error).
EXIT_NO_PAPERS = 2


async def run_question(question: str, backup: bool = False) -> tuple[str, bool]:
    """Return the answer and whether the no-papers check replaced its verdict."""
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
    args = parser.parse_args()
    answer, no_papers_read = asyncio.run(run_question(args.question, backup=args.backup))
    print(answer)
    if no_papers_read:
        print("Exiting with code {0}: no PubMed paper was read.".format(EXIT_NO_PAPERS), file=sys.stderr)
        sys.exit(EXIT_NO_PAPERS)


if __name__ == "__main__":
    main()
