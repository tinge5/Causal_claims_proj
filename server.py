"""CLI entry point coordinating MCP connections and the Gemini agent."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent import CausalityAgent
from mcp_client import MCPClientManager

APIFY_PUBMED_MCP_URL = "https://mcp-servers--pubmed-mcp-server.apify.actor/mcp"


def _build_mcp_server_configs() -> list[dict[str, Any]]:
    configs = [dict(config) for config in MCPClientManager.load_server_configs()]
    token = os.getenv("APIFY_TOKEN")
    has_pubmed_config = any(config.get("name") == "pubmed" for config in configs)
    if token and not has_pubmed_config:
        configs.insert(
            0,
            {
                "name": "pubmed",
                "transport": "streamable_http",
                "url": os.getenv("APIFY_PUBMED_MCP_URL", APIFY_PUBMED_MCP_URL),
                "headers": {"Authorization": "Bearer " + token},
            },
        )
    return configs


async def run_question(question: str) -> str:
    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")
    manager = MCPClientManager(server_configs=_build_mcp_server_configs())
    agent: CausalityAgent | None = None
    try:
        await manager.connect()
        agent = CausalityAgent(manager)
        return await agent.run_agent(question)
    finally:
        try:
            if agent is not None:
                await agent.close()
        finally:
            await manager.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a causal claim with Gemini and MCP tools.")
    parser.add_argument("question", help="The causal research question to evaluate")
    print(asyncio.run(run_question(parser.parse_args().question)))


if __name__ == "__main__":
    main()
