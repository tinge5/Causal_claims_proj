"""Smoke test: connect to both MCP servers through the agent's own MCP client and run one call per tool.

Run from the repo root while the servers are up:
    python mcp_servers/smoke_test.py                                   # laptop defaults
    python mcp_servers/smoke_test.py https://STATS-URL/mcp https://PUBMED-URL/mcp   # cloud copies
Prints PASS/FAIL per check and exits 1 if anything failed.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, for mcp_client.py
from mcp_client import MCPClientManager  # noqa: E402

STATS_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8001/mcp"
PUBMED_URL = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8002/mcp"
DATASET = "nhanes_2017_2018"


async def main() -> int:
    manager = MCPClientManager(server_configs=[
        {"name": "statistics", "transport": "streamable_http", "url": STATS_URL},
        {"name": "pubmed", "transport": "streamable_http", "url": PUBMED_URL},
    ])
    failures = 0
    try:
        await manager.connect()
        names = {tool["name"] for tool in manager.get_available_tools()}
        print("connected:", manager.connected_servers, "| problems:", manager.connection_failures or "none")
        print("tools:", sorted(names))

        checks = [
            ("list_datasets", {}),
            ("describe_dataset", {"dataset": DATASET}),
            ("correlation", {"dataset": DATASET, "x": "bmi", "y": "systolic_bp"}),
            ("compare_groups", {"dataset": DATASET, "outcome": "diabetes", "group": "obese"}),
            ("regression", {"dataset": DATASET, "outcome": "systolic_bp", "exposure": "current_smoker",
                            "covariates": ["age", "sex", "bmi"]}),
            ("assignment_ratio", {"dataset": DATASET, "treatment": "obese", "covariates": ["age", "sex", "education"]}),
            ("categorical_balance", {"dataset": DATASET, "treatment": "obese", "covariates": ["sex", "education", "ever_smoker"]}),
            ("propensity_score", {"dataset": DATASET, "treatment": "obese", "outcome": "diabetes",
                                  "covariates": ["age", "sex", "education", "income_poverty_ratio"]}),
            ("search_pubmed", {"query": "obesity type 2 diabetes", "max_results": 3, "study_types": ["Meta-Analysis"]}),
        ]
        pmids: list[str] = []
        for name, args in checks:
            start = time.time()
            result, failed = await manager.call_tool(name, args)
            ok = failed is None and name in names
            failures += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {name:<17} {time.time() - start:5.2f}s  {failed or ''}")
            if name == "search_pubmed" and ok:
                pmids = [a["pmid"] for a in result.get("structuredContent", {}).get("articles", [])][:2]
        if pmids:
            start = time.time()
            result, failed = await manager.call_tool("get_abstracts", {"pmids": pmids})
            failures += failed is not None
            print(f"{'PASS' if failed is None else 'FAIL'}  {'get_abstracts':<17} {time.time() - start:5.2f}s  {failed or ''}")
        else:
            failures += 1
            print("FAIL  get_abstracts      (no PMIDs from search_pubmed to fetch)")
    finally:
        await manager.close()
    print("ALL PASSED" if not failures else f"{failures} check(s) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
