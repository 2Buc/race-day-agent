import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .conftest import ROOT, SAMPLE_GPX


async def _roundtrip():
    params = StdioServerParameters(command=sys.executable, args=["-m", "race_agent.mcp_server"], cwd=str(ROOT))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            res = await session.call_tool("parse_gpx", {"path": str(SAMPLE_GPX)})
            return [t.name for t in tools.tools], res


def test_mcp_stdio_lists_tools_and_parses_gpx():
    names, res = asyncio.run(_roundtrip())
    assert sorted(names) == ["build_race_plan", "fetch_conditions", "parse_gpx"]
    payload = res.structured_content if getattr(res, "structured_content", None) else json.loads(res.content[0].text)
    payload = payload.get("result", payload)
    assert abs(payload["distance_km"] - 25.0) < 0.1 and payload["course_id"] == "course_1"
