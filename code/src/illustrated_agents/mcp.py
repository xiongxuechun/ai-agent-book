"""
模型上下文协议（MCP）客户端适配器（对应第 5 章）。

设计要点：
通过 `mcp` 官方 SDK 的标准输入输出传输层（`stdio_client`）拉起或连接独立运行的 MCP Server，
自动通过 `session.list_tools()` 发现服务端工具并桥接进 `TinyAgent` 的 `Tools` 注册表，
将 N×M 的工具定制适配解耦为统一的协议调用。
"""

import sys
import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from illustrated_agents.tools import Tools


class MCPTools(Tools):
    """基于 MCP 协议动态发现并远程调用外部工具的注册表扩展。"""

    def __init__(self):
        super().__init__()
        self._load_mcp_tools()

    def _get_server_params(self):
        """配置本地 MCP Server 子进程启动参数（此处指向第 5 章示例服务端模块）。"""
        return StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "illustrated_agents.chapters.ch5_mcp_server",
            ],
        )

    def _load_mcp_tools(self):
        """连接 MCP Server 拉取可用工具元数据，并逐一注册为本地可调用代理函数。"""

        async def fetch():
            async with stdio_client(self._get_server_params(), errlog=None) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    return tools.tools

        mcp_tools = asyncio.run(fetch())

        for tool in mcp_tools:
            self.add_tool(
                name=tool.name,
                func=self._make_tool_caller(tool.name),
                description=tool.description,
            )

    def _make_tool_caller(self, name: str):
        """为指定 MCP 工具名称生成同步调用闭包。"""

        def caller(**kwargs):
            return asyncio.run(self._call_tool(name, kwargs))

        return caller

    async def _call_tool(self, name: str, args: dict) -> str:
        """通过 MCP 会话向服务端发起 `call_tool` 请求并提取返回的文本结果。"""
        async with stdio_client(self._get_server_params(), errlog=None) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(name, args)
                return result.content[0].text
