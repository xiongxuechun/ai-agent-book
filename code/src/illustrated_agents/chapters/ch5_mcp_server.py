"""
第 5 章 MCP 服务端：使用 FastMCP 暴露标准化工具接口，实现工具定义与宿主 Agent 解耦。
"""

import urllib.request

from mcp.server.mcpserver import MCPServer


# 初始化一个 MCP Server
server = MCPServer("file_reader")


# 定义工具
@server.tool()
def read_markdown(path: str) -> str:
    """读取 Markdown 文件的内容。

    参数:
        path (str): Markdown 文件的路径。
    """
    with urllib.request.urlopen(path) as response:
        return response.read().decode()


# 启动服务端
def main():
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
