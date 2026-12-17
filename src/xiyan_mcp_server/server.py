import argparse
import asyncio
import logging
import signal
from typing import Optional

from starlette.middleware.trustedhost import TrustedHostMiddleware

from mcp.server import FastMCP
from mcp.types import TextContent

from . import config, hdfs_flow, http_routes, lifespan, query_flow, resources, state

# scripts/run_judge_batch.py 通过 server 导入 create_db_source，保留这个导出
from .state import create_db_source as create_db_source

logger = logging.getLogger("xiyan_mcp_server")

signal.signal(signal.SIGINT, state.signal_handler)
signal.signal(signal.SIGTERM, state.signal_handler)

logger.info("正在初始化 FastMCP...")

mcp = FastMCP("xiyan", lifespan=lifespan.app_lifespan, **config.mcp_config)
logger.info("FastMCP 初始化完成")

logger.info("正在注册资源和工具...")
@mcp.resource(
    config.dialect_scheme
    + "://"
    + (
        config.global_db_config.get("db_path", "")
        if config.dialect.lower() == "sqlite"
        else "/" + config.global_db_config.get("database", "")
    )
)
async def read_resource() -> str:
    """读取数据库 Schema，支持 TTL 缓存和表数量限制"""
    # 渲染 Schema 可能触发查库（延迟加载列信息），放到线程中执行，避免阻塞事件循环
    return await asyncio.to_thread(resources.read_schema_resource_sync)


@mcp.resource(config.dialect_scheme + "://{table_name}", name="read_resource")
async def read_table_resource(table_name: str) -> str:
    """Read table contents."""
    # 反射表结构和查询都是同步 DB I/O，放到线程中执行，避免阻塞事件循环
    return await asyncio.to_thread(resources.read_table_resource_sync, table_name)


@mcp.tool()
async def get_data(
    query: str,
    format: str = "markdown",
    stage2_enabled: Optional[bool] = None,
    stage1_n: Optional[int] = None,
    stage2_m: Optional[int] = None,
    run_tag: Optional[str] = None,
) -> list[TextContent]:
    """Fetch the data from database through a natural language query

    Args:
        query: The query in natural language
        format: Output format - 'markdown' (default), 'json', or 'csv'
        stage2_enabled: 临时覆盖配置中的二级筛选开关（None 表示用配置默认值）。
            实验中可逐条切换，例如 True 启用、False 关闭。
        stage1_n: 临时覆盖向量粗召回数量（仅在二级筛选启用时生效）
        stage2_m: 临时覆盖模型精筛保留数量（仅在二级筛选启用时生效）
        run_tag: 实验运行标签（如 "n20m5_flash"），同一天跑不同 (N,M) 配比时区分用；
            传入后追踪文件会变成 query_tracker_{date}_{tag}.jsonl，且每条记录会带 run_tag 字段。
    """
    return await query_flow.run_get_data(
        query, format=format, stage2_enabled=stage2_enabled, stage1_n=stage1_n, stage2_m=stage2_m, run_tag=run_tag
    )


@mcp.tool()
async def query_and_upload_to_hdfs(query: str, session_id: str = "", hdfs_path: str = "", run_tag: Optional[str] = None) -> list[TextContent]:
    """Execute natural language query and upload results to HDFS in parquet format

    This tool performs the following steps:
    1. Translates natural language to SQL using LLM
    2. Executes the SQL query on the database
    3. Converts results to Parquet format
    4. Uploads the Parquet file to HDFS
    5. Returns the HDFS file path

    Args:
        query: The query in natural language. Can include HDFS path descriptions like:
            - "查询xxx的前10条数据，上传到HDFS" (default path)
            - "查询xxx的前10条数据，命名为my_report上传到HDFS" (custom filename)
            - "查询xxx的前10条数据，上传到HDFS的test_batch目录下" (custom dir)
            - "查询xxx的前10条数据，保存到project/report" (full path)
        session_id: Optional session ID for file naming (ignored if hdfs_path is provided)
        hdfs_path: Custom HDFS storage path. Supports:
            - Empty (default): auto-generate timestamp-based directory and filename
            - "filename": use as filename under timestamp directory
              e.g. "my_report" -> {root}/{ts}_batch_001/parquet/my_report.parquet
            - "dir/": trailing slash means directory, filename auto-generated
              e.g. "project_a/" -> {root}/project_a/{ts}.parquet
            - "dir/filename": full path with filename
              e.g. "project/report" -> {root}/project/report.parquet

    Returns:
        HDFS path where the parquet file is stored (e.g., "/user_custom_data/20250415_143022_batch_001/parquet/result.parquet")

    Raises:
        RuntimeError: If HDFS is not enabled or upload fails
    """
    return await hdfs_flow.run_hdfs_upload(query, session_id=session_id, hdfs_path=hdfs_path, run_tag=run_tag)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Run MCP server.")
    parser.add_argument(
        "transport",
        nargs="?",
        default="stdio",
        choices=["stdio", "streamable-http", "sse"],
        help="Transport type (stdio, streamable-http or sse)",
    )
    parser.add_argument(
        "--host", default="localhost", help="host for the http transport"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="port for the http transport"
    )
    args = parser.parse_args()

    if args.transport == "streamable-http":
        mcp.settings.port = args.port
        mcp.settings.host = args.host
        # 禁用 MCP SDK 内置的 DNS rebinding protection
        mcp.settings.transport_security = None
        logger.info(f"MCP server running at {args.host}:{args.port}")

        # 获取原始 Starlette app
        app = mcp.streamable_http_app()

        # 添加健康检查路由（直接插入 router，不影响 SDK lifespan）
        http_routes.add_health_routes(app)

        # 服务启动时即初始化运行时组件（不等第一个 MCP 会话）
        lifespan.wrap_app_with_runtime_init(app)

        # 添加 TrustedHostMiddleware（Host 白名单）
        allowed_hosts = http_routes.get_allowed_hosts()
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
        logger.info(f"Host 白名单: {allowed_hosts}")

        # 使用 SDK 官方启动方式（anyio.run + await server.serve）
        import anyio

        async def _serve():
            uvicorn_config = uvicorn.Config(
                app,
                host=args.host,
                port=args.port,
                log_level="info",
                timeout_graceful_shutdown=40,
            )
            server = uvicorn.Server(uvicorn_config)
            await server.serve()

        anyio.run(_serve)

    elif args.transport == "sse":
        mcp.settings.port = args.port
        mcp.settings.host = args.host
        logger.info(f"MCP server running at {args.host}:{args.port}")
        # SSE 使用 mcp.run() 的内置支持
        mcp.run(transport="sse")
    else:
        mcp.run(transport=args.transport)


logger.info("Server 模块加载完成")

if __name__ == "__main__":
    main()
