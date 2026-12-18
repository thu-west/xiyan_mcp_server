"""streamable-http 模式下附加到 Starlette app 上的 HTTP 路由（健康检查、指标）与 Host 白名单配置。"""
import os

from . import lifespan, state


def add_health_routes(mcp_app):
    """在 MCP app 上直接添加健康检查端点
    
    提供：
    - /health/live: 存活检查
    - /health/ready: 就绪检查（考虑初始化和 draining 状态）
    - /metrics: 运行时指标（JSON 格式）
    
    注意：不能用 Mount 包裹 MCP app，否则 MCP SDK 的 lifespan 不会被触发。
    """
    from starlette.routing import Route
    from starlette.responses import JSONResponse, PlainTextResponse
    
    async def health_live(request):
        return PlainTextResponse("ok")
    
    async def health_ready(request):
        rc = state.runtime_controller
        if lifespan.runtime_init_error is not None and not lifespan.lifespan_initialized:
            return PlainTextResponse("init failed", status_code=503)
        if rc is None:
            return PlainTextResponse("initializing", status_code=503)
        if rc.is_ready:
            return PlainTextResponse("ready")
        return PlainTextResponse("not ready", status_code=503)
    
    async def metrics_endpoint(request):
        rc = state.runtime_controller
        if rc is None:
            return JSONResponse({"error": "not initialized"}, status_code=503)
        return JSONResponse(rc.get_metrics_snapshot())
    
    # 直接在 MCP app 的 router 中插入健康检查路由（优先匹配）
    health_routes = [
        Route("/health/live", health_live),
        Route("/health/ready", health_ready),
        Route("/metrics", metrics_endpoint),
    ]
    # 插入到路由列表开头，确保优先匹配
    mcp_app.router.routes = health_routes + mcp_app.router.routes
    return mcp_app


def get_allowed_hosts() -> list:
    """从环境变量或配置获取允许的 Host 列表
    
    环境变量 ALLOWED_HOSTS 用逗号分隔。
    默认允许所有 Host（向后兼容）。
    """
    env_hosts = os.getenv("ALLOWED_HOSTS", "")
    if env_hosts:
        return [h.strip() for h in env_hosts.split(",") if h.strip()]
    return ["*"]
