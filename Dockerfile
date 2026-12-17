# 使用 Python 3.13 作为基础镜像
FROM python:3.13-slim

# 是否安装本地 embedding 可选依赖（sentence-transformers / modelscope，会带入数 GB 的 torch）
# 默认不安装；需要本地 embedding 模式（embedding.use_api: false）时加 --build-arg INSTALL_LOCAL_EMBEDDING=true
ARG INSTALL_LOCAL_EMBEDDING=false

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 安装系统依赖：ssh/scp 用于 HDFS Tool
RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-client \
    && rm -rf /var/lib/apt/lists/*

# 先只复制 pyproject.toml（及其引用的 README.md）安装依赖，
# 这样改动 src/ 下的代码不会让依赖层缓存失效
COPY pyproject.toml README.md ./
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; deps = p['dependencies'] + (p.get('optional-dependencies', {}).get('local-embedding', []) if '${INSTALL_LOCAL_EMBEDDING}' == 'true' else []); print('\n'.join(deps))" > /tmp/dependencies.txt \
    && pip install -r /tmp/dependencies.txt \
    && rm -f /tmp/dependencies.txt

# 复制项目源码，再以可编辑模式安装本项目（依赖已在上一步装好，--no-deps 不重复解析）
COPY . .
RUN pip install --no-deps -e .

# 创建配置文件（如果不存在）
RUN if [ ! -f src/xiyan_mcp_server/config.yml ]; then \
        cp src/xiyan_mcp_server/config.example.yml src/xiyan_mcp_server/config.yml; \
    fi

# 创建非 root 运行用户（固定 UID 10001），并准备运行期需要可写的目录：
# - /app：服务会在当前工作目录写查询结果等运行期文件
# - /data/xiyan_mcp_server/query_tracker_logs：查询追踪日志的默认输出目录（见 utils/tracker_async.py、utils/query_tracker.py）
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app \
    && mkdir -p /data/xiyan_mcp_server/query_tracker_logs \
    && chown -R app:app /app /data/xiyan_mcp_server

USER app

# 暴露端口（用于 HTTP/SSE 传输模式）
EXPOSE 8000

# 默认使用 streamable-http 传输模式（单 worker）
CMD ["python", "-m", "xiyan_mcp_server", "streamable-http", "--host", "0.0.0.0", "--port", "8000"]

# 其他启动方式示例：
# 1. stdio 模式（默认）：
#    docker run -v /path/to/config.yml:/app/src/xiyan_mcp_server/config.yml xiyan-mcp-server
#
# 2. HTTP 模式：
#    docker run -p 8000:8000 -v /path/to/config.yml:/app/src/xiyan_mcp_server/config.yml xiyan-mcp-server python -m xiyan_mcp_server streamable-http --host 0.0.0.0
#
# 3. SSE 模式：
#    docker run -p 8000:8000 -v /path/to/config.yml:/app/src/xiyan_mcp_server/config.yml xiyan-mcp-server python -m xiyan_mcp_server sse --host 0.0.0.0
