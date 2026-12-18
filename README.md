<div align="center">
  <img src="https://raw.githubusercontent.com/XGenerationLab/XiYan-SQL/main/xiyanGBI.png" height="80" alt="XiYan Logo">
  <h1>XiYan MCP Server</h1>
  <p>
    <b>基于阿里 XiYanSQL 框架改造的 Model Context Protocol (MCP) 服务器</b>
  </p>
  <p>
    支持通过自然语言查询 GreptimeDB、CockroachDB、MySQL、PostgreSQL 等数据库
  </p>

  <p>
    <a href="https://opensource.org/licenses/Apache-2.0">
      <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0">
    </a>
    <a href="https://www.python.org/">
      <img src="https://img.shields.io/badge/Python-3.13+-blue.svg" alt="Python 3.13+">
    </a>
    <a href="https://github.com/4iKZ/xiyan_mcp_server">
      <img src="https://img.shields.io/github/stars/4iKZ/xiyan_mcp_server?style=social" alt="GitHub stars">
    </a>
    <a href="https://github.com/4iKZ/xiyan_mcp_server/releases">
      <img src="https://img.shields.io/github/v/release/4iKZ/xiyan_mcp_server" alt="Release">
    </a>
  </p>
</div>

---

## 目录

- [项目概述](#项目概述)
- [核心特性](#核心特性)
- [安装](#安装)
- [配置](#配置)
- [启动服务](#启动服务)
- [健康检查与监控](#健康检查与监控)
- [API 使用](#api-使用)
- [Docker 部署](#docker-部署)
- [可用工具](#可用工具)
- [项目架构](#项目架构)
- [与原项目的主要差异](#与原项目的主要差异)
- [Schema 知识库管理](#schema-知识库管理)
- [测试](#测试)
- [常见问题](#常见问题)
- [更新日志](#更新日志)
- [开源许可](#开源许可)
- [引用](#引用)

---

## 项目概述

本项目基于 [XGenerationLab/xiyan_mcp_server](https://github.com/XGenerationLab/xiyan_mcp_server) 进行深度改造，增强了以下功能：

- 支持 GreptimeDB 时序数据库
- 支持 CockroachDB 分布式数据库
- Schema 语义过滤与延迟加载优化
- 灵活的 Embedding 模型配置（云端 API / 本地 vLLM）
- 本地 vLLM 模型支持
- 多格式输出（Markdown、JSON、CSV）
- SQL 自动修复机制（按错误类型区分重试次数，最多 3 次）

## 核心特性

### 数据库支持
- **GreptimeDB**（时序数据库）
- **CockroachDB**（分布式关系型数据库）
- **MySQL**
- **PostgreSQL**
- **SQLite**

### 模型支持
- **通用 LLMs**（GPT、Qwen-Max 等）
- **XiYanSQL-QwenCoder** 系列模型
- **本地 vLLM** 部署模型

### 性能优化
- Redis 语义 Schema 检索
- 列信息延迟加载
- 全局数据库连接池（支持高并发查询，通过 `config.yml` 的 `database_pool` 配置）
  - 默认连接池大小：6（`pool_size`）
  - 默认最大溢出连接数：0（`max_overflow`）
  - 默认获取连接超时：5 秒（`pool_timeout_seconds`）
  - 自动连接回收与健康检查
- SQL 自动错误修复
- 多线程安全设计（支持 SQLite 并发访问）

## 安装

### 系统要求
- Python 3.13+
- Redis（可选，用于 Schema 过滤）

### 方式 1：从源码安装

```bash
# 克隆仓库
git clone https://github.com/4iKZ/xiyan_mcp_server.git
cd xiyan_mcp_server

# 安装依赖
pip install -e .

# 如使用本地 embedding 模型（config.yml 中 embedding.use_api: false），需额外安装可选依赖
pip install -e '.[local-embedding]'
```

使用云端 ModelScope API 或本地 vLLM API（`embedding.use_api: true`）时，`pip install -e .` 即可；只有本地 embedding 模型模式（`embedding.use_api: false`）需要安装 `local-embedding` 可选依赖（包含 `sentence-transformers`、`modelscope`，以及 modelscope pipeline 需要的 `addict`、`datasets`）。

### 方式 2：从 Release 安装

```bash
# 下载特定版本的源码
wget https://github.com/4iKZ/xiyan_mcp_server/archive/refs/tags/v0.2.0.tar.gz
tar -xzf v0.2.0.tar.gz
cd xiyan_mcp_server-0.2.0

# 安装依赖
pip install -e .
```

## 配置

编辑 `src/xiyan_mcp_server/config.yml`：

### 基础配置

```yaml
model:
  name: "/share/modelscope/XiYanSQL-QwenCoder-14B-2504"
  key: "not-needed"
  url: "http://10.0.0.8:10000/v1/"

database:
  system: "cockroach"        # 可选：greptimedb, mysql, postgresql, sqlite
  dialect: "greptimedb"      # 数据库方言
  host: "10.0.0.8"
  port: 4003
  user: "root"
  password: ""
  database: "public"

schema_filter:
  enabled: true
  knowledge_dir: "json"
  top_k: 5
  score_threshold: 0.4
  # table_list: "path/to/table_list.txt"  # 可选：表名清单文件（每行一个表名）
```

**重要**：`json/` 目录必须包含数据库 Schema 的 JSON 格式说明文档，否则语义检索功能无法使用。这些文档需要手动编写或通过脚本生成。

### Redis 配置

```yaml
redis:
  host: "localhost"
  port: 6379
  password: ""
  index_name: "xiyan_schema"
```

### 运行时与并发配置（可选）

以下配置段在 `src/xiyan_mcp_server/config.example.yml` 中给出，省略时使用默认值：

```yaml
runtime:
  max_in_flight: 4                # 单进程最大同时处理请求数
  max_waiters: 8                  # 最大排队请求数
  admission_wait_seconds: 5       # 排队等待上限（秒）
  get_data_deadline_seconds: 180  # get_data 请求超时（秒）
  hdfs_deadline_seconds: 300      # HDFS 请求超时（秒）
  max_result_rows: 50000          # 结果最大行数（同时作用于 get_data 和 HDFS 导出）

concurrency:
  llm: 2                          # LLM 每组并发上限
  schema_metadata: 2              # Schema 元数据并发上限
  sql: 4                          # SQL 执行并发上限
  hdfs: 2                         # HDFS 并发上限

database_pool:
  pool_size: 6                    # 连接池大小
  max_overflow: 0                 # 最大溢出连接数
  pool_timeout_seconds: 5         # 获取连接超时（秒）
  query_timeout_seconds: 60       # 查询超时（秒）
  metadata_reserved_connections: 2  # 元数据保留连接数

hdfs_timeouts:
  connect_timeout_seconds: 10     # SSH 连接超时（秒）
  scp_timeout_seconds: 60         # SCP 传输超时（秒）
  put_timeout_seconds: 120        # HDFS put 超时（秒）
  kill_grace_seconds: 2           # 进程终止宽限期（秒）

tracker:
  queue_capacity: 1000            # 追踪队列容量
  batch_size: 50                  # 批量写入大小
  flush_interval_seconds: 1       # 刷新间隔（秒）
  shutdown_flush_seconds: 5       # 关闭时刷新超时（秒）
```

**说明**：
- `runtime`：请求准入与超时控制。最多同时处理 `max_in_flight` 个请求，超出部分最多排队 `max_waiters` 个、等待不超过 `admission_wait_seconds` 秒；`max_result_rows` 同时限制 `get_data` 和 HDFS 导出的最大返回行数。
- `concurrency`：各阶段并发上限（LLM、Schema 元数据、SQL、HDFS）。
- `database_pool`：数据库连接池参数，直接作用于数据库引擎（不再修改 `utils/db_util.py` 的 `POOL_CONFIG`）。容量必须满足 `pool_size + max_overflow >= concurrency.sql + metadata_reserved_connections`，否则启动校验失败。默认 `pool_size: 6`、`max_overflow: 0`、`pool_timeout_seconds: 5`。
- `hdfs_timeouts`：HDFS 上传的 SSH/SCP/put 超时与进程终止宽限期。
- `tracker`：查询追踪日志的队列容量、批量写入大小、刷新间隔与关闭刷新超时。

### Embedding 配置（重要）

**注意：切换 embedding 模型后，必须重新生成 Redis 索引：**

```bash
python scripts/index_knowledge.py --config src/xiyan_mcp_server/config.yml --rebuild
```

#### 选项 1：云端 ModelScope API（推荐）

全精度模型，效果最佳：

```yaml
embedding:
  model: "Qwen/Qwen3-Embedding-8B"
  use_api: true
  api_key: "your-modelscope-api-key"
  vector_dim: 4096
```

#### 选项 2：本地 vLLM API

需自行部署 embedding 模型：

```yaml
embedding:
  model: "Qwen/Qwen3-Embedding-8B"
  use_api: true
  use_vllm_format: true
  api_url: "http://localhost:10001/v1/"
  api_key: "not-needed"
  vector_dim: 4096
```

**注意事项：**
- 使用 4bit 量化可能导致向量区分度下降，建议使用 FP16/BF16 量化
- 云端 API 会自动添加 `encoding_format="float"` 参数获取全精度向量

## 启动服务

### 方式 1：直接启动

```bash
# stdio 模式（默认）
python -m xiyan_mcp_server

# HTTP 模式
python -m xiyan_mcp_server streamable-http --host 0.0.0.0 --port 8000

# SSE 模式
python -m xiyan_mcp_server sse --host 0.0.0.0 --port 8000
```

### 方式 2：Systemd 服务

```bash
systemctl start xiyan-mcp-server
systemctl status xiyan-mcp-server
```

### 方式 3：查看日志

```bash
tail -f /tmp/xiyan_server.log
```

## 健康检查与监控

以下接口仅在 `streamable-http` 模式下提供：

| 接口 | 说明 |
|---|---|
| `GET /health/live` | 存活检查：进程存活即返回 200 `ok` |
| `GET /health/ready` | 就绪检查：服务启动并完成初始化后返回 200 `ready`；初始化失败或排空（draining）时返回 503 |
| `GET /metrics` | 以 JSON 格式返回运行时指标（活跃/等待/拒绝请求数、阶段耗时、连接池状态、事件循环延迟等） |

`docker-compose.yml` 的健康检查使用 `/health/live`。

## API 使用

### 初始化会话

```python
import requests

base_url = "http://localhost:8000/mcp"
headers = {
    "Content-Type": "application/json",
    "Accept": "application/json, text/event-stream"
}

# 初始化
init_request = {
    "jsonrpc": "2.0",
    "method": "initialize",
    "params": {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "test-client", "version": "1.0"}
    },
    "id": 1
}

resp = requests.post(base_url, headers=headers, json=init_request, timeout=60)
session_id = resp.headers.get("Mcp-Session-Id")
```

### 查询数据

```python
headers["Mcp-Session-Id"] = session_id

call_request = {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": {
        "name": "get_data",
        "arguments": {
            "query": "查询最近5小时数据库集群的平均内存使用率",
            "format": "markdown"  # markdown, json, csv
        }
    },
    "id": 2
}

resp = requests.post(base_url, headers=headers, json=call_request, timeout=300)
```

## Docker 部署

### 方式 1：使用 Docker 命令

```bash
# 构建镜像（默认不含本地 embedding 依赖）
docker build -t xiyan-mcp-server .

# 如需本地 embedding 模型（embedding.use_api: false），构建时安装 local-embedding 可选依赖
docker build --build-arg INSTALL_LOCAL_EMBEDDING=true -t xiyan-mcp-server .

# 运行容器（stdio 模式）
docker run -v $(pwd)/src/xiyan_mcp_server/config.yml:/app/src/xiyan_mcp_server/config.yml \
           xiyan-mcp-server

# 运行容器（HTTP 模式）
docker run -p 8000:8000 \
           -v $(pwd)/src/xiyan_mcp_server/config.yml:/app/src/xiyan_mcp_server/config.yml \
           xiyan-mcp-server \
           python -m xiyan_mcp_server streamable-http --host 0.0.0.0
```

### 方式 2：使用 Docker Compose（推荐）

```bash
# 启动服务
docker-compose up -d

# 查看日志
docker-compose logs -f xiyan-mcp-server

# 停止服务
docker-compose down
```

**提示**：编辑 `docker-compose.yml` 可以：
- 切换传输模式（stdio/HTTP/SSE）
- 添加 Redis 和 GreptimeDB 依赖服务
- 配置环境变量

**说明**：默认镜像不包含本地 embedding 依赖，需要时使用 `INSTALL_LOCAL_EMBEDDING=true` 构建；容器以非 root 用户（UID 10001）运行。

## 可用工具

### get_data

通过自然语言查询数据库并返回结果。

参数：
- `query`（必填）：自然语言查询问题
- `format`（可选）：输出格式
  - `markdown`：表格格式（默认）
  - `json`：JSON 格式
  - `csv`：CSV 格式

### query_and_upload_to_hdfs

通过自然语言查询数据库，将查询结果转换为 Parquet 文件并上传到 HDFS，返回 HDFS 文件路径（需要配置 `hdfs.enabled: true`）。

参数：
- `query`（必填）：自然语言查询问题，可包含 HDFS 路径描述
- `session_id`（可选，默认 `""`）：会话 ID，用于 Parquet 文件命名（提供 `hdfs_path` 时忽略）
- `hdfs_path`（可选，默认 `""`）：自定义 HDFS 存储路径
  - 留空：自动生成时间戳目录和文件名
  - `filename`：作为时间戳目录下的文件名，如 `my_report` → `{root}/{ts}_batch_001/parquet/my_report.parquet`
  - `dir/`：以 `/` 结尾表示目录，文件名自动生成
  - `dir/filename`：完整相对路径，如 `project/report` → `{root}/project/report.parquet`
- `run_tag`（可选）：实验运行标签，用于区分追踪日志文件名和记录字段

## 项目架构

```
src/xiyan_mcp_server/
├── server.py           # MCP 服务入口：FastMCP 实例、工具/资源注册、main()
├── config.py           # 配置加载（导入时读取 config.yml）
├── state.py            # 进程级单例：数据库、Redis、Embedding、Schema 检索器、运行时控制器
├── schema_env.py       # Schema 过滤开关、表名清单与 Schema 缓存
├── lifespan.py         # 运行时组件初始化（lifespan / 启动时）
├── query_flow.py       # get_data 工具实现
├── hdfs_flow.py        # query_and_upload_to_hdfs 工具实现
├── sql_pipeline.py     # SQL 生成、执行与修复
├── prompts.py          # SQL 生成与修复提示词
├── tracking.py         # 查询追踪记录拼装
├── resources.py        # Schema 资源读取
├── http_routes.py      # 健康检查路由与 Host 白名单
├── runtime.py          # 运行时契约：准入控制、deadline、错误码
├── database_env.py     # 数据库环境封装
├── config.yml          # 配置文件
├── config.example.yml  # 配置文件模板
└── utils/
    ├── db_util.py              # 数据库连接池
    ├── llm_util.py             # LLM API 调用
    ├── schema_retriever.py     # Schema 检索
    ├── embedding_service.py    # Embedding 服务（支持云端/本地）
    ├── db_source.py            # 数据库元数据
    └── greptimedb_source.py    # GreptimeDB 支持

scripts/
└── index_knowledge.py  # Schema 知识库索引工具

json/                   # Schema 知识库目录
```

## 与原项目的主要差异

1. **GreptimeDB 支持**：新增 GreptimeDB 方言和专用数据源
2. **CockroachDB 支持**：完整支持 CockroachDB 分布式数据库
3. **Schema 优化**：基于 Redis 的语义检索 + 延迟加载
4. **本地模型**：完整支持本地 vLLM 部署
5. **输出格式**：支持 Markdown/JSON/CSV 三种格式
6. **错误处理**：增强 SQL 修复逻辑（按错误类型区分重试次数，最多 3 次）
7. **配置分离**：Embedding 和主模型配置分离
8. **Embedding 灵活性**：支持云端 API 和本地 vLLM 两种部署方式

## Schema 知识库管理

**重要说明**：本项目依赖于 `json/` 目录下的数据库 Schema 解释文档。这些文档可以是：

1. **手动创建**：根据数据库结构手动编写表和列的说明文档
2. **脚本自动生成**：使用数据库脚本自动提取 Schema 信息

如果 `json/` 目录为空或缺少相关文档，Schema 语义检索功能将无法正常工作。请确保在使用前准备好这些文档。

### 首次索引

将 `json/` 目录下的数据库 Schema 信息索引到 Redis：

```bash
python scripts/index_knowledge.py --config src/xiyan_mcp_server/config.yml
```

### 重建索引

**注意：以下情况需要重建索引：**

- 切换 Embedding 模型（云端 API ↔ 本地 vLLM）
- 更换 Embedding 模型版本
- 修改数据库 Schema 结构
- 调整向量维度配置

```bash
python scripts/index_knowledge.py --config src/xiyan_mcp_server/config.yml --rebuild
```

### 检索失败时的退回行为

当 Schema 检索失败或 Schema 过滤初始化失败时：

- 配置了 `schema_filter.table_list`（表名清单文件，每行一个表名）：使用表名清单模式的精简 M-Schema（与 `schema_filter.enabled: false` 时相同）；
- 未配置 `table_list`：使用完整 Schema。

> **提示**：库里表很多时建议配置 `schema_filter.table_list`，否则退回完整 Schema 可能超出模型上下文窗口，导致请求失败。

### 检查 Schema

本项目无需独立检查脚本。可通过以下方式验证 Schema 配置正确性:

- 启动 MCP server,读取 `greptimedb://<database>` 资源查看完整 schema
- 启用 schema_filter 后,观察 query_tracker 日志中的 filtered_table_names 字段
- 离线分析: 用 `scripts/analyze_judge_results.py` 评估 SQL 生成质量

对应命令参考 `docs/dev-guide/EXPERIMENT_COMMANDS.md`。

## 测试

```bash
# 单元测试（默认，无需外部服务）
pytest

# 集成测试（需要 localhost:8000 上的 MCP Server）
pytest -m integration

# 端到端批量查询测试
pytest -m e2e

# 带覆盖率运行
pytest --cov=xiyan_mcp_server --cov-report=term-missing
```

## 常见问题

### 1. Python 版本要求

本项目需要 Python 3.13 或更高版本。

### 2. Redis 连接失败

确保 Redis 服务正在运行：

```bash
# 检查 Redis 状态
systemctl status redis

# 启动 Redis
systemctl start redis
```

### 3. Embedding 模型切换

切换 embedding 模型后，必须重新生成 Redis 索引，否则会影响检索效果。

### 4. Docker 容器无法访问数据库

确保容器网络可以访问数据库服务，可以使用 `docker network` 或 `--network host` 模式。

### 5. 并发连接数限制

数据库连接池默认 `pool_size: 6`、`max_overflow: 0`、`pool_timeout_seconds: 5`。如果需要更高的并发，请在 `config.yml` 的 `database_pool` 段调整：

```yaml
database_pool:
  pool_size: 20             # 增加连接池大小
  max_overflow: 30          # 增加最大溢出连接数
```

**注意**：连接池容量必须满足 `pool_size + max_overflow >= concurrency.sql + metadata_reserved_connections`，否则启动校验失败；增加连接数还需要确保数据库服务器能够处理相应数量的并发连接。

### 6. 连接池耗尽

如果出现连接池耗尽的错误，可能的原因：
- 并发请求过多，超过了最大连接数
- 连接没有正确释放（代码 bug）
- 数据库查询时间过长

**解决方案**：
- 在 `config.yml` 的 `database_pool` 段增加 `pool_size` 或 `max_overflow`（容量需满足上面的校验条件）
- 优化慢查询
- 检查代码是否有连接泄露

### 7. json 目录为空或缺少文档

如果 `json/` 目录为空或缺少数据库 Schema 文档，Schema 语义检索功能将无法正常工作。

**解决方案**：
1. 手动创建 JSON 格式的数据库 Schema 文档
2. 使用数据库脚本自动生成 Schema 文档
3. 确保文档包含表名、列名、数据类型和业务说明等信息

## 更新日志

### v0.2.0 (2026-12-17)

**运行时与并发**
- 新增运行时契约：请求准入控制（`max_in_flight` / `max_waiters`）、统一 deadline、统一错误码（`OVERLOADED` / `DEADLINE_EXCEEDED` / `SERVER_DRAINING` / `NOT_READY`）
- 数据库执行、LLM 调用（分组限流的 LLM Gateway）、Embedding、HDFS 上传、查询追踪全部异步化，热路径 I/O 移出事件循环
- 运行时组件在服务启动时初始化；新增 `/health/live` 与 `/health/ready` 健康检查
- 结果行数上限 `runtime.max_result_rows`，默认 50000，同时作用于 `get_data` 和 HDFS 导出

**Schema 检索与 SQL 生成**
- 二级筛选（Stage-2）：向量粗召回后由模型精筛候选表；检索失败或超时时退回全量表清单
- 全量表清单模式与 Schema 缓存预热
- 强化 GreptimeDB 方言规则，按错误类型选择 SQL 修复提示词，自动注入 LIMIT
- 补充 SQL 安全校验

**修复**
- 修复 lifespan 按会话触发导致的崩溃、健康检查端点导致 lifespan 未触发、MCP SDK 会话被 DELETE 请求销毁等问题
- 修复 Stage-2 超时未生效、连接池配置在 `concurrency.sql < 4` 时被误拒、HDFS 路径提取静默失效等问题

**工程**
- `server.py` 按职责拆分为 config、state、sql_pipeline、prompts、query_flow、hdfs_flow 等模块，外部接口不变
- 建立 pytest 测试框架（unit / integration / e2e），新增 GitHub Actions CI（ruff + pytest）
- 依赖整理：本地 Embedding 模型所需依赖移到可选依赖 `local-embedding`；Docker 镜像与多副本部署配置更新
- 新增评测与压测脚本：批量评测、Judge、噪声切换、知识库索引、并发压测
- 移除未使用的 PyPI 发布工作流（PyPI 上的同名包属于上游项目）

### v0.1.5 (2025-02-05) - Beta

**新增功能**
- 支持 GreptimeDB 时序数据库
- 支持 CockroachDB 分布式数据库
- Schema 语义过滤与延迟加载优化
- 数据脱敏处理

**优化改进**
- 修复 Async 函数阻塞问题
- 完善 .gitignore 配置
- 更新 Python 版本要求到 3.13
- 优化依赖版本管理

**Docker 支持**
- 重写 Dockerfile，支持 Python 3.13
- 添加 .dockerignore 文件
- 新增 docker-compose.yml 配置

## 开源许可

本项目基于 Apache 2.0 许可证开源。

## 致谢与原作者

本项目基于 [XGenerationLab/xiyan_mcp_server](https://github.com/XGenerationLab/xiyan_mcp_server) 进行改造。

感谢原项目的所有贡献者：

- XGenerationLab
- ahmedmustahid
- YifuLiu-L
- eltociear
- lwsinclair
- Matvey-Kuk
- willyomg
- ZhuangbilityY

原项目技术支持来自 [XiYan-SQL](https://github.com/XGenerationLab/XiYan-SQL) 框架。

## 引用

如果您在研究中使用了本项目，欢迎引用：

```bibtex
@article{XiYanSQL,
      title={XiYan-SQL: A Novel Multi-Generator Framework For Text-to-SQL},
      author={Yifu Liu and Yin Zhu and Yingqi Gao and Zhiling Luo and Xiaoxia Li and Xiaorong Shi and Yuntao Hong and Jinyang Gao and Yu Li and Bolin Ding and Jingren Zhou},
      year={2025},
      eprint={2507.04701},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2507.04701},
}
```
