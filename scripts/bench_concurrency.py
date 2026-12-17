#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""并发压测脚本：对运行中的 MCP 服务（streamable-http）并发调用 get_data。

度量单请求延迟、并发吞吐，以及压测期间 /health/live 的响应延迟（事件循环是否被阻塞）。

用法:
    PYTHONPATH=/data/pipspace python3 scripts/bench_concurrency.py \
        --input dataset/cockroach_nl2sql_100_queries_by_level.jsonl \
        --label main-c8 --concurrency 8 --out bench_out/main-c8

对比两次运行（只读 summary.json，不发任何请求）:
    python3 scripts/bench_concurrency.py --compare \
        bench_out/main-c8/summary.json bench_out/opt-c8/summary.json

仅依赖 stdlib + mcp + httpx。
"""

import argparse
import asyncio
import datetime as dt
import json
import math
import random
import sys
import time
import unicodedata
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import httpx
from mcp import ClientSession
from mcp.client import streamable_http as _streamable_http

# 失败响应前缀，与 server.py / runtime.py 的实际返回保持一致：
#   错误:           call_xiyan 返回 res["error"]
#   错误[           runtime.py error_response(ErrorCode.*)
#   内部错误        get_data 未预期异常
#   服务器正在关闭  is_shutting_down 拒绝新请求
#   数据库连接失败  call_xiyan 获取 db_source 异常
#   Error:          format_result 英文错误兜底
FAILURE_PREFIXES = ("错误:", "错误[", "内部错误", "服务器正在关闭", "数据库连接失败", "Error:")
FAILURE_MARKERS = ("DEADLINE_EXCEEDED",)
HEALTH_INTERVAL_SECONDS = 0.2
HEALTH_TIMEOUT_SECONDS = 5.0
ERROR_SUMMARY_CHARS = 200
DEFAULT_URL = "http://127.0.0.1:8000/mcp"
DEFAULT_HEALTH_URL = "http://127.0.0.1:8000/health/live"
DEFAULT_OUT_ROOT = "bench_out"


@dataclass(frozen=True)
class BenchQuery:
    query_id: Any
    query: str
    level: str


def load_queries(path, *, query_field: str = "query", level_field: str = "level") -> list[BenchQuery]:
    """读取 jsonl 题库；字段名默认与 scripts/batch_test_queries.py 一致（query / level）。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到题库文件: {path}")
    queries: list[BenchQuery] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            query = record.get(query_field)
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"{path}:{lineno} 缺少题目字段 {query_field!r}")
            level = record.get(level_field)
            queries.append(
                BenchQuery(
                    query_id=record.get("id", lineno),
                    query=query.strip(),
                    level=str(level) if level is not None else "?",
                )
            )
    return queries


def stratified_sample(queries: list[BenchQuery], sample_size: int, *, seed: int = 42) -> list[BenchQuery]:
    """按 level 分层均匀抽样：各 level 内用 seed 打乱，再各 level 轮流取。"""
    if sample_size <= 0:
        return []
    if sample_size >= len(queries):
        return list(queries)
    buckets: dict[str, list[BenchQuery]] = {}
    for item in queries:
        buckets.setdefault(item.level, []).append(item)
    rng = random.Random(seed)
    levels = sorted(buckets)
    for level in levels:
        rng.shuffle(buckets[level])
    picked: list[BenchQuery] = []
    cursor = {level: 0 for level in levels}
    while len(picked) < sample_size:
        progressed = False
        for level in levels:
            if len(picked) >= sample_size:
                break
            idx = cursor[level]
            if idx < len(buckets[level]):
                picked.append(buckets[level][idx])
                cursor[level] = idx + 1
                progressed = True
        if not progressed:
            break
    return picked


def percentile(values: list[float], p: float) -> float:
    """线性插值分位数（0~100），空列表返回 0.0。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (p / 100.0)
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return float(ordered[low])
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def is_failure(text: str, *, is_error: bool = False) -> bool:
    """判断一次 get_data 调用是否失败；调用抛异常也记为失败。"""
    if is_error:
        return True
    stripped = (text or "").lstrip()
    if stripped.startswith(FAILURE_PREFIXES):
        return True
    return any(marker in stripped for marker in FAILURE_MARKERS)


def extract_text(result: Any) -> str:
    """从 MCP CallToolResult 中提取文本内容。"""
    parts = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    return "".join(parts)


def error_excerpt(text: str, limit: int = ERROR_SUMMARY_CHARS) -> str:
    """错误摘要：去空白后截取前 limit 个字符。"""
    return (text or "").strip()[:limit]


def summarize(
    *,
    label: str,
    concurrency: int,
    records: list[dict],
    health_samples: list[dict],
    wall_seconds: float,
) -> dict:
    """聚合压测结果：成功率、吞吐、请求延迟分位、健康探针指标。"""
    total = len(records)
    succeeded = sum(1 for r in records if r.get("success"))
    latencies = [r["elapsed_ms"] for r in records]
    health_latencies = [s["latency_ms"] for s in health_samples]
    return {
        "label": label,
        "concurrency": concurrency,
        "total": total,
        "succeeded": succeeded,
        "failed": total - succeeded,
        "success_rate": round(succeeded / total, 4) if total else 0.0,
        "wall_seconds": round(wall_seconds, 3),
        "throughput_rps": round(succeeded / wall_seconds, 3) if wall_seconds > 0 else 0.0,
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 1),
            "p95": round(percentile(latencies, 95), 1),
            "max": round(max(latencies), 1) if latencies else 0.0,
        },
        "health": {
            "samples": len(health_samples),
            "p50_ms": round(percentile(health_latencies, 50), 1),
            "p95_ms": round(percentile(health_latencies, 95), 1),
            "max_ms": round(max(health_latencies), 1) if health_latencies else 0.0,
            "non_200": sum(1 for s in health_samples if s.get("status") != 200),
        },
    }


COMPARE_ROWS = (
    ("并发", ("concurrency",), "int"),
    ("题目数", ("total",), "int"),
    ("成功数", ("succeeded",), "int"),
    ("成功率", ("success_rate",), "rate"),
    ("墙钟时长(s)", ("wall_seconds",), "num"),
    ("吞吐(req/s)", ("throughput_rps",), "num"),
    ("延迟 p50(ms)", ("latency_ms", "p50"), "num"),
    ("延迟 p95(ms)", ("latency_ms", "p95"), "num"),
    ("延迟 max(ms)", ("latency_ms", "max"), "num"),
    ("健康 p50(ms)", ("health", "p50_ms"), "num"),
    ("健康 p95(ms)", ("health", "p95_ms"), "num"),
    ("健康 max(ms)", ("health", "max_ms"), "num"),
    ("健康非200", ("health", "non_200"), "int"),
)


def _dig(summary: dict, path: tuple[str, ...]) -> Optional[float]:
    value: Any = summary
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _format_value(value: Optional[float], kind: str) -> str:
    if value is None:
        return "n/a"
    if kind == "rate":
        return f"{value * 100:.1f}%"
    if kind == "int":
        return f"{value:.0f}"
    return f"{value:.2f}"


def _format_change(base: Optional[float], new: Optional[float]) -> str:
    if base is None or new is None:
        return "n/a"
    if base == 0:
        return "+0.0%" if new == 0 else "n/a"
    return f"{(new - base) / base * 100:+.1f}%"


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _render_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    widths = [max(_display_width(str(cell)) for cell in col) for col in zip(headers, *rows)]
    lines = []
    for row in (headers, *rows):
        cells = [str(cell) + " " * (widths[i] - _display_width(str(cell))) for i, cell in enumerate(row)]
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)


def render_comparison(summary_a: dict, summary_b: dict) -> str:
    """渲染两个 summary 的逐项对比表（数值 + 变化百分比）。"""
    headers = (
        "指标",
        f"A: {summary_a.get('label', 'A')}",
        f"B: {summary_b.get('label', 'B')}",
        "变化",
    )
    rows = []
    for title, path, kind in COMPARE_ROWS:
        a, b = _dig(summary_a, path), _dig(summary_b, path)
        rows.append((title, _format_value(a, kind), _format_value(b, kind), _format_change(a, b)))
    return _render_table(headers, rows)


def render_summary(summary: dict) -> str:
    lat, health = summary["latency_ms"], summary["health"]
    return "\n".join(
        [
            f"标签: {summary['label']} | 并发: {summary['concurrency']} | 题目数: {summary['total']}",
            f"成功率: {summary['success_rate'] * 100:.1f}% ({summary['succeeded']}/{summary['total']})"
            f" | 墙钟: {summary['wall_seconds']:.2f}s | 吞吐: {summary['throughput_rps']:.3f} req/s",
            f"请求延迟(ms): p50={lat['p50']:.1f} p95={lat['p95']:.1f} max={lat['max']:.1f}",
            f"健康探针: {health['samples']} 次 | p50={health['p50_ms']:.1f}ms p95={health['p95_ms']:.1f}ms"
            f" max={health['max_ms']:.1f}ms | 非200: {health['non_200']}",
        ]
    )


@asynccontextmanager
async def _open_transport(url: str, read_timeout: float):
    """打开 streamable-http 传输，兼容 mcp SDK 新旧客户端函数名。"""
    if hasattr(_streamable_http, "streamable_http_client"):
        # mcp >= 1.24：新函数由调用方传入 httpx.AsyncClient
        timeout = httpx.Timeout(30.0, read=read_timeout)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with _streamable_http.streamable_http_client(url, http_client=client) as streams:
                yield streams[0], streams[1]
    else:
        async with _streamable_http.streamablehttp_client(
            url, timeout=30.0, sse_read_timeout=read_timeout
        ) as streams:
            yield streams[0], streams[1]


async def call_once(
    session: ClientSession, item: BenchQuery, *, run_tag: str, timeout: float
) -> dict:
    """调用一次 get_data 并记录耗时与成败。"""
    started_at = dt.datetime.now().astimezone().isoformat(timespec="milliseconds")
    arguments = {"query": item.query, "format": "json", "run_tag": run_tag}
    t0 = time.perf_counter()
    try:
        result = await asyncio.wait_for(session.call_tool("get_data", arguments), timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        text = extract_text(result)
        is_error = bool(getattr(result, "isError", False) or getattr(result, "is_error", False))
        success = not is_failure(text, is_error=is_error)
        error = "" if success else (error_excerpt(text) or "工具调用返回错误标记但文本为空")
    except asyncio.TimeoutError:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        success = False
        error = error_excerpt(f"客户端超时: {timeout:.0f}s 内未返回")
    except Exception as e:  # 调用抛异常也记为失败
        elapsed_ms = (time.perf_counter() - t0) * 1000
        success = False
        error = error_excerpt(f"{type(e).__name__}: {e}")
    return {
        "id": item.query_id,
        "query": item.query,
        "level": item.level,
        "started_at": started_at,
        "elapsed_ms": round(elapsed_ms, 1),
        "success": success,
        "error": error,
    }


def _mark_worker_ready(ready_state: dict, ready_event: asyncio.Event) -> None:
    ready_state["count"] += 1
    if ready_state["count"] >= ready_state["total"]:
        ready_event.set()


async def worker(
    url: str,
    queue: "asyncio.Queue[BenchQuery]",
    records: list[dict],
    *,
    run_tag: str,
    timeout: float,
    ready_state: dict,
    ready_event: asyncio.Event,
    start_event: asyncio.Event,
) -> None:
    """一个 worker 独占一个 MCP session：initialize 后等待统一放行，再从共享队列取题。"""
    signalled = False
    try:
        async with _open_transport(url, timeout) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                _mark_worker_ready(ready_state, ready_event)
                signalled = True
                await start_event.wait()
                while True:
                    try:
                        item = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    records.append(await call_once(session, item, run_tag=run_tag, timeout=timeout))
    except BaseException:
        # 建连/初始化失败也要叫醒主协程，否则 ready_event 永远等不到
        if not signalled:
            _mark_worker_ready(ready_state, ready_event)
        raise


async def health_probe(
    client: httpx.AsyncClient, url: str, stop_event: asyncio.Event, samples: list[dict]
) -> None:
    """压测期间每 200ms 探测一次 /health/live，记录延迟与状态码。"""
    while not stop_event.is_set():
        t0 = time.perf_counter()
        status, error = 0, ""
        try:
            status = (await client.get(url)).status_code
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        samples.append(
            {
                "ts": dt.datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "status": status,
                "error": error,
            }
        )
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=HEALTH_INTERVAL_SECONDS)
        except asyncio.TimeoutError:
            pass


async def run_bench(args: argparse.Namespace) -> int:
    items = load_queries(args.input, query_field=args.query_field, level_field=args.level_field)
    selected = stratified_sample(items, args.sample, seed=args.seed)
    if not selected:
        print(f"错误: 题库 {args.input} 没有可压测的题目", file=sys.stderr)
        return 1
    print(f"题库: {args.input} | 共 {len(items)} 题 | 抽样 {len(selected)} 题 (seed={args.seed})")
    print(f"服务: {args.url} | 并发: {args.concurrency} | 标签: {args.label} | 客户端超时: {args.timeout:.0f}s")

    queue: "asyncio.Queue[BenchQuery]" = asyncio.Queue()
    for item in selected:
        queue.put_nowait(item)
    records: list[dict] = []
    run_tag = f"bench_{args.label}"

    ready_state = {"count": 0, "total": args.concurrency}
    ready_event, start_event = asyncio.Event(), asyncio.Event()
    tasks = [
        asyncio.create_task(
            worker(
                args.url,
                queue,
                records,
                run_tag=run_tag,
                timeout=args.timeout,
                ready_state=ready_state,
                ready_event=ready_event,
                start_event=start_event,
            )
        )
        for _ in range(args.concurrency)
    ]
    # 等所有 worker 建连并 initialize 后再起探针，避免把客户端启动耗时算进健康探针和墙钟
    await ready_event.wait()

    health_samples: list[dict] = []
    stop_event = asyncio.Event()
    # 探针的 httpx.AsyncClient 在计时开始前创建（创建 SSL 上下文可能阻塞事件循环）
    async with httpx.AsyncClient(timeout=HEALTH_TIMEOUT_SECONDS) as health_client:
        probe_task = asyncio.create_task(
            health_probe(health_client, args.health_url, stop_event, health_samples)
        )
        wall_start = time.perf_counter()
        start_event.set()
        outcomes: list[Any] = []
        try:
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            wall_seconds = time.perf_counter() - wall_start
            stop_event.set()
            await probe_task

    worker_errors = [f"{type(o).__name__}: {o}" for o in outcomes if isinstance(o, BaseException)]
    if worker_errors:
        print(f"警告: {len(worker_errors)} 个 worker 异常退出: {worker_errors[0]}", file=sys.stderr)
    # worker 异常退出时，队列中剩余的题补记为失败，保证题目数守恒
    while not queue.empty():
        item = queue.get_nowait()
        records.append(
            {
                "id": item.query_id,
                "query": item.query,
                "level": item.level,
                "started_at": dt.datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "elapsed_ms": 0.0,
                "success": False,
                "error": error_excerpt(f"未执行: worker 异常退出 ({worker_errors[0]})" if worker_errors else "未执行"),
            }
        )

    summary = summarize(
        label=args.label,
        concurrency=args.concurrency,
        records=records,
        health_samples=health_samples,
        wall_seconds=wall_seconds,
    )
    out_dir = Path(args.out) if args.out else Path(DEFAULT_OUT_ROOT) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    records.sort(key=lambda r: r["started_at"])
    with (out_dir / "requests.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + render_summary(summary))
    print(f"输出目录: {out_dir}")
    return 0


def run_compare(summary_a_path: str, summary_b_path: str) -> int:
    try:
        summary_a = json.loads(Path(summary_a_path).read_text(encoding="utf-8"))
        summary_b = json.loads(Path(summary_b_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"错误: 读取 summary 失败: {e}", file=sys.stderr)
        return 1
    print(render_comparison(summary_a, summary_b))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="并发压测 MCP 服务 get_data 工具")
    parser.add_argument("--input", help="题库 jsonl 路径")
    parser.add_argument("--query-field", default="query", help="题目字段名（默认 query，与 batch_test_queries.py 一致）")
    parser.add_argument("--level-field", default="level", help="level 字段名（默认 level，与 batch_test_queries.py 一致）")
    parser.add_argument("--sample", type=int, default=16, help="按 level 分层均匀抽样的题目数（默认 16）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--concurrency", type=int, default=1, help="并发 worker 数（默认 1）")
    parser.add_argument("--label", help="本次运行标签（必填，如 main-c8），run_tag 为 bench_<label>")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"MCP 服务地址（默认 {DEFAULT_URL}）")
    parser.add_argument("--health-url", default=DEFAULT_HEALTH_URL, help=f"健康探针地址（默认 {DEFAULT_HEALTH_URL}）")
    parser.add_argument("--out", help=f"输出目录（默认 {DEFAULT_OUT_ROOT}/<label>）")
    parser.add_argument("--timeout", type=float, default=300.0, help="单次 get_data 调用的客户端超时秒数（默认 300）")
    parser.add_argument(
        "--compare", nargs=2, metavar=("SUMMARY_A", "SUMMARY_B"), help="只对比两个 summary.json，不发任何请求"
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.compare:
        return run_compare(args.compare[0], args.compare[1])
    if not args.label:
        parser.error("--label 必填（例如 main-c8）")
    if not args.input:
        parser.error("--input 必填（题库 jsonl 路径）")
    if args.concurrency < 1:
        parser.error("--concurrency 必须 >= 1")
    if args.sample < 1:
        parser.error("--sample 必须 >= 1")
    if args.timeout <= 0:
        parser.error("--timeout 必须 > 0")
    return asyncio.run(run_bench(args))


if __name__ == "__main__":
    sys.exit(main())
