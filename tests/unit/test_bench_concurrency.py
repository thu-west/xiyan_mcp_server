"""scripts/bench_concurrency.py 纯函数单元测试（不访问网络、DB、Redis）。"""

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from xiyan_mcp_server.runtime import ErrorCode, error_response

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "bench_concurrency.py"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_concurrency", _SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load_bench_module()


def _make_queries(level_counts: dict) -> list:
    queries = []
    idx = 0
    for level, count in level_counts.items():
        for i in range(count):
            idx += 1
            queries.append(bench.BenchQuery(query_id=idx, query=f"{level}-q{i}", level=level))
    return queries


class TestStratifiedSample:
    def test_sample_size(self):
        queries = _make_queries({"L1": 10, "L2": 10, "L3": 10})
        assert len(bench.stratified_sample(queries, 16)) == 16

    def test_reproducible_with_same_seed(self):
        queries = _make_queries({"L1": 10, "L2": 10, "L3": 10, "L4": 10})
        first = bench.stratified_sample(queries, 16, seed=42)
        second = bench.stratified_sample(queries, 16, seed=42)
        assert [q.query_id for q in first] == [q.query_id for q in second]

    def test_different_seed_picks_different_questions(self):
        queries = _make_queries({"L1": 10, "L2": 10, "L3": 10})
        first = [q.query_id for q in bench.stratified_sample(queries, 16, seed=42)]
        second = [q.query_id for q in bench.stratified_sample(queries, 16, seed=7)]
        assert first != second

    def test_even_distribution_across_levels(self):
        queries = _make_queries({"L1": 10, "L2": 10, "L3": 10, "L4": 10})
        picked = bench.stratified_sample(queries, 16, seed=42)
        counts = Counter(q.level for q in picked)
        assert set(counts) == {"L1", "L2", "L3", "L4"}
        assert max(counts.values()) - min(counts.values()) <= 1

    def test_round_robin_continues_after_small_level_exhausted(self):
        queries = _make_queries({"L1": 1, "L2": 10})
        picked = bench.stratified_sample(queries, 6, seed=42)
        assert Counter(q.level for q in picked) == {"L1": 1, "L2": 5}

    def test_returns_all_when_sample_exceeds_total(self):
        queries = _make_queries({"L1": 2, "L2": 1})
        picked = bench.stratified_sample(queries, 10, seed=42)
        assert [q.query_id for q in picked] == [q.query_id for q in queries]

    def test_zero_sample_returns_empty(self):
        assert bench.stratified_sample(_make_queries({"L1": 2}), 0) == []


class TestLoadQueries:
    def test_default_fields_match_batch_script(self, tmp_path):
        path = tmp_path / "queries.jsonl"
        path.write_text(
            "\n".join(
                [
                    json.dumps({"id": 1, "query": "统计所有表", "level": 3}, ensure_ascii=False),
                    json.dumps({"id": 2, "query": "查 CPU 使用率"}, ensure_ascii=False),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        queries = bench.load_queries(path)
        assert [(q.query_id, q.query, q.level) for q in queries] == [
            (1, "统计所有表", "3"),
            (2, "查 CPU 使用率", "?"),
        ]

    def test_custom_field_names(self, tmp_path):
        path = tmp_path / "custom.jsonl"
        path.write_text(json.dumps({"question": "查表", "difficulty": "hard"}) + "\n", encoding="utf-8")
        queries = bench.load_queries(path, query_field="question", level_field="difficulty")
        assert queries[0].query == "查表"
        assert queries[0].level == "hard"

    def test_missing_query_field_raises(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text(json.dumps({"level": 1}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            bench.load_queries(path)


class TestPercentile:
    def test_empty_returns_zero(self):
        assert bench.percentile([], 50) == 0.0

    def test_single_value(self):
        assert bench.percentile([123.4], 95) == 123.4

    def test_median_and_extremes(self):
        values = [1, 2, 3, 4]
        assert bench.percentile(values, 0) == 1.0
        assert bench.percentile(values, 50) == 2.5
        assert bench.percentile(values, 100) == 4.0

    def test_p95_linear_interpolation(self):
        assert bench.percentile([1, 2, 3, 4], 95) == pytest.approx(3.85)

    def test_does_not_mutate_input(self):
        values = [3, 1, 2]
        bench.percentile(values, 50)
        assert values == [3, 1, 2]


class TestFailureJudgment:
    def test_normal_json_result_is_success(self):
        assert bench.is_failure('{"data": [], "fields": ["a"]}') is False

    def test_normal_markdown_result_is_success(self):
        assert bench.is_failure("| a | b |\n| --- | --- |\n| 1 | 2 |") is False

    @pytest.mark.parametrize(
        "text",
        [
            "错误: SQL 生成失败",
            "内部错误: 'NoneType' object has no attribute 'foo'",
            "服务器正在关闭，暂时不接受新请求",
            "错误[DEADLINE_EXCEEDED]: 请求处理超时",
            "错误[OVERLOADED]: 服务繁忙，请稍后重试",
            "错误[SERVER_DRAINING]: 服务器正在关闭，暂时不接受新请求",
            "数据库连接失败 connection refused",
            "Error: Unexpected result type dict",
        ],
    )
    def test_error_responses_are_failures(self, text):
        assert bench.is_failure(text) is True

    def test_deadline_exceeded_marker_anywhere_in_text(self):
        assert bench.is_failure("调用失败: DEADLINE_EXCEEDED 请求处理超时") is True

    @pytest.mark.parametrize("code", list(ErrorCode))
    def test_runtime_error_responses_are_failures(self, code):
        assert bench.is_failure(error_response(code)) is True

    def test_is_error_flag_marks_failure(self):
        assert bench.is_failure('{"data": [], "fields": []}', is_error=True) is True

    def test_whitespace_leading_text_is_stripped_before_prefix_check(self):
        assert bench.is_failure("  错误: SQL 执行失败") is True


class TestErrorExcerpt:
    def test_truncates_to_200_chars(self):
        assert len(bench.error_excerpt("x" * 500)) == 200

    def test_strips_whitespace(self):
        assert bench.error_excerpt("  错误: boom \n") == "错误: boom"


class TestSummarize:
    def _records(self) -> list:
        return [
            {"elapsed_ms": 100.0, "success": True},
            {"elapsed_ms": 200.0, "success": False},
            {"elapsed_ms": 300.0, "success": True},
        ]

    def _health(self) -> list:
        return [
            {"latency_ms": 10.0, "status": 200},
            {"latency_ms": 20.0, "status": 200},
            {"latency_ms": 30.0, "status": 503},
        ]

    def test_aggregates_counts_and_success_rate(self):
        summary = bench.summarize(
            label="main-c8",
            concurrency=8,
            records=self._records(),
            health_samples=self._health(),
            wall_seconds=2.0,
        )
        assert summary["label"] == "main-c8"
        assert summary["concurrency"] == 8
        assert summary["total"] == 3
        assert summary["succeeded"] == 2
        assert summary["failed"] == 1
        assert summary["success_rate"] == pytest.approx(0.6667)
        assert summary["wall_seconds"] == 2.0

    def test_throughput_is_success_count_over_wall_seconds(self):
        summary = bench.summarize(
            label="x", concurrency=1, records=self._records(), health_samples=[], wall_seconds=2.0
        )
        assert summary["throughput_rps"] == 1.0

    def test_latency_percentiles(self):
        summary = bench.summarize(
            label="x", concurrency=1, records=self._records(), health_samples=[], wall_seconds=1.0
        )
        assert summary["latency_ms"] == {"p50": 200.0, "p95": 290.0, "max": 300.0}

    def test_health_probe_metrics(self):
        summary = bench.summarize(
            label="x", concurrency=1, records=[], health_samples=self._health(), wall_seconds=1.0
        )
        assert summary["health"] == {
            "samples": 3,
            "p50_ms": 20.0,
            "p95_ms": 29.0,
            "max_ms": 30.0,
            "non_200": 1,
        }

    def test_empty_inputs_do_not_divide_by_zero(self):
        summary = bench.summarize(
            label="x", concurrency=1, records=[], health_samples=[], wall_seconds=0.0
        )
        assert summary["total"] == 0
        assert summary["success_rate"] == 0.0
        assert summary["throughput_rps"] == 0.0
        assert summary["latency_ms"] == {"p50": 0.0, "p95": 0.0, "max": 0.0}
        assert summary["health"]["non_200"] == 0


def _summary(label: str, **overrides) -> dict:
    summary = {
        "label": label,
        "concurrency": 8,
        "total": 16,
        "succeeded": 16,
        "failed": 0,
        "success_rate": 1.0,
        "wall_seconds": 100.0,
        "throughput_rps": 2.0,
        "latency_ms": {"p50": 1000.0, "p95": 2000.0, "max": 3000.0},
        "health": {"samples": 500, "p50_ms": 5.0, "p95_ms": 10.0, "max_ms": 20.0, "non_200": 0},
    }
    summary.update(overrides)
    return summary


class TestRenderComparison:
    def test_prints_values_and_change_percentage(self):
        a = _summary("main-c8")
        b = _summary(
            "opt-c8",
            success_rate=0.75,
            throughput_rps=3.0,
            latency_ms={"p50": 1100.0, "p95": 2000.0, "max": 3000.0},
            health={"samples": 500, "p50_ms": 5.0, "p95_ms": 150.0, "max_ms": 250.0, "non_200": 1},
        )
        text = bench.render_comparison(a, b)
        assert "A: main-c8" in text
        assert "B: opt-c8" in text
        assert "100.0%" in text and "75.0%" in text
        assert "-25.0%" in text  # 成功率
        assert "+50.0%" in text  # 吞吐 2.0 -> 3.0
        assert "+10.0%" in text  # 延迟 p50 1000 -> 1100
        assert "+1400.0%" in text  # 健康 p95 10 -> 150
        assert "健康非200" in text
        assert "n/a" in text  # 健康非200 从 0 到 1，增长率无意义

    def test_missing_field_renders_na(self):
        text = bench.render_comparison({"label": "a"}, _summary("b"))
        assert "n/a" in text

    def test_compare_cli_reads_summaries_without_requests(self, tmp_path, capsys):
        path_a = tmp_path / "a.json"
        path_b = tmp_path / "b.json"
        path_a.write_text(json.dumps(_summary("main-c8"), ensure_ascii=False), encoding="utf-8")
        path_b.write_text(
            json.dumps(_summary("opt-c8", throughput_rps=3.0), ensure_ascii=False), encoding="utf-8"
        )
        assert bench.main(["--compare", str(path_a), str(path_b)]) == 0
        out = capsys.readouterr().out
        assert "A: main-c8" in out and "B: opt-c8" in out
        assert "+50.0%" in out

    def test_compare_cli_missing_file_returns_error(self, tmp_path, capsys):
        code = bench.main(
            ["--compare", str(tmp_path / "missing_a.json"), str(tmp_path / "missing_b.json")]
        )
        assert code == 1
        assert "读取 summary 失败" in capsys.readouterr().err


class TestCliValidation:
    def test_bench_mode_requires_label(self):
        with pytest.raises(SystemExit):
            bench.main(["--input", "queries.jsonl"])

    def test_bench_mode_requires_input(self):
        with pytest.raises(SystemExit):
            bench.main(["--label", "smoke"])
