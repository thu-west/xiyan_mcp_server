"""查询追踪记录的拼装

get_data 与 query_and_upload_to_hdfs 交给异步 tracker 的记录大部分字段相同，
差异通过参数表达：
- get_data：记录 format、result_preview，以及二级筛选的 stage1_tables / stage2_tables / stage2_model；
- query_and_upload_to_hdfs：记录 hdfs_path。
记录的键顺序与重构前保持一致（tracker 按顺序写成 JSONL）。
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from . import config, schema_env
from .utils.query_tracker import count_available_tables, extract_relevant_schema

# 区分“没有这个字段”和“字段值为 None”
_UNSET: Any = object()


def build_query_record(
    *,
    tool: str,
    query: str,
    tracking: Dict[str, Any],
    res: Dict[str, Any],
    filtered_table_names: List[str],
    retrieval_meta: Dict[str, Any],
    run_tag: Optional[str],
    format_type: Optional[str] = _UNSET,
    hdfs_path: Optional[str] = _UNSET,
    include_result_preview: bool = False,
    include_stage2_details: bool = False,
) -> Dict[str, Any]:
    """拼装一条交给异步 tracker 的查询记录

    Args:
        tool: 工具名（get_data / query_and_upload_to_hdfs）
        query: 用户的原始自然语言查询
        tracking: sql_gen_and_execute 返回的 _tracking 数据
        res: sql_gen_and_execute 的返回结果（已弹出 _tracking）
        filtered_table_names: Schema 过滤得到的候选表名
        retrieval_meta: 二级筛选元数据
        run_tag: 实验运行标签
        format_type: 传入时记录 "format" 字段（get_data）
        hdfs_path: 传入时记录 "hdfs_path" 字段（query_and_upload_to_hdfs）
        include_result_preview: 是否记录 result_preview（结果前 3 行）
        include_stage2_details: 是否记录 stage1_tables / stage2_tables / stage2_model
    """
    retries_data = tracking.get("retries", [])
    # 根据修复历史判断最终成功/失败
    if retries_data:
        exec_success = retries_data[-1].get("success", False)
    else:
        exec_success = tracking.get("exec_error") is None
    # result_preview 只取真正的列表数据
    rows = res.get("truncated_results", [])
    if isinstance(rows, list):
        result_rows = len(rows)
        result_preview = rows[:3] if rows else None
    else:
        result_rows = 0
        result_preview = None
    tables_used = tracking.get("tables_used", [])
    full_schema = tracking.get("schema_used", "")

    record: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "nl_query": query,
        "tool": tool,
        "database": config.global_db_config.get("database", ""),
        "dialect": config.dialect,
    }
    if format_type is not _UNSET:
        record["format"] = format_type
    if hdfs_path is not _UNSET:
        record["hdfs_path"] = hdfs_path
    record.update({
        "schema_filtered": schema_env.schema_filter_enabled,
        "initial_sql": tracking.get("initial_sql", ""),
        "exec_success": exec_success,
        "exec_error": tracking.get("exec_error"),
        "error_type": tracking.get("error_type"),
        "result_rows": result_rows,
    })
    if include_result_preview:
        record["result_preview"] = result_preview
    record.update({
        "retry_count": len(retries_data),
        "retries": retries_data,
        "total_latency_ms": tracking.get("total_latency_ms", 0),
        "tables_used": tables_used,
        "fields": res.get("fields", []),
        "available_table_count": count_available_tables(full_schema),
        "relevant_schema": extract_relevant_schema(full_schema, tables_used),
        "filtered_table_names": filtered_table_names,
        "stage2_enabled": retrieval_meta.get("stage2_enabled"),
        "stage1_top_n": retrieval_meta.get("stage1_top_n"),
        "stage2_top_m": retrieval_meta.get("stage2_top_m"),
    })
    if include_stage2_details:
        record.update({
            "stage1_tables": retrieval_meta.get("stage1_tables"),
            "stage2_tables": retrieval_meta.get("stage2_tables"),
            "stage2_model": retrieval_meta.get("stage2_model"),
        })
    record.update({
        "run_tag": run_tag,
        "limit_injected": tracking.get("limit_injected"),
    })
    return record
