"""
Script: 13f_visualize_scene_metrics.py

Purpose
- Build final visual reporting artifacts from 13d aggregated scene metrics.
- Keep metric families separated, without a composite score.
- Export summary tables, partial rankings, charts, and panel images.

Methodological role
- This script corresponds to Block E of the metrics roadmap.
- It operates as a presentation layer on top of 13d outputs.
- It does not alter any file produced by 13d.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

# Matplotlib cache is redirected to a writable temporary location for WSL robustness.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib.pyplot as plt

import metrics_config as metrics_cfg

try:
    import pandas as pd  # type: ignore
except Exception:
    pd = None


# -----------------------------------------------------------------------------
# INPUT AND OUTPUT CONFIGURATION
# -----------------------------------------------------------------------------

PROJECT_ROOT = metrics_cfg.PROJECT_ROOT

SCENE_ID = metrics_cfg.SCENE_ID
DATASET_UNIT_NAME = metrics_cfg.DATASET_UNIT_NAME
DEFAULT_INPUT_DATASET_UNIT_DIR = metrics_cfg.DEFAULT_INPUT_DATASET_UNIT_DIR

INPUT_AGGREGATED_ROOT_DIR = Path("SET_INPUT_AGGREGATED_ROOT_AUTOMATIC")
INPUT_AGGREGATED_CSV_PATH = Path("SET_INPUT_AGGREGATED_CSV_AUTOMATIC")
INPUT_AGGREGATED_JSON_PATH = Path("SET_INPUT_AGGREGATED_JSON_AUTOMATIC")

OUTPUT_DIR = Path("SET_OUTPUT_DIR_AUTOMATIC")

TOP_K = 10
MAX_MODELS_PER_CHART = 15
CHART_DPI = 130
CHART_FIGSIZE = (10, 6)

METRICS_AGGREGATED_JSON_FILENAME = str(
    getattr(metrics_cfg, "METRICS_AGGREGATED_JSON_FILENAME", "scene_metrics_aggregated.json")
).strip()
METRICS_AGGREGATED_CSV_FILENAME = str(
    getattr(metrics_cfg, "METRICS_AGGREGATED_CSV_FILENAME", "scene_metrics_aggregated.csv")
).strip()
DISPLAY_MODEL_LABEL_FALLBACK_TOKEN = str(
    getattr(metrics_cfg, "DISPLAY_MODEL_LABEL_FALLBACK_TOKEN", "<missing>")
).strip() or "<missing>"
M6_PRIMARY_METRIC_COLUMN = str(
    getattr(metrics_cfg, "M6_PRIMARY_METRIC_COLUMN", "highpass_rmse")
).strip() or "highpass_rmse"
M6_SECONDARY_METRIC_CANDIDATES = list(
    getattr(
        metrics_cfg,
        "M6_SECONDARY_METRIC_CANDIDATES",
        ("highpass_correlation", "laplacian_variance_ratio", "gradient_mean_ratio"),
    )
)


# -----------------------------------------------------------------------------
# GENERIC UTILITY FUNCTIONS
# -----------------------------------------------------------------------------


def resolve_project_path(path_value: Path) -> Path:
    """
    Resolve one path against project root when relative.
    """
    return metrics_cfg.resolve_project_path(path_value)


def is_placeholder_path(path_value: Path | str) -> bool:
    """
    Detect placeholder-like path strings.
    """
    return metrics_cfg.is_placeholder_path(path_value)


def ensure_dir(path_dir: Path) -> None:
    """
    Create one directory tree when missing.
    """
    path_dir.mkdir(parents=True, exist_ok=True)


def to_posix(path_value: Path | str) -> str:
    """
    Convert one path-like value to normalized POSIX text.
    """
    return str(path_value).replace("\\", "/")


def normalize_text(value: Any) -> str:
    """
    Normalize one generic scalar to stripped text.
    """
    if value is None:
        return ""
    text_value = str(value).strip()
    if not text_value:
        return ""
    return text_value


def normalize_for_key(value: Any) -> str:
    """
    Normalize one scalar for deterministic grouping keys.
    """
    return normalize_text(value).lower()


def safe_slug(value: str) -> str:
    """
    Normalize one label for deterministic filenames.
    """
    base = normalize_text(value).lower()
    if not base:
        return "na"
    out_chars: List[str] = []
    for ch in base:
        if ch.isalnum():
            out_chars.append(ch)
        else:
            out_chars.append("_")
    slug = "".join(out_chars)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "na"


def to_float_or_none(value: Any) -> float | None:
    """
    Parse one scalar as float when possible.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.number)):
        if not math.isfinite(float(value)):
            return None
        return float(value)

    text_value = normalize_text(value)
    if not text_value:
        return None
    lowered = text_value.lower()
    if lowered in {"nan", "none", "null", "na", "n/a", "inf", "-inf", "infinity"}:
        return None

    # Decimal comma is tolerated for manual CSV edits.
    text_value = text_value.replace(",", ".")
    try:
        parsed = float(text_value)
    except Exception:
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """
    Write one JSON file with readable indentation.
    """
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> Dict[str, Any]:
    """
    Read one JSON file as dictionary.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def infer_field_order(rows: List[Dict[str, Any]]) -> List[str]:
    """
    Infer stable CSV field order from one list of dictionaries.
    """
    first_seen: List[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key in seen:
                continue
            seen.add(key)
            first_seen.append(key)
    return first_seen


def export_table_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    """
    Export one generic row table to CSV.

    Methodological note:
    - pandas is preferred when available for robust CSV serialization.
    - csv.DictWriter fallback is provided for minimal environments.
    """
    ensure_dir(path.parent)
    fieldnames = infer_field_order(rows)

    if pd is not None:
        frame = pd.DataFrame(rows)
        for field in fieldnames:
            if field not in frame.columns:
                frame[field] = None
        if fieldnames:
            frame = frame[fieldnames]
        frame.to_csv(path, index=False, encoding="utf-8")
        return

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def export_table_json(path: Path, rows: List[Dict[str, Any]]) -> None:
    """
    Export one generic row table to JSON list.
    """
    ensure_dir(path.parent)
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def build_group_key(row: Dict[str, Any], group_fields: Sequence[str]) -> Tuple[str, ...]:
    """
    Build deterministic grouping key from selected fields.
    """
    out: List[str] = []
    for field in group_fields:
        value = normalize_text(row.get(field))
        out.append(value if value else "<missing>")
    return tuple(out)


def numeric_summary(values: List[float]) -> Dict[str, Any]:
    """
    Compute robust summary statistics for one numeric vector.
    """
    if not values:
        return {
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
        }

    arr = np.array(values, dtype=np.float64)
    out: Dict[str, Any] = {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size >= 2 else None,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
    return out


def sort_rows_by_metric(rows: List[Dict[str, Any]], value_key: str, direction: str) -> List[Dict[str, Any]]:
    """
    Sort one ranking table by numeric value with None values at the end.
    """
    direction_norm = normalize_text(direction).lower()
    descending = direction_norm == "desc"

    def make_key(row: Dict[str, Any]) -> Tuple[int, float]:
        value = to_float_or_none(row.get(value_key))
        if value is None:
            return (1, float("inf"))
        if descending:
            return (0, -value)
        return (0, value)

    return sorted(rows, key=make_key)


def scene_label_from_scene_id(scene_id: str) -> str:
    """
    Build stable scene label for panel filenames.
    """
    text = normalize_text(scene_id)
    if not text:
        return "scene_unknown"

    digits = "".join(ch for ch in text if ch.isdigit())
    if digits:
        if len(digits) == 1:
            digits = f"0{digits}"
        return f"scene_{digits}"
    return safe_slug(text)


def build_display_model_label(row: Dict[str, Any]) -> str:
    """
    Build one readable model label for visual grouping and charts.

    Priority:
    1) model_name when present;
    2) source_family (+ optional variant/mode hint);
    3) source_group + tail of source identity path;
    4) source_group + tail of relative generated path;
    5) fallback token.
    """
    model_name = normalize_text(row.get("model_name"))
    if model_name:
        return model_name

    source_family = normalize_text(row.get("source_family"))
    variant_name = normalize_text(row.get("variant_name"))
    source_turn_mode = normalize_text(row.get("source_turn_mode"))
    source_run_mode = normalize_text(row.get("source_run_mode"))
    if source_family:
        hints: List[str] = []
        if variant_name and variant_name != source_family:
            hints.append(variant_name)
        if source_turn_mode:
            hints.append(source_turn_mode)
        elif source_run_mode:
            hints.append(source_run_mode)
        if hints:
            return f"{source_family} [{', '.join(hints)}]"
        return source_family

    source_group = normalize_text(row.get("source_group"))
    source_identity_path = normalize_text(row.get("source_identity_path"))
    if source_group and source_identity_path:
        segments = [seg for seg in source_identity_path.split("/") if seg]
        tail = "/".join(segments[-2:]) if len(segments) >= 2 else (segments[0] if segments else "")
        if tail:
            return f"{source_group}:{tail}"

    source_relative_generated_path = normalize_text(row.get("source_relative_generated_path"))
    if source_group and source_relative_generated_path:
        segments = [seg for seg in source_relative_generated_path.split("/") if seg]
        tail = "/".join(segments[-2:]) if len(segments) >= 2 else (segments[0] if segments else "")
        if tail:
            return f"{source_group}:{tail}"

    if source_group:
        return source_group
    return DISPLAY_MODEL_LABEL_FALLBACK_TOKEN


def model_label_from_row(row: Dict[str, Any]) -> str:
    """
    Resolve display model label from row, using precomputed value when available.
    """
    label = normalize_text(row.get("display_model_label"))
    if label:
        return label
    return build_display_model_label(row)


def enrich_rows_with_display_labels(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    Add display_model_label to each row for robust visual grouping.
    """
    fallback_used = 0
    unresolved = 0

    for row in rows:
        model_name = normalize_text(row.get("model_name"))
        label = model_label_from_row(row)
        row["display_model_label"] = label
        if not model_name and label and label != DISPLAY_MODEL_LABEL_FALLBACK_TOKEN:
            fallback_used += 1
        if label == DISPLAY_MODEL_LABEL_FALLBACK_TOKEN:
            unresolved += 1

    return {
        "display_label_fallback_used_rows": int(fallback_used),
        "display_label_unresolved_rows": int(unresolved),
    }


# -----------------------------------------------------------------------------
# PATH RESOLUTION
# -----------------------------------------------------------------------------


def resolve_dataset_unit_dir(
    scene_id: str,
    dataset_unit_name: str,
    input_dataset_unit_dir: Path | None,
) -> Path:
    """
    Resolve dataset unit directory using shared config helper.
    """
    return metrics_cfg.resolve_dataset_unit_dir(
        scene_id=scene_id,
        dataset_unit_name=dataset_unit_name,
        input_dataset_unit_dir=input_dataset_unit_dir,
    )


def resolve_input_paths(args: argparse.Namespace) -> Dict[str, Path]:
    """
    Resolve all input and output paths with deterministic fallback rules.
    """
    selected_scene_id = normalize_text(args.scene_id) or normalize_text(SCENE_ID)
    selected_dataset_unit_name = normalize_text(args.dataset_unit_name) or normalize_text(DATASET_UNIT_NAME)

    dataset_unit_dir = resolve_dataset_unit_dir(
        scene_id=selected_scene_id,
        dataset_unit_name=selected_dataset_unit_name,
        input_dataset_unit_dir=args.input_dataset_unit_dir,
    )
    active_dataset_unit_name = metrics_cfg.resolve_dataset_unit_identity(
        dataset_unit_dir=dataset_unit_dir,
        preferred_dataset_unit_name=selected_dataset_unit_name,
    )
    scene_output_dir = metrics_cfg.derive_scene_output_dir_from_dataset_unit_dir(dataset_unit_dir)

    if args.input_aggregated_root_dir is not None:
        aggregated_root_dir = resolve_project_path(args.input_aggregated_root_dir)
    elif not is_placeholder_path(INPUT_AGGREGATED_ROOT_DIR):
        aggregated_root_dir = resolve_project_path(INPUT_AGGREGATED_ROOT_DIR)
    else:
        candidates = metrics_cfg.build_metrics_aggregated_dir_candidates(
            scene_output_dir=scene_output_dir,
            dataset_unit_name=active_dataset_unit_name,
        )
        chosen = candidates[0]
        for candidate in candidates:
            csv_candidate = candidate / METRICS_AGGREGATED_CSV_FILENAME
            json_candidate = candidate / METRICS_AGGREGATED_JSON_FILENAME
            if csv_candidate.is_file() and json_candidate.is_file():
                chosen = candidate
                break
            if candidate.is_dir():
                chosen = candidate
        aggregated_root_dir = chosen

    if args.input_aggregated_csv is not None:
        aggregated_csv_path = resolve_project_path(args.input_aggregated_csv)
    elif not is_placeholder_path(INPUT_AGGREGATED_CSV_PATH):
        aggregated_csv_path = resolve_project_path(INPUT_AGGREGATED_CSV_PATH)
    else:
        aggregated_csv_path = (aggregated_root_dir / METRICS_AGGREGATED_CSV_FILENAME).resolve()

    if args.input_aggregated_json is not None:
        aggregated_json_path = resolve_project_path(args.input_aggregated_json)
    elif not is_placeholder_path(INPUT_AGGREGATED_JSON_PATH):
        aggregated_json_path = resolve_project_path(INPUT_AGGREGATED_JSON_PATH)
    else:
        aggregated_json_path = (aggregated_root_dir / METRICS_AGGREGATED_JSON_FILENAME).resolve()

    if args.output_dir is not None:
        output_dir = resolve_project_path(args.output_dir)
    elif not is_placeholder_path(OUTPUT_DIR):
        output_dir = resolve_project_path(OUTPUT_DIR)
    else:
        output_dir = metrics_cfg.build_metrics_visual_report_output_dir(
            scene_output_dir=scene_output_dir,
            dataset_unit_name=active_dataset_unit_name,
        )

    return {
        "dataset_unit_dir": dataset_unit_dir,
        "dataset_unit_name": active_dataset_unit_name,
        "scene_output_dir": scene_output_dir,
        "aggregated_root_dir": aggregated_root_dir,
        "aggregated_csv_path": aggregated_csv_path,
        "aggregated_json_path": aggregated_json_path,
        "output_dir": output_dir,
    }


# -----------------------------------------------------------------------------
# INPUT LOADING
# -----------------------------------------------------------------------------


def load_aggregated_csv(path: Path) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """
    Load 13d aggregated CSV with pandas-first strategy and robust fallback.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Aggregated CSV not found: {path}")

    warnings: List[str] = []

    if pd is not None:
        frame = pd.read_csv(path)
        if frame.empty:
            raise ValueError(f"Aggregated CSV is empty: {path}")
        frame = frame.replace({np.nan: None})
        rows = frame.to_dict(orient="records")
        columns = [str(col) for col in frame.columns.tolist()]
        return rows, columns, warnings

    warnings.append(
        "pandas is not available: csv.DictReader fallback was used. "
        "Install pandas in .venv for stronger schema and numeric handling."
    )
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]

    if not columns:
        raise ValueError(f"Aggregated CSV has no header columns: {path}")
    if not rows:
        raise ValueError(f"Aggregated CSV has no rows: {path}")

    return rows, columns, warnings


def load_aggregated_json(path: Path) -> Tuple[Dict[str, Any], List[str]]:
    """
    Load 13d aggregated JSON and validate minimal structure.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Aggregated JSON not found: {path}")

    warnings: List[str] = []
    payload = read_json(path)

    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"Aggregated JSON does not contain a valid 'rows' list: {path}")

    if payload.get("counts") is None:
        warnings.append("Aggregated JSON does not expose a 'counts' block.")

    return payload, warnings


# -----------------------------------------------------------------------------
# METRIC FAMILY CONFIGURATION
# -----------------------------------------------------------------------------


def define_metric_families() -> List[Dict[str, Any]]:
    """
    Define metric families with explicit ranking direction and fallback chain.
    """
    return [
        {
            "family_id": "M1",
            "family_name": "ROI edit magnitude",
            "direction": "desc",
            "primary_candidates": ["edit_changed_ratio", "edit_changed_pixels", "edit_rmse"],
            "candidate_columns": ["edit_changed_ratio", "edit_changed_pixels", "edit_rmse", "edit_mae", "edit_mse"],
        },
        {
            "family_id": "M2",
            "family_name": "Protected region preservation",
            "direction": "asc",
            "primary_candidates": ["protect_changed_ratio", "protect_changed_pixels", "protect_rmse"],
            "candidate_columns": ["protect_changed_ratio", "protect_changed_pixels", "protect_rmse", "protect_mae", "protect_mse"],
        },
        {
            "family_id": "M3",
            "family_name": "Border leakage",
            "direction": "asc",
            "primary_candidates": ["border_changed_ratio", "border_changed_pixels", "border_rmse"],
            "candidate_columns": ["border_changed_ratio", "border_changed_pixels", "border_rmse", "border_mae", "border_mse"],
        },
        {
            "family_id": "M4",
            "family_name": "Color adherence",
            "direction": "asc",
            "primary_candidates": [
                "distance_lab_generated_to_target",
                "distance_rgb_generated_to_target",
                "improvement_lab_percent",
                "roi_pixels_within_lab_tolerance_ratio",
            ],
            "candidate_columns": [
                "distance_lab_generated_to_target",
                "distance_rgb_generated_to_target",
                "improvement_lab_percent",
                "improvement_rgb_percent",
                "roi_pixels_within_lab_tolerance_ratio",
                "roi_pixels_within_rgb_tolerance_ratio",
            ],
        },
        {
            "family_id": "M6",
            "family_name": "Surface texture consistency relative to original",
            # Direction is ASC because highpass_rmse is a distance metric to minimize.
            "direction": "asc",
            "primary_candidates": [M6_PRIMARY_METRIC_COLUMN, "highpass_mae"],
            "candidate_columns": [
                M6_PRIMARY_METRIC_COLUMN,
                "highpass_mae",
                "highpass_correlation",
                "laplacian_variance_ratio",
                "gradient_mean_ratio",
            ],
        },
        {
            "family_id": "M5",
            "family_name": "Run stability",
            "direction": "asc",
            "primary_candidates": ["stability_primary_std"],
            "candidate_columns": ["stability_primary_std", "stability_primary_mean", "stability_case_count"],
        },
    ]


def select_primary_metric_column(
    family: Dict[str, Any],
    rows: List[Dict[str, Any]],
    columns: List[str],
) -> Tuple[str | None, Dict[str, Any]]:
    """
    Select effective primary metric with explicit fallback diagnostics.
    """
    diag: Dict[str, Any] = {
        "family_id": family["family_id"],
        "family_name": family["family_name"],
        "direction": family["direction"],
        "candidate_columns": list(family["primary_candidates"]),
        "selected_primary_column": None,
        "fallback_used": False,
        "fallback_from": None,
        "available_numeric_rows": 0,
        "active": False,
        "inactive_reason": "",
    }

    primary_candidates: List[str] = list(family["primary_candidates"])
    if not primary_candidates:
        diag["inactive_reason"] = "No primary candidates configured."
        return None, diag

    selected: str | None = None
    selected_valid_count = 0

    for candidate in primary_candidates:
        if candidate not in columns:
            continue
        valid_count = 0
        for row in rows:
            if to_float_or_none(row.get(candidate)) is not None:
                valid_count += 1
        if valid_count > 0:
            selected = candidate
            selected_valid_count = valid_count
            break

    if selected is None:
        diag["inactive_reason"] = "No candidate primary metric column available with numeric values."
        return None, diag

    diag["selected_primary_column"] = selected
    diag["available_numeric_rows"] = selected_valid_count
    diag["active"] = True
    if selected != primary_candidates[0]:
        diag["fallback_used"] = True
        diag["fallback_from"] = primary_candidates[0]

    return selected, diag


def select_secondary_metric_column(
    rows: List[Dict[str, Any]],
    columns: List[str],
    candidates: List[str],
    exclude_column: str | None = None,
) -> str | None:
    """
    Select one secondary metric column with available numeric values.
    """
    exclude_norm = normalize_text(exclude_column)
    for candidate in candidates:
        if candidate not in columns:
            continue
        if exclude_norm and normalize_text(candidate) == exclude_norm:
            continue
        numeric_count = 0
        for row in rows:
            if to_float_or_none(row.get(candidate)) is not None:
                numeric_count += 1
        if numeric_count > 0:
            return candidate
    return None


# -----------------------------------------------------------------------------
# AGGREGATED INPUT VALIDATION
# -----------------------------------------------------------------------------


def validate_aggregated_inputs(
    rows: List[Dict[str, Any]],
    columns: List[str],
    aggregated_json: Dict[str, Any],
    family_map: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Validate minimum schema and row-level consistency before visualization.
    """
    warnings: List[str] = []
    errors: List[str] = []

    if not rows:
        errors.append("Aggregated CSV contains zero rows.")

    required_identity_columns = [
        "generated_image_name",
        "model_name",
        "source_group",
        "match_status",
        "dataset_unit_name",
        "scene_id",
    ]

    missing_identity = [name for name in required_identity_columns if name not in columns]
    if missing_identity:
        errors.append(
            "Aggregated CSV misses required identity columns: " + ", ".join(missing_identity)
        )

    row_total = len(rows)
    row_complete = 0
    row_partial = 0
    row_hard_mismatch = 0
    row_soft_mismatch = 0

    for row in rows:
        status = normalize_text(row.get("match_status"))
        mismatch_fields = normalize_text(row.get("match_metadata_mismatch_fields"))

        if status in {"matched_complete", "matched_soft_mismatch", "matched_hard_mismatch"}:
            row_complete += 1
        elif status in {"region_only", "color_only", "texture_only"}:
            row_partial += 1

        if status == "matched_hard_mismatch":
            row_hard_mismatch += 1
        if status == "matched_soft_mismatch" or mismatch_fields:
            row_soft_mismatch += 1

    json_rows = aggregated_json.get("rows") if isinstance(aggregated_json.get("rows"), list) else []
    if len(json_rows) != row_total:
        warnings.append(
            "CSV/JSON row count mismatch detected: "
            f"csv_rows={row_total}, json_rows={len(json_rows)}"
        )

    family_columns_presence: Dict[str, Dict[str, Any]] = {}
    for family in family_map:
        candidates = list(family.get("candidate_columns", []))
        present = [col for col in candidates if col in columns]
        missing = [col for col in candidates if col not in columns]
        family_columns_presence[family["family_id"]] = {
            "family_name": family["family_name"],
            "candidate_columns": candidates,
            "present_columns": present,
            "missing_columns": missing,
        }
        if not present and family["family_id"] != "M5":
            warnings.append(
                f"Family {family['family_id']} has no candidate columns in aggregated CSV."
            )

    return {
        "errors": errors,
        "warnings": warnings,
        "row_counts": {
            "rows_total": row_total,
            "rows_complete": row_complete,
            "rows_partial": row_partial,
            "rows_hard_mismatch": row_hard_mismatch,
            "rows_soft_mismatch": row_soft_mismatch,
        },
        "columns_found": list(columns),
        "missing_identity_columns": missing_identity,
        "family_columns_presence": family_columns_presence,
    }


# -----------------------------------------------------------------------------
# SUMMARY TABLES
# -----------------------------------------------------------------------------


def build_metric_summary_row(
    values: List[float],
    total_cases: int,
    extra_fields: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Build one normalized summary row with coverage and descriptive statistics.
    """
    summary = numeric_summary(values)
    valid_cases = len(values)
    null_cases = max(total_cases - valid_cases, 0)
    valid_ratio = (valid_cases / total_cases) if total_cases > 0 else 0.0

    row: Dict[str, Any] = {
        **extra_fields,
        "count_cases": int(total_cases),
        "count_valid": int(valid_cases),
        "count_null": int(null_cases),
        "valid_ratio": float(valid_ratio),
        "mean": summary["mean"],
        "median": summary["median"],
        "std": summary["std"],
        "min": summary["min"],
        "max": summary["max"],
    }
    return row


def build_family_summaries(
    rows: List[Dict[str, Any]],
    active_families: List[Dict[str, Any]],
    scene_id: str,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Build all required summary tables.
    """
    summary_global_scene: List[Dict[str, Any]] = []
    summary_by_family: List[Dict[str, Any]] = []
    summary_by_model: List[Dict[str, Any]] = []
    summary_by_source_group: List[Dict[str, Any]] = []

    rows_total = len(rows)
    complete_count = 0
    partial_count = 0
    for row in rows:
        status = normalize_text(row.get("match_status"))
        if status in {"matched_complete", "matched_soft_mismatch", "matched_hard_mismatch"}:
            complete_count += 1
        elif status in {"region_only", "color_only", "texture_only"}:
            partial_count += 1

    summary_global_scene.append(
        {
            "scene_id": scene_id,
            "rows_total": rows_total,
            "rows_complete": complete_count,
            "rows_partial": partial_count,
            "rows_other_status": max(rows_total - complete_count - partial_count, 0),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }
    )

    for family in active_families:
        family_id = family["family_id"]
        metric_col = family["selected_primary_column"]
        direction = family["direction"]

        global_values: List[float] = []
        for row in rows:
            value = to_float_or_none(row.get(metric_col))
            if value is not None:
                global_values.append(value)

        summary_by_family.append(
            build_metric_summary_row(
                values=global_values,
                total_cases=len(rows),
                extra_fields={
                    "scene_id": scene_id,
                    "family_id": family_id,
                    "family_name": family["family_name"],
                    "primary_metric": metric_col,
                    "direction": direction,
                },
            )
        )

        group_model: Dict[Tuple[str, ...], List[float]] = defaultdict(list)
        group_source: Dict[Tuple[str, ...], List[float]] = defaultdict(list)
        count_model: Counter[Tuple[str, ...]] = Counter()
        count_source: Counter[Tuple[str, ...]] = Counter()

        for row in rows:
            value = to_float_or_none(row.get(metric_col))

            model_key = (model_label_from_row(row),)
            source_key = build_group_key(row, ["source_group"])
            count_model[model_key] += 1
            count_source[source_key] += 1

            if value is not None:
                group_model[model_key].append(value)
                group_source[source_key].append(value)

        for model_key, total_cases in sorted(count_model.items(), key=lambda item: item[0]):
            values = group_model.get(model_key, [])
            summary_by_model.append(
                build_metric_summary_row(
                    values=values,
                    total_cases=total_cases,
                    extra_fields={
                        "scene_id": scene_id,
                        "family_id": family_id,
                        "family_name": family["family_name"],
                        "primary_metric": metric_col,
                        "direction": direction,
                        "model_name": model_key[0],
                        "display_model_label": model_key[0],
                    },
                )
            )

        for source_key, total_cases in sorted(count_source.items(), key=lambda item: item[0]):
            values = group_source.get(source_key, [])
            summary_by_source_group.append(
                build_metric_summary_row(
                    values=values,
                    total_cases=total_cases,
                    extra_fields={
                        "scene_id": scene_id,
                        "family_id": family_id,
                        "family_name": family["family_name"],
                        "primary_metric": metric_col,
                        "direction": direction,
                        "source_group": source_key[0],
                    },
                )
            )

    return {
        "summary_global_scene": summary_global_scene,
        "summary_by_family": summary_by_family,
        "summary_by_model": summary_by_model,
        "summary_by_source_group": summary_by_source_group,
    }


# -----------------------------------------------------------------------------
# PARTIAL RANKINGS (NO COMPOSITE SCORE)
# -----------------------------------------------------------------------------


def build_image_ranking(
    rows: List[Dict[str, Any]],
    family: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Build row-level ranking for one metric family.
    """
    metric_col = family["selected_primary_column"]

    ranking_rows: List[Dict[str, Any]] = []
    for row in rows:
        value = to_float_or_none(row.get(metric_col))
        if value is None:
            continue
        ranking_rows.append(
            {
                "family_id": family["family_id"],
                "family_name": family["family_name"],
                "primary_metric": metric_col,
                "direction": family["direction"],
                "metric_value": value,
                "generated_image_name": normalize_text(row.get("generated_image_name")),
                "model_name": normalize_text(row.get("model_name")),
                "display_model_label": model_label_from_row(row),
                "source_group": normalize_text(row.get("source_group")),
                "variant_name": normalize_text(row.get("variant_name")),
                "condition_name": normalize_text(row.get("condition_name")),
                "source_turn_mode": normalize_text(row.get("source_turn_mode")),
                "source_run_mode": normalize_text(row.get("source_run_mode")),
                "source_run_id": normalize_text(row.get("source_run_id")),
                "seed": normalize_text(row.get("seed")),
                "match_status": normalize_text(row.get("match_status")),
            }
        )

    sorted_rows = sort_rows_by_metric(ranking_rows, "metric_value", family["direction"])
    for index, item in enumerate(sorted_rows, start=1):
        item["rank"] = index
    return sorted_rows


def build_group_ranking(
    rows: List[Dict[str, Any]],
    family: Dict[str, Any],
    group_fields: List[str],
    group_label: str,
) -> List[Dict[str, Any]]:
    """
    Build aggregated ranking by arbitrary grouping fields.
    """
    metric_col = family["selected_primary_column"]

    grouped_values: Dict[Tuple[str, ...], List[float]] = defaultdict(list)
    grouped_total: Counter[Tuple[str, ...]] = Counter()

    for row in rows:
        key = build_group_key(row, group_fields)
        grouped_total[key] += 1

        value = to_float_or_none(row.get(metric_col))
        if value is not None:
            grouped_values[key].append(value)

    ranking_rows: List[Dict[str, Any]] = []
    for key in sorted(grouped_total.keys()):
        values = grouped_values.get(key, [])
        summary = numeric_summary(values)
        total_cases = grouped_total[key]
        valid_cases = len(values)

        row: Dict[str, Any] = {
            "family_id": family["family_id"],
            "family_name": family["family_name"],
            "group_kind": group_label,
            "primary_metric": metric_col,
            "direction": family["direction"],
            "count_cases": int(total_cases),
            "count_valid": int(valid_cases),
            "count_null": int(max(total_cases - valid_cases, 0)),
            "valid_ratio": float(valid_cases / total_cases) if total_cases > 0 else 0.0,
            "metric_mean": summary["mean"],
            "metric_median": summary["median"],
            "metric_std": summary["std"],
            "metric_min": summary["min"],
            "metric_max": summary["max"],
        }

        for index, field_name in enumerate(group_fields):
            row[field_name] = key[index]

        ranking_rows.append(row)

    sorted_rows = sort_rows_by_metric(ranking_rows, "metric_mean", family["direction"])
    for index, item in enumerate(sorted_rows, start=1):
        item["rank"] = index
    return sorted_rows


def build_family_rankings(
    rows: List[Dict[str, Any]],
    active_families: List[Dict[str, Any]],
    available_columns: List[str],
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """
    Build required partial rankings for each active metric family.
    """
    rankings: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    combo_candidate_fields = [
        "source_group",
        "display_model_label",
        "variant_name",
        "condition_name",
        "source_turn_mode",
        "source_run_mode",
    ]
    combo_fields = [field for field in combo_candidate_fields if field in available_columns]
    if not combo_fields:
        if "display_model_label" in available_columns:
            combo_fields = ["display_model_label"]
        else:
            combo_fields = ["model_name"] if "model_name" in available_columns else ["generated_image_name"]

    for family in active_families:
        by_image = build_image_ranking(rows, family)
        if "display_model_label" in available_columns:
            by_model = build_group_ranking(rows, family, ["display_model_label"], "display_model_label")
            for item in by_model:
                if "model_name" not in item or not normalize_text(item.get("model_name")):
                    item["model_name"] = normalize_text(item.get("display_model_label"))
        else:
            by_model = build_group_ranking(rows, family, ["model_name"], "model_name")
        by_combo = build_group_ranking(rows, family, combo_fields, "source_model_variant_condition")

        rankings[family["family_id"]] = {
            "by_image": by_image,
            "by_model": by_model,
            "by_combo": by_combo,
        }

    return rankings


def build_m6_secondary_support_table(
    rows: List[Dict[str, Any]],
    m6_family: Dict[str, Any] | None,
) -> List[Dict[str, Any]]:
    """
    Build one M6 support table with primary + secondary indicators by model label.
    """
    if not isinstance(m6_family, dict):
        return []

    primary_col = normalize_text(m6_family.get("selected_primary_column"))
    secondary_col = normalize_text(m6_family.get("selected_secondary_column"))
    if not primary_col:
        return []

    grouped_primary: Dict[str, List[float]] = defaultdict(list)
    grouped_secondary: Dict[str, List[float]] = defaultdict(list)
    grouped_total: Counter[str] = Counter()

    for row in rows:
        label = model_label_from_row(row)
        grouped_total[label] += 1

        primary_val = to_float_or_none(row.get(primary_col))
        if primary_val is not None:
            grouped_primary[label].append(primary_val)

        if secondary_col:
            secondary_val = to_float_or_none(row.get(secondary_col))
            if secondary_val is not None:
                grouped_secondary[label].append(secondary_val)

    out_rows: List[Dict[str, Any]] = []
    for label in sorted(grouped_total.keys()):
        primary_vals = grouped_primary.get(label, [])
        secondary_vals = grouped_secondary.get(label, [])
        primary_summary = numeric_summary(primary_vals)
        secondary_summary = numeric_summary(secondary_vals)

        out_rows.append(
            {
                "family_id": "M6",
                "family_name": "Surface texture consistency relative to original",
                "display_model_label": label,
                "model_name": label,
                "count_cases": int(grouped_total[label]),
                "primary_metric": primary_col,
                "primary_metric_mean": primary_summary["mean"],
                "primary_metric_median": primary_summary["median"],
                "primary_metric_std": primary_summary["std"],
                "secondary_metric": secondary_col,
                "secondary_metric_mean": secondary_summary["mean"] if secondary_col else None,
                "secondary_metric_median": secondary_summary["median"] if secondary_col else None,
                "secondary_metric_std": secondary_summary["std"] if secondary_col else None,
                "secondary_metric_valid_count": int(len(secondary_vals)) if secondary_col else 0,
            }
        )

    return sort_rows_by_metric(out_rows, "primary_metric_mean", "asc")


# -----------------------------------------------------------------------------
# OPTIONAL M5 RUN STABILITY
# -----------------------------------------------------------------------------


def build_m5_stability(
    rows: List[Dict[str, Any]],
    available_columns: List[str],
    supporting_families: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Build optional M5 run stability synthesis when data supports comparability.
    """
    info: Dict[str, Any] = {
        "active": False,
        "reason": "",
        "metric_reference": "",
        "group_fields": [],
        "groups_total": 0,
        "groups_valid": 0,
    }

    metric_candidates: List[str] = []
    for family in supporting_families:
        selected = normalize_text(family.get("selected_primary_column"))
        if selected:
            metric_candidates.append(selected)

    metric_candidates = [m for m in metric_candidates if m in available_columns]
    if not metric_candidates:
        info["reason"] = "No numeric metric available from M1-M4 or M6 for stability synthesis."
        return info, []

    metric_col = metric_candidates[0]

    preferred_group_fields = ["display_model_label", "variant_name", "condition_name"]
    group_fields = [field for field in preferred_group_fields if field in available_columns]
    if "display_model_label" not in group_fields and "model_name" in available_columns:
        group_fields = ["model_name"] + [field for field in group_fields if field != "model_name"]
    if not group_fields:
        info["reason"] = "No grouping fields available for comparable run stability groups."
        return info, []

    grouped_rows: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped_rows[build_group_key(row, group_fields)].append(row)

    stability_rows: List[Dict[str, Any]] = []
    valid_groups = 0

    for group_key, group_items in sorted(grouped_rows.items()):
        values: List[float] = []
        run_ids: set[str] = set()
        seeds: set[str] = set()

        for row in group_items:
            run_id = normalize_text(row.get("source_run_id"))
            seed = normalize_text(row.get("seed"))
            if run_id:
                run_ids.add(run_id)
            if seed:
                seeds.add(seed)

            value = to_float_or_none(row.get(metric_col))
            if value is not None:
                values.append(value)

        comparable = len(values) >= 2 and (len(run_ids) >= 2 or len(seeds) >= 2)
        if not comparable:
            continue

        summary = numeric_summary(values)
        out_row: Dict[str, Any] = {
            "family_id": "M5",
            "family_name": "Run stability",
            "primary_metric": "stability_primary_std",
            "direction": "asc",
            "stability_reference_metric": metric_col,
            "stability_primary_std": summary["std"],
            "stability_primary_mean": summary["mean"],
            "stability_primary_median": summary["median"],
            "stability_primary_min": summary["min"],
            "stability_primary_max": summary["max"],
            "stability_case_count": len(values),
            "group_rows_total": len(group_items),
            "group_unique_run_ids": len(run_ids),
            "group_unique_seeds": len(seeds),
        }
        for index, field_name in enumerate(group_fields):
            out_row[field_name] = group_key[index]
        if "display_model_label" in out_row and not normalize_text(out_row.get("model_name")):
            out_row["model_name"] = normalize_text(out_row.get("display_model_label"))

        stability_rows.append(out_row)
        valid_groups += 1

    info["metric_reference"] = metric_col
    info["group_fields"] = group_fields
    info["groups_total"] = len(grouped_rows)
    info["groups_valid"] = valid_groups

    if not stability_rows:
        info["reason"] = (
            "No comparable groups with at least 2 numeric observations and run/seed variability."
        )
        return info, []

    info["active"] = True
    sorted_rows = sort_rows_by_metric(stability_rows, "stability_primary_std", "asc")
    for index, item in enumerate(sorted_rows, start=1):
        item["rank"] = index
    return info, sorted_rows


# -----------------------------------------------------------------------------
# CHARTS
# -----------------------------------------------------------------------------


def render_bar_chart(
    labels: List[str],
    values: List[float],
    title: str,
    ylabel: str,
    output_path: Path,
) -> bool:
    """
    Render one simple bar chart.
    """
    if not labels or not values:
        return False

    ensure_dir(output_path.parent)
    plt.figure(figsize=CHART_FIGSIZE)
    plt.bar(labels, values)
    plt.title(title)
    plt.xlabel("Category")
    plt.ylabel(ylabel)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=CHART_DPI)
    plt.close()
    return True


def render_histogram(
    values: List[float],
    title: str,
    xlabel: str,
    output_path: Path,
) -> bool:
    """
    Render one global histogram for a metric distribution.
    """
    if not values:
        return False

    ensure_dir(output_path.parent)
    bins = min(max(len(values) // 4, 8), 30)

    plt.figure(figsize=CHART_FIGSIZE)
    plt.hist(values, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_path, dpi=CHART_DPI)
    plt.close()
    return True


def render_boxplot(
    grouped_values: Dict[str, List[float]],
    title: str,
    ylabel: str,
    output_path: Path,
) -> bool:
    """
    Render one boxplot grouped by model.
    """
    cleaned = [(label, vals) for label, vals in grouped_values.items() if vals]
    if not cleaned:
        return False

    labels = [item[0] for item in cleaned]
    values = [item[1] for item in cleaned]

    ensure_dir(output_path.parent)
    plt.figure(figsize=CHART_FIGSIZE)
    try:
        plt.boxplot(values, tick_labels=labels, showfliers=True)
    except TypeError:
        plt.boxplot(values, labels=labels, showfliers=True)
    plt.title(title)
    plt.xlabel("Model")
    plt.ylabel(ylabel)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=CHART_DPI)
    plt.close()
    return True


def render_matrix_chart(
    matrix: np.ndarray,
    x_labels: List[str],
    y_labels: List[str],
    title: str,
    output_path: Path,
) -> bool:
    """
    Render one readable count matrix for model vs source group.
    """
    if matrix.size == 0:
        return False

    ensure_dir(output_path.parent)
    plt.figure(figsize=CHART_FIGSIZE)
    plt.imshow(matrix, aspect="auto")
    plt.title(title)
    plt.xlabel("Source group")
    plt.ylabel("Model")
    plt.xticks(np.arange(len(x_labels)), x_labels, rotation=35, ha="right")
    plt.yticks(np.arange(len(y_labels)), y_labels)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=8)

    plt.colorbar(label="Count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=CHART_DPI)
    plt.close()
    return True


def build_family_charts(
    rows: List[Dict[str, Any]],
    family: Dict[str, Any],
    rankings: Dict[str, List[Dict[str, Any]]],
    charts_dir: Path,
    max_models_per_chart: int,
) -> Tuple[List[Path], List[str]]:
    """
    Build required charts for one active family.
    """
    chart_paths: List[Path] = []
    warnings: List[str] = []

    family_slug = safe_slug(f"{family['family_id']}_{family['family_name']}")
    metric_col = family["selected_primary_column"]

    ranking_model = rankings.get("by_model", [])
    top_model_rows = ranking_model[:max_models_per_chart]
    bar_labels = [model_label_from_row(item) for item in top_model_rows]
    bar_values = [to_float_or_none(item.get("metric_mean")) for item in top_model_rows]
    bar_values_clean = [value if value is not None else np.nan for value in bar_values]

    bar_chart_path = charts_dir / f"chart_{family_slug}_top_models_bar.png"
    if render_bar_chart(
        labels=bar_labels,
        values=[float(v) for v in bar_values_clean if not math.isnan(float(v))],
        title=f"{family['family_id']} - Top models by {metric_col}",
        ylabel=metric_col,
        output_path=bar_chart_path,
    ):
        chart_paths.append(bar_chart_path)
    else:
        warnings.append(f"Bar chart not generated for {family['family_id']}: insufficient data.")

    per_model_values: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        model_name = model_label_from_row(row)
        value = to_float_or_none(row.get(metric_col))
        if value is not None:
            per_model_values[model_name].append(value)

    sorted_models = sorted(per_model_values.keys(), key=lambda m: len(per_model_values[m]), reverse=True)
    limited_model_values = {name: per_model_values[name] for name in sorted_models[:max_models_per_chart]}

    boxplot_path = charts_dir / f"chart_{family_slug}_distribution_boxplot.png"
    if render_boxplot(
        grouped_values=limited_model_values,
        title=f"{family['family_id']} - Distribution by model ({metric_col})",
        ylabel=metric_col,
        output_path=boxplot_path,
    ):
        chart_paths.append(boxplot_path)
    else:
        warnings.append(f"Boxplot not generated for {family['family_id']}: insufficient grouped data.")

    global_values: List[float] = []
    for row in rows:
        value = to_float_or_none(row.get(metric_col))
        if value is not None:
            global_values.append(value)

    hist_path = charts_dir / f"chart_{family_slug}_global_histogram.png"
    if render_histogram(
        values=global_values,
        title=f"{family['family_id']} - Global distribution ({metric_col})",
        xlabel=metric_col,
        output_path=hist_path,
    ):
        chart_paths.append(hist_path)
    else:
        warnings.append(f"Histogram not generated for {family['family_id']}: no numeric values.")

    if family.get("family_id") == "M6":
        secondary_col = normalize_text(family.get("selected_secondary_column"))
        if secondary_col:
            secondary_values: List[float] = []
            for row in rows:
                value = to_float_or_none(row.get(secondary_col))
                if value is not None:
                    secondary_values.append(value)

            secondary_hist_path = charts_dir / f"chart_{family_slug}_{safe_slug(secondary_col)}_secondary_histogram.png"
            if render_histogram(
                values=secondary_values,
                title=f"M6 - Secondary distribution ({secondary_col})",
                xlabel=secondary_col,
                output_path=secondary_hist_path,
            ):
                chart_paths.append(secondary_hist_path)
            else:
                warnings.append("M6 secondary histogram not generated: no numeric values.")

    return chart_paths, warnings


def build_coverage_charts(
    rows: List[Dict[str, Any]],
    charts_dir: Path,
    max_models_per_chart: int,
) -> Tuple[List[Path], List[str]]:
    """
    Build diagnostic coverage charts independent from metric families.
    """
    out_paths: List[Path] = []
    warnings: List[str] = []

    source_counter = Counter(normalize_text(row.get("source_group")) or "<missing>" for row in rows)
    source_labels = list(sorted(source_counter.keys()))
    source_values = [float(source_counter[label]) for label in source_labels]

    p1 = charts_dir / "chart_coverage_source_group_counts.png"
    if render_bar_chart(source_labels, source_values, "Coverage by source_group", "Count", p1):
        out_paths.append(p1)
    else:
        warnings.append("Coverage chart source_group not generated.")

    model_counter = Counter(model_label_from_row(row) for row in rows)
    model_items = sorted(model_counter.items(), key=lambda item: item[1], reverse=True)[:max_models_per_chart]
    model_labels = [item[0] for item in model_items]
    model_values = [float(item[1]) for item in model_items]

    p2 = charts_dir / "chart_coverage_model_name_counts.png"
    if render_bar_chart(model_labels, model_values, "Coverage by model label", "Count", p2):
        out_paths.append(p2)
    else:
        warnings.append("Coverage chart model label not generated.")

    model_labels_matrix = [item[0] for item in model_items]
    source_labels_matrix = source_labels
    matrix = np.zeros((len(model_labels_matrix), len(source_labels_matrix)), dtype=np.int32)
    source_idx = {label: i for i, label in enumerate(source_labels_matrix)}
    model_idx = {label: i for i, label in enumerate(model_labels_matrix)}

    for row in rows:
        model_name = model_label_from_row(row)
        source_group = normalize_text(row.get("source_group")) or "<missing>"
        if model_name in model_idx and source_group in source_idx:
            matrix[model_idx[model_name], source_idx[source_group]] += 1

    p3 = charts_dir / "chart_coverage_model_by_source_group_matrix.png"
    if render_matrix_chart(
        matrix=matrix,
        x_labels=source_labels_matrix,
        y_labels=model_labels_matrix,
        title="Coverage matrix: model_label x source_group",
        output_path=p3,
    ):
        out_paths.append(p3)
    else:
        warnings.append("Coverage matrix chart not generated.")

    status_counter = Counter()
    for row in rows:
        status = normalize_text(row.get("match_status"))
        if status in {"matched_complete", "matched_soft_mismatch", "matched_hard_mismatch"}:
            status_counter["complete"] += 1
        elif status in {"region_only", "color_only", "texture_only"}:
            status_counter["partial"] += 1
        else:
            status_counter["other"] += 1

    p4 = charts_dir / "chart_coverage_complete_vs_partial.png"
    if render_bar_chart(
        labels=["complete", "partial", "other"],
        values=[float(status_counter.get("complete", 0)), float(status_counter.get("partial", 0)), float(status_counter.get("other", 0))],
        title="Coverage: complete vs partial rows",
        ylabel="Count",
        output_path=p4,
    ):
        out_paths.append(p4)
    else:
        warnings.append("Coverage complete/partial chart not generated.")

    return out_paths, warnings


# -----------------------------------------------------------------------------
# PANELS
# -----------------------------------------------------------------------------


def compose_panel(
    title: str,
    image_paths: List[Path],
    output_path: Path,
    columns: int = 2,
    tile_size: Tuple[int, int] = (800, 450),
) -> bool:
    """
    Compose one simple panel image from pre-rendered charts.
    """
    valid_paths = [p for p in image_paths if p.is_file()]
    if not valid_paths:
        return False

    columns = max(columns, 1)
    rows_count = int(math.ceil(len(valid_paths) / columns))

    margin = 20
    header_h = 70
    tile_w, tile_h = tile_size

    panel_w = margin + columns * (tile_w + margin)
    panel_h = header_h + margin + rows_count * (tile_h + margin)

    panel = Image.new("RGB", (panel_w, panel_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(panel)
    draw.text((margin, 20), title, fill=(0, 0, 0))

    for index, path in enumerate(valid_paths):
        col = index % columns
        row = index // columns
        x = margin + col * (tile_w + margin)
        y = header_h + margin + row * (tile_h + margin)

        img = Image.open(path).convert("RGB")
        img = img.resize((tile_w, tile_h))
        panel.paste(img, (x, y))

        draw.text((x, y + tile_h + 3), path.name, fill=(0, 0, 0))

    ensure_dir(output_path.parent)
    panel.save(output_path)
    return True


# -----------------------------------------------------------------------------
# EXPORT ORCHESTRATION
# -----------------------------------------------------------------------------


def export_family_rankings(
    rankings_dir: Path,
    family: Dict[str, Any],
    family_rankings: Dict[str, List[Dict[str, Any]]],
    top_k: int,
) -> List[Path]:
    """
    Export full and top-k ranking tables for one metric family.
    """
    exported: List[Path] = []
    family_slug = safe_slug(f"{family['family_id']}_{family['family_name']}")

    for ranking_name, rows in family_rankings.items():
        base_name = f"ranking_{family_slug}_{ranking_name}"

        csv_path = rankings_dir / f"{base_name}.csv"
        json_path = rankings_dir / f"{base_name}.json"
        export_table_csv(csv_path, rows)
        export_table_json(json_path, rows)
        exported.extend([csv_path, json_path])

        top_rows = rows[:top_k]
        top_csv_path = rankings_dir / f"{base_name}_top_{top_k}.csv"
        top_json_path = rankings_dir / f"{base_name}_top_{top_k}.json"
        export_table_csv(top_csv_path, top_rows)
        export_table_json(top_json_path, top_rows)
        exported.extend([top_csv_path, top_json_path])

    return exported


def export_summary_tables(summaries_dir: Path, summary_tables: Dict[str, List[Dict[str, Any]]]) -> List[Path]:
    """
    Export summary tables to CSV and JSON formats.
    """
    exported: List[Path] = []
    for table_name, rows in summary_tables.items():
        csv_path = summaries_dir / f"{table_name}.csv"
        json_path = summaries_dir / f"{table_name}.json"
        export_table_csv(csv_path, rows)
        export_table_json(json_path, rows)
        exported.extend([csv_path, json_path])
    return exported


def build_output_directories(base_output_dir: Path) -> Dict[str, Path]:
    """
    Create deterministic output directory tree.
    """
    tables_dir = base_output_dir / "tables"
    summaries_dir = tables_dir / "summaries"
    rankings_dir = tables_dir / "rankings"
    charts_dir = base_output_dir / "charts"
    panels_dir = base_output_dir / "panels"
    diagnostics_dir = base_output_dir / "diagnostics"

    for path in [base_output_dir, tables_dir, summaries_dir, rankings_dir, charts_dir, panels_dir, diagnostics_dir]:
        ensure_dir(path)

    return {
        "base_output_dir": base_output_dir,
        "tables_dir": tables_dir,
        "summaries_dir": summaries_dir,
        "rankings_dir": rankings_dir,
        "charts_dir": charts_dir,
        "panels_dir": panels_dir,
        "diagnostics_dir": diagnostics_dir,
    }


# -----------------------------------------------------------------------------
# ARGUMENTS
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for reusable scene-level reporting.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Visual reporting layer for scene metrics aggregation. "
            "This script reads 13d outputs and exports summary tables, partial rankings, charts, and panels."
        )
    )
    parser.add_argument("--scene-id", default=SCENE_ID)
    parser.add_argument("--dataset-unit-name", default=DATASET_UNIT_NAME)
    parser.add_argument("--input-dataset-unit-dir", type=Path, default=None)

    parser.add_argument("--input-aggregated-root-dir", type=Path, default=None)
    parser.add_argument("--input-aggregated-csv", type=Path, default=None)
    parser.add_argument("--input-aggregated-json", type=Path, default=None)

    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--max-models-per-chart", type=int, default=MAX_MODELS_PER_CHART)
    return parser.parse_args()


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------


def main() -> None:
    """
    Run visual reporting pipeline for one aggregated scene benchmark.
    """
    args = parse_args()

    if args.top_k <= 0:
        raise ValueError("--top-k must be > 0")
    if args.max_models_per_chart <= 0:
        raise ValueError("--max-models-per-chart must be > 0")

    selected_scene_id = normalize_text(args.scene_id) or normalize_text(SCENE_ID)

    paths = resolve_input_paths(args)
    out_dirs = build_output_directories(paths["output_dir"])

    warnings_all: List[str] = []
    exported_paths: List[Path] = []

    csv_rows, csv_columns, csv_warnings = load_aggregated_csv(paths["aggregated_csv_path"])
    aggregated_json, json_warnings = load_aggregated_json(paths["aggregated_json_path"])
    warnings_all.extend(csv_warnings)
    warnings_all.extend(json_warnings)
    display_label_stats = enrich_rows_with_display_labels(csv_rows)
    if "display_model_label" not in csv_columns:
        csv_columns = list(csv_columns) + ["display_model_label"]

    family_specs = define_metric_families()

    validation = validate_aggregated_inputs(
        rows=csv_rows,
        columns=csv_columns,
        aggregated_json=aggregated_json,
        family_map=family_specs,
    )
    warnings_all.extend(validation["warnings"])
    if validation["errors"]:
        diagnostics_error = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "status": "failed_validation",
            "errors": validation["errors"],
            "warnings": warnings_all,
            "input_files": {
                "aggregated_csv": to_posix(paths["aggregated_csv_path"]),
                "aggregated_json": to_posix(paths["aggregated_json_path"]),
            },
        }
        write_json(out_dirs["diagnostics_dir"] / "visual_reporting_diagnostics.json", diagnostics_error)
        raise ValueError("Aggregated input validation failed. See diagnostics JSON for details.")

    family_diagnostics: List[Dict[str, Any]] = []
    active_families: List[Dict[str, Any]] = []

    for family in family_specs:
        if family["family_id"] == "M5":
            continue

        selected_col, family_diag = select_primary_metric_column(family, csv_rows, csv_columns)
        selected_secondary_col: str | None = None
        if family.get("family_id") == "M6":
            selected_secondary_col = select_secondary_metric_column(
                rows=csv_rows,
                columns=csv_columns,
                candidates=[str(x) for x in M6_SECONDARY_METRIC_CANDIDATES],
                exclude_column=selected_col,
            )
            family_diag["selected_secondary_column"] = selected_secondary_col
            family_diag["secondary_candidates"] = [str(x) for x in M6_SECONDARY_METRIC_CANDIDATES]
        family_diagnostics.append(family_diag)
        if selected_col is None:
            continue

        enriched = dict(family)
        enriched["selected_primary_column"] = selected_col
        if family.get("family_id") == "M6":
            enriched["selected_secondary_column"] = selected_secondary_col
        active_families.append(enriched)

    if not active_families:
        raise RuntimeError(
            "No active metric families were detected (M1-M4 or M6). "
            "Aggregated columns do not provide usable numeric metrics."
        )

    summary_tables = build_family_summaries(
        rows=csv_rows,
        active_families=active_families,
        scene_id=selected_scene_id,
    )
    exported_paths.extend(export_summary_tables(out_dirs["summaries_dir"], summary_tables))

    m6_family_active = next((f for f in active_families if f.get("family_id") == "M6"), None)
    m6_support_rows = build_m6_secondary_support_table(csv_rows, m6_family_active)
    if m6_support_rows:
        m6_support_csv = out_dirs["summaries_dir"] / "summary_m6_primary_secondary_by_model.csv"
        m6_support_json = out_dirs["summaries_dir"] / "summary_m6_primary_secondary_by_model.json"
        export_table_csv(m6_support_csv, m6_support_rows)
        export_table_json(m6_support_json, m6_support_rows)
        exported_paths.extend([m6_support_csv, m6_support_json])

    family_rankings = build_family_rankings(
        rows=csv_rows,
        active_families=active_families,
        available_columns=csv_columns,
    )

    for family in active_families:
        exported_paths.extend(
            export_family_rankings(
                rankings_dir=out_dirs["rankings_dir"],
                family=family,
                family_rankings=family_rankings[family["family_id"]],
                top_k=args.top_k,
            )
        )

    m5_info, m5_ranking_rows = build_m5_stability(
        rows=csv_rows,
        available_columns=csv_columns,
        supporting_families=active_families,
    )

    if m5_info.get("active"):
        m5_family = {
            "family_id": "M5",
            "family_name": "Run stability",
            "selected_primary_column": "stability_primary_std",
            "direction": "asc",
        }
        m5_rankings = {
            "by_combo": m5_ranking_rows,
            "by_model": build_group_ranking(
                rows=m5_ranking_rows,
                family={
                    "family_id": "M5",
                    "family_name": "Run stability",
                    "selected_primary_column": "stability_primary_std",
                    "direction": "asc",
                },
                group_fields=["model_name"],
                group_label="model_name",
            ),
            "by_image": [],
        }
        exported_paths.extend(
            export_family_rankings(
                rankings_dir=out_dirs["rankings_dir"],
                family=m5_family,
                family_rankings=m5_rankings,
                top_k=args.top_k,
            )
        )

        family_diagnostics.append(
            {
                "family_id": "M5",
                "family_name": "Run stability",
                "direction": "asc",
                "selected_primary_column": "stability_primary_std",
                "fallback_used": False,
                "fallback_from": None,
                "active": True,
                "inactive_reason": "",
                "m5_context": m5_info,
            }
        )
    else:
        family_diagnostics.append(
            {
                "family_id": "M5",
                "family_name": "Run stability",
                "direction": "asc",
                "selected_primary_column": None,
                "fallback_used": False,
                "fallback_from": None,
                "active": False,
                "inactive_reason": m5_info.get("reason", "M5 not activated."),
                "m5_context": m5_info,
            }
        )

    family_chart_map: Dict[str, List[Path]] = {}
    for family in active_families:
        charts, chart_warnings = build_family_charts(
            rows=csv_rows,
            family=family,
            rankings=family_rankings[family["family_id"]],
            charts_dir=out_dirs["charts_dir"],
            max_models_per_chart=args.max_models_per_chart,
        )
        family_chart_map[family["family_id"]] = charts
        warnings_all.extend(chart_warnings)
        exported_paths.extend(charts)

    coverage_charts, coverage_warnings = build_coverage_charts(
        rows=csv_rows,
        charts_dir=out_dirs["charts_dir"],
        max_models_per_chart=args.max_models_per_chart,
    )
    warnings_all.extend(coverage_warnings)
    exported_paths.extend(coverage_charts)

    scene_label = scene_label_from_scene_id(selected_scene_id)

    panel_overview_path = out_dirs["panels_dir"] / f"panel_overview_{scene_label}.png"
    overview_images = coverage_charts[:4]
    if "M1" in family_chart_map:
        overview_images.extend(family_chart_map["M1"][:1])
    if compose_panel(
        title=f"Overview panel - {selected_scene_id}",
        image_paths=overview_images,
        output_path=panel_overview_path,
        columns=2,
    ):
        exported_paths.append(panel_overview_path)

    panel_name_map = {
        "M1": "panel_m1_roi_activation.png",
        "M2": "panel_m2_protected_preservation.png",
        "M3": "panel_m3_border_leakage.png",
        "M4": "panel_m4_color_adherence.png",
        "M6": "panel_m6_surface_texture.png",
    }

    for family_id, panel_name in panel_name_map.items():
        family_images = family_chart_map.get(family_id, [])
        if not family_images:
            warnings_all.append(f"Panel {panel_name} not generated: family {family_id} has no charts.")
            continue

        panel_path = out_dirs["panels_dir"] / panel_name
        if compose_panel(
            title=f"{family_id} comparative panel",
            image_paths=family_images,
            output_path=panel_path,
            columns=2,
        ):
            exported_paths.append(panel_path)

    if m5_info.get("active"):
        m5_images: List[Path] = []
        m5_chart = out_dirs["charts_dir"] / "chart_m5_run_stability_std_bar.png"
        labels = [model_label_from_row(row) for row in m5_ranking_rows[: args.max_models_per_chart]]
        values = [to_float_or_none(row.get("stability_primary_std")) for row in m5_ranking_rows[: args.max_models_per_chart]]
        clean_pairs = [(l, v) for l, v in zip(labels, values) if v is not None]
        if clean_pairs:
            ok = render_bar_chart(
                labels=[item[0] for item in clean_pairs],
                values=[float(item[1]) for item in clean_pairs],
                title="M5 - Run stability (lower std is better)",
                ylabel="stability_primary_std",
                output_path=m5_chart,
            )
            if ok:
                m5_images.append(m5_chart)
                exported_paths.append(m5_chart)

        panel_m5_path = out_dirs["panels_dir"] / "panel_m5_run_stability.png"
        if compose_panel(
            title="M5 run stability panel",
            image_paths=m5_images,
            output_path=panel_m5_path,
            columns=1,
        ):
            exported_paths.append(panel_m5_path)

    match_status_table: List[Dict[str, Any]] = []
    match_status_counter = Counter(normalize_text(row.get("match_status")) or "<missing>" for row in csv_rows)
    for status, count in sorted(match_status_counter.items()):
        match_status_table.append({"match_status": status, "count": int(count)})

    match_status_csv = out_dirs["diagnostics_dir"] / "table_match_status_counts.csv"
    match_status_json = out_dirs["diagnostics_dir"] / "table_match_status_counts.json"
    export_table_csv(match_status_csv, match_status_table)
    export_table_json(match_status_json, match_status_table)
    exported_paths.extend([match_status_csv, match_status_json])

    exported_unique = sorted({to_posix(path.resolve()) for path in exported_paths})

    diagnostics_payload: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "completed",
        "scene_id": selected_scene_id,
        "dataset_unit_name": normalize_text(csv_rows[0].get("dataset_unit_name")) if csv_rows else "",
        "input_files": {
            "aggregated_root_dir": to_posix(paths["aggregated_root_dir"]),
            "aggregated_csv": to_posix(paths["aggregated_csv_path"]),
            "aggregated_json": to_posix(paths["aggregated_json_path"]),
        },
        "output_paths": {
            "base_output_dir": to_posix(out_dirs["base_output_dir"]),
            "tables_dir": to_posix(out_dirs["tables_dir"]),
            "charts_dir": to_posix(out_dirs["charts_dir"]),
            "panels_dir": to_posix(out_dirs["panels_dir"]),
            "diagnostics_dir": to_posix(out_dirs["diagnostics_dir"]),
        },
        "counts": {
            **validation["row_counts"],
            "columns_found": len(csv_columns),
            "families_active": len([d for d in family_diagnostics if d.get("active")]),
            "families_inactive": len([d for d in family_diagnostics if not d.get("active")]),
            "outputs_generated": len(exported_unique),
            "charts_generated": len([p for p in exported_unique if p.lower().endswith(".png")]),
            "display_label_fallback_used_rows": display_label_stats.get("display_label_fallback_used_rows", 0),
            "display_label_unresolved_rows": display_label_stats.get("display_label_unresolved_rows", 0),
        },
        "schema": {
            "columns_found": csv_columns,
            "missing_identity_columns": validation["missing_identity_columns"],
            "family_columns_presence": validation["family_columns_presence"],
        },
        "family_diagnostics": family_diagnostics,
        "methodology_notes": {
            "m6": {
                "definition": "original_relative_microstructural_consistency_in_edit_roi",
                "target_relation": "non_target_relative",
                "primary_metric_for_ranking": (
                    normalize_text(m6_family_active.get("selected_primary_column"))
                    if isinstance(m6_family_active, dict)
                    else ""
                ),
                "secondary_metric_for_interpretation": (
                    normalize_text(m6_family_active.get("selected_secondary_column"))
                    if isinstance(m6_family_active, dict)
                    else ""
                ),
                "interpretation_note": (
                    "M6 ranking uses primary distance metric and should be read together with at least one "
                    "secondary structural indicator."
                ),
            }
        },
        "m6_support_table": {
            "generated": bool(m6_support_rows),
            "rows": int(len(m6_support_rows)),
            "table_csv": (
                to_posix(out_dirs["summaries_dir"] / "summary_m6_primary_secondary_by_model.csv")
                if m6_support_rows
                else ""
            ),
            "table_json": (
                to_posix(out_dirs["summaries_dir"] / "summary_m6_primary_secondary_by_model.json")
                if m6_support_rows
                else ""
            ),
        },
        "validation": {
            "warnings": validation["warnings"],
            "errors": validation["errors"],
        },
        "environment": {
            "pandas_available": bool(pd is not None),
            "pandas_warning": (
                "Install pandas in the project .venv for preferred CSV handling."
                if pd is None
                else ""
            ),
        },
        "warnings": warnings_all,
        "exported_files": exported_unique,
    }

    diagnostics_path = out_dirs["diagnostics_dir"] / "visual_reporting_diagnostics.json"
    write_json(diagnostics_path, diagnostics_payload)

    print("Visual scene metrics reporting completed.")
    print(f"Input CSV: {to_posix(paths['aggregated_csv_path'])}")
    print(f"Input JSON: {to_posix(paths['aggregated_json_path'])}")
    print(f"Output directory: {to_posix(out_dirs['base_output_dir'])}")
    print(f"Families active: {len([d for d in family_diagnostics if d.get('active')])}")
    print(f"Warnings emitted: {len(warnings_all)}")
    print(f"Exported files: {len(exported_unique)}")
    print(f"Diagnostics JSON: {to_posix(diagnostics_path)}")


if __name__ == "__main__":
    main()
