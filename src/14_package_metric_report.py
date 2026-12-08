"""
Script: 14_package_metric_report.py

Purpose
- Build one final compact package from existing metric outputs.
- Consolidate key artifacts produced by 13d and 13e.
- Export summary and manifest files for baseline freezing and reporting.

Methodological role
- This script does not compute metrics and does not re-run benchmark logic.
- This script does not introduce new metric families.
- This script does not create any composite score.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import metrics_config as metrics_cfg


# -----------------------------------------------------------------------------
# INPUT AND OUTPUT CONFIGURATION
# -----------------------------------------------------------------------------

PROJECT_ROOT = metrics_cfg.PROJECT_ROOT

SCENE_ID = metrics_cfg.SCENE_ID
DATASET_UNIT_NAME = metrics_cfg.DATASET_UNIT_NAME
DEFAULT_INPUT_DATASET_UNIT_DIR = metrics_cfg.DEFAULT_INPUT_DATASET_UNIT_DIR

INPUT_DATASET_UNIT_DIR = DEFAULT_INPUT_DATASET_UNIT_DIR
INPUT_AGGREGATED_ROOT_DIR = Path("SET_INPUT_AGGREGATED_ROOT_AUTOMATIC")
INPUT_AGGREGATED_CSV_PATH = Path("SET_INPUT_AGGREGATED_CSV_AUTOMATIC")
INPUT_AGGREGATED_JSON_PATH = Path("SET_INPUT_AGGREGATED_JSON_AUTOMATIC")
INPUT_VISUAL_REPORT_ROOT_DIR = Path("SET_INPUT_VISUAL_REPORT_ROOT_AUTOMATIC")

OUTPUT_DIR = Path("SET_OUTPUT_DIR_AUTOMATIC")

METRICS_AGGREGATED_CSV_FILENAME = str(
    getattr(metrics_cfg, "METRICS_AGGREGATED_CSV_FILENAME", "scene_metrics_aggregated.csv")
).strip()
METRICS_AGGREGATED_JSON_FILENAME = str(
    getattr(metrics_cfg, "METRICS_AGGREGATED_JSON_FILENAME", "scene_metrics_aggregated.json")
).strip()

SUMMARY_JSON_FILENAME = "metric_report_package_summary.json"
SUMMARY_MD_FILENAME = "metric_report_package_summary.md"
MANIFEST_FILENAME = "metric_report_package_manifest.json"
DIAGNOSTICS_FILENAME = "metric_report_package_diagnostics.json"

# Selection patterns are ordered from preferred to fallback.
SELECTED_TABLE_PATTERNS = {
    "summary_global_scene_csv": ["tables/summaries/summary_global_scene.csv"],
    "summary_global_scene_json": ["tables/summaries/summary_global_scene.json"],
    "summary_by_model_csv": ["tables/summaries/summary_by_model.csv"],
    "summary_by_model_json": ["tables/summaries/summary_by_model.json"],
    "summary_m6_primary_secondary_by_model_csv": ["tables/summaries/summary_m6_primary_secondary_by_model.csv"],
    "summary_m6_primary_secondary_by_model_json": ["tables/summaries/summary_m6_primary_secondary_by_model.json"],
}

SELECTED_RANKING_PATTERNS = {
    "ranking_m4_primary_csv": [
        "tables/rankings/ranking_m4*_by_model.csv",
        "tables/rankings/ranking_m4*_by_model_top_*.csv",
        "tables/rankings/ranking_m4*_by_combo.csv",
        "tables/rankings/ranking_m4*_by_combo_top_*.csv",
    ],
    "ranking_m4_primary_json": [
        "tables/rankings/ranking_m4*_by_model.json",
        "tables/rankings/ranking_m4*_by_model_top_*.json",
        "tables/rankings/ranking_m4*_by_combo.json",
        "tables/rankings/ranking_m4*_by_combo_top_*.json",
    ],
    "ranking_m6_primary_csv": [
        "tables/rankings/ranking_m6*_by_model.csv",
        "tables/rankings/ranking_m6*_by_model_top_*.csv",
        "tables/rankings/ranking_m6*_by_combo.csv",
        "tables/rankings/ranking_m6*_by_combo_top_*.csv",
    ],
    "ranking_m6_primary_json": [
        "tables/rankings/ranking_m6*_by_model.json",
        "tables/rankings/ranking_m6*_by_model_top_*.json",
        "tables/rankings/ranking_m6*_by_combo.json",
        "tables/rankings/ranking_m6*_by_combo_top_*.json",
    ],
}

SELECTED_CHART_PATTERNS = {
    "chart_m4_primary": [
        "charts/chart_m4*_top_models_bar.png",
        "charts/chart_m4*_global_histogram.png",
        "charts/chart_m4*_distribution_boxplot.png",
    ],
    "chart_m6_primary": [
        "charts/chart_m6*_top_models_bar.png",
        "charts/chart_m6*_global_histogram.png",
        "charts/chart_m6*_distribution_boxplot.png",
    ],
    "chart_m6_secondary": [
        "charts/chart_m6*secondary*.png",
        "charts/chart_m6*highpass_correlation*.png",
        "charts/chart_m6*laplacian_variance_ratio*.png",
    ],
}

SELECTED_PANEL_PATTERNS = {
    "panel_overview": ["panels/panel_overview_*.png"],
    "panel_m4": ["panels/panel_m4_color_adherence.png", "panels/panel_m4*.png"],
    "panel_m6": ["panels/panel_m6_surface_texture.png", "panels/panel_m6*.png"],
}

SELECTED_DIAGNOSTIC_PATTERNS = {
    "visual_reporting_diagnostics_json": ["diagnostics/visual_reporting_diagnostics.json"],
    "match_status_counts_csv": ["diagnostics/table_match_status_counts.csv"],
    "match_status_counts_json": ["diagnostics/table_match_status_counts.json"],
}


# -----------------------------------------------------------------------------
# GENERIC UTILITIES
# -----------------------------------------------------------------------------


def resolve_project_path(path_value: Path) -> Path:
    """
    Resolve one path against project root when relative.
    """
    return metrics_cfg.resolve_project_path(path_value)



def is_placeholder_path(path_value: Path | str) -> bool:
    """
    Detect placeholder-like path values.
    """
    return metrics_cfg.is_placeholder_path(path_value)



def ensure_dir(path_dir: Path) -> None:
    """
    Create one directory tree when missing.
    """
    path_dir.mkdir(parents=True, exist_ok=True)



def to_posix(value: Any) -> str:
    """
    Convert one path-like value to normalized POSIX text.
    """
    return str(value or "").replace("\\", "/")



def normalize_text(value: Any) -> str:
    """
    Normalize one scalar to stripped text.
    """
    if value is None:
        return ""
    return str(value).strip()



def read_json(path: Path) -> Dict[str, Any]:
    """
    Read JSON as dictionary.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload



def read_json_safe(path: Path) -> Tuple[Dict[str, Any] | None, str | None]:
    """
    Read JSON with safe error propagation.
    """
    try:
        return read_json(path), None
    except Exception as exc:
        return None, str(exc)



def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """
    Write one JSON payload with stable indentation.
    """
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")



def write_text(path: Path, text: str) -> None:
    """
    Write one UTF-8 text file.
    """
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")



def count_csv_data_rows(path: Path) -> int:
    """
    Count CSV data rows excluding header.
    """
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        row_count = 0
        for index, _ in enumerate(reader):
            if index == 0:
                continue
            row_count += 1
    return row_count



def read_csv_header(path: Path) -> List[str]:
    """
    Read one CSV header row when available.
    """
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            return [normalize_text(col) for col in row]
    return []



def file_size_bytes(path: Path) -> int:
    """
    Return file size in bytes, or zero if unavailable.
    """
    try:
        return int(path.stat().st_size)
    except Exception:
        return 0



def pick_first_by_patterns(root_dir: Path, patterns: List[str]) -> Path | None:
    """
    Pick first matching file using ordered glob patterns.
    """
    if not root_dir.is_dir():
        return None

    for pattern in patterns:
        matches = sorted(
            [p.resolve() for p in root_dir.glob(pattern) if p.is_file()],
            key=lambda p: str(p).lower(),
        )
        if matches:
            return matches[0]
    return None


# -----------------------------------------------------------------------------
# PATH RESOLUTION
# -----------------------------------------------------------------------------


def resolve_dataset_unit_dir(
    scene_id: str,
    dataset_unit_name: str,
    cli_dataset_unit_dir: Path | None,
) -> Path:
    """
    Resolve dataset unit using shared metric config helper.
    """
    configured_dataset_dir = None if is_placeholder_path(INPUT_DATASET_UNIT_DIR) else INPUT_DATASET_UNIT_DIR
    return metrics_cfg.resolve_dataset_unit_dir(
        scene_id=scene_id,
        dataset_unit_name=dataset_unit_name,
        input_dataset_unit_dir=cli_dataset_unit_dir if cli_dataset_unit_dir is not None else configured_dataset_dir,
    )



def resolve_input_paths(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Resolve all input and output paths with deterministic fallback rules.
    """
    scene_id = normalize_text(args.scene_id) or normalize_text(SCENE_ID)
    dataset_unit_name = normalize_text(args.dataset_unit_name) or normalize_text(DATASET_UNIT_NAME)

    dataset_unit_dir = resolve_dataset_unit_dir(
        scene_id=scene_id,
        dataset_unit_name=dataset_unit_name,
        cli_dataset_unit_dir=args.input_dataset_unit_dir,
    )
    active_dataset_unit_name = metrics_cfg.resolve_dataset_unit_identity(
        dataset_unit_dir=dataset_unit_dir,
        preferred_dataset_unit_name=dataset_unit_name,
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
            if (candidate / METRICS_AGGREGATED_CSV_FILENAME).is_file() and (
                candidate / METRICS_AGGREGATED_JSON_FILENAME
            ).is_file():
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

    if args.input_visual_report_root_dir is not None:
        visual_report_root_dir = resolve_project_path(args.input_visual_report_root_dir)
    elif not is_placeholder_path(INPUT_VISUAL_REPORT_ROOT_DIR):
        visual_report_root_dir = resolve_project_path(INPUT_VISUAL_REPORT_ROOT_DIR)
    else:
        visual_report_root_dir = metrics_cfg.build_metrics_visual_report_output_dir(
            scene_output_dir=scene_output_dir,
            dataset_unit_name=active_dataset_unit_name,
        )

    if args.output_dir is not None:
        output_dir = resolve_project_path(args.output_dir)
    elif not is_placeholder_path(OUTPUT_DIR):
        output_dir = resolve_project_path(OUTPUT_DIR)
    else:
        output_dir = metrics_cfg.build_metrics_report_package_output_dir(
            scene_output_dir=scene_output_dir,
            dataset_unit_name=active_dataset_unit_name,
        )

    return {
        "scene_id": scene_id,
        "dataset_unit_dir": dataset_unit_dir,
        "dataset_unit_name": active_dataset_unit_name,
        "scene_output_dir": scene_output_dir,
        "aggregated_root_dir": aggregated_root_dir,
        "aggregated_csv_path": aggregated_csv_path,
        "aggregated_json_path": aggregated_json_path,
        "visual_report_root_dir": visual_report_root_dir,
        "output_dir": output_dir,
    }


# -----------------------------------------------------------------------------
# SELECTION AND PACKAGING
# -----------------------------------------------------------------------------


def scan_visual_reporting_outputs(visual_root_dir: Path) -> Dict[str, Any]:
    """
    Scan visual reporting output tree for diagnostics and selection context.
    """
    if not visual_root_dir.is_dir():
        return {
            "visual_root_exists": False,
            "files_total": 0,
            "relative_files": [],
        }

    files = sorted(
        [p for p in visual_root_dir.rglob("*") if p.is_file()],
        key=lambda p: str(p).lower(),
    )
    return {
        "visual_root_exists": True,
        "files_total": len(files),
        "relative_files": [to_posix(path.relative_to(visual_root_dir)) for path in files],
    }



def select_key_outputs(paths: Dict[str, Path]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Select a compact and representative set of output files.
    """
    warnings: List[str] = []
    selected: List[Dict[str, Any]] = []

    def add_selected(category: str, role: str, source_path: Path | None, required: bool = False) -> None:
        if source_path is None or (not source_path.is_file()):
            if required:
                warnings.append(f"Missing required package file for role '{role}'.")
            else:
                warnings.append(f"Optional package file not found for role '{role}'.")
            return
        selected.append(
            {
                "category": category,
                "role": role,
                "source_path": source_path.resolve(),
            }
        )

    aggregated_csv_path = paths["aggregated_csv_path"]
    aggregated_json_path = paths["aggregated_json_path"]
    visual_root_dir = paths["visual_report_root_dir"]

    add_selected("selected_tables", "aggregated_csv", aggregated_csv_path, required=True)
    add_selected("selected_tables", "aggregated_json", aggregated_json_path, required=True)

    for role, patterns in SELECTED_TABLE_PATTERNS.items():
        add_selected(
            "selected_tables",
            role,
            pick_first_by_patterns(visual_root_dir, patterns),
            required=("summary_global_scene" in role or "summary_by_model" in role),
        )

    for role, patterns in SELECTED_RANKING_PATTERNS.items():
        required = role in {"ranking_m4_primary_csv", "ranking_m6_primary_csv"}
        add_selected("selected_rankings", role, pick_first_by_patterns(visual_root_dir, patterns), required=required)

    for role, patterns in SELECTED_CHART_PATTERNS.items():
        required = role in {"chart_m4_primary", "chart_m6_primary"}
        add_selected("selected_charts", role, pick_first_by_patterns(visual_root_dir, patterns), required=required)

    for role, patterns in SELECTED_PANEL_PATTERNS.items():
        required = role == "panel_overview"
        add_selected("selected_panels", role, pick_first_by_patterns(visual_root_dir, patterns), required=required)

    for role, patterns in SELECTED_DIAGNOSTIC_PATTERNS.items():
        add_selected("diagnostics", role, pick_first_by_patterns(visual_root_dir, patterns), required=False)

    # Deduplicate by absolute source path while preserving deterministic order.
    deduped: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for item in selected:
        key = to_posix(item["source_path"]).lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    return deduped, warnings



def copy_selected_files(
    selected_files: List[Dict[str, Any]],
    output_dir: Path,
) -> List[Dict[str, Any]]:
    """
    Copy selected files into package category folders.
    """
    copied: List[Dict[str, Any]] = []
    used_dest_keys: set[str] = set()

    for item in selected_files:
        category = str(item["category"]).strip()
        role = str(item["role"]).strip()
        source_path: Path = item["source_path"]

        dest_dir = output_dir / category
        ensure_dir(dest_dir)

        base_name = source_path.name
        dest_path = dest_dir / base_name

        suffix_counter = 1
        while to_posix(dest_path.relative_to(output_dir)).lower() in used_dest_keys:
            dest_path = dest_dir / f"{source_path.stem}__{suffix_counter}{source_path.suffix}"
            suffix_counter += 1

        shutil.copy2(source_path, dest_path)

        rel_dest = to_posix(dest_path.relative_to(output_dir))
        used_dest_keys.add(rel_dest.lower())
        copied.append(
            {
                "category": category,
                "role": role,
                "source_path": to_posix(source_path),
                "package_relative_path": rel_dest,
                "size_bytes": file_size_bytes(dest_path),
            }
        )

    return copied


# -----------------------------------------------------------------------------
# SUMMARY AND MANIFEST
# -----------------------------------------------------------------------------


def collect_m4_m6_key_assets(copied_files: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """
    Collect compact diagnostics for expected M4/M6 package assets.
    """
    roles_present = {normalize_text(item.get("role")) for item in copied_files if isinstance(item, dict)}

    expected = {
        "m4": {
            "ranking": {"ranking_m4_primary_csv", "ranking_m4_primary_json"},
            "chart": {"chart_m4_primary"},
            "panel": {"panel_m4"},
        },
        "m6": {
            "ranking": {"ranking_m6_primary_csv", "ranking_m6_primary_json"},
            "chart": {"chart_m6_primary"},
            "panel": {"panel_m6"},
        },
    }

    out: Dict[str, List[str]] = {
        "expected_m4_assets_found": [],
        "expected_m4_assets_missing": [],
        "expected_m6_assets_found": [],
        "expected_m6_assets_missing": [],
    }

    for family_key in ("m4", "m6"):
        found_key = f"expected_{family_key}_assets_found"
        missing_key = f"expected_{family_key}_assets_missing"
        for asset_kind, acceptable_roles in expected[family_key].items():
            if any(role in roles_present for role in acceptable_roles):
                out[found_key].append(asset_kind)
            else:
                out[missing_key].append(asset_kind)

    return out


def detect_families_from_columns(columns: List[str]) -> List[str]:
    """
    Detect available families from aggregated columns when 13e diagnostics are missing.
    """
    available: List[str] = []
    cols = set(columns)

    if "edit_changed_ratio" in cols:
        available.append("M1")
    if "protect_changed_ratio" in cols:
        available.append("M2")
    if "border_changed_ratio" in cols:
        available.append("M3")
    if "distance_lab_generated_to_target" in cols or "distance_rgb_generated_to_target" in cols:
        available.append("M4")
    if "stability_primary_std" in cols:
        available.append("M5")
    if "highpass_rmse" in cols or "highpass_mae" in cols:
        available.append("M6")

    return available



def extract_aggregated_core_info(
    aggregated_json_payload: Dict[str, Any] | None,
    aggregated_csv_path: Path,
) -> Dict[str, Any]:
    """
    Extract core benchmark counts and identifiers from 13d outputs.
    """
    payload = aggregated_json_payload if isinstance(aggregated_json_payload, dict) else {}

    scene_id = normalize_text(payload.get("scene_id"))
    dataset_unit_name = normalize_text(payload.get("dataset_unit_name"))

    counts = payload.get("counts") if isinstance(payload.get("counts"), dict) else {}
    rows_list = payload.get("rows") if isinstance(payload.get("rows"), list) else []

    rows_final = int(counts.get("rows_final", len(rows_list))) if counts else int(len(rows_list))
    rows_complete = int(counts.get("rows_complete", 0)) if counts else 0

    # CSV count remains useful for compatibility checks.
    csv_rows = count_csv_data_rows(aggregated_csv_path)

    columns_from_json: List[str] = []
    if rows_list and isinstance(rows_list[0], dict):
        columns_from_json = list(rows_list[0].keys())
    if not columns_from_json:
        columns_from_json = read_csv_header(aggregated_csv_path)

    if rows_complete <= 0 and rows_list:
        for row in rows_list:
            if not isinstance(row, dict):
                continue
            status = normalize_text(row.get("match_status"))
            if status in {"matched_complete", "matched_soft_mismatch", "matched_hard_mismatch"}:
                rows_complete += 1

    return {
        "scene_id": scene_id,
        "dataset_unit_name": dataset_unit_name,
        "rows_final": rows_final,
        "rows_complete": rows_complete,
        "rows_csv_count": csv_rows,
        "columns": columns_from_json,
        "counts_block": counts,
    }



def build_package_summary_json(
    paths: Dict[str, Any],
    copied_files: List[Dict[str, Any]],
    warnings: List[str],
    family_asset_balance: Dict[str, List[str]],
) -> Dict[str, Any]:
    """
    Build machine-readable package summary.
    """
    aggregated_json_payload, aggregated_json_error = read_json_safe(paths["aggregated_json_path"])
    visual_diagnostics_path = paths["visual_report_root_dir"] / "diagnostics" / "visual_reporting_diagnostics.json"
    visual_diag_payload, visual_diag_error = read_json_safe(visual_diagnostics_path)

    aggregated_core = extract_aggregated_core_info(
        aggregated_json_payload=aggregated_json_payload,
        aggregated_csv_path=paths["aggregated_csv_path"],
    )

    families_available: List[str] = []
    family_primary_metrics: Dict[str, str] = {}
    if isinstance(visual_diag_payload, dict):
        family_diags = visual_diag_payload.get("family_diagnostics")
        if isinstance(family_diags, list):
            for item in family_diags:
                if not isinstance(item, dict):
                    continue
                family_id = normalize_text(item.get("family_id"))
                if not family_id:
                    continue
                active = bool(item.get("active"))
                if active and family_id not in families_available:
                    families_available.append(family_id)
                selected_primary = normalize_text(item.get("selected_primary_column"))
                if selected_primary:
                    family_primary_metrics[family_id] = selected_primary
    else:
        families_available = detect_families_from_columns(aggregated_core.get("columns", []))

    m4_primary_metric = family_primary_metrics.get("M4", "")
    m6_primary_metric = family_primary_metrics.get("M6", "")
    m6_secondary_metric = ""
    if isinstance(visual_diag_payload, dict):
        methodology_notes = visual_diag_payload.get("methodology_notes")
        if isinstance(methodology_notes, dict):
            m6_notes = methodology_notes.get("m6")
            if isinstance(m6_notes, dict):
                m6_secondary_metric = normalize_text(m6_notes.get("secondary_metric_for_interpretation"))

    method_notes = {
        "no_composite_score": True,
        "benchmark_editorial_main_axes": ["M4", "M6"],
        "m4_definition": "color_adherence",
        "m4_target_relation": "target_relative",
        "m4_primary_metric_for_ranking": m4_primary_metric,
        "m6_definition": "surface_texture_consistency_relative_to_original",
        "m6_target_relation": "non_target_relative",
        "m6_not_material_target_adherence": True,
        "m6_primary_metric_for_ranking": m6_primary_metric,
        "m6_secondary_metric_for_interpretation": m6_secondary_metric,
        "package_role": "selection_and_consolidation_only",
    }

    summary_payload: Dict[str, Any] = {
        "scene_id": aggregated_core.get("scene_id", "") or normalize_text(paths.get("scene_id")),
        "dataset_unit_name": aggregated_core.get("dataset_unit_name", "") or normalize_text(paths.get("dataset_unit_name")),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "input_files": {
            "aggregated_csv": to_posix(paths["aggregated_csv_path"]),
            "aggregated_json": to_posix(paths["aggregated_json_path"]),
            "visual_report_root_dir": to_posix(paths["visual_report_root_dir"]),
            "visual_reporting_diagnostics_json": to_posix(visual_diagnostics_path),
        },
        "input_read_errors": {
            "aggregated_json": aggregated_json_error or "",
            "visual_reporting_diagnostics_json": visual_diag_error or "",
        },
        "record_counts": {
            "aggregated_rows_final": int(aggregated_core.get("rows_final", 0)),
            "aggregated_rows_complete": int(aggregated_core.get("rows_complete", 0)),
            "aggregated_csv_rows": int(aggregated_core.get("rows_csv_count", 0)),
        },
        "families_available": families_available,
        "family_primary_metric": family_primary_metrics,
        "family_asset_balance": family_asset_balance,
        "selected_files": copied_files,
        "selected_files_count": int(len(copied_files)),
        "warnings": warnings,
        "method_notes": method_notes,
    }
    return summary_payload



def build_package_summary_markdown(summary_payload: Dict[str, Any]) -> str:
    """
    Build human-readable markdown summary.
    """
    scene_id = normalize_text(summary_payload.get("scene_id"))
    dataset_unit_name = normalize_text(summary_payload.get("dataset_unit_name"))
    counts = summary_payload.get("record_counts") if isinstance(summary_payload.get("record_counts"), dict) else {}
    families = summary_payload.get("families_available") if isinstance(summary_payload.get("families_available"), list) else []
    selected_files = summary_payload.get("selected_files") if isinstance(summary_payload.get("selected_files"), list) else []
    method_notes = summary_payload.get("method_notes") if isinstance(summary_payload.get("method_notes"), dict) else {}
    family_asset_balance = (
        summary_payload.get("family_asset_balance")
        if isinstance(summary_payload.get("family_asset_balance"), dict)
        else {}
    )
    m4_primary_metric = normalize_text(method_notes.get("m4_primary_metric_for_ranking"))
    m6_primary_metric = normalize_text(method_notes.get("m6_primary_metric_for_ranking"))
    m6_secondary_metric = normalize_text(method_notes.get("m6_secondary_metric_for_interpretation"))

    key_files_lines: List[str] = []
    for item in selected_files:
        if not isinstance(item, dict):
            continue
        category = normalize_text(item.get("category"))
        role = normalize_text(item.get("role"))
        rel_path = normalize_text(item.get("package_relative_path"))
        if category in {"selected_tables", "selected_rankings", "selected_charts", "selected_panels"}:
            key_files_lines.append(f"- `{category}` | `{role}` | `{rel_path}`")

    family_recap_lines = [
        "- `M1`: ROI edit magnitude",
        "- `M2`: Protected region preservation",
        "- `M3`: Border leakage",
        "- `M4`: Color adherence",
        "- `M5`: Run stability (if present)",
        "- `M6`: Surface texture consistency relative to original",
    ]

    markdown = "\n".join(
        [
            "# Metric Report Package Summary",
            "",
            f"- Scene ID: `{scene_id}`",
            f"- Dataset unit: `{dataset_unit_name}`",
            f"- Timestamp: `{normalize_text(summary_payload.get('timestamp'))}`",
            f"- Aggregated rows (final): `{counts.get('aggregated_rows_final', 0)}`",
            f"- Aggregated rows (complete): `{counts.get('aggregated_rows_complete', 0)}`",
            "",
            "## Methodological Notes",
            "- This package does not recompute benchmark outputs.",
            "- No composite final score is defined.",
            "- The package highlights two principal benchmark axes: M4 and M6.",
            "- M4 represents the chromatic axis (target-relative).",
            "- M6 is original-relative and non target-relative.",
            "- M6 is not material target adherence.",
            (
                f"- M4 primary metric used for ranking: `{m4_primary_metric}`."
                if m4_primary_metric
                else "- M4 primary metric used for ranking: `<not_available>`."
            ),
            (
                f"- M6 primary metric used for ranking: `{m6_primary_metric}`."
                if m6_primary_metric
                else "- M6 primary metric used for ranking: `<not_available>`."
            ),
            (
                f"- M6 secondary indicator for interpretation: `{m6_secondary_metric}`."
                if m6_secondary_metric
                else "- M6 secondary indicator for interpretation: `<not_available>`."
            ),
            "",
            "## Included Families",
            f"- Available in this package: `{', '.join([str(x) for x in families])}`",
            *family_recap_lines,
            "",
            "## M4-M6 Asset Balance",
            f"- M4 assets found: `{', '.join([str(x) for x in family_asset_balance.get('expected_m4_assets_found', [])])}`",
            f"- M4 assets missing: `{', '.join([str(x) for x in family_asset_balance.get('expected_m4_assets_missing', [])])}`",
            f"- M6 assets found: `{', '.join([str(x) for x in family_asset_balance.get('expected_m6_assets_found', [])])}`",
            f"- M6 assets missing: `{', '.join([str(x) for x in family_asset_balance.get('expected_m6_assets_missing', [])])}`",
            "",
            "## Key Files To Read",
            *key_files_lines,
            "",
        ]
    )
    return markdown



def build_manifest(
    output_dir: Path,
    copied_files: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build manifest with all package files, size, category, and relative paths.
    """
    source_map: Dict[str, str] = {}
    for item in copied_files:
        rel = normalize_text(item.get("package_relative_path"))
        src = normalize_text(item.get("source_path"))
        if rel:
            source_map[rel] = src

    files = sorted([p for p in output_dir.rglob("*") if p.is_file()], key=lambda p: str(p).lower())
    manifest_files: List[Dict[str, Any]] = []
    for path in files:
        rel = to_posix(path.relative_to(output_dir))
        parts = rel.split("/")
        category = parts[0] if len(parts) >= 2 else "root"
        manifest_files.append(
            {
                "relative_path": rel,
                "category": category,
                "size_bytes": file_size_bytes(path),
                "source_path": source_map.get(rel, ""),
            }
        )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "package_root": to_posix(output_dir),
        "file_count": len(manifest_files),
        "files": manifest_files,
    }



def export_diagnostics(
    output_dir: Path,
    paths: Dict[str, Any],
    scan_info: Dict[str, Any],
    selection_warnings: List[str],
    copied_files: List[Dict[str, Any]],
    family_asset_balance: Dict[str, List[str]],
) -> Dict[str, Any]:
    """
    Export packaging diagnostics with input resolution and warnings.
    """
    diagnostics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "completed",
        "resolved_paths": {
            "dataset_unit_dir": to_posix(paths["dataset_unit_dir"]),
            "scene_output_dir": to_posix(paths["scene_output_dir"]),
            "aggregated_root_dir": to_posix(paths["aggregated_root_dir"]),
            "aggregated_csv_path": to_posix(paths["aggregated_csv_path"]),
            "aggregated_json_path": to_posix(paths["aggregated_json_path"]),
            "visual_report_root_dir": to_posix(paths["visual_report_root_dir"]),
            "output_dir": to_posix(paths["output_dir"]),
        },
        "scan_visual_reporting": scan_info,
        "selection_warnings": selection_warnings,
        "selected_files_count": len(copied_files),
        "selected_files_roles": [
            {
                "category": normalize_text(item.get("category")),
                "role": normalize_text(item.get("role")),
                "package_relative_path": normalize_text(item.get("package_relative_path")),
            }
            for item in copied_files
        ],
        "family_balance_checks": family_asset_balance,
    }
    write_json(output_dir / "diagnostics" / DIAGNOSTICS_FILENAME, diagnostics)
    return diagnostics


# -----------------------------------------------------------------------------
# ARGUMENTS
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """
    Parse CLI overrides for reusable packaging execution.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Build final compact package from 13d aggregated outputs and 13e visual reporting outputs. "
            "No metric recomputation is performed."
        )
    )
    parser.add_argument("--scene-id", default=SCENE_ID)
    parser.add_argument("--dataset-unit-name", default=DATASET_UNIT_NAME)
    parser.add_argument("--input-dataset-unit-dir", type=Path, default=None)

    parser.add_argument("--input-aggregated-root-dir", type=Path, default=None)
    parser.add_argument("--input-aggregated-csv", type=Path, default=None)
    parser.add_argument("--input-aggregated-json", type=Path, default=None)
    parser.add_argument("--input-visual-report-root-dir", type=Path, default=None)

    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------


def main() -> None:
    """
    Run final metric report packaging workflow.
    """
    args = parse_args()
    paths = resolve_input_paths(args)

    output_dir = paths["output_dir"]
    ensure_dir(output_dir)

    selection_warnings: List[str] = []

    if not paths["aggregated_csv_path"].is_file():
        selection_warnings.append("Aggregated CSV file was not found.")
    if not paths["aggregated_json_path"].is_file():
        selection_warnings.append("Aggregated JSON file was not found.")

    if not paths["aggregated_csv_path"].is_file() and not paths["aggregated_json_path"].is_file():
        raise FileNotFoundError(
            "At least one aggregated input file is required. "
            f"csv={to_posix(paths['aggregated_csv_path'])}, "
            f"json={to_posix(paths['aggregated_json_path'])}"
        )

    scan_info = scan_visual_reporting_outputs(paths["visual_report_root_dir"])

    selected_files, selection_scan_warnings = select_key_outputs(paths)
    selection_warnings.extend(selection_scan_warnings)

    copied_files = copy_selected_files(selected_files, output_dir)
    family_asset_balance = collect_m4_m6_key_assets(copied_files)

    summary_payload = build_package_summary_json(
        paths=paths,
        copied_files=copied_files,
        warnings=selection_warnings,
        family_asset_balance=family_asset_balance,
    )
    summary_json_path = output_dir / "summary" / SUMMARY_JSON_FILENAME
    write_json(summary_json_path, summary_payload)

    summary_md = build_package_summary_markdown(summary_payload)
    summary_md_path = output_dir / "summary" / SUMMARY_MD_FILENAME
    write_text(summary_md_path, summary_md)

    diagnostics_payload = export_diagnostics(
        output_dir=output_dir,
        paths=paths,
        scan_info=scan_info,
        selection_warnings=selection_warnings,
        copied_files=copied_files,
        family_asset_balance=family_asset_balance,
    )

    manifest_payload = build_manifest(output_dir=output_dir, copied_files=copied_files)
    manifest_path = output_dir / MANIFEST_FILENAME
    write_json(manifest_path, manifest_payload)

    print("Metric report package completed.")
    print(f"Output directory: {to_posix(output_dir)}")
    print(f"Selected files copied: {len(copied_files)}")
    print(f"Warnings: {len(selection_warnings)}")
    print(f"Summary JSON: {to_posix(summary_json_path)}")
    print(f"Summary Markdown: {to_posix(summary_md_path)}")
    print(f"Manifest JSON: {to_posix(manifest_path)}")
    print(
        "Diagnostics JSON: "
        f"{to_posix(output_dir / 'diagnostics' / DIAGNOSTICS_FILENAME)}"
    )

    # Diagnostics payload is intentionally retained for debug visibility in execution logs.
    _ = diagnostics_payload


if __name__ == "__main__":
    main()
