"""
Script: 13e_aggregate_scene_metrics.py

Purpose
- Aggregate scene-level benchmark rows from metric reports already produced by 13b, 13c, and optional 13f.
- Standardize heterogeneous local JSON reports into one flat table suitable for ranking and plotting.
- Export one traceable JSON plus tabular outputs (CSV, optional XLSX).

Methodological role
- 13b and 13c intentionally produce many local JSON files mirrored on generated-image paths.
- This local granularity preserves provenance and diagnostics close to each generated output.
- A dedicated aggregation layer is required to move from local per-image diagnostics to
  comparative benchmark analysis across models, variants, and conditions.

Architectural principle
- The script is dataset-centric and config-driven.
- It does not scan raw generated-image roots as primary sources.
- It only consolidates JSON reports found under metric output trees:
  metrics_single_v*, metrics_color_adherence_v*, and optional metrics_surface_texture_v*.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import metrics_config as metrics_cfg

try:
    import pandas as pd
except Exception:
    pd = None  # type: ignore[assignment]


# -----------------------------------------------------------------------------
# INPUT AND OUTPUT CONFIGURATION
# -----------------------------------------------------------------------------

PROJECT_ROOT = metrics_cfg.PROJECT_ROOT

SCENE_ID = metrics_cfg.SCENE_ID
DATASET_UNIT_NAME = metrics_cfg.DATASET_UNIT_NAME

METRICS_SINGLE_VERSION_DIRNAME = metrics_cfg.METRICS_SINGLE_VERSION_DIRNAME
METRICS_COLOR_VERSION_DIRNAME = metrics_cfg.METRICS_COLOR_VERSION_DIRNAME
METRICS_SURFACE_TEXTURE_VERSION_DIRNAME = metrics_cfg.METRICS_SURFACE_TEXTURE_VERSION_DIRNAME
METRICS_AGGREGATED_VERSION_DIRNAME = metrics_cfg.METRICS_AGGREGATED_VERSION_DIRNAME

REGION_METRICS_FILENAME = "region_metrics_single.json"
COLOR_METRICS_FILENAME = "color_adherence_metrics.json"
TEXTURE_METRICS_FILENAME = "surface_texture_metrics.json"

AGGREGATION_STRICT_MATCH = bool(getattr(metrics_cfg, "AGGREGATION_STRICT_MATCH", False))
ALLOW_PARTIAL_ROWS = bool(getattr(metrics_cfg, "ALLOW_PARTIAL_ROWS", True))
AGGREGATION_DUPLICATE_POLICY = str(getattr(metrics_cfg, "AGGREGATION_DUPLICATE_POLICY", "keep_latest")).strip()
AGGREGATION_FAIL_ON_DUPLICATE_IN_STRICT = bool(
    getattr(metrics_cfg, "AGGREGATION_FAIL_ON_DUPLICATE_IN_STRICT", True)
)

EXPORT_AGGREGATED_JSON = bool(getattr(metrics_cfg, "EXPORT_AGGREGATED_JSON", True))
EXPORT_AGGREGATED_CSV = bool(getattr(metrics_cfg, "EXPORT_AGGREGATED_CSV", True))
EXPORT_AGGREGATED_XLSX = bool(getattr(metrics_cfg, "EXPORT_AGGREGATED_XLSX", False))

AGGREGATED_JSON_FILENAME = "scene_metrics_aggregated.json"
AGGREGATED_CSV_FILENAME = "scene_metrics_aggregated.csv"
AGGREGATED_XLSX_FILENAME = "scene_metrics_aggregated.xlsx"

KNOWN_SOURCE_GROUPS = ("runs", "runs_openai", "runs_gemini", "benchmark_gemini")
GEMINI_TURN_MODES = {"single_turn", "multi_turn"}
PROMPT_TYPE_HINTS = {"masked_inpaint", "prompt_only", "croma"}

MODEL_NAME_FROM_MODEL_FIELD_STRATEGIES = {
    "payload.model",
    "payload_secondary.model",
    "source_metadata.model",
    "source_metadata.results_model",
}
MODEL_NAME_PATH_FALLBACK_STRATEGIES = {
    "source_identity_path.inferred_model_name",
    "source_relative_generated_path.inferred_model_name",
    "run_context_path.inferred_model_name",
}
MODEL_NAME_INFERRED_STRATEGIES = {
    "source_metadata.model_name",
    "source_metadata.model",
    "source_metadata.model_names_singleton",
    "source_metadata.results_model_name",
    "source_metadata.results_model",
    "source_identity_path.inferred_model_name",
    "source_relative_generated_path.inferred_model_name",
    "run_context_path.inferred_model_name",
}


# Column order is explicitly declared to keep CSV readability stable across runs.
BASE_COLUMN_ORDER = [
    "dataset_unit_name",
    "generated_image_name",
    "scene_id",
    "camera_id",
    "task_id",
    "mode",
    "source_group",
    "source_group_raw",
    "source_family",
    "source_run_id",
    "source_run_mode",
    "source_turn_mode",
    "source_identity_path",
    "source_relative_generated_path",
    "model_name",
    "model_name_resolution_strategy",
    "variant_name",
    "condition_name",
    "prompt_type",
    "seed",
    "matching_key",
    "source_region_metrics_json_path",
    "source_color_metrics_json_path",
    "source_texture_metrics_json_path",
    "region_validation_passed",
    "color_validation_passed",
    "texture_validation_passed",
    "region_validation_messages",
    "color_validation_messages",
    "texture_validation_messages",
    "region_warning_count",
    "color_warning_count",
    "texture_warning_count",
    "match_status",
    "edit_pixels",
    "border_pixels",
    "protect_pixels",
    "edit_mae",
    "edit_mse",
    "edit_rmse",
    "border_mae",
    "border_mse",
    "border_rmse",
    "protect_mae",
    "protect_mse",
    "protect_rmse",
    "edit_changed_pixels",
    "border_changed_pixels",
    "protect_changed_pixels",
    "edit_changed_ratio",
    "border_changed_ratio",
    "protect_changed_ratio",
    "edit_to_border_changed_pixels_ratio",
    "edit_to_border_changed_pixels_ratio_status",
    "edit_to_protect_changed_pixels_ratio",
    "edit_to_protect_changed_pixels_ratio_status",
    "edit_to_border_changed_ratio_ratio",
    "edit_to_border_changed_ratio_ratio_status",
    "edit_to_protect_changed_ratio_ratio",
    "edit_to_protect_changed_ratio_ratio_status",
    "target_source",
    "target_color_name",
    "target_rgb_r",
    "target_rgb_g",
    "target_rgb_b",
    "original_mean_rgb_r",
    "original_mean_rgb_g",
    "original_mean_rgb_b",
    "generated_mean_rgb_r",
    "generated_mean_rgb_g",
    "generated_mean_rgb_b",
    "distance_rgb_original_to_target",
    "distance_rgb_generated_to_target",
    "improvement_rgb_absolute",
    "improvement_rgb_percent",
    "improvement_rgb_percent_status",
    "distance_lab_original_to_target",
    "distance_lab_generated_to_target",
    "improvement_lab_absolute",
    "improvement_lab_percent",
    "improvement_lab_percent_status",
    "generated_std_rgb",
    "generated_std_lab",
    "roi_pixels_within_rgb_tolerance_ratio",
    "roi_pixels_within_lab_tolerance_ratio",
    "region_preview_path",
    "diffmap_edit_path",
    "diffmap_border_path",
    "diffmap_protect_path",
    "color_preview_path",
    "color_swatch_path",
    "laplacian_variance_original",
    "laplacian_variance_generated",
    "laplacian_variance_ratio",
    "laplacian_variance_delta",
    "gradient_mean_original",
    "gradient_mean_generated",
    "gradient_mean_ratio",
    "gradient_std_original",
    "gradient_std_generated",
    "gradient_std_ratio",
    "highpass_mae",
    "highpass_rmse",
    "highpass_correlation",
    "highpass_correlation_status",
    "texture_preservation_status",
    "texture_preview_path",
    "texture_highpass_original_path",
    "texture_highpass_generated_path",
    "texture_difference_map_path",
    "run_manifest_path",
    "source_metadata_path",
    "target_condition_id",
    "target_condition_match_mode",
    "target_resolution_source_kind",
    "match_metadata_mismatch_fields",
]


# -----------------------------------------------------------------------------
# GENERIC UTILITIES
# -----------------------------------------------------------------------------


def resolve_project_path(path_value: Path) -> Path:
    """
    Resolve one path against project root when relative.
    """
    return metrics_cfg.resolve_project_path(path_value)


def ensure_dir(path_dir: Path) -> None:
    """
    Create one directory tree when missing.
    """
    path_dir.mkdir(parents=True, exist_ok=True)


def to_posix(path_value: Any) -> str:
    """
    Normalize one path-like value to POSIX-style text.
    """
    text = str(path_value or "").strip()
    if not text:
        return ""
    return text.replace("\\", "/")


def is_specified_text(value: Any) -> bool:
    """
    Check whether one value is explicit and non-empty.
    """
    if value is None:
        return False
    text = str(value).strip()
    return bool(text)


def read_json_file_safe(path: Path) -> Tuple[Dict[str, Any] | None, str | None]:
    """
    Read one JSON file with robust error reporting.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, str(exc)
    if not isinstance(payload, dict):
        return None, "JSON root is not an object."
    return payload, None


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """
    Write one JSON file with readable indentation.
    """
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def normalize_for_key(text_value: Any) -> str:
    """
    Normalize one text value for stable key matching.
    """
    text = str(text_value or "").strip().lower()
    text = text.replace("\\", "/")
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_scalar(value: Any) -> Any:
    """
    Normalize scalar values before tabular export.

    Lists and dicts are serialized to compact JSON strings to keep CSV flat.
    """
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def parse_datetime_safe(value: Any) -> datetime | None:
    """
    Parse one datetime string with tolerant ISO handling.
    """
    if not is_specified_text(value):
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except Exception:
        return None


def list_to_text(items: Any) -> str:
    """
    Convert one list-like field to a pipe-separated text.
    """
    if isinstance(items, list):
        return " | ".join([str(x) for x in items])
    if items is None:
        return ""
    return str(items)


def count_list_items(items: Any) -> int:
    """
    Count list items safely.
    """
    if isinstance(items, list):
        return len(items)
    if items is None:
        return 0
    return 1


def get_nested(payload: Dict[str, Any], *keys: str) -> Any:
    """
    Read one nested key path from dictionary payload.
    """
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def to_float_or_none(value: Any) -> float | None:
    """
    Convert one value to float when possible and finite.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if not math.isfinite(out):
        return None
    return out


def to_int_or_none(value: Any) -> int | None:
    """
    Convert one value to int when possible.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        return int(round(float(value)))
    except Exception:
        return None


def pick_first_non_empty(*values: Any) -> str:
    """
    Return first non-empty text among candidates.
    """
    for value in values:
        if is_specified_text(value):
            return str(value).strip()
    return ""


def unique_non_empty_texts(values: List[Any]) -> List[str]:
    """
    Build ordered unique non-empty text values.
    """
    out: List[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        key = normalize_for_key(text)
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def collect_model_names_from_results(results_value: Any) -> List[str]:
    """
    Extract model-name candidates from one results list payload.
    """
    if not isinstance(results_value, list):
        return []

    candidates: List[Any] = []
    for item in results_value:
        if not isinstance(item, dict):
            continue
        candidates.append(item.get("model_name"))
        candidates.append(item.get("model"))
    return unique_non_empty_texts(candidates)


def extract_model_name_from_metadata_payload(
    metadata_payload: Dict[str, Any],
) -> Tuple[str, str, List[str]]:
    """
    Extract one model name from metadata payload with ambiguity safeguards.

    Returns:
    - resolved model name (or empty)
    - resolution strategy token
    - diagnostic notes
    """
    notes: List[str] = []

    direct_model_name = pick_first_non_empty(metadata_payload.get("model_name"))
    if direct_model_name:
        return direct_model_name, "source_metadata.model_name", notes

    direct_model = pick_first_non_empty(metadata_payload.get("model"))
    if direct_model:
        return direct_model, "source_metadata.model", notes

    model_names_list = unique_non_empty_texts(
        metadata_payload.get("model_names")
        if isinstance(metadata_payload.get("model_names"), list)
        else []
    )
    if len(model_names_list) == 1:
        return model_names_list[0], "source_metadata.model_names_singleton", notes
    if len(model_names_list) > 1:
        notes.append("source_metadata_model_names_ambiguous_multiple_values")

    results_model_names = collect_model_names_from_results(metadata_payload.get("results"))
    if len(results_model_names) == 1:
        only = results_model_names[0]
        if is_specified_text(metadata_payload.get("results")):
            # Distinguish explicit model_name vs model in result entry when possible.
            for item in metadata_payload.get("results", []):
                if not isinstance(item, dict):
                    continue
                if normalize_for_key(item.get("model_name", "")) == normalize_for_key(only):
                    return only, "source_metadata.results_model_name", notes
            return only, "source_metadata.results_model", notes
    if len(results_model_names) > 1:
        notes.append("source_metadata_results_models_ambiguous_multiple_values")

    return "", "", notes


def resolve_model_name_from_external_metadata(
    source_metadata_path_text: str,
) -> Tuple[str, str, List[str]]:
    """
    Resolve model name from one external metadata JSON path.
    """
    path_text = to_posix(source_metadata_path_text).strip()
    if not path_text:
        return "", "", []

    path = Path(path_text)
    if not path.is_file():
        return "", "", ["source_metadata_file_missing_or_not_file"]

    payload, error = read_json_file_safe(path)
    if error is not None or payload is None:
        return "", "", [f"source_metadata_read_error:{error}"]

    return extract_model_name_from_metadata_payload(payload)


def resolve_model_name(
    current_metadata: Dict[str, str],
    payload: Dict[str, Any],
    source_identity_inferred_model: str,
    source_relative_inferred_model: str,
    run_context_inferred_model: str,
) -> Dict[str, Any]:
    """
    Resolve model_name using one explicit conservative fallback chain.

    Ordered fallback:
    1) canonical_metadata.model_name
    2) payload top-level model_name
    3) payload top-level model
    4) payload secondary metadata + external source metadata file
    5) inference from source_identity_path
    6) inference from source_relative_generated_path
    7) inference from run context/generated path candidates
    """
    notes: List[str] = []

    canonical_model_name = pick_first_non_empty(current_metadata.get("model_name"))
    if canonical_model_name:
        return {
            "model_name": canonical_model_name,
            "strategy": "canonical_metadata.model_name",
            "notes": notes,
        }

    payload_model_name = pick_first_non_empty(payload.get("model_name"))
    if payload_model_name:
        return {
            "model_name": payload_model_name,
            "strategy": "payload.model_name",
            "notes": notes,
        }

    payload_model = pick_first_non_empty(payload.get("model"))
    if payload_model:
        return {
            "model_name": payload_model,
            "strategy": "payload.model",
            "notes": notes,
        }

    secondary_payload_candidates = [
        get_nested(payload, "run_context", "model_name"),
        get_nested(payload, "run_context", "model"),
        get_nested(payload, "target_resolution_context", "model_name"),
        get_nested(payload, "target_resolution_context", "model"),
    ]
    for value in secondary_payload_candidates:
        text = pick_first_non_empty(value)
        if text:
            strategy = "payload_secondary.model_name"
            if normalize_for_key(text) == normalize_for_key(pick_first_non_empty(get_nested(payload, "run_context", "model"))):
                strategy = "payload_secondary.model"
            if normalize_for_key(text) == normalize_for_key(pick_first_non_empty(get_nested(payload, "target_resolution_context", "model"))):
                strategy = "payload_secondary.model"
            return {
                "model_name": text,
                "strategy": strategy,
                "notes": notes,
            }

    # Handle black-box summary/config style payloads conservatively.
    payload_fallback_name, payload_fallback_strategy, payload_fallback_notes = extract_model_name_from_metadata_payload(payload)
    notes.extend(payload_fallback_notes)
    if payload_fallback_name and payload_fallback_strategy:
        return {
            "model_name": payload_fallback_name,
            "strategy": payload_fallback_strategy,
            "notes": notes,
        }

    metadata_path_candidates = unique_non_empty_texts(
        [
            current_metadata.get("source_metadata_path"),
            get_nested(payload, "target_color", "source_metadata_path"),
            get_nested(payload, "target_resolution_context", "source_metadata_path"),
        ]
    )
    for source_metadata_path in metadata_path_candidates:
        resolved_name, strategy, metadata_notes = resolve_model_name_from_external_metadata(source_metadata_path)
        notes.extend(metadata_notes)
        if resolved_name and strategy:
            return {
                "model_name": resolved_name,
                "strategy": strategy,
                "notes": notes,
            }

    if is_specified_text(source_identity_inferred_model):
        return {
            "model_name": source_identity_inferred_model,
            "strategy": "source_identity_path.inferred_model_name",
            "notes": notes,
        }

    if is_specified_text(source_relative_inferred_model):
        return {
            "model_name": source_relative_inferred_model,
            "strategy": "source_relative_generated_path.inferred_model_name",
            "notes": notes,
        }

    if is_specified_text(run_context_inferred_model):
        return {
            "model_name": run_context_inferred_model,
            "strategy": "run_context_path.inferred_model_name",
            "notes": notes,
        }

    notes.append("model_name_unresolved_after_ordered_fallback_chain")
    return {
        "model_name": "",
        "strategy": "unresolved",
        "notes": notes,
    }

# -----------------------------------------------------------------------------
# PATH RESOLUTION
# -----------------------------------------------------------------------------


def resolve_dataset_unit_dir(
    scene_id: str,
    dataset_unit_name: str,
    cli_dataset_unit_dir: Path | None,
) -> Path:
    """
    Resolve dataset unit path from explicit override or config identity.
    """
    configured_dir = (
        None
        if metrics_cfg.is_placeholder_path(metrics_cfg.DEFAULT_INPUT_DATASET_UNIT_DIR)
        else metrics_cfg.DEFAULT_INPUT_DATASET_UNIT_DIR
    )
    return metrics_cfg.resolve_dataset_unit_dir(
        scene_id=scene_id,
        dataset_unit_name=dataset_unit_name,
        input_dataset_unit_dir=cli_dataset_unit_dir if cli_dataset_unit_dir is not None else configured_dir,
    )


def resolve_scene_output_dir(dataset_unit_dir: Path) -> Path:
    """
    Resolve scene output root from dataset unit location.
    """
    return metrics_cfg.derive_scene_output_dir_from_dataset_unit_dir(dataset_unit_dir)


def resolve_metrics_version_root_dir(
    scene_output_dir: Path,
    version_dirname: str,
    cli_override_dir: Path | None,
    warnings: List[str],
) -> Path:
    """
    Resolve one metric version root.

    Canonical target is:
    output/<scene>_out/<version_dirname>

    A controlled fallback searches nested directories when canonical root is missing.
    This fallback supports prior experiments that stored metric folders inside wrappers
    (for example test/...), while keeping strict focus on metric report trees.
    """
    if cli_override_dir is not None:
        override = resolve_project_path(cli_override_dir)
        if not override.is_dir():
            raise FileNotFoundError(f"Metrics root override not found: {override}")
        return override

    canonical = (scene_output_dir / version_dirname).resolve()
    if canonical.is_dir():
        return canonical

    candidates = sorted(
        [p.resolve() for p in scene_output_dir.rglob(version_dirname) if p.is_dir()],
        key=lambda p: (len(p.parts), str(p).lower()),
    )
    if not candidates:
        raise FileNotFoundError(
            "Metrics version directory not found. "
            f"Expected canonical root: {canonical}"
        )

    selected = candidates[0]
    if len(candidates) > 1:
        warnings.append(
            "Multiple nested metric version directories found for "
            f"'{version_dirname}'. First deterministic candidate selected: {to_posix(selected)}"
        )
    else:
        warnings.append(
            "Canonical metric version directory not found; nested candidate selected: "
            f"{to_posix(selected)}"
        )
    return selected


def discover_metric_json_paths(root_dir: Path, filename: str) -> List[Path]:
    """
    Discover JSON reports recursively in one metric root.

    Theory note:
    13b and 13c mirror generated-image hierarchy inside metric folders.
    Recursive scanning is therefore required to collect all local reports.
    """
    return sorted(
        [p.resolve() for p in root_dir.rglob(filename) if p.is_file()],
        key=lambda p: str(p).lower(),
    )


# -----------------------------------------------------------------------------
# METADATA EXTRACTION
# -----------------------------------------------------------------------------


def extract_generated_image_name(payload: Dict[str, Any], json_path: Path) -> str:
    """
    Resolve generated image filename with robust fallbacks.
    """
    direct_name = str(payload.get("generated_image_name", "")).strip()
    if direct_name:
        return direct_name

    input_generated = str(get_nested(payload, "inputs", "INPUT_GENERATED_IMAGE_PATH") or "").strip()
    if input_generated:
        return Path(input_generated).name

    parent_name = json_path.parent.name.strip()
    if parent_name:
        return f"{parent_name}.png"
    return ""


def extract_dataset_unit_name(payload: Dict[str, Any], json_path: Path) -> str:
    """
    Resolve dataset unit name with JSON priority and cautious path fallback.
    """
    direct_value = str(payload.get("dataset_unit_name", "")).strip()
    if direct_value:
        return direct_value

    dataset_unit_dir = str(get_nested(payload, "inputs", "INPUT_DATASET_UNIT_DIR") or "").strip()
    if dataset_unit_dir:
        candidate_dir = Path(dataset_unit_dir)
        candidate_name = candidate_dir.name
        if normalize_for_key(candidate_name) == normalize_for_key(metrics_cfg.DATASET_VERSION_DIRNAME):
            sample_json_path = candidate_dir / "sample.json"
            sample_payload, sample_error = metrics_cfg.read_json_file_safe(sample_json_path)
            if sample_error is None and isinstance(sample_payload, dict):
                sample_id = normalize_text(sample_payload.get("sample_id"))
                if sample_id:
                    return sample_id
            fallback_default = normalize_text(DATASET_UNIT_NAME)
            if fallback_default:
                return fallback_default
        return candidate_name

    parts = [part for part in to_posix(json_path).split("/") if part]
    for part in reversed(parts):
        if "__" in part:
            return part
    return ""


def parse_seed_from_text(text_value: str) -> str:
    """
    Parse seed token from one filename-like text.
    """
    return metrics_cfg.parse_seed_from_text(text_value)


def parse_condition_from_text(text_value: str) -> str:
    """
    Parse condition token from one filename-like text.
    """
    return metrics_cfg.parse_condition_from_text(text_value)


def parse_prompt_type_from_text(text_value: str) -> str:
    """
    Parse prompt type hints from one filename-like text.
    """
    return metrics_cfg.parse_prompt_type_from_text(text_value)


def _extract_source_group_tail(path_text: str) -> Tuple[str, List[str], str]:
    """
    Split one path into source group and remaining tail.

    Returns:
    - normalized source_group
    - tail segments after the source_group
    - raw source group token as found in path
    """
    return metrics_cfg._extract_source_group_tail(path_text)


def _extract_source_identity_from_path(
    path_text: str,
    dataset_unit_name: str,
    generated_image_name_hint: str,
) -> Dict[str, str]:
    """
    Extract source identity metadata from one path.

    Methodological note:
    generated_image_name alone is not a safe identifier in this benchmark. The same
    filename can exist under different model families, run ids, and generation modes.
    This parser derives source-level identity from path structure to avoid semantic
    collapses during aggregation.
    """
    return metrics_cfg.extract_source_identity_from_path(
        path_text=path_text,
        dataset_unit_name=dataset_unit_name,
        generated_image_name_hint=generated_image_name_hint,
    )


def extract_metadata_from_generated_path(generated_image_path_text: str) -> Dict[str, str]:
    """
    Backward-compatible helper for generated path metadata extraction.
    """
    return metrics_cfg.extract_source_identity_from_path(
        path_text=generated_image_path_text,
        dataset_unit_name="",
        generated_image_name_hint="",
    )


def extract_record_metadata(payload: Dict[str, Any], json_path: Path) -> Dict[str, str]:
    """
    Build one normalized metadata block for matching and table output.

    Metadata priority:
    1) canonical_metadata block when present,
    2) structured legacy JSON fields,
    3) controlled path fallback.
    """
    canonical_metadata = metrics_cfg.extract_canonical_metadata_from_payload(payload)

    generated_image_name = extract_generated_image_name(payload, json_path)
    dataset_unit_name = extract_dataset_unit_name(payload, json_path)

    target_color = payload.get("target_color") if isinstance(payload.get("target_color"), dict) else {}
    target_resolution_context = (
        payload.get("target_resolution_context")
        if isinstance(payload.get("target_resolution_context"), dict)
        else {}
    )
    run_context = payload.get("run_context") if isinstance(payload.get("run_context"), dict) else {}

    input_generated_path = pick_first_non_empty(
        get_nested(payload, "inputs", "INPUT_GENERATED_IMAGE_PATH"),
        get_nested(payload, "target_resolution_context", "generated_image_path"),
    )
    legacy_metadata = metrics_cfg.build_canonical_metric_metadata(
        dataset_unit_name=dataset_unit_name,
        generated_image_path=input_generated_path if input_generated_path else None,
        generated_image_name=generated_image_name,
        scene_id=payload.get("scene_id"),
        camera_id=payload.get("camera_id"),
        task_id=payload.get("task_id"),
        mode=payload.get("mode"),
        run_metadata_context=run_context,
        target_resolution_context=target_resolution_context,
        target_color=target_color,
        explicit_fields={
            "generated_image_name": generated_image_name,
            "scene_id": payload.get("scene_id"),
            "camera_id": payload.get("camera_id"),
            "task_id": payload.get("task_id"),
            "mode": payload.get("mode"),
            "source_group": payload.get("source_group"),
            "source_group_raw": payload.get("source_group_raw"),
            "source_family": payload.get("source_family"),
            "source_run_id": payload.get("source_run_id"),
            "source_run_mode": payload.get("source_run_mode"),
            "source_turn_mode": payload.get("source_turn_mode"),
            "source_identity_path": payload.get("source_identity_path"),
            "source_relative_generated_path": payload.get("source_relative_generated_path"),
            "model_name": payload.get("model_name"),
            "variant_name": payload.get("variant_name"),
            "condition_name": payload.get("condition_name"),
            "prompt_type": payload.get("prompt_type"),
            "seed": payload.get("seed"),
            "run_manifest_path": pick_first_non_empty(
                target_color.get("run_manifest_path"),
                get_nested(payload, "inputs", "RUN_MANIFEST_PATH"),
                target_resolution_context.get("run_manifest_path"),
                run_context.get("run_manifest_path"),
            ),
            "source_metadata_path": pick_first_non_empty(
                target_color.get("source_metadata_path"),
                target_resolution_context.get("source_metadata_path"),
            ),
            "target_condition_id": target_color.get("condition_id"),
            "target_condition_match_mode": target_color.get("condition_match_mode"),
            "target_resolution_source_kind": pick_first_non_empty(
                target_resolution_context.get("source_kind"),
                run_context.get("source_kind"),
            ),
            "source_generated_image_path": input_generated_path,
        },
        report_json_path=json_path,
        auto_resolve_target_traceability=False,
    )

    if not canonical_metadata:
        return legacy_metadata

    merged: Dict[str, str] = {}
    for field_name in metrics_cfg.CANONICAL_METADATA_ALL_FIELDS:
        merged[field_name] = pick_first_non_empty(
            canonical_metadata.get(field_name),
            legacy_metadata.get(field_name),
        )
    return metrics_cfg.serialize_canonical_metadata(merged)


def _collect_metadata_path_candidates(
    payload: Dict[str, Any],
    json_path: Path,
    metadata: Dict[str, str],
    generated_image_name: str,
) -> List[str]:
    """
    Collect ordered path candidates used to enrich readable metadata fields.
    """
    run_context = payload.get("run_context") if isinstance(payload.get("run_context"), dict) else {}
    target_context = (
        payload.get("target_resolution_context")
        if isinstance(payload.get("target_resolution_context"), dict)
        else {}
    )
    inputs = payload.get("inputs") if isinstance(payload.get("inputs"), dict) else {}

    candidates_raw = [
        metadata.get("source_generated_image_path", ""),
        inputs.get("INPUT_GENERATED_IMAGE_PATH", ""),
        target_context.get("generated_image_path", ""),
        run_context.get("generated_image_path", ""),
        metadata.get("source_relative_generated_path", ""),
        metadata.get("source_identity_path", ""),
        to_posix(json_path),
    ]

    candidates: List[str] = []
    seen: set[str] = set()
    for candidate in candidates_raw:
        text = to_posix(candidate).strip()
        if not text:
            continue
        key = normalize_for_key(text)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(text)

    # The generated image name can enrich identity extraction when one candidate
    # does not include filename segments.
    if generated_image_name and not any(generated_image_name in path for path in candidates):
        for idx, candidate in enumerate(list(candidates)):
            source_group, _, _ = _extract_source_group_tail(candidate)
            if source_group:
                candidates[idx] = candidate.rstrip("/") + "/" + generated_image_name
                break

    return candidates


def enrich_readable_metadata_fields(
    metadata: Dict[str, str],
    payload: Dict[str, Any],
    json_path: Path,
) -> Tuple[Dict[str, str], List[str], Dict[str, Any]]:
    """
    Enrich readable metadata fields without changing matching-key logic.

    Ordered model_name fallback chain:
    1) canonical_metadata.model_name;
    2) payload top-level model_name;
    3) payload top-level model;
    4) secondary payload/source metadata schemas;
    5) source_identity_path inference;
    6) source_relative_generated_path inference;
    7) run/input path inference.
    """
    current = metrics_cfg.serialize_canonical_metadata(metadata)

    generated_image_name = pick_first_non_empty(
        current.get("generated_image_name"),
        extract_generated_image_name(payload, json_path),
    )
    dataset_unit_name = pick_first_non_empty(
        current.get("dataset_unit_name"),
        extract_dataset_unit_name(payload, json_path),
    )
    run_context = payload.get("run_context") if isinstance(payload.get("run_context"), dict) else {}

    path_candidates = _collect_metadata_path_candidates(
        payload=payload,
        json_path=json_path,
        metadata=current,
        generated_image_name=generated_image_name,
    )
    inferred_identities = [
        _extract_source_identity_from_path(
            path_text=path_text,
            dataset_unit_name=dataset_unit_name,
            generated_image_name_hint=generated_image_name,
        )
        for path_text in path_candidates
    ]

    def pick_from_inferred(field_name: str) -> str:
        return pick_first_non_empty(*[identity.get(field_name, "") for identity in inferred_identities])

    payload_model_name = pick_first_non_empty(payload.get("model_name"))
    payload_variant_name = pick_first_non_empty(
        payload.get("variant_name"),
        payload.get("source_run_id"),
    )

    source_identity_path_candidate = pick_first_non_empty(
        current.get("source_identity_path"),
        payload.get("source_identity_path"),
    )
    source_relative_generated_path_candidate = pick_first_non_empty(
        current.get("source_relative_generated_path"),
        payload.get("source_relative_generated_path"),
    )

    source_identity_inferred_model = ""
    if source_identity_path_candidate:
        source_identity_meta = _extract_source_identity_from_path(
            path_text=source_identity_path_candidate,
            dataset_unit_name=dataset_unit_name,
            generated_image_name_hint=generated_image_name,
        )
        source_identity_inferred_model = pick_first_non_empty(source_identity_meta.get("model_name"))

    source_relative_inferred_model = ""
    if source_relative_generated_path_candidate:
        source_relative_meta = _extract_source_identity_from_path(
            path_text=source_relative_generated_path_candidate,
            dataset_unit_name=dataset_unit_name,
            generated_image_name_hint=generated_image_name,
        )
        source_relative_inferred_model = pick_first_non_empty(source_relative_meta.get("model_name"))

    source_identity_key = normalize_for_key(source_identity_path_candidate)
    source_relative_key = normalize_for_key(source_relative_generated_path_candidate)
    run_context_inferred_model = ""
    for candidate_path, identity in zip(path_candidates, inferred_identities):
        candidate_key = normalize_for_key(candidate_path)
        if candidate_key and candidate_key in {source_identity_key, source_relative_key}:
            continue
        model_name = pick_first_non_empty(identity.get("model_name"))
        if model_name:
            run_context_inferred_model = model_name
            break

    model_resolution = resolve_model_name(
        current_metadata=current,
        payload=payload,
        source_identity_inferred_model=source_identity_inferred_model,
        source_relative_inferred_model=source_relative_inferred_model,
        run_context_inferred_model=run_context_inferred_model,
    )
    resolved_model_name = pick_first_non_empty(model_resolution.get("model_name"))
    model_resolution_strategy = pick_first_non_empty(model_resolution.get("strategy")) or "unresolved"
    model_resolution_notes = model_resolution.get("notes") if isinstance(model_resolution.get("notes"), list) else []

    enriched = dict(current)
    enriched["generated_image_name"] = generated_image_name
    enriched["dataset_unit_name"] = dataset_unit_name
    enriched["source_group"] = pick_first_non_empty(
        current.get("source_group"),
        payload.get("source_group"),
        pick_from_inferred("source_group"),
        metrics_cfg.normalize_source_group(run_context.get("source_kind")),
    )
    enriched["source_group_raw"] = pick_first_non_empty(
        current.get("source_group_raw"),
        payload.get("source_group_raw"),
        pick_from_inferred("source_group_raw"),
        run_context.get("source_kind"),
    )
    enriched["source_family"] = pick_first_non_empty(
        current.get("source_family"),
        payload.get("source_family"),
        pick_from_inferred("source_family"),
    )
    enriched["source_run_id"] = pick_first_non_empty(
        current.get("source_run_id"),
        payload.get("source_run_id"),
        pick_from_inferred("source_run_id"),
    )
    enriched["source_run_mode"] = pick_first_non_empty(
        current.get("source_run_mode"),
        payload.get("source_run_mode"),
        pick_from_inferred("source_run_mode"),
    )
    enriched["source_turn_mode"] = pick_first_non_empty(
        current.get("source_turn_mode"),
        payload.get("source_turn_mode"),
        pick_from_inferred("source_turn_mode"),
    )
    enriched["source_identity_path"] = pick_first_non_empty(
        current.get("source_identity_path"),
        payload.get("source_identity_path"),
        pick_from_inferred("source_identity_path"),
    )
    enriched["source_relative_generated_path"] = pick_first_non_empty(
        current.get("source_relative_generated_path"),
        payload.get("source_relative_generated_path"),
        pick_from_inferred("source_relative_generated_path"),
    )
    enriched["model_name"] = pick_first_non_empty(
        resolved_model_name,
    )
    enriched["variant_name"] = pick_first_non_empty(
        current.get("variant_name"),
        payload_variant_name,
        pick_from_inferred("variant_name"),
        enriched.get("source_run_id", ""),
        enriched.get("source_turn_mode", ""),
    )
    enriched["prompt_type"] = pick_first_non_empty(
        current.get("prompt_type"),
        payload.get("prompt_type"),
        pick_from_inferred("prompt_type"),
        parse_prompt_type_from_text(Path(generated_image_name).stem if generated_image_name else ""),
    )
    enriched["seed"] = pick_first_non_empty(
        current.get("seed"),
        payload.get("seed"),
        pick_from_inferred("seed"),
        parse_seed_from_text(Path(generated_image_name).stem if generated_image_name else ""),
    )
    enriched["condition_name"] = pick_first_non_empty(
        current.get("condition_name"),
        payload.get("condition_name"),
        pick_from_inferred("condition_name"),
        parse_condition_from_text(Path(generated_image_name).stem if generated_image_name else ""),
    )
    enriched["source_generated_image_path"] = pick_first_non_empty(
        current.get("source_generated_image_path"),
        get_nested(payload, "inputs", "INPUT_GENERATED_IMAGE_PATH"),
        run_context.get("generated_image_path"),
    )

    notes: List[str] = []
    for note in model_resolution_notes:
        text = str(note).strip()
        if text:
            notes.append(text)
    notes.append(f"model_name_resolution_strategy:{model_resolution_strategy}")
    if not is_specified_text(enriched.get("model_name")):
        notes.append("model_name_unresolved_after_fallback_chain")
    if not is_specified_text(enriched.get("variant_name")):
        notes.append("variant_name_unresolved_after_fallback_chain")
    if not is_specified_text(enriched.get("source_family")):
        notes.append("source_family_unresolved_after_fallback_chain")
    if not is_specified_text(enriched.get("source_identity_path")):
        notes.append("source_identity_path_unresolved_after_fallback_chain")

    return (
        metrics_cfg.serialize_canonical_metadata(enriched),
        notes,
        {
            "resolved_model_name": enriched.get("model_name", ""),
            "resolution_strategy": model_resolution_strategy,
            "is_inferred": bool(
                is_specified_text(enriched.get("model_name", ""))
                and model_resolution_strategy in MODEL_NAME_INFERRED_STRATEGIES
            ),
            "from_model_field": bool(
                is_specified_text(enriched.get("model_name", ""))
                and model_resolution_strategy in MODEL_NAME_FROM_MODEL_FIELD_STRATEGIES
            ),
            "from_path_fallback": bool(
                is_specified_text(enriched.get("model_name", ""))
                and model_resolution_strategy in MODEL_NAME_PATH_FALLBACK_STRATEGIES
            ),
        },
    )


def build_legacy_weak_key(metadata: Dict[str, str]) -> str:
    """
    Build legacy weak key used only for collision diagnostics.
    """
    dataset = normalize_for_key(metadata.get("dataset_unit_name", ""))
    image_name = normalize_for_key(metadata.get("generated_image_name", ""))
    if not dataset or not image_name:
        return ""
    return f"{dataset}::{image_name}"


def build_matching_key(metadata: Dict[str, str]) -> str:
    """
    Build robust logical key used to associate 13b and 13c reports.

    Methodological note:
    generated_image_name is not sufficient because different models and run modes can
    produce files with identical names. Deduplication must happen only after source
    identity is incorporated into the key.

    Hierarchical strategy:
    1) primary anchor: source-relative generated path (or source identity path),
    2) fallback anchor: structured metadata tuple including source/model/run fields.
    """
    return metrics_cfg.build_canonical_matching_key(metadata)


def compare_optional_metadata(
    region_metadata: Dict[str, str],
    color_metadata: Dict[str, str],
) -> Dict[str, List[str]]:
    """
    Compare canonical metadata blocks for hard versus soft mismatch diagnostics.
    """
    return metrics_cfg.compare_canonical_metadata(region_metadata, color_metadata)


# -----------------------------------------------------------------------------
# JSON LOADING, FILTERING, AND DEDUPLICATION
# -----------------------------------------------------------------------------


def dataset_unit_matches_active(
    metadata: Dict[str, str],
    json_path: Path,
    active_dataset_unit_name: str,
) -> Tuple[bool, str]:
    """
    Check dataset-unit consistency.

    Preferred source is JSON metadata; path is used only as controlled fallback.
    """
    active_norm = normalize_for_key(active_dataset_unit_name)
    payload_unit_norm = normalize_for_key(metadata.get("dataset_unit_name", ""))

    if payload_unit_norm:
        if payload_unit_norm == active_norm:
            return True, "json_field_match"
        return False, "json_field_mismatch"

    path_parts_norm = [normalize_for_key(part) for part in json_path.parts]
    if active_norm in path_parts_norm:
        return True, "path_fallback_match"

    return False, "dataset_unit_not_resolved"

def load_metric_reports(
    json_paths: List[Path],
    source_type: str,
    active_dataset_unit_name: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """
    Load metric JSON reports with minimal validation.

    Theory note:
    Local report JSON files may be incomplete or heterogeneous across script versions.
    Loading is therefore resilient: invalid files are skipped with explicit diagnostics.
    """
    loaded: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for path in json_paths:
        payload, error = read_json_file_safe(path)
        if error is not None or payload is None:
            issues.append(
                {
                    "level": "error",
                    "source_type": source_type,
                    "path": to_posix(path),
                    "reason": "json_read_error",
                    "message": str(error),
                }
            )
            continue

        metadata_base = extract_record_metadata(payload, path)
        match_ok, match_reason = dataset_unit_matches_active(metadata_base, path, active_dataset_unit_name)
        if not match_ok:
            issues.append(
                {
                    "level": "warning",
                    "source_type": source_type,
                    "path": to_posix(path),
                    "reason": match_reason,
                    "message": (
                        "Report skipped because dataset unit does not match active unit. "
                        f"active='{active_dataset_unit_name}', observed='{metadata_base.get('dataset_unit_name', '')}'"
                    ),
                }
            )
            continue

        # Matching key is intentionally computed from the baseline metadata block.
        # Readable-field enrichment is applied only after key derivation.
        key = build_matching_key(metadata_base)
        if not key:
            issues.append(
                {
                    "level": "error",
                    "source_type": source_type,
                    "path": to_posix(path),
                    "reason": "missing_matching_fields",
                    "message": (
                        "Mandatory matching fields are missing. "
                        "dataset_unit_name and/or generated_image_name were not resolved."
                    ),
                }
            )
            continue

        metadata, metadata_resolution_notes, model_name_resolution = enrich_readable_metadata_fields(
            metadata=metadata_base,
            payload=payload,
            json_path=path,
        )

        generated_at = parse_datetime_safe(payload.get("generated_at"))
        loaded.append(
            {
                "source_type": source_type,
                "path": path,
                "path_text": to_posix(path),
                "payload": payload,
                "metadata": metadata,
                "matching_key": key,
                "generated_at": generated_at,
                "mtime": datetime.fromtimestamp(path.stat().st_mtime),
                "validation_passed": payload.get("validation_passed"),
                "validation_messages": payload.get("validation_messages", []),
                "warnings": payload.get("warnings", []),
                "metadata_resolution_notes": metadata_resolution_notes,
                "model_name_resolution": model_name_resolution,
            }
        )

        if match_reason == "path_fallback_match":
            warnings.append(
                "Dataset unit was inferred from path fallback for one report: "
                f"{to_posix(path)}"
            )

    return loaded, issues, warnings


def analyze_key_collisions_avoided(
    reports: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Diagnose collisions that would occur with the legacy weak key.

    Methodological note:
    These are not true duplicates. They represent distinct source identities sharing
    the same generated_image_name within the same dataset unit.
    """
    by_weak_to_strong: Dict[str, set[str]] = defaultdict(set)
    by_weak_paths: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))

    for item in reports:
        metadata = item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {}
        weak_key = build_legacy_weak_key(metadata)
        strong_key = str(item.get("matching_key", "")).strip()
        if not weak_key or not strong_key:
            continue
        by_weak_to_strong[weak_key].add(strong_key)
        by_weak_paths[weak_key][strong_key].append(str(item.get("path_text", "")))

    events: List[Dict[str, Any]] = []
    additional_distinct_keys = 0
    records_in_collisions = 0

    for weak_key in sorted(by_weak_to_strong.keys()):
        strong_keys = sorted(list(by_weak_to_strong[weak_key]))
        if len(strong_keys) <= 1:
            continue

        additional_distinct_keys += len(strong_keys) - 1
        records_for_weak = 0
        strong_breakdown: List[Dict[str, Any]] = []
        for strong_key in strong_keys:
            paths = sorted(by_weak_paths[weak_key].get(strong_key, []))
            records_for_weak += len(paths)
            strong_breakdown.append(
                {
                    "strong_key": strong_key,
                    "count": len(paths),
                    "paths": paths,
                }
            )

        records_in_collisions += records_for_weak
        events.append(
            {
                "legacy_weak_key": weak_key,
                "distinct_strong_keys": len(strong_keys),
                "records_in_weak_key": records_for_weak,
                "strong_key_breakdown": strong_breakdown,
            }
        )

    summary = {
        "weak_keys_with_collision": len(events),
        "additional_distinct_keys_preserved": int(additional_distinct_keys),
        "records_in_collision_groups": int(records_in_collisions),
    }
    return events, summary


def choose_preferred_duplicate(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Choose one report among duplicates.

    Preference order:
    1) newest generated_at from report payload,
    2) newest filesystem mtime,
    3) lexicographic path for deterministic tie-break.
    """

    def ranking(item: Dict[str, Any]) -> Tuple[float, float, str]:
        generated_at = item.get("generated_at")
        generated_ts = generated_at.timestamp() if isinstance(generated_at, datetime) else float("-inf")
        mtime = item.get("mtime")
        mtime_ts = mtime.timestamp() if isinstance(mtime, datetime) else float("-inf")
        return generated_ts, mtime_ts, item.get("path_text", "")

    return sorted(items, key=ranking, reverse=True)[0]


def deduplicate_reports(
    reports: List[Dict[str, Any]],
    source_type: str,
    strict_match: bool,
    duplicate_policy: str,
    fail_on_duplicate_in_strict: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """
    Deduplicate reports by logical key with explicit policy.
    """
    by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in reports:
        by_key[item["matching_key"]].append(item)

    deduped: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    warnings: List[str] = []

    policy = duplicate_policy.strip().lower() if is_specified_text(duplicate_policy) else "keep_latest"
    if policy not in {"keep_latest", "fail"}:
        warnings.append(
            f"Unknown duplicate policy '{duplicate_policy}' detected. Fallback to keep_latest."
        )
        policy = "keep_latest"

    for key, items in by_key.items():
        if len(items) == 1:
            deduped.append(items[0])
            continue

        selected = choose_preferred_duplicate(items)
        event = {
            "source_type": source_type,
            "duplicate_type": "true_duplicate_strong_key",
            "matching_key": key,
            "count": len(items),
            "selected_path": selected.get("path_text", ""),
            "candidate_paths": [x.get("path_text", "") for x in items],
            "policy": policy,
        }
        events.append(event)

        fail_for_strict = strict_match and fail_on_duplicate_in_strict
        if policy == "fail" or fail_for_strict:
            reason = (
                "Duplicate reports found for logical key and policy requires failure. "
                f"source_type={source_type}, key={key}, count={len(items)}"
            )
            raise ValueError(reason)

        deduped.append(selected)
        warnings.append(
            "True duplicates were resolved by keep_latest policy on strong key. "
            f"source_type={source_type}, key={key}, selected={selected.get('path_text', '')}"
        )

    deduped_sorted = sorted(deduped, key=lambda x: x.get("matching_key", ""))
    return deduped_sorted, events, warnings


# -----------------------------------------------------------------------------
# FLATTENING AND MERGE
# -----------------------------------------------------------------------------


def extract_rgb_triplet(values: Any) -> Tuple[float | None, float | None, float | None]:
    """
    Extract RGB triplet with graceful fallback.
    """
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        return None, None, None
    return to_float_or_none(values[0]), to_float_or_none(values[1]), to_float_or_none(values[2])


def extract_ratio_from_percent_or_ratio(raw_metrics: Dict[str, Any], prefix: str) -> float | None:
    """
    Resolve changed-ratio field from either ratio or percent representation.
    """
    ratio_key = f"{prefix}_changed_ratio"
    percent_key = f"{prefix}_changed_percent"

    ratio_val = to_float_or_none(raw_metrics.get(ratio_key))
    if ratio_val is not None:
        return ratio_val

    percent_val = to_float_or_none(raw_metrics.get(percent_key))
    if percent_val is not None:
        return percent_val / 100.0
    return None


def extract_ratio_status(container: Dict[str, Any], detail_key: str, value_key: str) -> str:
    """
    Resolve ratio status from *_detail if available, with conservative fallback.
    """
    detail = container.get(detail_key)
    if isinstance(detail, dict) and is_specified_text(detail.get("status")):
        return str(detail.get("status")).strip()

    value = container.get(value_key)
    if value is None:
        return "undefined"
    return "defined"


def flatten_region_metrics(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten region metrics from 13b into one row fragment.
    """
    payload = report.get("payload", {}) if isinstance(report.get("payload"), dict) else {}
    edit = payload.get("edit_metrics") if isinstance(payload.get("edit_metrics"), dict) else {}
    border = payload.get("border_metrics") if isinstance(payload.get("border_metrics"), dict) else {}
    protect = payload.get("protect_metrics") if isinstance(payload.get("protect_metrics"), dict) else {}
    support = payload.get("aggregate_support_metrics") if isinstance(payload.get("aggregate_support_metrics"), dict) else {}
    outputs = payload.get("outputs") if isinstance(payload.get("outputs"), dict) else {}

    out = {
        "edit_pixels": to_int_or_none(edit.get("edit_pixels")),
        "border_pixels": to_int_or_none(border.get("border_pixels")),
        "protect_pixels": to_int_or_none(protect.get("protect_pixels")),
        "edit_mae": to_float_or_none(edit.get("edit_mae")),
        "edit_mse": to_float_or_none(edit.get("edit_mse")),
        "edit_rmse": to_float_or_none(edit.get("edit_rmse")),
        "border_mae": to_float_or_none(border.get("border_mae")),
        "border_mse": to_float_or_none(border.get("border_mse")),
        "border_rmse": to_float_or_none(border.get("border_rmse")),
        "protect_mae": to_float_or_none(protect.get("protect_mae")),
        "protect_mse": to_float_or_none(protect.get("protect_mse")),
        "protect_rmse": to_float_or_none(protect.get("protect_rmse")),
        "edit_changed_pixels": to_int_or_none(edit.get("edit_changed_pixels")),
        "border_changed_pixels": to_int_or_none(border.get("border_changed_pixels")),
        "protect_changed_pixels": to_int_or_none(protect.get("protect_changed_pixels")),
        "edit_changed_ratio": extract_ratio_from_percent_or_ratio(edit, "edit"),
        "border_changed_ratio": extract_ratio_from_percent_or_ratio(border, "border"),
        "protect_changed_ratio": extract_ratio_from_percent_or_ratio(protect, "protect"),
        "edit_to_border_changed_pixels_ratio": to_float_or_none(support.get("edit_to_border_changed_pixels_ratio")),
        "edit_to_protect_changed_pixels_ratio": to_float_or_none(support.get("edit_to_protect_changed_pixels_ratio")),
        "edit_to_border_changed_ratio_ratio": to_float_or_none(support.get("edit_to_border_changed_ratio_ratio")),
        "edit_to_protect_changed_ratio_ratio": to_float_or_none(support.get("edit_to_protect_changed_ratio_ratio")),
        "edit_to_border_changed_pixels_ratio_status": extract_ratio_status(
            support,
            "edit_to_border_changed_pixels_ratio_detail",
            "edit_to_border_changed_pixels_ratio",
        ),
        "edit_to_protect_changed_pixels_ratio_status": extract_ratio_status(
            support,
            "edit_to_protect_changed_pixels_ratio_detail",
            "edit_to_protect_changed_pixels_ratio",
        ),
        "edit_to_border_changed_ratio_ratio_status": extract_ratio_status(
            support,
            "edit_to_border_changed_ratio_ratio_detail",
            "edit_to_border_changed_ratio_ratio",
        ),
        "edit_to_protect_changed_ratio_ratio_status": extract_ratio_status(
            support,
            "edit_to_protect_changed_ratio_ratio_detail",
            "edit_to_protect_changed_ratio_ratio",
        ),
        "region_preview_path": pick_first_non_empty(outputs.get("OUTPUT_PREVIEW_PATH")),
        "diffmap_edit_path": pick_first_non_empty(outputs.get("OUTPUT_DIFFMAP_EDIT_PATH")),
        "diffmap_border_path": pick_first_non_empty(outputs.get("OUTPUT_DIFFMAP_BORDER_PATH")),
        "diffmap_protect_path": pick_first_non_empty(outputs.get("OUTPUT_DIFFMAP_PROTECT_PATH")),
    }
    return out


def extract_target_source(payload: Dict[str, Any]) -> str:
    """
    Resolve target source for color adherence report.
    """
    target_color = payload.get("target_color") if isinstance(payload.get("target_color"), dict) else {}
    return pick_first_non_empty(
        target_color.get("target_source"),
        target_color.get("source"),
    )


def extract_tolerance_ratio(payload: Dict[str, Any], key: str) -> float | None:
    """
    Extract tolerance ratio in [0,1] from target_closeness section.

    Existing reports may expose percent; ratio is derived as percent / 100.
    """
    closeness = payload.get("target_closeness") if isinstance(payload.get("target_closeness"), dict) else {}
    block = closeness.get(key) if isinstance(closeness.get(key), dict) else {}

    ratio = to_float_or_none(block.get("ratio"))
    if ratio is not None:
        return ratio

    percent = to_float_or_none(block.get("percent"))
    if percent is not None:
        return percent / 100.0

    within = to_float_or_none(block.get("within_pixels"))
    total = to_float_or_none(block.get("total_pixels"))
    if within is not None and total not in (None, 0.0):
        return float(within / total)
    return None


def flatten_color_metrics(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten color-adherence metrics from 13c into one row fragment.
    """
    payload = report.get("payload", {}) if isinstance(report.get("payload"), dict) else {}
    target_color = payload.get("target_color") if isinstance(payload.get("target_color"), dict) else {}
    roi_original = payload.get("roi_original") if isinstance(payload.get("roi_original"), dict) else {}
    roi_generated = payload.get("roi_generated") if isinstance(payload.get("roi_generated"), dict) else {}
    distance = payload.get("distance_metrics") if isinstance(payload.get("distance_metrics"), dict) else {}
    outputs = payload.get("outputs") if isinstance(payload.get("outputs"), dict) else {}
    target_context = payload.get("target_resolution_context") if isinstance(payload.get("target_resolution_context"), dict) else {}

    target_r, target_g, target_b = extract_rgb_triplet(target_color.get("rgb"))
    orig_r, orig_g, orig_b = extract_rgb_triplet(roi_original.get("mean_rgb"))
    gen_r, gen_g, gen_b = extract_rgb_triplet(roi_generated.get("mean_rgb"))

    rgb_percent_detail = distance.get("improvement_rgb_percent_detail") if isinstance(distance.get("improvement_rgb_percent_detail"), dict) else {}
    lab_percent_detail = distance.get("improvement_lab_percent_detail") if isinstance(distance.get("improvement_lab_percent_detail"), dict) else {}

    out = {
        "target_source": extract_target_source(payload),
        "target_color_name": str(target_color.get("name", "")).strip(),
        "target_rgb_r": target_r,
        "target_rgb_g": target_g,
        "target_rgb_b": target_b,
        "original_mean_rgb_r": orig_r,
        "original_mean_rgb_g": orig_g,
        "original_mean_rgb_b": orig_b,
        "generated_mean_rgb_r": gen_r,
        "generated_mean_rgb_g": gen_g,
        "generated_mean_rgb_b": gen_b,
        "distance_rgb_original_to_target": to_float_or_none(
            pick_first_non_empty(
                distance.get("distance_rgb_original_target"),
                distance.get("distance_rgb_original_to_target"),
            )
        ),
        "distance_rgb_generated_to_target": to_float_or_none(
            pick_first_non_empty(
                distance.get("distance_rgb_generated_target"),
                distance.get("distance_rgb_generated_to_target"),
            )
        ),
        "improvement_rgb_absolute": to_float_or_none(distance.get("improvement_rgb_absolute")),
        "improvement_rgb_percent": to_float_or_none(distance.get("improvement_rgb_percent")),
        "improvement_rgb_percent_status": pick_first_non_empty(rgb_percent_detail.get("status")),
        "distance_lab_original_to_target": to_float_or_none(
            pick_first_non_empty(
                distance.get("distance_lab_original_target"),
                distance.get("distance_lab_original_to_target"),
            )
        ),
        "distance_lab_generated_to_target": to_float_or_none(
            pick_first_non_empty(
                distance.get("distance_lab_generated_target"),
                distance.get("distance_lab_generated_to_target"),
            )
        ),
        "improvement_lab_absolute": to_float_or_none(distance.get("improvement_lab_absolute")),
        "improvement_lab_percent": to_float_or_none(distance.get("improvement_lab_percent")),
        "improvement_lab_percent_status": pick_first_non_empty(lab_percent_detail.get("status")),
        "generated_std_rgb": normalize_scalar(roi_generated.get("std_rgb")),
        "generated_std_lab": normalize_scalar(roi_generated.get("std_lab")),
        "roi_pixels_within_rgb_tolerance_ratio": extract_tolerance_ratio(payload, "rgb"),
        "roi_pixels_within_lab_tolerance_ratio": extract_tolerance_ratio(payload, "lab"),
        "color_preview_path": pick_first_non_empty(outputs.get("OUTPUT_COLOR_PREVIEW_PATH")),
        "color_swatch_path": pick_first_non_empty(outputs.get("OUTPUT_COLOR_SWATCH_PATH")),
        "run_manifest_path": pick_first_non_empty(
            target_color.get("run_manifest_path"),
            get_nested(payload, "inputs", "RUN_MANIFEST_PATH"),
            target_context.get("run_manifest_path"),
        ),
        "source_metadata_path": pick_first_non_empty(
            target_color.get("source_metadata_path"),
            target_context.get("source_metadata_path"),
        ),
        "target_condition_id": pick_first_non_empty(target_color.get("condition_id")),
        "target_condition_match_mode": pick_first_non_empty(target_color.get("condition_match_mode")),
        "target_resolution_source_kind": pick_first_non_empty(target_context.get("source_kind")),
    }
    return out


def flatten_texture_metrics(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten surface-texture metrics from 13f into one row fragment.
    """
    payload = report.get("payload", {}) if isinstance(report.get("payload"), dict) else {}
    texture_energy = (
        payload.get("texture_energy_metrics")
        if isinstance(payload.get("texture_energy_metrics"), dict)
        else {}
    )
    gradient = payload.get("gradient_metrics") if isinstance(payload.get("gradient_metrics"), dict) else {}
    highpass = (
        payload.get("highpass_similarity_metrics")
        if isinstance(payload.get("highpass_similarity_metrics"), dict)
        else {}
    )
    diagnostic = (
        payload.get("diagnostic_texture_interpretation")
        if isinstance(payload.get("diagnostic_texture_interpretation"), dict)
        else {}
    )
    outputs = payload.get("outputs") if isinstance(payload.get("outputs"), dict) else {}

    return {
        "laplacian_variance_original": to_float_or_none(texture_energy.get("laplacian_variance_original")),
        "laplacian_variance_generated": to_float_or_none(texture_energy.get("laplacian_variance_generated")),
        "laplacian_variance_ratio": to_float_or_none(texture_energy.get("laplacian_variance_ratio")),
        "laplacian_variance_delta": to_float_or_none(texture_energy.get("laplacian_variance_delta")),
        "gradient_mean_original": to_float_or_none(gradient.get("gradient_mean_original")),
        "gradient_mean_generated": to_float_or_none(gradient.get("gradient_mean_generated")),
        "gradient_mean_ratio": to_float_or_none(gradient.get("gradient_mean_ratio")),
        "gradient_std_original": to_float_or_none(gradient.get("gradient_std_original")),
        "gradient_std_generated": to_float_or_none(gradient.get("gradient_std_generated")),
        "gradient_std_ratio": to_float_or_none(gradient.get("gradient_std_ratio")),
        "highpass_mae": to_float_or_none(highpass.get("highpass_mae")),
        "highpass_rmse": to_float_or_none(highpass.get("highpass_rmse")),
        "highpass_correlation": to_float_or_none(highpass.get("highpass_correlation")),
        "highpass_correlation_status": pick_first_non_empty(highpass.get("highpass_correlation_status")),
        "texture_preservation_status": pick_first_non_empty(diagnostic.get("texture_preservation_status")),
        "texture_preview_path": pick_first_non_empty(outputs.get("OUTPUT_TEXTURE_PREVIEW_PATH")),
        "texture_highpass_original_path": pick_first_non_empty(outputs.get("OUTPUT_TEXTURE_HIGHPASS_ORIGINAL_PATH")),
        "texture_highpass_generated_path": pick_first_non_empty(outputs.get("OUTPUT_TEXTURE_HIGHPASS_GENERATED_PATH")),
        "texture_difference_map_path": pick_first_non_empty(outputs.get("OUTPUT_TEXTURE_DIFFERENCE_MAP_PATH")),
    }


def merge_metadata(
    region_report: Dict[str, Any] | None,
    color_report: Dict[str, Any] | None,
    texture_report: Dict[str, Any] | None,
) -> Dict[str, str]:
    """
    Merge metadata preferring region report as primary anchor.
    """
    region_meta = region_report.get("metadata", {}) if isinstance(region_report, dict) else {}
    color_meta = color_report.get("metadata", {}) if isinstance(color_report, dict) else {}
    texture_meta = texture_report.get("metadata", {}) if isinstance(texture_report, dict) else {}

    out: Dict[str, str] = {}
    for field in metrics_cfg.CANONICAL_METADATA_ALL_FIELDS:
        out[field] = pick_first_non_empty(
            region_meta.get(field),
            color_meta.get(field),
            texture_meta.get(field),
        )
    return metrics_cfg.serialize_canonical_metadata(out)


def resolve_row_model_name_diagnostics(
    region_report: Dict[str, Any] | None,
    color_report: Dict[str, Any] | None,
    texture_report: Dict[str, Any] | None,
    merged_model_name: str,
) -> Dict[str, Any]:
    """
    Resolve model-name strategy details for one merged row.

    The function keeps strategy traceability without affecting matching logic.
    """
    merged_norm = normalize_for_key(merged_model_name)
    report_candidates = [region_report, color_report, texture_report]

    for report in report_candidates:
        if not isinstance(report, dict):
            continue

        resolution = (
            report.get("model_name_resolution")
            if isinstance(report.get("model_name_resolution"), dict)
            else {}
        )
        metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}

        candidate_name = pick_first_non_empty(
            resolution.get("resolved_model_name"),
            metadata.get("model_name"),
        )
        candidate_norm = normalize_for_key(candidate_name)
        if merged_norm and candidate_norm and merged_norm != candidate_norm:
            continue

        strategy = pick_first_non_empty(resolution.get("resolution_strategy"), "unresolved")
        return {
            "resolved_model_name": candidate_name if merged_norm else "",
            "resolution_strategy": strategy,
            "from_model_field": bool(
                resolution.get("from_model_field")
                or strategy in MODEL_NAME_FROM_MODEL_FIELD_STRATEGIES
            ),
            "from_path_fallback": bool(
                resolution.get("from_path_fallback")
                or strategy in MODEL_NAME_PATH_FALLBACK_STRATEGIES
            ),
            "is_inferred": bool(
                resolution.get("is_inferred")
                or strategy in MODEL_NAME_INFERRED_STRATEGIES
            ),
        }

    if merged_norm:
        return {
            "resolved_model_name": merged_model_name,
            "resolution_strategy": "merged_without_source_resolution_trace",
            "from_model_field": False,
            "from_path_fallback": False,
            "is_inferred": False,
        }

    return {
        "resolved_model_name": "",
        "resolution_strategy": "unresolved",
        "from_model_field": False,
        "from_path_fallback": False,
        "is_inferred": False,
    }


def build_aggregated_rows(
    region_reports: List[Dict[str, Any]],
    color_reports: List[Dict[str, Any]],
    texture_reports: List[Dict[str, Any]],
    strict_match: bool,
    allow_partial_rows: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], List[Dict[str, Any]], List[str]]:
    """
    Merge region, color, and optional texture reports by matching key and flatten final rows.

    Theory note:
    Aggregation enables comparative analysis by moving from heterogeneous
    local reports to one aligned table where each row represents one generated output.
    """
    region_by_key = {item["matching_key"]: item for item in region_reports}
    color_by_key = {item["matching_key"]: item for item in color_reports}
    texture_by_key = {item["matching_key"]: item for item in texture_reports}

    all_keys = sorted(set(region_by_key.keys()) | set(color_by_key.keys()) | set(texture_by_key.keys()))

    rows: List[Dict[str, Any]] = []
    metadata_mismatch_events: List[Dict[str, Any]] = []
    warnings: List[str] = []

    stats = {
        "keys_total": len(all_keys),
        "rows_kept": 0,
        "rows_complete": 0,
        "rows_partial": 0,
        "rows_region_only": 0,
        "rows_color_only": 0,
        "rows_texture_only": 0,
        "rows_skipped_due_policy": 0,
        "rows_matched_clean": 0,
        "rows_with_hard_mismatch": 0,
        "rows_with_soft_mismatch": 0,
        "rows_with_metadata_mismatch": 0,
    }

    for key in all_keys:
        region_report = region_by_key.get(key)
        color_report = color_by_key.get(key)
        texture_report = texture_by_key.get(key)

        has_region = region_report is not None
        has_color = color_report is not None
        has_texture = texture_report is not None
        is_complete = has_region and has_color

        if strict_match and not is_complete:
            stats["rows_skipped_due_policy"] += 1
            continue
        if (not strict_match) and (not allow_partial_rows) and (not is_complete):
            stats["rows_skipped_due_policy"] += 1
            continue

        if is_complete:
            stats["rows_complete"] += 1
        else:
            stats["rows_partial"] += 1
            if has_region:
                stats["rows_region_only"] += 1
            if has_color:
                stats["rows_color_only"] += 1
            if has_texture and (not has_region) and (not has_color):
                stats["rows_texture_only"] += 1

        metadata = merge_metadata(region_report, color_report, texture_report)

        hard_mismatch_fields: List[str] = []
        soft_mismatch_fields: List[str] = []
        if has_region and has_color:
            mismatch_result = compare_optional_metadata(
                region_report.get("metadata", {}),
                color_report.get("metadata", {}),
            )
            hard_mismatch_fields = mismatch_result.get("hard_mismatch_fields", [])
            soft_mismatch_fields = mismatch_result.get("soft_mismatch_fields", [])

            if hard_mismatch_fields:
                stats["rows_with_hard_mismatch"] += 1
            if soft_mismatch_fields:
                stats["rows_with_soft_mismatch"] += 1
            if hard_mismatch_fields or soft_mismatch_fields:
                stats["rows_with_metadata_mismatch"] += 1
                metadata_mismatch_events.append(
                    {
                        "matching_key": key,
                        "source_region_metrics_json_path": region_report.get("path_text", ""),
                        "source_color_metrics_json_path": color_report.get("path_text", ""),
                        "source_texture_metrics_json_path": texture_report.get("path_text", "") if has_texture else "",
                        "hard_mismatch_fields": hard_mismatch_fields,
                        "soft_mismatch_fields": soft_mismatch_fields,
                        "region_metadata_snapshot": region_report.get("metadata", {}),
                        "color_metadata_snapshot": color_report.get("metadata", {}),
                        "texture_metadata_snapshot": texture_report.get("metadata", {}) if has_texture else {},
                    }
                )
            else:
                stats["rows_matched_clean"] += 1

        if has_region and has_color and hard_mismatch_fields:
            match_status = "matched_hard_mismatch"
        elif has_region and has_color and soft_mismatch_fields:
            match_status = "matched_soft_mismatch"
        elif has_region and has_color:
            match_status = "matched_complete"
        elif has_region:
            match_status = "region_only"
        elif has_color:
            match_status = "color_only"
        elif has_texture:
            match_status = "texture_only"
        else:
            match_status = "missing_sources"

        model_resolution_diag = resolve_row_model_name_diagnostics(
            region_report=region_report,
            color_report=color_report,
            texture_report=texture_report,
            merged_model_name=metadata.get("model_name", ""),
        )

        row: Dict[str, Any] = {
            "dataset_unit_name": metadata.get("dataset_unit_name", ""),
            "generated_image_name": metadata.get("generated_image_name", ""),
            "scene_id": metadata.get("scene_id", ""),
            "camera_id": metadata.get("camera_id", ""),
            "task_id": metadata.get("task_id", ""),
            "mode": metadata.get("mode", ""),
            "source_group": metadata.get("source_group", ""),
            "source_group_raw": metadata.get("source_group_raw", ""),
            "source_family": metadata.get("source_family", ""),
            "source_run_id": metadata.get("source_run_id", ""),
            "source_run_mode": metadata.get("source_run_mode", ""),
            "source_turn_mode": metadata.get("source_turn_mode", ""),
            "source_identity_path": metadata.get("source_identity_path", ""),
            "source_relative_generated_path": metadata.get("source_relative_generated_path", ""),
            "model_name": metadata.get("model_name", ""),
            "model_name_resolution_strategy": model_resolution_diag.get("resolution_strategy", ""),
            "variant_name": metadata.get("variant_name", ""),
            "condition_name": metadata.get("condition_name", ""),
            "prompt_type": metadata.get("prompt_type", ""),
            "seed": metadata.get("seed", ""),
            "matching_key": key,
            "source_region_metrics_json_path": region_report.get("path_text", "") if has_region else "",
            "source_color_metrics_json_path": color_report.get("path_text", "") if has_color else "",
            "source_texture_metrics_json_path": texture_report.get("path_text", "") if has_texture else "",
            "region_validation_passed": (
                bool(region_report.get("validation_passed"))
                if has_region and region_report.get("validation_passed") is not None
                else None
            ),
            "color_validation_passed": (
                bool(color_report.get("validation_passed"))
                if has_color and color_report.get("validation_passed") is not None
                else None
            ),
            "texture_validation_passed": (
                bool(texture_report.get("validation_passed"))
                if has_texture and texture_report.get("validation_passed") is not None
                else None
            ),
            "region_validation_messages": (
                list_to_text(region_report.get("validation_messages")) if has_region else ""
            ),
            "color_validation_messages": (
                list_to_text(color_report.get("validation_messages")) if has_color else ""
            ),
            "texture_validation_messages": (
                list_to_text(texture_report.get("validation_messages")) if has_texture else ""
            ),
            "region_warning_count": count_list_items(region_report.get("warnings")) if has_region else 0,
            "color_warning_count": count_list_items(color_report.get("warnings")) if has_color else 0,
            "texture_warning_count": count_list_items(texture_report.get("warnings")) if has_texture else 0,
            "match_status": match_status,
            "match_metadata_mismatch_fields": "|".join(soft_mismatch_fields),
            "run_manifest_path": metadata.get("run_manifest_path", ""),
            "source_metadata_path": metadata.get("source_metadata_path", ""),
            "target_condition_id": metadata.get("target_condition_id", ""),
            "target_condition_match_mode": metadata.get("target_condition_match_mode", ""),
            "target_resolution_source_kind": metadata.get("target_resolution_source_kind", ""),
        }

        if not is_specified_text(metadata.get("model_name", "")):
            row["model_name_resolution_note"] = "unresolved_after_fallback_chain"
            if is_specified_text(model_resolution_diag.get("resolution_strategy")):
                row["model_name_resolution_note"] += (
                    f" ({model_resolution_diag.get('resolution_strategy')})"
                )
        if not is_specified_text(metadata.get("variant_name", "")):
            row["variant_name_resolution_note"] = "unresolved_after_fallback_chain"

        if has_region:
            row.update(flatten_region_metrics(region_report))
        if has_color:
            row.update(flatten_color_metrics(color_report))
        if has_texture:
            row.update(flatten_texture_metrics(texture_report))

        metadata_notes: List[str] = []
        for source_report in [region_report, color_report, texture_report]:
            if not isinstance(source_report, dict):
                continue
            raw_notes = source_report.get("metadata_resolution_notes", [])
            if isinstance(raw_notes, list):
                for note in raw_notes:
                    text = str(note).strip()
                    if text:
                        metadata_notes.append(text)
        if metadata_notes:
            row["metadata_resolution_notes"] = " | ".join(sorted(set(metadata_notes)))

        for key_name, value in list(row.items()):
            row[key_name] = normalize_scalar(value)

        rows.append(row)

    stats["rows_kept"] = len(rows)

    if stats["rows_skipped_due_policy"] > 0:
        warnings.append(
            "Some keys were skipped due to strict/permissive matching policy. "
            f"skipped={stats['rows_skipped_due_policy']}"
        )

    return rows, stats, metadata_mismatch_events, warnings


def build_missing_readable_identity_diagnostics(
    rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build diagnostics for unresolved readable identity fields.
    """
    missing_model_rows: List[Dict[str, Any]] = []
    missing_variant_rows: List[Dict[str, Any]] = []
    unresolved_rows: List[Dict[str, Any]] = []
    resolution_rows: List[Dict[str, Any]] = []
    rows_with_inferred_model_name = 0
    rows_with_model_name_from_model_field = 0
    rows_with_model_name_from_path_fallback = 0
    inferred_strategy_norms = {normalize_for_key(x) for x in MODEL_NAME_INFERRED_STRATEGIES}
    model_field_strategy_norms = {normalize_for_key(x) for x in MODEL_NAME_FROM_MODEL_FIELD_STRATEGIES}
    path_fallback_strategy_norms = {normalize_for_key(x) for x in MODEL_NAME_PATH_FALLBACK_STRATEGIES}

    for row in rows:
        model_name = normalize_for_key(row.get("model_name", ""))
        variant_name = normalize_for_key(row.get("variant_name", ""))
        resolution_strategy = str(row.get("model_name_resolution_strategy", "")).strip()
        resolution_strategy_norm = normalize_for_key(resolution_strategy)

        item = {
            "matching_key": str(row.get("matching_key", "")).strip(),
            "generated_image_name": str(row.get("generated_image_name", "")).strip(),
            "source_group": str(row.get("source_group", "")).strip(),
            "source_identity_path": str(row.get("source_identity_path", "")).strip(),
            "source_relative_generated_path": str(row.get("source_relative_generated_path", "")).strip(),
            "resolved_model_name": str(row.get("model_name", "")).strip(),
            "model_name": str(row.get("model_name", "")).strip(),
            "variant_name": str(row.get("variant_name", "")).strip(),
            "resolution_strategy": resolution_strategy,
        }

        missing_model = not bool(model_name)
        missing_variant = not bool(variant_name)

        if (not missing_model) and resolution_strategy_norm in inferred_strategy_norms:
            rows_with_inferred_model_name += 1
        if (not missing_model) and resolution_strategy_norm in model_field_strategy_norms:
            rows_with_model_name_from_model_field += 1
        if (not missing_model) and resolution_strategy_norm in path_fallback_strategy_norms:
            rows_with_model_name_from_path_fallback += 1

        if missing_model:
            missing_model_rows.append(item)
        if missing_variant:
            missing_variant_rows.append(item)
        if missing_model or missing_variant:
            unresolved_rows.append(item)
        if resolution_strategy:
            resolution_rows.append(item)

    return {
        "rows_with_missing_model_name": int(len(missing_model_rows)),
        "rows_with_missing_variant_name": int(len(missing_variant_rows)),
        "rows_with_missing_model_or_variant": int(len(unresolved_rows)),
        "rows_with_inferred_model_name": int(rows_with_inferred_model_name),
        "rows_with_model_name_from_model_field": int(rows_with_model_name_from_model_field),
        "rows_with_model_name_from_path_fallback": int(rows_with_model_name_from_path_fallback),
        "rows_missing_identity_fields": unresolved_rows,
        "model_name_resolution_rows": resolution_rows,
    }


# -----------------------------------------------------------------------------
# EXPORTS
# -----------------------------------------------------------------------------


def build_column_order(rows: List[Dict[str, Any]]) -> List[str]:
    """
    Build stable column order: required base first, then extra discovered fields.
    """
    extras = sorted({key for row in rows for key in row.keys() if key not in BASE_COLUMN_ORDER})
    return BASE_COLUMN_ORDER + extras


def export_csv(
    rows: List[Dict[str, Any]],
    column_order: List[str],
    output_csv_path: Path,
) -> None:
    """
    Export rows to CSV using pandas when available, otherwise csv module.
    """
    ensure_dir(output_csv_path.parent)

    if pd is not None:
        frame = pd.DataFrame(rows)
        for col in column_order:
            if col not in frame.columns:
                frame[col] = None
        frame = frame[column_order]
        frame.to_csv(output_csv_path, index=False, encoding="utf-8")
        return

    with output_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=column_order)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in column_order})


def export_xlsx(
    rows: List[Dict[str, Any]],
    column_order: List[str],
    output_xlsx_path: Path,
) -> Tuple[bool, str]:
    """
    Export rows to XLSX using pandas/openpyxl backend when available.
    """
    ensure_dir(output_xlsx_path.parent)

    if pd is None:
        return False, "pandas is not available; XLSX export skipped."

    try:
        frame = pd.DataFrame(rows)
        for col in column_order:
            if col not in frame.columns:
                frame[col] = None
        frame = frame[column_order]
        frame.to_excel(output_xlsx_path, index=False)
        return True, ""
    except Exception as exc:
        return False, f"XLSX export failed: {exc}"


# -----------------------------------------------------------------------------
# ARGUMENTS
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """
    Parse optional CLI overrides.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate scene metric reports generated by 13b, 13c, and optional 13f into one benchmark table."
        )
    )
    parser.add_argument("--scene-id", default=SCENE_ID)
    parser.add_argument("--dataset-unit-name", default=DATASET_UNIT_NAME)
    parser.add_argument("--input-dataset-unit-dir", type=Path, default=None)
    parser.add_argument("--metrics-single-root-dir", type=Path, default=None)
    parser.add_argument("--metrics-color-root-dir", type=Path, default=None)
    parser.add_argument("--metrics-texture-root-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)

    parser.add_argument("--strict-match", action="store_true")
    parser.add_argument("--permissive-match", action="store_true")
    parser.add_argument("--allow-partial-rows", action="store_true")
    parser.add_argument("--no-allow-partial-rows", action="store_true")

    parser.add_argument("--duplicate-policy", choices=["keep_latest", "fail"], default=None)

    parser.add_argument("--export-json", action="store_true")
    parser.add_argument("--no-export-json", action="store_true")
    parser.add_argument("--export-csv", action="store_true")
    parser.add_argument("--no-export-csv", action="store_true")
    parser.add_argument("--export-xlsx", action="store_true")
    parser.add_argument("--no-export-xlsx", action="store_true")

    return parser.parse_args()


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------


def main() -> None:
    """
    Run aggregation workflow.
    """
    args = parse_args()

    scene_id = str(args.scene_id).strip() if args.scene_id else str(SCENE_ID).strip()
    dataset_unit_name = (
        str(args.dataset_unit_name).strip() if args.dataset_unit_name else str(DATASET_UNIT_NAME).strip()
    )

    strict_match = bool(AGGREGATION_STRICT_MATCH)
    if args.strict_match and args.permissive_match:
        raise ValueError("Conflicting match flags: --strict-match and --permissive-match.")
    if args.strict_match:
        strict_match = True
    if args.permissive_match:
        strict_match = False

    allow_partial_rows = bool(ALLOW_PARTIAL_ROWS)
    if args.allow_partial_rows and args.no_allow_partial_rows:
        raise ValueError("Conflicting partial-row flags: --allow-partial-rows and --no-allow-partial-rows.")
    if args.allow_partial_rows:
        allow_partial_rows = True
    if args.no_allow_partial_rows:
        allow_partial_rows = False

    export_json = bool(EXPORT_AGGREGATED_JSON)
    export_csv_enabled = bool(EXPORT_AGGREGATED_CSV)
    export_xlsx_enabled = bool(EXPORT_AGGREGATED_XLSX)

    if args.export_json and args.no_export_json:
        raise ValueError("Conflicting JSON export flags.")
    if args.export_csv and args.no_export_csv:
        raise ValueError("Conflicting CSV export flags.")
    if args.export_xlsx and args.no_export_xlsx:
        raise ValueError("Conflicting XLSX export flags.")

    if args.export_json:
        export_json = True
    if args.no_export_json:
        export_json = False

    if args.export_csv:
        export_csv_enabled = True
    if args.no_export_csv:
        export_csv_enabled = False

    if args.export_xlsx:
        export_xlsx_enabled = True
    if args.no_export_xlsx:
        export_xlsx_enabled = False

    if not export_json and not export_csv_enabled and not export_xlsx_enabled:
        raise ValueError("At least one export format must be enabled.")

    duplicate_policy = (
        str(args.duplicate_policy).strip()
        if args.duplicate_policy is not None
        else str(AGGREGATION_DUPLICATE_POLICY).strip()
    )

    processing_warnings: List[str] = []

    dataset_unit_dir = resolve_dataset_unit_dir(
        scene_id=scene_id,
        dataset_unit_name=dataset_unit_name,
        cli_dataset_unit_dir=args.input_dataset_unit_dir,
    )
    active_dataset_unit_name = metrics_cfg.resolve_dataset_unit_identity(
        dataset_unit_dir=dataset_unit_dir,
        preferred_dataset_unit_name=dataset_unit_name,
    )
    scene_output_dir = resolve_scene_output_dir(dataset_unit_dir)

    metrics_single_root_dir = resolve_metrics_version_root_dir(
        scene_output_dir=scene_output_dir,
        version_dirname=METRICS_SINGLE_VERSION_DIRNAME,
        cli_override_dir=args.metrics_single_root_dir,
        warnings=processing_warnings,
    )
    metrics_color_root_dir = resolve_metrics_version_root_dir(
        scene_output_dir=scene_output_dir,
        version_dirname=METRICS_COLOR_VERSION_DIRNAME,
        cli_override_dir=args.metrics_color_root_dir,
        warnings=processing_warnings,
    )
    metrics_texture_root_dir: Path | None = None
    try:
        metrics_texture_root_dir = resolve_metrics_version_root_dir(
            scene_output_dir=scene_output_dir,
            version_dirname=METRICS_SURFACE_TEXTURE_VERSION_DIRNAME,
            cli_override_dir=args.metrics_texture_root_dir,
            warnings=processing_warnings,
        )
    except FileNotFoundError:
        if args.metrics_texture_root_dir is not None:
            raise
        metrics_texture_root_dir = None
        processing_warnings.append(
            "Optional M6 texture metrics root was not found. "
            f"version={METRICS_SURFACE_TEXTURE_VERSION_DIRNAME}"
        )

    region_json_paths = discover_metric_json_paths(metrics_single_root_dir, REGION_METRICS_FILENAME)
    color_json_paths = discover_metric_json_paths(metrics_color_root_dir, COLOR_METRICS_FILENAME)
    texture_json_paths = (
        discover_metric_json_paths(metrics_texture_root_dir, TEXTURE_METRICS_FILENAME)
        if metrics_texture_root_dir is not None
        else []
    )

    if not region_json_paths and not color_json_paths and not texture_json_paths:
        raise FileNotFoundError(
            "No metric JSON reports found for aggregation. "
            f"single_root={to_posix(metrics_single_root_dir)}, "
            f"color_root={to_posix(metrics_color_root_dir)}, "
            f"texture_root={to_posix(metrics_texture_root_dir) if metrics_texture_root_dir is not None else '<missing>'}"
        )

    region_reports_raw, region_issues, region_warnings = load_metric_reports(
        json_paths=region_json_paths,
        source_type="region",
        active_dataset_unit_name=active_dataset_unit_name,
    )
    color_reports_raw, color_issues, color_warnings = load_metric_reports(
        json_paths=color_json_paths,
        source_type="color",
        active_dataset_unit_name=active_dataset_unit_name,
    )
    texture_reports_raw, texture_issues, texture_warnings = load_metric_reports(
        json_paths=texture_json_paths,
        source_type="texture",
        active_dataset_unit_name=active_dataset_unit_name,
    )

    processing_warnings.extend(region_warnings)
    processing_warnings.extend(color_warnings)
    processing_warnings.extend(texture_warnings)

    region_collision_events, region_collision_summary = analyze_key_collisions_avoided(region_reports_raw)
    color_collision_events, color_collision_summary = analyze_key_collisions_avoided(color_reports_raw)
    texture_collision_events, texture_collision_summary = analyze_key_collisions_avoided(texture_reports_raw)

    region_reports, region_true_duplicate_events, region_dup_warnings = deduplicate_reports(
        reports=region_reports_raw,
        source_type="region",
        strict_match=strict_match,
        duplicate_policy=duplicate_policy,
        fail_on_duplicate_in_strict=AGGREGATION_FAIL_ON_DUPLICATE_IN_STRICT,
    )
    color_reports, color_true_duplicate_events, color_dup_warnings = deduplicate_reports(
        reports=color_reports_raw,
        source_type="color",
        strict_match=strict_match,
        duplicate_policy=duplicate_policy,
        fail_on_duplicate_in_strict=AGGREGATION_FAIL_ON_DUPLICATE_IN_STRICT,
    )
    texture_reports, texture_true_duplicate_events, texture_dup_warnings = deduplicate_reports(
        reports=texture_reports_raw,
        source_type="texture",
        strict_match=False,
        duplicate_policy=duplicate_policy,
        fail_on_duplicate_in_strict=False,
    )

    processing_warnings.extend(region_dup_warnings)
    processing_warnings.extend(color_dup_warnings)
    processing_warnings.extend(texture_dup_warnings)

    rows, merge_stats, mismatch_events, merge_warnings = build_aggregated_rows(
        region_reports=region_reports,
        color_reports=color_reports,
        texture_reports=texture_reports,
        strict_match=strict_match,
        allow_partial_rows=allow_partial_rows,
    )
    processing_warnings.extend(merge_warnings)
    missing_identity_diag = build_missing_readable_identity_diagnostics(rows)
    if int(missing_identity_diag.get("rows_with_missing_model_name", 0)) > 0:
        processing_warnings.append(
            "Some aggregated rows still have unresolved model_name after fallback enrichment."
        )
    if int(missing_identity_diag.get("rows_with_missing_variant_name", 0)) > 0:
        processing_warnings.append(
            "Some aggregated rows still have unresolved variant_name after fallback enrichment."
        )

    if not rows:
        raise RuntimeError(
            "No aggregated rows were produced. "
            "Check strict/permissive settings and dataset-unit filter."
        )

    output_dir = (
        resolve_project_path(args.output_dir)
        if args.output_dir is not None
        else (
            scene_output_dir
            / METRICS_AGGREGATED_VERSION_DIRNAME
            / metrics_cfg.resolve_metrics_dataset_unit_dirname(active_dataset_unit_name)
        ).resolve()
    )
    ensure_dir(output_dir)

    column_order = build_column_order(rows)

    aggregated_payload: Dict[str, Any] = {
        "scene_id": scene_id,
        "dataset_unit_name": active_dataset_unit_name,
        "config": {
            "metrics_single_version_dirname": METRICS_SINGLE_VERSION_DIRNAME,
            "metrics_color_version_dirname": METRICS_COLOR_VERSION_DIRNAME,
            "metrics_surface_texture_version_dirname": METRICS_SURFACE_TEXTURE_VERSION_DIRNAME,
            "metrics_aggregated_version_dirname": METRICS_AGGREGATED_VERSION_DIRNAME,
            "strict_match": bool(strict_match),
            "allow_partial_rows": bool(allow_partial_rows),
            "duplicate_policy": duplicate_policy,
            "fail_on_duplicate_in_strict": bool(AGGREGATION_FAIL_ON_DUPLICATE_IN_STRICT),
            "exports": {
                "json": bool(export_json),
                "csv": bool(export_csv_enabled),
                "xlsx": bool(export_xlsx_enabled),
            },
        },
        "paths": {
            "project_root": to_posix(PROJECT_ROOT),
            "dataset_unit_dir": to_posix(dataset_unit_dir),
            "scene_output_dir": to_posix(scene_output_dir),
            "metrics_single_root_dir": to_posix(metrics_single_root_dir),
            "metrics_color_root_dir": to_posix(metrics_color_root_dir),
            "metrics_texture_root_dir": (
                to_posix(metrics_texture_root_dir) if metrics_texture_root_dir is not None else ""
            ),
            "output_dir": to_posix(output_dir),
        },
        "counts": {
            "region_json_found": len(region_json_paths),
            "color_json_found": len(color_json_paths),
            "texture_json_found": len(texture_json_paths),
            "region_reports_loaded": len(region_reports_raw),
            "color_reports_loaded": len(color_reports_raw),
            "texture_reports_loaded": len(texture_reports_raw),
            "region_reports_after_dedup": len(region_reports),
            "color_reports_after_dedup": len(color_reports),
            "texture_reports_after_dedup": len(texture_reports),
            "rows_final": len(rows),
            "rows_complete": merge_stats.get("rows_complete", 0),
            "rows_partial": merge_stats.get("rows_partial", 0),
            "rows_matched_clean": merge_stats.get("rows_matched_clean", 0),
            "rows_with_hard_mismatch": merge_stats.get("rows_with_hard_mismatch", 0),
            "rows_with_soft_mismatch": merge_stats.get("rows_with_soft_mismatch", 0),
            "rows_region_only": merge_stats.get("rows_region_only", 0),
            "rows_color_only": merge_stats.get("rows_color_only", 0),
            "rows_texture_only": merge_stats.get("rows_texture_only", 0),
            "rows_skipped_due_policy": merge_stats.get("rows_skipped_due_policy", 0),
            "true_duplicates_region": len(region_true_duplicate_events),
            "true_duplicates_color": len(color_true_duplicate_events),
            "true_duplicates_texture": len(texture_true_duplicate_events),
            "key_collisions_avoided_region": region_collision_summary.get("additional_distinct_keys_preserved", 0),
            "key_collisions_avoided_color": color_collision_summary.get("additional_distinct_keys_preserved", 0),
            "key_collisions_avoided_texture": texture_collision_summary.get("additional_distinct_keys_preserved", 0),
            "records_kept_after_true_dedup_region": len(region_reports),
            "records_kept_after_true_dedup_color": len(color_reports),
            "records_kept_after_true_dedup_texture": len(texture_reports),
            "metadata_mismatch_rows": merge_stats.get("rows_with_metadata_mismatch", 0),
            "issues_region": len(region_issues),
            "issues_color": len(color_issues),
            "issues_texture": len(texture_issues),
            "rows_with_missing_model_name": missing_identity_diag.get("rows_with_missing_model_name", 0),
            "rows_with_missing_variant_name": missing_identity_diag.get("rows_with_missing_variant_name", 0),
            "rows_with_inferred_model_name": missing_identity_diag.get("rows_with_inferred_model_name", 0),
            "rows_with_model_name_from_model_field": missing_identity_diag.get("rows_with_model_name_from_model_field", 0),
            "rows_with_model_name_from_path_fallback": missing_identity_diag.get("rows_with_model_name_from_path_fallback", 0),
            "warnings_total": len(processing_warnings),
        },
        "issues": {
            "region": region_issues,
            "color": color_issues,
            "texture": texture_issues,
        },
        "true_duplicates": {
            "region": region_true_duplicate_events,
            "color": color_true_duplicate_events,
            "texture": texture_true_duplicate_events,
        },
        "key_collisions_avoided": {
            "region": {
                **region_collision_summary,
                "events": region_collision_events,
            },
            "color": {
                **color_collision_summary,
                "events": color_collision_events,
            },
            "texture": {
                **texture_collision_summary,
                "events": texture_collision_events,
            },
        },
        "records_kept_after_true_dedup": {
            "region": len(region_reports),
            "color": len(color_reports),
            "texture": len(texture_reports),
            "rows_after_merge": len(rows),
        },
        "duplicate_events": {
            "region": region_true_duplicate_events,
            "color": color_true_duplicate_events,
            "texture": texture_true_duplicate_events,
        },
        "metadata_mismatch_events": mismatch_events,
        "readable_identity_diagnostics": missing_identity_diag,
        "processing_warnings": processing_warnings,
        "column_order": column_order,
        "rows": rows,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    exported_paths: List[str] = []

    if export_json:
        output_json_path = output_dir / AGGREGATED_JSON_FILENAME
        write_json(output_json_path, aggregated_payload)
        exported_paths.append(to_posix(output_json_path))

    if export_csv_enabled:
        output_csv_path = output_dir / AGGREGATED_CSV_FILENAME
        export_csv(rows=rows, column_order=column_order, output_csv_path=output_csv_path)
        exported_paths.append(to_posix(output_csv_path))

    if export_xlsx_enabled:
        output_xlsx_path = output_dir / AGGREGATED_XLSX_FILENAME
        ok, message = export_xlsx(rows=rows, column_order=column_order, output_xlsx_path=output_xlsx_path)
        if ok:
            exported_paths.append(to_posix(output_xlsx_path))
        else:
            processing_warnings.append(message)
            print(f"[Warning] {message}")

    print("Scene metrics aggregation completed.")
    print(f"Dataset unit aggregated: {active_dataset_unit_name}")
    print(f"13b JSON found: {len(region_json_paths)}")
    print(f"13c JSON found: {len(color_json_paths)}")
    print(f"13f JSON found: {len(texture_json_paths)}")
    print(f"Final aggregated rows: {len(rows)}")
    print(f"Complete records: {merge_stats.get('rows_complete', 0)}")
    print(f"Partial records: {merge_stats.get('rows_partial', 0)}")
    print(f"Rows with missing model_name: {missing_identity_diag.get('rows_with_missing_model_name', 0)}")
    print(f"Rows with missing variant_name: {missing_identity_diag.get('rows_with_missing_variant_name', 0)}")
    print(
        "Rows with inferred model_name: "
        f"{missing_identity_diag.get('rows_with_inferred_model_name', 0)}"
    )
    print(
        "Rows with model_name from model field: "
        f"{missing_identity_diag.get('rows_with_model_name_from_model_field', 0)}"
    )
    print(
        "Rows with model_name from path fallback: "
        f"{missing_identity_diag.get('rows_with_model_name_from_path_fallback', 0)}"
    )
    print(
        "True duplicates detected: "
        f"{len(region_true_duplicate_events) + len(color_true_duplicate_events) + len(texture_true_duplicate_events)}"
    )
    print(
        "Key collisions avoided: "
        f"region={region_collision_summary.get('additional_distinct_keys_preserved', 0)}, "
        f"color={color_collision_summary.get('additional_distinct_keys_preserved', 0)}, "
        f"texture={texture_collision_summary.get('additional_distinct_keys_preserved', 0)}"
    )
    print(f"Metadata mismatches: {len(mismatch_events)}")
    print(f"Warnings emitted: {len(processing_warnings)}")

    if exported_paths:
        print("Exported files:")
        for file_path in exported_paths:
            print(f"- {file_path}")


if __name__ == "__main__":
    main()











