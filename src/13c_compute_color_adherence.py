"""
Script: 13c_compute_color_adherence.py

Purpose
- Compute color adherence metrics in the edit ROI for one generated image.
- Use mask_edit_metric from 13a as primary ROI definition.
- Quantify target color convergence as a separate evaluation axis.

Methodological role
- This module is complementary to 13b.
- 13b measures change behavior across regions.
- 13c measures chromatic correctness inside edit ROI.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import metrics_config as metrics_cfg


# -----------------------------------------------------------------------------
# INPUT AND OUTPUT CONFIGURATION
# -----------------------------------------------------------------------------

PROJECT_ROOT = metrics_cfg.PROJECT_ROOT

# Selection helpers for reusable multi-scene and multi-mask workflows.
SCENE_ID = metrics_cfg.SCENE_ID
DATASET_UNIT_NAME = metrics_cfg.DATASET_UNIT_NAME

# Coherent defaults with 13a and 13b conventions.
DEFAULT_INPUT_DATASET_UNIT_DIR = metrics_cfg.DEFAULT_INPUT_DATASET_UNIT_DIR
DEFAULT_INPUT_METRIC_REGIONS_DIR = metrics_cfg.DEFAULT_METRIC_REGIONS_DIR

INPUT_DATASET_UNIT_DIR = DEFAULT_INPUT_DATASET_UNIT_DIR
INPUT_METRIC_REGIONS_DIR = Path("SET_METRIC_REGIONS_DIR_AUTOMATIC")
# Generated image selection:
# 1) explicit file path via INPUT_GENERATED_IMAGE_PATH
# 2) directory + file name via INPUT_GENERATED_IMAGE_DIR + INPUT_GENERATED_IMAGE_NAME
# 3) scene-batch multi-root discovery via INPUT_GENERATED_IMAGE_ROOT_DIRS
INPUT_GENERATED_IMAGE_DIR = (
    metrics_cfg.INPUT_GENERATED_IMAGE_DIR
)
INPUT_GENERATED_IMAGE_ROOT_DIRS = list(metrics_cfg.INPUT_GENERATED_IMAGE_ROOT_DIRS)
INPUT_GENERATED_IMAGE_NAME = metrics_cfg.INPUT_GENERATED_IMAGE_NAME
INPUT_GENERATED_IMAGE_GLOB = metrics_cfg.INPUT_GENERATED_IMAGE_GLOB
USE_SINGLE_GENERATED_IMAGE = metrics_cfg.USE_SINGLE_GENERATED_IMAGE
RECURSIVE_IMAGE_SEARCH = metrics_cfg.RECURSIVE_IMAGE_SEARCH
INPUT_GENERATED_IMAGE_PATH = metrics_cfg.INPUT_GENERATED_IMAGE_PATH
INPUT_COLOR_DICTIONARY_JSON_PATH = metrics_cfg.INPUT_COLOR_DICTIONARY_JSON_PATH

# Optional output override.
# If placeholder-like, output path is derived under:
# output/<scene>_out/metrics_color_adherence_v1/...
OUTPUT_DIR = Path("SET_OUTPUT_DIR_AUTOMATIC")

# Required derived input files.
INPUT_RGB_PATH = INPUT_DATASET_UNIT_DIR / "rgb.png"
INPUT_MASK_EDIT_METRIC_PATH = INPUT_METRIC_REGIONS_DIR / "mask_edit_metric.png"
INPUT_METRIC_VALIDATION_JSON_PATH = INPUT_METRIC_REGIONS_DIR / "metric_regions_validation.json"

# Required output files.
OUTPUT_COLOR_METRICS_JSON_PATH = OUTPUT_DIR / "color_adherence_metrics.json"
OUTPUT_COLOR_SWATCH_PATH = OUTPUT_DIR / "color_swatch.png"
OUTPUT_COLOR_PREVIEW_PATH = OUTPUT_DIR / "color_adherence_preview.png"

# Processing and validation parameters.
MASK_BIN_THRESHOLD = metrics_cfg.MASK_BIN_THRESHOLD
ALLOW_RESIZE_IF_NEEDED = metrics_cfg.ALLOW_RESIZE_IF_NEEDED
RESIZE_MODE = metrics_cfg.RESIZE_MODE  # nearest, linear, area, cubic, lanczos
AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH = (
    metrics_cfg.AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH
)
FAIL_IF_REGION_VALIDATION_FAILED = metrics_cfg.FAIL_IF_REGION_VALIDATION_FAILED
FAIL_IF_PNG_EXPORT_CONSISTENCY_FAILED = metrics_cfg.FAIL_IF_PNG_EXPORT_CONSISTENCY_FAILED
FAIL_IF_EDIT_PIXEL_COUNT_MISMATCH = metrics_cfg.FAIL_IF_EDIT_PIXEL_COUNT_MISMATCH
EPSILON = 1e-8

# Target color configuration.
# Target must always be resolved automatically from structured run metadata.
USE_COLOR_DICTIONARY = metrics_cfg.USE_COLOR_DICTIONARY
USE_RUN_MANIFEST_FOR_TARGET = metrics_cfg.USE_RUN_MANIFEST_FOR_TARGET
USE_RUN_MANIFEST_FOR_METADATA = metrics_cfg.USE_RUN_MANIFEST_FOR_METADATA
FAIL_IF_TARGET_NOT_RESOLVED_AUTOMATICALLY = metrics_cfg.FAIL_IF_TARGET_NOT_RESOLVED_AUTOMATICALLY

# Thresholds for optional closeness percentages.
COLOR_DISTANCE_TOLERANCE_RGB = 25.0
COLOR_DISTANCE_TOLERANCE_LAB = 12.0

# Optional visual artifacts.
SAVE_COLOR_SWATCH = True
SAVE_COLOR_PREVIEW = True


# -----------------------------------------------------------------------------
# UTILITY FUNCTIONS
# -----------------------------------------------------------------------------


def resolve_project_path(path_value: Path) -> Path:
    """
    Resolve a path against project root when it is relative.
    """
    return metrics_cfg.resolve_project_path(path_value)


def derive_scene_output_dir_from_dataset_unit_dir(dataset_unit_dir: Path) -> Path:
    """
    Derive scene output directory from dataset unit location.

    Expected canonical layout:
    output/<scene>_out/dataset_v1/<dataset_unit_name>
    """
    return metrics_cfg.derive_scene_output_dir_from_dataset_unit_dir(dataset_unit_dir)


def is_placeholder_path(path_value: Path) -> bool:
    """
    Detect placeholder paths that require user configuration.
    """
    return metrics_cfg.is_placeholder_path(path_value)


def ensure_dir(path_dir: Path) -> None:
    """
    Create output directory tree if missing.
    """
    path_dir.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Dict[str, Any]:
    """
    Read JSON file with UTF-8 encoding.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """
    Write JSON file with readable indentation.
    """
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def imread_unicode(path: Path, flags: int) -> np.ndarray:
    """
    Read image robustly on Windows unicode and spaced paths.
    """
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        raise FileNotFoundError(f"Image file not found or empty: {path}")
    img = cv2.imdecode(raw, flags)
    if img is None:
        raise ValueError(f"Image decode failed: {path}")
    return img


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    """
    Write image robustly on Windows unicode and spaced paths.
    """
    ensure_dir(path.parent)
    suffix = path.suffix if path.suffix else ".png"
    ok, enc = cv2.imencode(suffix, image)
    if not ok:
        raise IOError(f"Image encode failed: {path}")
    enc.tofile(str(path))


def load_rgb_u8(path: Path) -> np.ndarray:
    """
    Load image in RGB order for color metric computation.
    """
    bgr = imread_unicode(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_gray_u8(path: Path) -> np.ndarray:
    """
    Load grayscale image as uint8.
    """
    return imread_unicode(path, cv2.IMREAD_GRAYSCALE).astype(np.uint8, copy=False)


def validate_required_files(paths_map: Dict[str, Path]) -> None:
    """
    Validate that required files exist.
    """
    missing = [f"{name}: {path}" for name, path in paths_map.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required files are missing.\n" + "\n".join(missing))


def validate_rgb_triplet(rgb_value: Any, field_name: str) -> List[int]:
    """
    Validate and normalize one RGB triplet in range [0,255].
    """
    if not isinstance(rgb_value, (list, tuple)) or len(rgb_value) != 3:
        raise ValueError(f"{field_name} must be a list/tuple of 3 integers in [0,255].")

    out: List[int] = []
    for idx, x in enumerate(rgb_value):
        if isinstance(x, bool):
            raise ValueError(f"{field_name}[{idx}] is boolean, expected numeric value.")
        try:
            v = int(round(float(x)))
        except Exception as exc:
            raise ValueError(f"{field_name}[{idx}] is not numeric: {x}") from exc
        if v < 0 or v > 255:
            raise ValueError(f"{field_name}[{idx}] out of range [0,255]: {v}")
        out.append(v)
    return out


# -----------------------------------------------------------------------------
# PATH RESOLUTION
# -----------------------------------------------------------------------------


def resolve_dataset_unit_dir(
    scene_id: str,
    dataset_unit_name: str,
    cli_dataset_unit_dir: Path | None,
) -> Path:
    """
    Resolve dataset unit directory from CLI, direct config, or scene+dataset name.
    """
    configured_dataset_dir = None if is_placeholder_path(INPUT_DATASET_UNIT_DIR) else INPUT_DATASET_UNIT_DIR
    return metrics_cfg.resolve_dataset_unit_dir(
        scene_id=scene_id,
        dataset_unit_name=dataset_unit_name,
        input_dataset_unit_dir=cli_dataset_unit_dir if cli_dataset_unit_dir is not None else configured_dataset_dir,
    )


def resolve_metric_regions_dir(
    dataset_unit_dir: Path,
    dataset_unit_name: str,
    cli_metric_regions_dir: Path | None,
) -> Path:
    """
    Resolve 13a metric region directory.
    """
    configured_metric_dir = None if is_placeholder_path(INPUT_METRIC_REGIONS_DIR) else INPUT_METRIC_REGIONS_DIR
    return metrics_cfg.resolve_metric_regions_dir(
        dataset_unit_dir=dataset_unit_dir,
        dataset_unit_name=dataset_unit_name,
        input_metric_regions_dir=(
            cli_metric_regions_dir if cli_metric_regions_dir is not None else configured_metric_dir
        ),
    )


def is_specified_text(value: Any) -> bool:
    """
    Check whether one value contains an explicit non-placeholder string.
    """
    return metrics_cfg.is_specified_text(value)


def resolve_default_generated_image_dir() -> Path:
    """
    Resolve generated image directory from configuration.
    """
    return metrics_cfg.resolve_generated_image_dir(INPUT_GENERATED_IMAGE_DIR)


def collect_generated_image_candidates(generated_image_dir: Path, pattern: str) -> List[Path]:
    """
    Collect image candidates from one directory with deterministic ordering.
    """
    return metrics_cfg.collect_generated_image_candidates(
        generated_image_dir=generated_image_dir,
        pattern=pattern,
        recursive=False,
    )


def resolve_generated_image_paths_from_dir(
    generated_image_dir: Path,
    generated_image_name: str | None,
    generated_image_glob: str | None,
) -> List[Path]:
    """
    Resolve one or many generated image paths from one directory.

    Rule:
    - if name is specified, select only that file;
    - if name is not specified, select all files matching one glob pattern.
    """
    return metrics_cfg.discover_generated_image_paths(
        use_single_generated_image=True if is_specified_text(generated_image_name) else False,
        input_generated_image_path=None,
        input_generated_image_dir=generated_image_dir,
        input_generated_image_name=generated_image_name,
        input_generated_image_glob=generated_image_glob,
        recursive_image_search=False,
    )


def resolve_generated_image_paths(
    cli_generated_image_path: Path | None,
    cli_generated_image_dir: Path | None,
    cli_generated_image_name: str | None,
    cli_generated_image_glob: str | None,
    cli_use_single_generated_image: bool | None = None,
    cli_recursive_image_search: bool | None = None,
) -> List[Path]:
    """
    Resolve one or many generated image paths.

    Selection order:
    1) explicit file path,
    2) directory + exact file name,
    3) scene-batch multi-root discovery.
    """
    effective_use_single = (
        bool(USE_SINGLE_GENERATED_IMAGE)
        if cli_use_single_generated_image is None
        else bool(cli_use_single_generated_image)
    )
    selected_generated_dir = (
        cli_generated_image_dir
        if cli_generated_image_dir is not None
        else (INPUT_GENERATED_IMAGE_DIR if effective_use_single else None)
    )

    return metrics_cfg.discover_generated_image_paths(
        use_single_generated_image=effective_use_single,
        input_generated_image_path=(
            cli_generated_image_path if cli_generated_image_path is not None else INPUT_GENERATED_IMAGE_PATH
        ),
        input_generated_image_dir=selected_generated_dir,
        input_generated_image_root_dirs=INPUT_GENERATED_IMAGE_ROOT_DIRS,
        input_generated_image_name=(
            cli_generated_image_name if cli_generated_image_name is not None else INPUT_GENERATED_IMAGE_NAME
        ),
        input_generated_image_glob=(
            cli_generated_image_glob if cli_generated_image_glob is not None else INPUT_GENERATED_IMAGE_GLOB
        ),
        recursive_image_search=cli_recursive_image_search,
    )


def resolve_generated_image_path(
    cli_generated_image_path: Path | None,
    cli_generated_image_dir: Path | None,
    cli_generated_image_name: str | None,
    cli_generated_image_glob: str | None,
    cli_use_single_generated_image: bool | None = None,
    cli_recursive_image_search: bool | None = None,
) -> Path:
    """
    Backward-compatible wrapper returning the first resolved image path.
    """
    return resolve_generated_image_paths(
        cli_generated_image_path=cli_generated_image_path,
        cli_generated_image_dir=cli_generated_image_dir,
        cli_generated_image_name=cli_generated_image_name,
        cli_generated_image_glob=cli_generated_image_glob,
        cli_use_single_generated_image=cli_use_single_generated_image,
        cli_recursive_image_search=cli_recursive_image_search,
    )[0]


def derive_default_output_parent_dir_from_generated_path(
    dataset_unit_name: str,
    generated_image_path: Path,
) -> Path:
    """
    Derive parent output directory without image stem.

    Preferred structure:
    output/<scene>_out/metrics_color_adherence_v1/<mirrored_generated_parent>/<dataset_unit_name>
    """
    return metrics_cfg.derive_metric_output_parent_dir_from_generated_path(
        dataset_unit_name=dataset_unit_name,
        generated_image_path=generated_image_path,
        metrics_version_dirname=metrics_cfg.METRICS_COLOR_VERSION_DIRNAME,
    )


def resolve_output_dir(
    dataset_unit_name: str,
    generated_image_path: Path,
    cli_output_dir: Path | None,
    multiple_images: bool = False,
) -> Path:
    """
    Resolve output directory for one color adherence run.
    """
    output_override = cli_output_dir if cli_output_dir is not None else OUTPUT_DIR
    return metrics_cfg.build_metric_output_dir_for_image(
        dataset_unit_name=dataset_unit_name,
        generated_image_path=generated_image_path,
        metrics_version_dirname=metrics_cfg.METRICS_COLOR_VERSION_DIRNAME,
        output_dir_override=output_override,
        multiple_images=multiple_images,
    )


# -----------------------------------------------------------------------------
# 13A CONTRACT VALIDATION
# -----------------------------------------------------------------------------


def extract_13a_contract(region_meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract mandatory contract fields from 13a JSON with alias handling.
    """
    final_stats = region_meta.get("final_stats")
    if final_stats is None:
        final_stats = region_meta.get("final_statistics")
    if not isinstance(final_stats, dict):
        final_stats = {}

    png_export_consistency = region_meta.get("png_export_consistency")
    if png_export_consistency is None:
        png_export_consistency = region_meta.get("exported_metric_pngs_match_final_validated_regions")
    if png_export_consistency is None:
        nested = region_meta.get("exported_metric_masks_consistency")
        if isinstance(nested, dict):
            png_export_consistency = nested.get("consistency_passed")

    return {
        "validation_passed": bool(region_meta.get("validation_passed", False)),
        "final_stats": final_stats,
        "png_export_consistency": bool(png_export_consistency),
    }


def validate_13a_contract(
    contract: Dict[str, Any],
    fail_if_region_validation_failed: bool,
    fail_if_png_export_consistency_failed: bool,
) -> Tuple[bool, List[str]]:
    """
    Validate mandatory 13a contract before color adherence computation.
    """
    messages: List[str] = []
    ok = True

    if not isinstance(contract.get("final_stats", {}), dict) or not contract["final_stats"]:
        ok = False
        messages.append("13a JSON does not provide final_stats/final_statistics.")

    if not contract["validation_passed"]:
        msg = "13a validation_passed is False."
        if fail_if_region_validation_failed:
            ok = False
            messages.append(msg)
        else:
            messages.append("Warning: " + msg)

    if not contract["png_export_consistency"]:
        msg = "13a png_export_consistency is False."
        if fail_if_png_export_consistency_failed:
            ok = False
            messages.append(msg)
        else:
            messages.append("Warning: " + msg)

    if ok:
        messages.append("13a contract validation: OK.")

    return ok, messages

# -----------------------------------------------------------------------------
# IMAGE, ROI, AND COLOR UTILITIES
# -----------------------------------------------------------------------------


def validate_dimensions(
    original_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    edit_mask: np.ndarray,
) -> Tuple[bool, List[str]]:
    """
    Validate dimensional consistency among original, generated, and edit mask.
    """
    messages: List[str] = []
    ok = True

    h, w = original_rgb.shape[:2]

    if generated_rgb.shape[:2] != (h, w):
        ok = False
        messages.append(f"Generated image dimension mismatch: {generated_rgb.shape[:2]} vs {(h, w)}")

    if edit_mask.shape != (h, w):
        ok = False
        messages.append(f"Edit mask dimension mismatch: {edit_mask.shape} vs {(h, w)}")

    if ok:
        messages.append("Dimension check original/generated/edit mask: OK.")

    return ok, messages


def resize_generated_image(image_rgb: np.ndarray, target_w: int, target_h: int, mode: str) -> np.ndarray:
    """
    Resize generated image with controlled interpolation mode.
    """
    interpolation_map = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "area": cv2.INTER_AREA,
        "cubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    mode_norm = str(mode).strip().lower()
    if mode_norm not in interpolation_map:
        raise ValueError("RESIZE_MODE invalid. Allowed: nearest, linear, area, cubic, lanczos.")
    return cv2.resize(image_rgb, (target_w, target_h), interpolation=interpolation_map[mode_norm])


def rgb_color_to_lab_f32(rgb_triplet_u8: List[int]) -> np.ndarray:
    """
    Convert one RGB color to Lab using OpenCV float conversion.

    Note:
    - This implementation uses OpenCV Lab conversion with float input in [0,1].
    - Distance in Lab is used as a simplified perceptual approximation.
    """
    rgb_arr = np.array(rgb_triplet_u8, dtype=np.float32).reshape(1, 1, 3) / 255.0
    lab_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB)
    return lab_arr.reshape(3).astype(np.float32)


def rgb_pixels_to_lab_f32(rgb_pixels_u8: np.ndarray) -> np.ndarray:
    """
    Convert ROI RGB pixels (N,3) uint8 to Lab float32 (N,3).
    """
    if rgb_pixels_u8.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    rgb_img = rgb_pixels_u8.reshape(-1, 1, 3).astype(np.float32) / 255.0
    lab_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
    return lab_img.reshape(-1, 3).astype(np.float32)


def compute_euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute Euclidean distance between two 3D vectors.
    """
    return float(np.linalg.norm(vec_a.astype(np.float32) - vec_b.astype(np.float32)))


def compute_safe_improvement_percent(
    baseline_distance: float,
    improved_distance: float,
    epsilon: float,
) -> Dict[str, Any]:
    """
    Compute relative improvement percent with explicit undefined-state handling.

    Improvement is defined as baseline_distance - improved_distance.
    """
    baseline = float(baseline_distance)
    improved = float(improved_distance)
    improvement_abs = float(baseline - improved)
    tol = max(float(epsilon), 0.0)

    baseline_zero = abs(baseline) <= tol
    improved_zero = abs(improved) <= tol

    if baseline_zero and improved_zero:
        return {
            "value": None,
            "status": "both_zero",
            "numerator": improvement_abs,
            "denominator": baseline,
        }

    if baseline_zero and not improved_zero:
        return {
            "value": None,
            "status": "undefined_baseline_zero",
            "numerator": improvement_abs,
            "denominator": baseline,
        }

    return {
        "value": float((improvement_abs / baseline) * 100.0),
        "status": "defined",
        "numerator": improvement_abs,
        "denominator": baseline,
    }


def compute_target_closeness_percent(
    distances: np.ndarray,
    threshold: float,
    epsilon: float,
) -> Dict[str, Any]:
    """
    Compute percent of ROI pixels with distance <= threshold.
    """
    if threshold < 0:
        raise ValueError("Distance threshold must be non-negative.")

    total = int(distances.size)
    within = int(np.count_nonzero(distances <= float(threshold)))
    denom = max(float(total), max(float(epsilon), 1e-12))

    return {
        "threshold": float(threshold),
        "within_pixels": within,
        "total_pixels": total,
        "percent": float((within / denom) * 100.0) if total > 0 else 0.0,
    }


def extract_filename_from_path_like(path_like: Any) -> str:
    """
    Extract filename from one generic path-like string.
    """
    text = str(path_like or "").strip().replace("\\", "/")
    if not text:
        return ""
    return text.split("/")[-1]


def resolve_target_color_from_run_manifest(
    generated_image_path: Path,
) -> Tuple[Dict[str, Any] | None, Dict[str, Any], List[str]]:
    """
    Resolve target color from local run_manifest.json when available.

    Methodological note:
    - For local structured runs, manifest metadata is the authoritative source.
    - Filename parsing is not used as primary mechanism.
    """
    warnings: List[str] = []
    runtime_context = metrics_cfg.resolve_generated_image_runtime_context(generated_image_path)

    manifest_context: Dict[str, Any] = {
        **runtime_context,
        "use_run_manifest_for_target": bool(USE_RUN_MANIFEST_FOR_TARGET),
        "run_manifest_loaded": False,
        "run_manifest_read_error": "",
        "resolved_condition_id": "",
        "resolved_condition_match_mode": "",
    }

    if not USE_RUN_MANIFEST_FOR_TARGET:
        return None, manifest_context, warnings

    if str(runtime_context.get("source_kind", "")) != "runs":
        warnings.append(
            "Generated image is not under local runs hierarchy; run manifest target lookup skipped."
        )
        return None, manifest_context, warnings

    manifest_path_text = str(runtime_context.get("run_manifest_path", "")).strip()
    if not manifest_path_text:
        warnings.append(
            "Local runs source detected but run_manifest.json is missing."
        )
        return None, manifest_context, warnings

    manifest_path = resolve_project_path(Path(manifest_path_text))
    manifest_payload, manifest_error = metrics_cfg.read_json_file_safe(manifest_path)
    if manifest_error:
        warnings.append(
            "run_manifest.json could not be read. "
            f"path={manifest_path}, error={manifest_error}"
        )
        manifest_context["run_manifest_read_error"] = str(manifest_error)
        return None, manifest_context, warnings

    if manifest_payload is None:
        warnings.append("run_manifest.json is empty or invalid.")
        return None, manifest_context, warnings

    manifest_context["run_manifest_loaded"] = True

    protocol = manifest_payload.get("protocol")
    conditions = protocol.get("conditions", []) if isinstance(protocol, dict) else []
    runtime_diagnostics = manifest_payload.get("runtime_diagnostics", [])

    matched_condition_id = ""
    matched_mode = ""

    if isinstance(runtime_diagnostics, list):
        generated_name_norm = generated_image_path.name.strip().lower()
        generated_parent_norm = generated_image_path.parent.name.strip().lower()
        matches: List[Tuple[int, Dict[str, Any]]] = []

        for item in runtime_diagnostics:
            if not isinstance(item, dict):
                continue
            output_name = extract_filename_from_path_like(item.get("output_path")).strip().lower()
            if not output_name:
                continue
            if output_name != generated_name_norm:
                continue

            phase_name = str(item.get("phase", "")).strip().lower()
            score = 2
            if phase_name and phase_name == generated_parent_norm:
                score += 1
            matches.append((score, item))

        if matches:
            matches.sort(key=lambda x: x[0], reverse=True)
            top_score = matches[0][0]
            top_items = [item for score, item in matches if score == top_score]
            if len(top_items) > 1:
                warnings.append(
                    "Multiple runtime_diagnostics entries matched the same generated image. "
                    "First deterministic entry was selected."
                )
            selected_diag = top_items[0]
            matched_condition_id = str(selected_diag.get("condition", "")).strip()
            matched_mode = "runtime_diagnostics"

    selected_condition: Dict[str, Any] | None = None
    if matched_condition_id and isinstance(conditions, list):
        condition_norm = matched_condition_id.lower()
        for condition in conditions:
            if not isinstance(condition, dict):
                continue
            if str(condition.get("name", "")).strip().lower() == condition_norm:
                selected_condition = condition
                break
        if selected_condition is None:
            warnings.append(
                "Condition id from runtime_diagnostics was not found in protocol.conditions. "
                f"condition_id={matched_condition_id}"
            )

    if selected_condition is not None:
        rgb_value = selected_condition.get("prompt_target_rgb")
        if rgb_value is None:
            warnings.append(
                "Selected condition does not expose prompt_target_rgb in run_manifest.json."
            )
        else:
            rgb = validate_rgb_triplet(rgb_value, "RUN_MANIFEST_PROMPT_TARGET_RGB")
            manifest_context["resolved_condition_id"] = matched_condition_id
            manifest_context["resolved_condition_match_mode"] = matched_mode
            return {
                "source": "run_manifest",
                "name": matched_condition_id,
                "rgb": rgb,
                "dictionary_path": "",
                "run_manifest_path": str(manifest_path).replace("\\", "/"),
                "condition_id": matched_condition_id,
                "condition_match_mode": matched_mode,
            }, manifest_context, warnings

    # If diagnostics matching is unavailable, a unique protocol target can be used.
    # This remains manifest-based and avoids filename parsing as default strategy.
    unique_targets: List[List[int]] = []
    if isinstance(conditions, list):
        for condition in conditions:
            if not isinstance(condition, dict):
                continue
            rgb_value = condition.get("prompt_target_rgb")
            if rgb_value is None:
                continue
            try:
                rgb_triplet = validate_rgb_triplet(rgb_value, "RUN_MANIFEST_PROMPT_TARGET_RGB")
            except Exception:
                continue
            if rgb_triplet not in unique_targets:
                unique_targets.append(rgb_triplet)

    if len(unique_targets) == 1:
        manifest_context["resolved_condition_match_mode"] = "unique_protocol_target"
        return {
            "source": "run_manifest",
            "name": "",
            "rgb": unique_targets[0],
            "dictionary_path": "",
            "run_manifest_path": str(manifest_path).replace("\\", "/"),
            "condition_id": "",
            "condition_match_mode": "unique_protocol_target",
        }, manifest_context, warnings

    warnings.append(
        "Target could not be resolved from run_manifest.json with sufficient confidence."
    )
    return None, manifest_context, warnings


def resolve_target_color(
    generated_image_path: Path,
    use_color_dictionary: bool,
    color_dictionary_path: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """
    Resolve target color with ordered robust fallbacks.

    Ordered strategy:
    1) local run manifest for output under runs/...,
    2) metadata prompt + color dictionary for API-oriented outputs.

    Manual target override is intentionally disallowed.
    """
    warnings: List[str] = []
    manifest_context: Dict[str, Any] = {
        "source_kind": metrics_cfg.classify_generated_image_source(generated_image_path),
        "run_manifest_path": "",
        "run_manifest_found": False,
        "run_manifest_loaded": False,
        "resolved_condition_id": "",
        "resolved_condition_match_mode": "",
        "use_run_manifest_for_target": bool(USE_RUN_MANIFEST_FOR_TARGET),
    }

    target_from_manifest, manifest_context_resolved, manifest_warnings = resolve_target_color_from_run_manifest(
        generated_image_path
    )
    warnings.extend(manifest_warnings)
    manifest_context.update(manifest_context_resolved)
    if target_from_manifest is not None:
        return target_from_manifest, manifest_context, warnings

    # Automatic metadata-driven target for API-oriented outputs.
    if not use_color_dictionary:
        raise ValueError(
            "Automatic target resolution for API-oriented outputs requires USE_COLOR_DICTIONARY=True."
        )
    if not color_dictionary_path.is_file():
        raise FileNotFoundError(
            "Color dictionary JSON is required for automatic target resolution from metadata prompt.\n"
            f"path={color_dictionary_path}"
        )

    metadata_path = metrics_cfg.find_source_metadata_for_generated_image(generated_image_path)
    if metadata_path is not None:
        metadata_payload, metadata_error = metrics_cfg.read_json_file_safe(metadata_path)
        if metadata_error:
            warnings.append(
                "Source metadata file found but unreadable. "
                f"path={metadata_path}, error={metadata_error}"
            )
        elif metadata_payload is None:
            warnings.append(
                "Source metadata file found but empty/invalid."
            )
        else:
            color_dict_map = metrics_cfg.load_color_dictionary_map(color_dictionary_path)
            prompt_text = metrics_cfg.extract_prompt_from_metadata_payload(metadata_payload)
            if prompt_text:
                prompt_match = metrics_cfg.match_color_name_in_text(prompt_text, color_dict_map)
                if prompt_match is not None:
                    color_name_norm, rgb = prompt_match
                    return {
                        "source": "metadata_prompt_dictionary",
                        "name": color_name_norm,
                        "rgb": rgb,
                        "dictionary_path": str(color_dictionary_path).replace("\\", "/"),
                        "run_manifest_path": "",
                        "condition_id": "",
                        "condition_match_mode": "metadata_prompt_match",
                        "source_metadata_path": str(metadata_path).replace("\\", "/"),
                    }, manifest_context, warnings
                warnings.append(
                    "No color name from dictionary matched metadata prompt text."
                )
            else:
                warnings.append(
                    "Source metadata was found but no supported prompt key was available."
                )
    else:
        warnings.append(
            "No source metadata file was found for automatic target resolution."
        )

    raise ValueError(
        "Automatic target resolution failed. "
        "No reliable target was found from run_manifest or source metadata JSON."
    )


def any_nan_or_inf(value: Any) -> bool:
    """
    Recursively detect NaN or Inf in float fields.
    """
    if isinstance(value, dict):
        return any(any_nan_or_inf(v) for v in value.values())
    if isinstance(value, list):
        return any(any_nan_or_inf(v) for v in value)
    if isinstance(value, float):
        return not math.isfinite(value)
    return False

# -----------------------------------------------------------------------------
# VISUALIZATION HELPERS
# -----------------------------------------------------------------------------


def overlay_roi_on_bgr(image_rgb: np.ndarray, roi_mask: np.ndarray, color_bgr: Tuple[int, int, int], alpha: float) -> np.ndarray:
    """
    Blend ROI over image with a constant color.
    """
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    out = bgr.astype(np.float32)
    mask = roi_mask.astype(bool)

    if np.any(mask):
        color = np.array(color_bgr, dtype=np.float32)
        out[mask] = (1.0 - alpha) * out[mask] + alpha * color

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def build_color_swatch(
    target_rgb: List[int],
    original_mean_rgb: np.ndarray,
    generated_mean_rgb: np.ndarray,
    width: int = 900,
    height: int = 160,
) -> np.ndarray:
    """
    Build swatch image with target, original ROI mean, and generated ROI mean.
    """
    swatch = np.zeros((height, width, 3), dtype=np.uint8)
    labels = [
        "target",
        "original_mean",
        "generated_mean",
    ]
    colors_rgb = [
        np.array(target_rgb, dtype=np.uint8),
        np.clip(np.round(original_mean_rgb), 0, 255).astype(np.uint8),
        np.clip(np.round(generated_mean_rgb), 0, 255).astype(np.uint8),
    ]

    panel_w = width // 3
    for idx, (label, color_rgb) in enumerate(zip(labels, colors_rgb)):
        x0 = idx * panel_w
        x1 = width if idx == 2 else (idx + 1) * panel_w
        color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
        swatch[:, x0:x1] = color_bgr

        text = f"{label}: [{int(color_rgb[0])}, {int(color_rgb[1])}, {int(color_rgb[2])}]"
        cv2.putText(
            swatch,
            text,
            (x0 + 10, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return swatch


def build_target_distance_heatmap(
    generated_rgb: np.ndarray,
    roi_mask: np.ndarray,
    target_lab: np.ndarray,
) -> np.ndarray:
    """
    Build ROI heatmap of per-pixel Lab distance to target.
    """
    gen_lab = rgb_pixels_to_lab_f32(generated_rgb.reshape(-1, 3).astype(np.uint8)).reshape(generated_rgb.shape)
    dist = np.linalg.norm(gen_lab - target_lab.reshape(1, 1, 3), axis=2)

    if np.any(roi_mask):
        roi_vals = dist[roi_mask]
        max_val = float(max(np.max(roi_vals), 1e-6))
        normalized = np.zeros_like(dist, dtype=np.float32)
        normalized[roi_mask] = np.clip(roi_vals / max_val, 0.0, 1.0)
    else:
        normalized = np.zeros_like(dist, dtype=np.float32)

    heat_u8 = np.clip(normalized * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)


def build_color_preview(
    original_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    roi_mask: np.ndarray,
    target_rgb: List[int],
    original_mean_rgb: np.ndarray,
    generated_mean_rgb: np.ndarray,
    target_lab: np.ndarray,
) -> np.ndarray:
    """
    Build one preview panel with ROI overlays, target-distance heatmap, and swatch strip.
    """
    original_overlay = overlay_roi_on_bgr(original_rgb, roi_mask, color_bgr=(0, 255, 255), alpha=0.35)
    generated_overlay = overlay_roi_on_bgr(generated_rgb, roi_mask, color_bgr=(0, 255, 0), alpha=0.35)
    heatmap = build_target_distance_heatmap(generated_rgb, roi_mask, target_lab)

    top = np.concatenate([original_overlay, generated_overlay, heatmap], axis=1)
    swatch = build_color_swatch(
        target_rgb=target_rgb,
        original_mean_rgb=original_mean_rgb,
        generated_mean_rgb=generated_mean_rgb,
        width=top.shape[1],
        height=max(130, top.shape[0] // 4),
    )
    return np.concatenate([top, swatch], axis=0)


# -----------------------------------------------------------------------------
# ARGUMENTS
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """
    Parse optional CLI overrides for reusable execution.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compute color adherence metrics in edit ROI using 13a metric regions. "
            "Target color can be direct RGB or dictionary name lookup."
        )
    )
    parser.add_argument("--scene-id", default=SCENE_ID)
    parser.add_argument("--dataset-unit-name", default=DATASET_UNIT_NAME)
    parser.add_argument("--input-dataset-unit-dir", type=Path, default=None)
    parser.add_argument("--input-metric-regions-dir", type=Path, default=None)
    parser.add_argument("--generated-image-path", type=Path, default=None)
    parser.add_argument("--generated-image-dir", type=Path, default=None)
    parser.add_argument("--generated-image-name", type=str, default=None)
    parser.add_argument("--generated-image-glob", type=str, default=None)
    parser.add_argument("--use-single-generated-image", action="store_true")
    parser.add_argument("--use-batch-generated-images", action="store_true")
    parser.add_argument("--recursive-image-search", action="store_true")
    parser.add_argument("--non-recursive-image-search", action="store_true")
    parser.add_argument("--color-dictionary-json-path", type=Path, default=None)
    parser.add_argument("--use-color-dictionary", action="store_true")
    parser.add_argument("--disable-color-dictionary", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()

# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------


def main() -> None:
    """
    Run color adherence computation for one dataset unit and one or many generated images.
    """
    args = parse_args()

    scene_id = str(args.scene_id).strip() if args.scene_id else SCENE_ID.strip()
    dataset_unit_name = (
        str(args.dataset_unit_name).strip() if args.dataset_unit_name else DATASET_UNIT_NAME.strip()
    )

    dataset_unit_dir = resolve_dataset_unit_dir(
        scene_id=scene_id,
        dataset_unit_name=dataset_unit_name,
        cli_dataset_unit_dir=args.input_dataset_unit_dir,
    )
    active_dataset_unit_name = metrics_cfg.resolve_dataset_unit_identity(
        dataset_unit_dir=dataset_unit_dir,
        preferred_dataset_unit_name=dataset_unit_name,
    )
    metric_regions_dir = resolve_metric_regions_dir(
        dataset_unit_dir=dataset_unit_dir,
        dataset_unit_name=active_dataset_unit_name,
        cli_metric_regions_dir=args.input_metric_regions_dir,
    )

    cli_use_single_generated_image: bool | None = None
    if args.use_single_generated_image and args.use_batch_generated_images:
        raise ValueError(
            "Conflicting generated image mode flags: "
            "--use-single-generated-image and --use-batch-generated-images."
        )
    if args.use_single_generated_image:
        cli_use_single_generated_image = True
    elif args.use_batch_generated_images:
        cli_use_single_generated_image = False
    else:
        if args.generated_image_name is not None and str(args.generated_image_name).strip():
            cli_use_single_generated_image = True
        else:
            cli_use_single_generated_image = bool(USE_SINGLE_GENERATED_IMAGE)

    cli_recursive_image_search: bool | None = None
    if args.recursive_image_search and args.non_recursive_image_search:
        raise ValueError(
            "Conflicting recursive search flags: "
            "--recursive-image-search and --non-recursive-image-search."
        )
    if args.recursive_image_search:
        cli_recursive_image_search = True
    elif args.non_recursive_image_search:
        cli_recursive_image_search = False
    else:
        cli_recursive_image_search = bool(RECURSIVE_IMAGE_SEARCH)

    generated_image_paths = resolve_generated_image_paths(
        cli_generated_image_path=args.generated_image_path,
        cli_generated_image_dir=args.generated_image_dir,
        cli_generated_image_name=args.generated_image_name,
        cli_generated_image_glob=args.generated_image_glob,
        cli_use_single_generated_image=cli_use_single_generated_image,
        cli_recursive_image_search=cli_recursive_image_search,
    )
    multiple_images = len(generated_image_paths) > 1

    color_dictionary_path = (
        resolve_project_path(args.color_dictionary_json_path)
        if args.color_dictionary_json_path is not None
        else resolve_project_path(INPUT_COLOR_DICTIONARY_JSON_PATH)
    )

    use_color_dictionary = bool(USE_COLOR_DICTIONARY)
    if args.use_color_dictionary:
        use_color_dictionary = True
    if args.disable_color_dictionary:
        use_color_dictionary = False

    input_rgb_path = dataset_unit_dir / "rgb.png"
    input_mask_edit_metric_path = metric_regions_dir / "mask_edit_metric.png"
    input_metric_validation_json_path = metric_regions_dir / "metric_regions_validation.json"

    required_files = {
        "INPUT_RGB_PATH": input_rgb_path,
        "INPUT_MASK_EDIT_METRIC_PATH": input_mask_edit_metric_path,
        "INPUT_METRIC_VALIDATION_JSON_PATH": input_metric_validation_json_path,
    }
    validate_required_files(required_files)

    region_meta = read_json(input_metric_validation_json_path)
    contract = extract_13a_contract(region_meta)
    contract_ok, contract_messages = validate_13a_contract(
        contract=contract,
        fail_if_region_validation_failed=FAIL_IF_REGION_VALIDATION_FAILED,
        fail_if_png_export_consistency_failed=FAIL_IF_PNG_EXPORT_CONSISTENCY_FAILED,
    )
    if not contract_ok:
        raise ValueError("13a contract validation failed:\n" + "\n".join(contract_messages))

    original_rgb = load_rgb_u8(input_rgb_path)
    edit_mask_metric = load_gray_u8(input_mask_edit_metric_path) > int(MASK_BIN_THRESHOLD)

    roi_pixels = int(np.count_nonzero(edit_mask_metric))
    if roi_pixels <= 0:
        raise ValueError("Edit ROI is empty. Color adherence cannot be computed.")

    final_stats = contract.get("final_stats", {})
    expected_edit_pixels = int(final_stats.get("edit_pixels", roi_pixels))
    edit_pixel_count_match = (expected_edit_pixels == roi_pixels)
    if not edit_pixel_count_match and FAIL_IF_EDIT_PIXEL_COUNT_MISMATCH:
        raise ValueError(
            "Edit ROI pixel count mismatch between mask_edit_metric PNG and 13a final_stats. "
            f"png={roi_pixels}, final_stats={expected_edit_pixels}"
        )

    validation_messages: List[str] = []
    validation_messages.extend(contract_messages)
    method_notes = {
        "lab_distance_method": "euclidean_distance_on_opencv_lab_float",
        "lab_distance_note": (
            "Lab distance is a simplified perceptual approximation. "
            "Advanced DeltaE variants are not used in this script."
        ),
        "roi_source_note": "ROI is mask_edit_metric exported by 13a.",
        "target_definition_note": (
            "Target color uses ordered robust sources: run_manifest for local runs, "
            "then source metadata prompt plus color dictionary for API-oriented outputs. "
            "Manual target overrides are disabled."
        ),
    }
    reports: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    for index, generated_image_path in enumerate(generated_image_paths, start=1):
        output_dir = resolve_output_dir(
            dataset_unit_name=active_dataset_unit_name,
            generated_image_path=generated_image_path,
            cli_output_dir=args.output_dir,
            multiple_images=multiple_images,
        )
        output_color_metrics_json_path = output_dir / OUTPUT_COLOR_METRICS_JSON_PATH.name
        output_color_swatch_path = output_dir / OUTPUT_COLOR_SWATCH_PATH.name
        output_color_preview_path = output_dir / OUTPUT_COLOR_PREVIEW_PATH.name

        try:
            validate_required_files({"INPUT_GENERATED_IMAGE_PATH": generated_image_path})
            generated_rgb = load_rgb_u8(generated_image_path)
            target_color, target_manifest_context, target_resolution_warnings = resolve_target_color(
                generated_image_path=generated_image_path,
                use_color_dictionary=use_color_dictionary,
                color_dictionary_path=color_dictionary_path,
            )
            target_rgb_np = np.array(target_color["rgb"], dtype=np.float32)
            target_lab_np = rgb_color_to_lab_f32(target_color["rgb"])

            dim_ok, dim_messages = validate_dimensions(original_rgb, generated_rgb, edit_mask_metric)
            resize_applied = False
            if not dim_ok:
                h, w = original_rgb.shape[:2]
                source_kind = str(target_manifest_context.get("source_kind", ""))
                is_api_source = source_kind in {"runs_openai", "runs_gemini", "benchmark_gemini"}
                allow_resize_for_this_image = bool(ALLOW_RESIZE_IF_NEEDED) or (
                    bool(AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH) and is_api_source
                )
                if allow_resize_for_this_image and generated_rgb.shape[:2] != (h, w):
                    generated_rgb = resize_generated_image(generated_rgb, w, h, RESIZE_MODE)
                    resize_applied = True
                    dim_ok_after, dim_messages_after = validate_dimensions(original_rgb, generated_rgb, edit_mask_metric)
                    dim_messages.extend(["Resize generated image applied."] + dim_messages_after)
                    if not dim_ok_after:
                        raise ValueError("Dimension mismatch persists after resize.")
                else:
                    raise ValueError("Dimension mismatch detected and resize is disabled.")

            # ROI extraction in RGB.
            original_roi_rgb_u8 = original_rgb[edit_mask_metric]
            generated_roi_rgb_u8 = generated_rgb[edit_mask_metric]

            original_roi_rgb_f32 = original_roi_rgb_u8.astype(np.float32)
            generated_roi_rgb_f32 = generated_roi_rgb_u8.astype(np.float32)

            original_mean_rgb = original_roi_rgb_f32.mean(axis=0)
            generated_mean_rgb = generated_roi_rgb_f32.mean(axis=0)
            original_median_rgb = np.median(original_roi_rgb_f32, axis=0)
            generated_median_rgb = np.median(generated_roi_rgb_f32, axis=0)
            generated_std_rgb = generated_roi_rgb_f32.std(axis=0)

            # ROI conversion to Lab for simplified perceptual analysis.
            original_roi_lab_f32 = rgb_pixels_to_lab_f32(original_roi_rgb_u8)
            generated_roi_lab_f32 = rgb_pixels_to_lab_f32(generated_roi_rgb_u8)

            original_mean_lab = original_roi_lab_f32.mean(axis=0)
            generated_mean_lab = generated_roi_lab_f32.mean(axis=0)
            original_median_lab = np.median(original_roi_lab_f32, axis=0)
            generated_median_lab = np.median(generated_roi_lab_f32, axis=0)
            generated_std_lab = generated_roi_lab_f32.std(axis=0)

            # Mean-color distance metrics.
            distance_rgb_original_target = compute_euclidean_distance(original_mean_rgb, target_rgb_np)
            distance_rgb_generated_target = compute_euclidean_distance(generated_mean_rgb, target_rgb_np)
            improvement_rgb_absolute = float(distance_rgb_original_target - distance_rgb_generated_target)
            improvement_rgb_percent_detail = compute_safe_improvement_percent(
                baseline_distance=distance_rgb_original_target,
                improved_distance=distance_rgb_generated_target,
                epsilon=EPSILON,
            )

            distance_lab_original_target = compute_euclidean_distance(original_mean_lab, target_lab_np)
            distance_lab_generated_target = compute_euclidean_distance(generated_mean_lab, target_lab_np)
            improvement_lab_absolute = float(distance_lab_original_target - distance_lab_generated_target)
            improvement_lab_percent_detail = compute_safe_improvement_percent(
                baseline_distance=distance_lab_original_target,
                improved_distance=distance_lab_generated_target,
                epsilon=EPSILON,
            )

            # Per-pixel target closeness metrics.
            rgb_distances_generated_to_target = np.linalg.norm(
                generated_roi_rgb_f32 - target_rgb_np.reshape(1, 3), axis=1
            )
            lab_distances_generated_to_target = np.linalg.norm(
                generated_roi_lab_f32 - target_lab_np.reshape(1, 3), axis=1
            )

            target_closeness_rgb = compute_target_closeness_percent(
                distances=rgb_distances_generated_to_target,
                threshold=float(COLOR_DISTANCE_TOLERANCE_RGB),
                epsilon=EPSILON,
            )
            target_closeness_lab = compute_target_closeness_percent(
                distances=lab_distances_generated_to_target,
                threshold=float(COLOR_DISTANCE_TOLERANCE_LAB),
                epsilon=EPSILON,
            )

            # Uniformity metrics.
            uniformity_rgb_norm = float(np.linalg.norm(generated_std_rgb))
            uniformity_lab_norm = float(np.linalg.norm(generated_std_lab))
            uniformity_rgb_index = float(1.0 / (1.0 + uniformity_rgb_norm))
            uniformity_lab_index = float(1.0 / (1.0 + uniformity_lab_norm))

            warnings: List[str] = []
            if not edit_pixel_count_match:
                warnings.append(
                    "Edit ROI pixel count differs from 13a final_stats edit_pixels. "
                    f"png={roi_pixels}, final_stats={expected_edit_pixels}"
                )
            warnings.extend(target_resolution_warnings)
            if resize_applied:
                source_kind = str(target_manifest_context.get("source_kind", ""))
                is_api_source = source_kind in {"runs_openai", "runs_gemini", "benchmark_gemini"}
                if is_api_source and not ALLOW_RESIZE_IF_NEEDED:
                    warnings.append(
                        "Resize applied automatically for API source with dimension mismatch."
                    )
            if improvement_rgb_percent_detail["status"] != "defined":
                warnings.append(
                    "RGB improvement percent is not defined because baseline distance is zero or degenerate."
                )
            if improvement_lab_percent_detail["status"] != "defined":
                warnings.append(
                    "Lab improvement percent is not defined because baseline distance is zero or degenerate."
                )

            ensure_dir(output_dir)
            saved_files: List[str] = []

            if SAVE_COLOR_SWATCH:
                swatch = build_color_swatch(
                    target_rgb=target_color["rgb"],
                    original_mean_rgb=original_mean_rgb,
                    generated_mean_rgb=generated_mean_rgb,
                    width=900,
                    height=160,
                )
                imwrite_unicode(output_color_swatch_path, swatch)
                saved_files.append(str(output_color_swatch_path).replace("\\", "/"))

            if SAVE_COLOR_PREVIEW:
                preview = build_color_preview(
                    original_rgb=original_rgb,
                    generated_rgb=generated_rgb,
                    roi_mask=edit_mask_metric,
                    target_rgb=target_color["rgb"],
                    original_mean_rgb=original_mean_rgb,
                    generated_mean_rgb=generated_mean_rgb,
                    target_lab=target_lab_np,
                )
                imwrite_unicode(output_color_preview_path, preview)
                saved_files.append(str(output_color_preview_path).replace("\\", "/"))

            image_validation_messages = list(validation_messages)
            image_validation_messages.extend(dim_messages)

            canonical_metadata = metrics_cfg.build_canonical_metric_metadata(
                dataset_unit_name=active_dataset_unit_name,
                generated_image_path=generated_image_path,
                generated_image_name=generated_image_path.name,
                scene_id=str(region_meta.get("scene_id", scene_id)),
                camera_id=str(region_meta.get("camera_id", "")),
                task_id=str(region_meta.get("task_id", "")),
                mode=str(region_meta.get("mode", "")),
                target_resolution_context=target_manifest_context,
                target_color=target_color,
                explicit_fields={
                    "source_generated_image_path": str(generated_image_path).replace("\\", "/"),
                },
                auto_resolve_target_traceability=True,
                use_run_manifest_for_target=USE_RUN_MANIFEST_FOR_TARGET,
                use_color_dictionary=use_color_dictionary,
                color_dictionary_path=color_dictionary_path,
            )

            report: Dict[str, Any] = {
                "dataset_unit_name": active_dataset_unit_name,
                "generated_image_name": generated_image_path.name,
                "metric_regions_dir_name": metric_regions_dir.name,
                "scene_id": str(region_meta.get("scene_id", scene_id)),
                "camera_id": str(region_meta.get("camera_id", "")),
                "task_id": str(region_meta.get("task_id", "")),
                "mode": str(region_meta.get("mode", "")),
                "width": int(original_rgb.shape[1]),
                "height": int(original_rgb.shape[0]),
                "roi_pixels": int(roi_pixels),
                "inputs": {
                    "INPUT_DATASET_UNIT_DIR": str(dataset_unit_dir).replace("\\", "/"),
                    "INPUT_METRIC_REGIONS_DIR": str(metric_regions_dir).replace("\\", "/"),
                    "INPUT_RGB_PATH": str(input_rgb_path).replace("\\", "/"),
                    "INPUT_MASK_EDIT_METRIC_PATH": str(input_mask_edit_metric_path).replace("\\", "/"),
                    "INPUT_METRIC_VALIDATION_JSON_PATH": str(input_metric_validation_json_path).replace("\\", "/"),
                    "INPUT_GENERATED_IMAGE_PATH": str(generated_image_path).replace("\\", "/"),
                    "INPUT_COLOR_DICTIONARY_JSON_PATH": str(color_dictionary_path).replace("\\", "/"),
                    "RUN_MANIFEST_PATH": str(target_manifest_context.get("run_manifest_path", "")),
                },
                "outputs": {
                    "OUTPUT_DIR": str(output_dir).replace("\\", "/"),
                    "OUTPUT_COLOR_METRICS_JSON_PATH": str(output_color_metrics_json_path).replace("\\", "/"),
                    "OUTPUT_COLOR_SWATCH_PATH": str(output_color_swatch_path).replace("\\", "/"),
                    "OUTPUT_COLOR_PREVIEW_PATH": str(output_color_preview_path).replace("\\", "/"),
                },
                "parameters": {
                    "MASK_BIN_THRESHOLD": int(MASK_BIN_THRESHOLD),
                    "ALLOW_RESIZE_IF_NEEDED": bool(ALLOW_RESIZE_IF_NEEDED),
                    "AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH": bool(
                        AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH
                    ),
                    "RESIZE_MODE": str(RESIZE_MODE),
                    "USE_COLOR_DICTIONARY": bool(use_color_dictionary),
                    "FAIL_IF_TARGET_NOT_RESOLVED_AUTOMATICALLY": bool(
                        FAIL_IF_TARGET_NOT_RESOLVED_AUTOMATICALLY
                    ),
                    "USE_RUN_MANIFEST_FOR_TARGET": bool(USE_RUN_MANIFEST_FOR_TARGET),
                    "USE_RUN_MANIFEST_FOR_METADATA": bool(USE_RUN_MANIFEST_FOR_METADATA),
                    "COLOR_DISTANCE_TOLERANCE_RGB": float(COLOR_DISTANCE_TOLERANCE_RGB),
                    "COLOR_DISTANCE_TOLERANCE_LAB": float(COLOR_DISTANCE_TOLERANCE_LAB),
                    "SAVE_COLOR_SWATCH": bool(SAVE_COLOR_SWATCH),
                    "SAVE_COLOR_PREVIEW": bool(SAVE_COLOR_PREVIEW),
                    "resize_applied": bool(resize_applied),
                },
                "region_contract_from_13a": contract,
                "roi_validation": {
                    "edit_pixels_from_mask": int(roi_pixels),
                    "edit_pixels_from_13a_final_stats": int(expected_edit_pixels),
                    "edit_pixel_count_match": bool(edit_pixel_count_match),
                },
                "target_color": {
                    "name": str(target_color.get("name", "")),
                    "source": str(target_color.get("source", "")),
                    "target_source": str(target_color.get("source", "")),
                    "rgb": [int(x) for x in target_color["rgb"]],
                    "lab": [float(x) for x in target_lab_np.tolist()],
                    "run_manifest_path": str(target_color.get("run_manifest_path", "")),
                    "source_metadata_path": str(target_color.get("source_metadata_path", "")),
                    "condition_id": str(target_color.get("condition_id", "")),
                    "condition_match_mode": str(target_color.get("condition_match_mode", "")),
                },
                "target_resolution_context": target_manifest_context,
                "roi_original": {
                    "mean_rgb": [float(x) for x in original_mean_rgb.tolist()],
                    "median_rgb": [float(x) for x in original_median_rgb.tolist()],
                    "mean_lab": [float(x) for x in original_mean_lab.tolist()],
                    "median_lab": [float(x) for x in original_median_lab.tolist()],
                },
                "roi_generated": {
                    "mean_rgb": [float(x) for x in generated_mean_rgb.tolist()],
                    "median_rgb": [float(x) for x in generated_median_rgb.tolist()],
                    "std_rgb": [float(x) for x in generated_std_rgb.tolist()],
                    "mean_lab": [float(x) for x in generated_mean_lab.tolist()],
                    "median_lab": [float(x) for x in generated_median_lab.tolist()],
                    "std_lab": [float(x) for x in generated_std_lab.tolist()],
                },
                "distance_metrics": {
                    "distance_rgb_original_target": float(distance_rgb_original_target),
                    "distance_rgb_generated_target": float(distance_rgb_generated_target),
                    "improvement_rgb_absolute": float(improvement_rgb_absolute),
                    "improvement_rgb_percent": improvement_rgb_percent_detail["value"],
                    "improvement_rgb_percent_detail": improvement_rgb_percent_detail,
                    "distance_lab_original_target": float(distance_lab_original_target),
                    "distance_lab_generated_target": float(distance_lab_generated_target),
                    "improvement_lab_absolute": float(improvement_lab_absolute),
                    "improvement_lab_percent": improvement_lab_percent_detail["value"],
                    "improvement_lab_percent_detail": improvement_lab_percent_detail,
                },
                "uniformity_metrics": {
                    "uniformity_rgb_norm": float(uniformity_rgb_norm),
                    "uniformity_lab_norm": float(uniformity_lab_norm),
                    "uniformity_rgb_index": float(uniformity_rgb_index),
                    "uniformity_lab_index": float(uniformity_lab_index),
                },
                "target_closeness": {
                    "rgb": target_closeness_rgb,
                    "lab": target_closeness_lab,
                },
                "method_notes": method_notes,
                metrics_cfg.CANONICAL_METADATA_BLOCK_NAME: canonical_metadata,
                "warnings": warnings,
                "validation_passed": bool(contract_ok),
                "validation_messages": image_validation_messages,
                "saved_files": saved_files + [str(output_color_metrics_json_path).replace("\\", "/")],
                "generated_at": datetime.now().isoformat(timespec="seconds"),
            }

            if any_nan_or_inf(report):
                raise ValueError("NaN or Inf detected in final color adherence report.")

            write_json(output_color_metrics_json_path, report)
            reports.append(report)
            print(
                f"[{index}/{len(generated_image_paths)}] "
                f"{generated_image_path.name} -> validation={report['validation_passed']}"
            )
        except Exception as exc:
            failures.append(
                {
                    "generated_image_path": str(generated_image_path).replace("\\", "/"),
                    "error": str(exc),
                }
            )
            print(f"[{index}/{len(generated_image_paths)}] {generated_image_path.name} -> error: {exc}")
            if FAIL_IF_TARGET_NOT_RESOLVED_AUTOMATICALLY and (
                "Automatic target resolution failed" in str(exc)
            ):
                raise

    if not reports:
        raise RuntimeError(
            "No generated image was processed successfully. "
            "Check generated image input paths, dimensions, and validation parameters."
        )

    print("Color adherence computation completed.")
    print(f"Dataset unit: {dataset_unit_dir}")
    print(f"Input images selected: {len(generated_image_paths)}")
    print(f"Successful reports: {len(reports)}")
    print(f"Failed reports: {len(failures)}")
    target_sources = sorted(
        {
            str(report.get("target_color", {}).get("source", ""))
            for report in reports
        }
    )
    print(f"Target sources used: {', '.join([s for s in target_sources if s])}")
    if len(reports) == 1:
        single_target = reports[0].get("target_color", {})
        print(
            "Target color: "
            f"name='{single_target.get('name', '')}' "
            f"rgb={single_target.get('rgb', [])} "
            f"source={single_target.get('source', '')}"
        )


if __name__ == "__main__":
    main()
