"""
Script: 13d_compute_surface_texture_metrics.py

Purpose
- Compute surface texture consistency metrics (M6) in the edit ROI.
- Compare original versus generated microstructure in the same ROI from 13a.
- Export one local JSON report and diagnostic PNG artifacts for each generated image.

Methodological role
- M4 (13c) measures target-relative color adherence.
- M6 measures original-relative microtexture consistency in ROI edit.
- M6 does not replace M4 and remains a separate metric family.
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

SCENE_ID = metrics_cfg.SCENE_ID
DATASET_UNIT_NAME = metrics_cfg.DATASET_UNIT_NAME

DEFAULT_INPUT_DATASET_UNIT_DIR = metrics_cfg.DEFAULT_INPUT_DATASET_UNIT_DIR
DEFAULT_INPUT_METRIC_REGIONS_DIR = metrics_cfg.DEFAULT_METRIC_REGIONS_DIR

INPUT_DATASET_UNIT_DIR = DEFAULT_INPUT_DATASET_UNIT_DIR
INPUT_METRIC_REGIONS_DIR = Path("SET_METRIC_REGIONS_DIR_AUTOMATIC")

INPUT_GENERATED_IMAGE_DIR = metrics_cfg.INPUT_GENERATED_IMAGE_DIR
INPUT_GENERATED_IMAGE_ROOT_DIRS = list(metrics_cfg.INPUT_GENERATED_IMAGE_ROOT_DIRS)
INPUT_GENERATED_IMAGE_NAME = metrics_cfg.INPUT_GENERATED_IMAGE_NAME
INPUT_GENERATED_IMAGE_GLOB = metrics_cfg.INPUT_GENERATED_IMAGE_GLOB
USE_SINGLE_GENERATED_IMAGE = metrics_cfg.USE_SINGLE_GENERATED_IMAGE
RECURSIVE_IMAGE_SEARCH = metrics_cfg.RECURSIVE_IMAGE_SEARCH
INPUT_GENERATED_IMAGE_PATH = metrics_cfg.INPUT_GENERATED_IMAGE_PATH

OUTPUT_DIR = Path("SET_OUTPUT_DIR_AUTOMATIC")

INPUT_RGB_PATH = INPUT_DATASET_UNIT_DIR / "rgb.png"
INPUT_MASK_EDIT_METRIC_PATH = INPUT_METRIC_REGIONS_DIR / "mask_edit_metric.png"
INPUT_METRIC_VALIDATION_JSON_PATH = INPUT_METRIC_REGIONS_DIR / "metric_regions_validation.json"

OUTPUT_TEXTURE_METRICS_JSON_PATH = OUTPUT_DIR / "surface_texture_metrics.json"
OUTPUT_TEXTURE_PREVIEW_PATH = OUTPUT_DIR / "texture_preview.png"
OUTPUT_TEXTURE_HIGHPASS_ORIGINAL_PATH = OUTPUT_DIR / "texture_highpass_original.png"
OUTPUT_TEXTURE_HIGHPASS_GENERATED_PATH = OUTPUT_DIR / "texture_highpass_generated.png"
OUTPUT_TEXTURE_DIFFERENCE_MAP_PATH = OUTPUT_DIR / "texture_difference_map.png"

MASK_BIN_THRESHOLD = metrics_cfg.MASK_BIN_THRESHOLD
ALLOW_RESIZE_IF_NEEDED = metrics_cfg.ALLOW_RESIZE_IF_NEEDED
RESIZE_MODE = metrics_cfg.RESIZE_MODE
AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH = (
    metrics_cfg.AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH
)

FAIL_IF_REGION_VALIDATION_FAILED = metrics_cfg.FAIL_IF_REGION_VALIDATION_FAILED
FAIL_IF_PNG_EXPORT_CONSISTENCY_FAILED = metrics_cfg.FAIL_IF_PNG_EXPORT_CONSISTENCY_FAILED
FAIL_IF_EDIT_PIXEL_COUNT_MISMATCH = metrics_cfg.FAIL_IF_EDIT_PIXEL_COUNT_MISMATCH
CONTINUE_BATCH_ON_IMAGE_ERROR = metrics_cfg.CONTINUE_BATCH_ON_IMAGE_ERROR

USE_RUN_MANIFEST_FOR_METADATA = metrics_cfg.USE_RUN_MANIFEST_FOR_METADATA

SAVE_TEXTURE_PREVIEW = True
SAVE_TEXTURE_HIGHPASS_ORIGINAL = True
SAVE_TEXTURE_HIGHPASS_GENERATED = True
SAVE_TEXTURE_DIFFERENCE_MAP = True

SAVE_BATCH_SUMMARY_JSON = True
BATCH_SUMMARY_JSON_NAME = "batch_surface_texture_metrics_summary.json"

EPSILON = 1e-8

# Texture preprocessing and operator selection.
TEXTURE_GRAY_MODE = "luminance_bt709"  # luminance_bt709, luminance_bt601, opencv_gray
ENABLE_LOCAL_NORMALIZATION = False
LOCAL_NORMALIZATION_BLUR_KERNEL = 15
LOCAL_NORMALIZATION_EPSILON = 1e-6

HIGHPASS_METHOD = "blur_subtract"  # blur_subtract, laplacian
HIGHPASS_BLUR_KERNEL = 9
HIGHPASS_LAPLACIAN_KSIZE = 3

GRADIENT_OPERATOR = "sobel"  # sobel, scharr
GRADIENT_SOBEL_KSIZE = 3

STATUS_THRESHOLDS = {
    "preserved_ratio_min": 0.85,
    "preserved_ratio_max": 1.15,
    "amplified_ratio_min": 1.25,
    "attenuated_ratio_max": 0.75,
    "preserved_highpass_rmse_max": 18.0,
    "preserved_highpass_correlation_min": 0.65,
    "unstable_highpass_correlation_max": 0.35,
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
    Detect placeholder-like paths used in config.
    """
    return metrics_cfg.is_placeholder_path(path_value)



def is_specified_text(value: Any) -> bool:
    """
    Check whether one textual value is explicit and non-placeholder.
    """
    return metrics_cfg.is_specified_text(value)



def ensure_dir(path_dir: Path) -> None:
    """
    Create one directory tree when missing.
    """
    path_dir.mkdir(parents=True, exist_ok=True)



def read_json(path: Path) -> Dict[str, Any]:
    """
    Read one JSON payload.
    """
    return json.loads(path.read_text(encoding="utf-8"))



def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """
    Write one JSON payload with readable indentation.
    """
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")



def validate_required_files(paths_map: Dict[str, Path]) -> None:
    """
    Validate required files before computation.
    """
    missing = [f"{name}: {path}" for name, path in paths_map.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required files are missing.\n" + "\n".join(missing))



def imread_unicode(path: Path, flags: int) -> np.ndarray:
    """
    Read one image with robust path handling.
    """
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        raise FileNotFoundError(f"Image file not found or empty: {path}")
    image = cv2.imdecode(raw, flags)
    if image is None:
        raise ValueError(f"Image decode failed: {path}")
    return image



def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    """
    Write one image with robust path handling.
    """
    ensure_dir(path.parent)
    suffix = path.suffix if path.suffix else ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise IOError(f"Image encode failed: {path}")
    encoded.tofile(str(path))



def load_rgb_u8(path: Path) -> np.ndarray:
    """
    Load one image as RGB uint8.
    """
    bgr = imread_unicode(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)



def load_gray_u8(path: Path) -> np.ndarray:
    """
    Load one image as grayscale uint8.
    """
    return imread_unicode(path, cv2.IMREAD_GRAYSCALE).astype(np.uint8, copy=False)



def to_posix(value: Any) -> str:
    """
    Convert one path-like value to POSIX-style text.
    """
    return str(value or "").replace("\\", "/")



def to_float_or_none(value: Any) -> float | None:
    """
    Convert one value to finite float when possible.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if not math.isfinite(out):
        return None
    return out



def count_list_items(value: Any) -> int:
    """
    Count items robustly for list-like values.
    """
    if isinstance(value, list):
        return len(value)
    if value is None:
        return 0
    return 1



def list_to_text(items: Any) -> str:
    """
    Convert list-like messages to one textual field.
    """
    if isinstance(items, list):
        return " | ".join([str(x) for x in items])
    if items is None:
        return ""
    return str(items)



def any_nan_or_inf(value: Any) -> bool:
    """
    Detect NaN/Inf recursively in nested payloads.
    """
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, np.floating):
        return not math.isfinite(float(value))
    if isinstance(value, dict):
        return any(any_nan_or_inf(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(any_nan_or_inf(v) for v in value)
    return False


# -----------------------------------------------------------------------------
# PATH RESOLUTION
# -----------------------------------------------------------------------------


def resolve_dataset_unit_dir(
    scene_id: str,
    dataset_unit_name: str,
    cli_dataset_unit_dir: Path | None,
) -> Path:
    """
    Resolve dataset unit from CLI override or scene+dataset identifiers.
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
    Resolve 13a metric regions directory.
    """
    configured_metric_dir = None if is_placeholder_path(INPUT_METRIC_REGIONS_DIR) else INPUT_METRIC_REGIONS_DIR
    return metrics_cfg.resolve_metric_regions_dir(
        dataset_unit_dir=dataset_unit_dir,
        dataset_unit_name=dataset_unit_name,
        input_metric_regions_dir=(
            cli_metric_regions_dir if cli_metric_regions_dir is not None else configured_metric_dir
        ),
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



def resolve_output_dir(
    dataset_unit_name: str,
    generated_image_path: Path,
    cli_output_dir: Path | None,
    multiple_images: bool = False,
) -> Path:
    """
    Resolve output directory for one generated image.
    """
    output_override = cli_output_dir if cli_output_dir is not None else OUTPUT_DIR
    return metrics_cfg.build_metric_output_dir_for_image(
        dataset_unit_name=dataset_unit_name,
        generated_image_path=generated_image_path,
        metrics_version_dirname=metrics_cfg.METRICS_SURFACE_TEXTURE_VERSION_DIRNAME,
        output_dir_override=output_override,
        multiple_images=multiple_images,
    )



def resolve_batch_summary_output_path(
    dataset_unit_name: str,
    reference_generated_image_path: Path,
    cli_output_dir: Path | None,
) -> Path:
    """
    Resolve summary JSON path for batch execution.
    """
    output_override = cli_output_dir if cli_output_dir is not None else OUTPUT_DIR
    return metrics_cfg.build_metric_batch_summary_path(
        dataset_unit_name=dataset_unit_name,
        reference_generated_image_path=reference_generated_image_path,
        metrics_version_dirname=metrics_cfg.METRICS_SURFACE_TEXTURE_VERSION_DIRNAME,
        summary_json_name=BATCH_SUMMARY_JSON_NAME,
        output_dir_override=output_override,
    )


# -----------------------------------------------------------------------------
# 13A CONTRACT VALIDATION
# -----------------------------------------------------------------------------


def extract_13a_contract(region_meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract mandatory 13a contract fields with alias handling.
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
    Validate mandatory 13a contract before texture computation.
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
# RUNTIME CONTEXT
# -----------------------------------------------------------------------------


def collect_generated_image_run_metadata(generated_image_path: Path) -> Tuple[Dict[str, Any], List[str]]:
    """
    Collect structured runtime context for one generated image.
    """
    warnings: List[str] = []
    context = metrics_cfg.resolve_generated_image_runtime_context(generated_image_path)

    manifest_summary: Dict[str, Any] = {
        "run_manifest_filename": metrics_cfg.RUN_MANIFEST_FILENAME,
        "use_run_manifest_for_metadata": bool(USE_RUN_MANIFEST_FOR_METADATA),
        "run_manifest_loaded": False,
        "run_manifest_read_error": "",
        "manifest_created_at": "",
        "manifest_runtime_mode": "",
        "manifest_conditions_count": 0,
    }

    manifest_path_text = str(context.get("run_manifest_path", "")).strip()
    if USE_RUN_MANIFEST_FOR_METADATA and manifest_path_text:
        manifest_path = resolve_project_path(Path(manifest_path_text))
        manifest_payload, manifest_error = metrics_cfg.read_json_file_safe(manifest_path)
        if manifest_error:
            warnings.append(
                "Run manifest is present but unreadable. "
                f"path={manifest_path}, error={manifest_error}"
            )
            manifest_summary["run_manifest_read_error"] = str(manifest_error)
        elif manifest_payload is not None:
            protocol = manifest_payload.get("protocol")
            conditions = protocol.get("conditions", []) if isinstance(protocol, dict) else []
            manifest_summary["run_manifest_loaded"] = True
            manifest_summary["manifest_created_at"] = str(manifest_payload.get("created_at", ""))
            manifest_summary["manifest_runtime_mode"] = str(manifest_payload.get("runtime_mode", ""))
            manifest_summary["manifest_conditions_count"] = int(len(conditions)) if isinstance(conditions, list) else 0
    elif context.get("is_local_runs_source", False):
        warnings.append("Local runs source detected but run_manifest.json was not found.")

    return {
        **context,
        **manifest_summary,
    }, warnings


# -----------------------------------------------------------------------------
# IMAGE, ROI, AND TEXTURE PREPROCESSING
# -----------------------------------------------------------------------------


def load_original_and_generated_images(
    input_rgb_path: Path,
    generated_image_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load original and generated RGB images.
    """
    return load_rgb_u8(input_rgb_path), load_rgb_u8(generated_image_path)



def load_edit_mask(mask_path: Path, threshold: int) -> np.ndarray:
    """
    Load edit mask as boolean ROI.
    """
    if threshold < 0 or threshold > 255:
        raise ValueError(f"MASK_BIN_THRESHOLD must be in [0,255]. Received: {threshold}")
    return load_gray_u8(mask_path) > int(threshold)



def validate_dimensions(
    original_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    edit_mask: np.ndarray,
) -> Tuple[bool, List[str]]:
    """
    Validate dimensional consistency among original, generated, and mask.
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
    Resize generated image with controlled interpolation.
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
        raise ValueError("RESIZE_MODE is invalid. Allowed: nearest, linear, area, cubic, lanczos.")
    return cv2.resize(image_rgb, (target_w, target_h), interpolation=interpolation_map[mode_norm])



def ensure_odd_kernel_size(value: int, minimum: int = 3) -> int:
    """
    Ensure one positive odd kernel size for OpenCV operators.
    """
    k = max(int(value), int(minimum))
    if k % 2 == 0:
        k += 1
    return k



def rgb_to_texture_gray_f32(image_rgb: np.ndarray, mode: str) -> np.ndarray:
    """
    Convert RGB image to one grayscale/luminance representation for texture analysis.
    """
    mode_norm = str(mode).strip().lower()
    image_f32 = image_rgb.astype(np.float32)

    if mode_norm == "luminance_bt709":
        return (
            0.2126 * image_f32[:, :, 0]
            + 0.7152 * image_f32[:, :, 1]
            + 0.0722 * image_f32[:, :, 2]
        ).astype(np.float32)

    if mode_norm == "luminance_bt601":
        return (
            0.2990 * image_f32[:, :, 0]
            + 0.5870 * image_f32[:, :, 1]
            + 0.1140 * image_f32[:, :, 2]
        ).astype(np.float32)

    if mode_norm == "opencv_gray":
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return gray.astype(np.float32)

    raise ValueError(
        "TEXTURE_GRAY_MODE is invalid. Allowed: luminance_bt709, luminance_bt601, opencv_gray."
    )



def apply_local_normalization(gray_f32: np.ndarray, blur_kernel: int, epsilon: float) -> np.ndarray:
    """
    Apply one simple local contrast normalization to reduce chromatic/lighting bias.
    """
    kernel = ensure_odd_kernel_size(blur_kernel)
    eps = max(float(epsilon), 1e-12)

    local_mean = cv2.GaussianBlur(gray_f32, (kernel, kernel), 0)
    local_sq_mean = cv2.GaussianBlur(gray_f32 * gray_f32, (kernel, kernel), 0)
    local_var = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)
    local_std = np.sqrt(local_var + eps)

    normalized = (gray_f32 - local_mean) / local_std
    return normalized.astype(np.float32)



def compute_safe_ratio_detail(numerator: float, denominator: float, epsilon: float) -> Dict[str, Any]:
    """
    Compute one ratio with explicit status for degenerate denominators.
    """
    num = float(numerator)
    den = float(denominator)
    eps = max(float(epsilon), 1e-12)

    num_zero = abs(num) <= eps
    den_zero = abs(den) <= eps

    if den_zero and num_zero:
        return {
            "value": None,
            "status": "both_zero",
            "numerator": num,
            "denominator": den,
        }

    if den_zero:
        return {
            "value": None,
            "status": "undefined_denominator_zero",
            "numerator": num,
            "denominator": den,
        }

    return {
        "value": float(num / den),
        "status": "defined",
        "numerator": num,
        "denominator": den,
    }



def compute_laplacian_metrics(
    gray_original: np.ndarray,
    gray_generated: np.ndarray,
    roi_mask: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """
    Compute Laplacian-based texture energy metrics in ROI.
    """
    lap_original = cv2.Laplacian(gray_original, cv2.CV_32F, ksize=3)
    lap_generated = cv2.Laplacian(gray_generated, cv2.CV_32F, ksize=3)

    roi_original = lap_original[roi_mask]
    roi_generated = lap_generated[roi_mask]

    var_original = float(np.var(roi_original))
    var_generated = float(np.var(roi_generated))
    ratio_detail = compute_safe_ratio_detail(var_generated, var_original, EPSILON)

    metrics = {
        "laplacian_variance_original": var_original,
        "laplacian_variance_generated": var_generated,
        "laplacian_variance_ratio": ratio_detail["value"],
        "laplacian_variance_ratio_status": ratio_detail["status"],
        "laplacian_variance_delta": float(var_generated - var_original),
    }
    return metrics, lap_original, lap_generated



def compute_gradient_magnitude(gray: np.ndarray, operator: str, sobel_ksize: int) -> np.ndarray:
    """
    Compute gradient magnitude map using configured operator.
    """
    op = str(operator).strip().lower()

    if op == "sobel":
        k = ensure_odd_kernel_size(sobel_ksize)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=k)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=k)
    elif op == "scharr":
        grad_x = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
        grad_y = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    else:
        raise ValueError("GRADIENT_OPERATOR is invalid. Allowed: sobel, scharr.")

    return np.sqrt((grad_x * grad_x) + (grad_y * grad_y)).astype(np.float32)



def compute_gradient_metrics(
    gray_original: np.ndarray,
    gray_generated: np.ndarray,
    roi_mask: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """
    Compute gradient magnitude statistics in ROI.
    """
    grad_original = compute_gradient_magnitude(gray_original, GRADIENT_OPERATOR, GRADIENT_SOBEL_KSIZE)
    grad_generated = compute_gradient_magnitude(gray_generated, GRADIENT_OPERATOR, GRADIENT_SOBEL_KSIZE)

    roi_original = grad_original[roi_mask]
    roi_generated = grad_generated[roi_mask]

    mean_original = float(np.mean(roi_original))
    mean_generated = float(np.mean(roi_generated))
    std_original = float(np.std(roi_original))
    std_generated = float(np.std(roi_generated))

    mean_ratio_detail = compute_safe_ratio_detail(mean_generated, mean_original, EPSILON)
    std_ratio_detail = compute_safe_ratio_detail(std_generated, std_original, EPSILON)

    metrics = {
        "gradient_mean_original": mean_original,
        "gradient_mean_generated": mean_generated,
        "gradient_mean_ratio": mean_ratio_detail["value"],
        "gradient_mean_ratio_status": mean_ratio_detail["status"],
        "gradient_std_original": std_original,
        "gradient_std_generated": std_generated,
        "gradient_std_ratio": std_ratio_detail["value"],
        "gradient_std_ratio_status": std_ratio_detail["status"],
    }
    return metrics, grad_original, grad_generated



def compute_highpass_map(gray: np.ndarray, method: str, blur_kernel: int, laplacian_ksize: int) -> np.ndarray:
    """
    Compute one high-pass representation for microtexture comparison.
    """
    method_norm = str(method).strip().lower()

    if method_norm == "blur_subtract":
        kernel = ensure_odd_kernel_size(blur_kernel)
        low_pass = cv2.GaussianBlur(gray, (kernel, kernel), 0)
        return (gray - low_pass).astype(np.float32)

    if method_norm == "laplacian":
        ksize = ensure_odd_kernel_size(laplacian_ksize)
        return cv2.Laplacian(gray, cv2.CV_32F, ksize=ksize)

    raise ValueError("HIGHPASS_METHOD is invalid. Allowed: blur_subtract, laplacian.")



def compute_safe_correlation(vec_a: np.ndarray, vec_b: np.ndarray, epsilon: float) -> Dict[str, Any]:
    """
    Compute correlation with explicit status for degenerate cases.
    """
    eps = max(float(epsilon), 1e-12)
    if vec_a.size != vec_b.size:
        return {
            "value": None,
            "status": "size_mismatch",
            "samples": int(min(vec_a.size, vec_b.size)),
        }

    if vec_a.size < 2:
        return {
            "value": None,
            "status": "insufficient_samples",
            "samples": int(vec_a.size),
        }

    std_a = float(np.std(vec_a))
    std_b = float(np.std(vec_b))
    mean_a = float(np.mean(vec_a))
    mean_b = float(np.mean(vec_b))

    if std_a <= eps and std_b <= eps:
        if abs(mean_a - mean_b) <= eps:
            status = "both_constant_equal"
        else:
            status = "both_constant_shifted"
        return {
            "value": None,
            "status": status,
            "samples": int(vec_a.size),
        }

    if std_a <= eps or std_b <= eps:
        return {
            "value": None,
            "status": "one_constant_low_variance",
            "samples": int(vec_a.size),
        }

    corr = float(np.corrcoef(vec_a, vec_b)[0, 1])
    if not math.isfinite(corr):
        return {
            "value": None,
            "status": "non_finite",
            "samples": int(vec_a.size),
        }

    return {
        "value": corr,
        "status": "defined",
        "samples": int(vec_a.size),
    }



def compute_highpass_similarity_metrics(
    gray_original: np.ndarray,
    gray_generated: np.ndarray,
    roi_mask: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute high-pass similarity metrics in ROI.
    """
    highpass_original = compute_highpass_map(
        gray_original,
        method=HIGHPASS_METHOD,
        blur_kernel=HIGHPASS_BLUR_KERNEL,
        laplacian_ksize=HIGHPASS_LAPLACIAN_KSIZE,
    )
    highpass_generated = compute_highpass_map(
        gray_generated,
        method=HIGHPASS_METHOD,
        blur_kernel=HIGHPASS_BLUR_KERNEL,
        laplacian_ksize=HIGHPASS_LAPLACIAN_KSIZE,
    )

    roi_original = highpass_original[roi_mask].astype(np.float64)
    roi_generated = highpass_generated[roi_mask].astype(np.float64)

    diff = roi_generated - roi_original
    mae = float(np.mean(np.abs(diff)))
    rmse = float(math.sqrt(float(np.mean(diff * diff))))

    corr_detail = compute_safe_correlation(roi_original, roi_generated, EPSILON)

    full_diff_abs_map = np.abs(highpass_generated - highpass_original).astype(np.float32)

    metrics = {
        "highpass_mae": mae,
        "highpass_rmse": rmse,
        "highpass_correlation": corr_detail["value"],
        "highpass_correlation_status": corr_detail["status"],
        "highpass_correlation_samples": corr_detail["samples"],
    }
    return metrics, highpass_original, highpass_generated, full_diff_abs_map



def compute_texture_status(
    laplacian_metrics: Dict[str, Any],
    gradient_metrics: Dict[str, Any],
    highpass_metrics: Dict[str, Any],
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    """
    Compute diagnostic texture status without introducing a composite benchmark score.
    """
    lap_ratio = to_float_or_none(laplacian_metrics.get("laplacian_variance_ratio"))
    grad_ratio = to_float_or_none(gradient_metrics.get("gradient_mean_ratio"))
    highpass_rmse = to_float_or_none(highpass_metrics.get("highpass_rmse"))
    highpass_corr = to_float_or_none(highpass_metrics.get("highpass_correlation"))
    highpass_corr_status = str(highpass_metrics.get("highpass_correlation_status", "")).strip()

    preserved_min = float(thresholds.get("preserved_ratio_min", 0.85))
    preserved_max = float(thresholds.get("preserved_ratio_max", 1.15))
    amplified_min = float(thresholds.get("amplified_ratio_min", 1.25))
    attenuated_max = float(thresholds.get("attenuated_ratio_max", 0.75))
    rmse_preserved_max = float(thresholds.get("preserved_highpass_rmse_max", 18.0))
    corr_preserved_min = float(thresholds.get("preserved_highpass_correlation_min", 0.65))
    corr_unstable_max = float(thresholds.get("unstable_highpass_correlation_max", 0.35))

    if highpass_corr_status != "defined" or highpass_corr is None:
        status = "unstable_or_low_similarity"
        reason = "High-pass correlation is not defined."
    elif lap_ratio is None or grad_ratio is None or highpass_rmse is None:
        status = "unstable_or_low_similarity"
        reason = "One or more mandatory diagnostic metrics are undefined."
    elif highpass_corr <= corr_unstable_max:
        status = "unstable_or_low_similarity"
        reason = "High-pass correlation is below unstable threshold."
    elif (
        preserved_min <= lap_ratio <= preserved_max
        and preserved_min <= grad_ratio <= preserved_max
        and highpass_rmse <= rmse_preserved_max
        and highpass_corr >= corr_preserved_min
    ):
        status = "preserved_like_original"
        reason = "Texture energy, gradients, and high-pass similarity are within preservation thresholds."
    elif lap_ratio >= amplified_min or grad_ratio >= amplified_min:
        status = "amplified_vs_original"
        reason = "Texture energy and/or local gradients are amplified versus original ROI."
    elif lap_ratio <= attenuated_max or grad_ratio <= attenuated_max:
        status = "attenuated_vs_original"
        reason = "Texture energy and/or local gradients are attenuated versus original ROI."
    else:
        status = "unstable_or_low_similarity"
        reason = "Metrics do not satisfy preserved/amplified/attenuated thresholds consistently."

    return {
        "texture_preservation_status": status,
        "status_reason": reason,
        "thresholds_used": {
            "preserved_ratio_min": preserved_min,
            "preserved_ratio_max": preserved_max,
            "amplified_ratio_min": amplified_min,
            "attenuated_ratio_max": attenuated_max,
            "preserved_highpass_rmse_max": rmse_preserved_max,
            "preserved_highpass_correlation_min": corr_preserved_min,
            "unstable_highpass_correlation_max": corr_unstable_max,
        },
    }


# -----------------------------------------------------------------------------
# PREVIEW AND DIAGNOSTIC ARTIFACTS
# -----------------------------------------------------------------------------


def draw_roi_outline(rgb_image: np.ndarray, roi_mask: np.ndarray, color_rgb: Tuple[int, int, int]) -> np.ndarray:
    """
    Draw ROI contour on one RGB image for diagnostics.
    """
    out = rgb_image.copy()
    mask_u8 = (roi_mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    color_bgr = (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0]))
    cv2.drawContours(bgr, contours, -1, color_bgr, 2)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)



def normalize_diverging_map_to_u8(data_f32: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    """
    Normalize signed map to [0,255] using ROI robust scale around zero.
    """
    roi_values = data_f32[roi_mask]
    if roi_values.size == 0:
        return np.zeros_like(data_f32, dtype=np.uint8)

    p95 = float(np.percentile(np.abs(roi_values), 95.0))
    scale = max(p95, float(np.max(np.abs(roi_values))), 1e-6)
    normalized = ((data_f32 / scale) + 1.0) * 127.5
    normalized = np.clip(normalized, 0.0, 255.0).astype(np.uint8)

    out = np.zeros_like(normalized, dtype=np.uint8)
    out[roi_mask] = normalized[roi_mask]
    return out



def normalize_positive_map_to_u8(data_f32: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    """
    Normalize non-negative map to [0,255] using ROI robust upper bound.
    """
    roi_values = data_f32[roi_mask]
    if roi_values.size == 0:
        return np.zeros_like(data_f32, dtype=np.uint8)

    p95 = float(np.percentile(roi_values, 95.0))
    scale = max(p95, float(np.max(roi_values)), 1e-6)
    normalized = np.clip((data_f32 / scale) * 255.0, 0.0, 255.0).astype(np.uint8)

    out = np.zeros_like(normalized, dtype=np.uint8)
    out[roi_mask] = normalized[roi_mask]
    return out



def build_texture_preview(
    original_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    roi_mask: np.ndarray,
    highpass_original: np.ndarray,
    highpass_generated: np.ndarray,
    difference_map_abs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build diagnostic visual artifacts and one composite preview panel.
    """
    original_with_roi = draw_roi_outline(original_rgb, roi_mask, (255, 80, 80))
    generated_with_roi = draw_roi_outline(generated_rgb, roi_mask, (80, 220, 120))

    highpass_original_u8 = normalize_diverging_map_to_u8(highpass_original, roi_mask)
    highpass_generated_u8 = normalize_diverging_map_to_u8(highpass_generated, roi_mask)
    diff_u8 = normalize_positive_map_to_u8(difference_map_abs, roi_mask)

    highpass_original_bgr = cv2.applyColorMap(highpass_original_u8, cv2.COLORMAP_TURBO)
    highpass_generated_bgr = cv2.applyColorMap(highpass_generated_u8, cv2.COLORMAP_TURBO)
    diff_bgr = cv2.applyColorMap(diff_u8, cv2.COLORMAP_INFERNO)

    tile_a = cv2.cvtColor(original_with_roi, cv2.COLOR_RGB2BGR)
    tile_b = cv2.cvtColor(generated_with_roi, cv2.COLOR_RGB2BGR)
    tile_c = highpass_original_bgr
    tile_d = diff_bgr

    h, w = tile_a.shape[:2]
    tile_b = cv2.resize(tile_b, (w, h), interpolation=cv2.INTER_AREA)
    tile_c = cv2.resize(tile_c, (w, h), interpolation=cv2.INTER_AREA)
    tile_d = cv2.resize(tile_d, (w, h), interpolation=cv2.INTER_AREA)

    cv2.putText(tile_a, "Original + ROI", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(tile_b, "Generated + ROI", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(tile_c, "High-pass Original", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(tile_d, "High-pass Difference", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    top = cv2.hconcat([tile_a, tile_b])
    bottom = cv2.hconcat([tile_c, tile_d])
    preview_bgr = cv2.vconcat([top, bottom])

    return preview_bgr, highpass_original_bgr, highpass_generated_bgr, diff_bgr


# -----------------------------------------------------------------------------
# SINGLE REPORT COMPUTATION
# -----------------------------------------------------------------------------


def export_single_report(
    scene_id: str,
    dataset_unit_name: str,
    dataset_unit_dir: Path,
    metric_regions_dir: Path,
    generated_image_path: Path,
    output_dir: Path,
    input_rgb_path: Path,
    input_mask_edit_metric_path: Path,
    input_metric_validation_json_path: Path,
    region_meta: Dict[str, Any],
    contract: Dict[str, Any],
    contract_ok: bool,
    contract_messages: List[str],
    original_rgb: np.ndarray,
    edit_mask_metric: np.ndarray,
    roi_pixels: int,
    expected_edit_pixels: int,
) -> Dict[str, Any]:
    """
    Compute metrics and export artifacts for one generated image.
    """
    output_metrics_json_path = output_dir / OUTPUT_TEXTURE_METRICS_JSON_PATH.name
    output_texture_preview_path = output_dir / OUTPUT_TEXTURE_PREVIEW_PATH.name
    output_texture_highpass_original_path = output_dir / OUTPUT_TEXTURE_HIGHPASS_ORIGINAL_PATH.name
    output_texture_highpass_generated_path = output_dir / OUTPUT_TEXTURE_HIGHPASS_GENERATED_PATH.name
    output_texture_difference_map_path = output_dir / OUTPUT_TEXTURE_DIFFERENCE_MAP_PATH.name

    run_context, run_context_warnings = collect_generated_image_run_metadata(generated_image_path)
    source_kind = str(run_context.get("source_kind", ""))
    is_api_source = source_kind in {"runs_openai", "runs_gemini", "benchmark_gemini"}

    _, generated_rgb = load_original_and_generated_images(input_rgb_path, generated_image_path)

    dim_ok, dim_messages = validate_dimensions(original_rgb, generated_rgb, edit_mask_metric)
    resize_applied = False
    if not dim_ok:
        h, w = original_rgb.shape[:2]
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

    gray_original = rgb_to_texture_gray_f32(original_rgb, TEXTURE_GRAY_MODE)
    gray_generated = rgb_to_texture_gray_f32(generated_rgb, TEXTURE_GRAY_MODE)

    if ENABLE_LOCAL_NORMALIZATION:
        kernel = ensure_odd_kernel_size(LOCAL_NORMALIZATION_BLUR_KERNEL)
        gray_original = apply_local_normalization(gray_original, kernel, LOCAL_NORMALIZATION_EPSILON)
        gray_generated = apply_local_normalization(gray_generated, kernel, LOCAL_NORMALIZATION_EPSILON)

    texture_energy_metrics, lap_original, lap_generated = compute_laplacian_metrics(
        gray_original=gray_original,
        gray_generated=gray_generated,
        roi_mask=edit_mask_metric,
    )

    gradient_metrics, grad_original, grad_generated = compute_gradient_metrics(
        gray_original=gray_original,
        gray_generated=gray_generated,
        roi_mask=edit_mask_metric,
    )

    highpass_similarity_metrics, highpass_original, highpass_generated, highpass_difference_abs = (
        compute_highpass_similarity_metrics(
            gray_original=gray_original,
            gray_generated=gray_generated,
            roi_mask=edit_mask_metric,
        )
    )

    diagnostic_texture_interpretation = compute_texture_status(
        laplacian_metrics=texture_energy_metrics,
        gradient_metrics=gradient_metrics,
        highpass_metrics=highpass_similarity_metrics,
        thresholds=STATUS_THRESHOLDS,
    )

    preview_bgr, highpass_original_bgr, highpass_generated_bgr, diff_bgr = build_texture_preview(
        original_rgb=original_rgb,
        generated_rgb=generated_rgb,
        roi_mask=edit_mask_metric,
        highpass_original=highpass_original,
        highpass_generated=highpass_generated,
        difference_map_abs=highpass_difference_abs,
    )

    ensure_dir(output_dir)
    saved_files: List[str] = []

    if SAVE_TEXTURE_PREVIEW:
        imwrite_unicode(output_texture_preview_path, preview_bgr)
        saved_files.append(to_posix(output_texture_preview_path))

    if SAVE_TEXTURE_HIGHPASS_ORIGINAL:
        imwrite_unicode(output_texture_highpass_original_path, highpass_original_bgr)
        saved_files.append(to_posix(output_texture_highpass_original_path))

    if SAVE_TEXTURE_HIGHPASS_GENERATED:
        imwrite_unicode(output_texture_highpass_generated_path, highpass_generated_bgr)
        saved_files.append(to_posix(output_texture_highpass_generated_path))

    if SAVE_TEXTURE_DIFFERENCE_MAP:
        imwrite_unicode(output_texture_difference_map_path, diff_bgr)
        saved_files.append(to_posix(output_texture_difference_map_path))

    edit_pixel_count_match = expected_edit_pixels == roi_pixels

    warnings: List[str] = []
    if not contract.get("validation_passed", False):
        warnings.append("13a validation_passed is False.")
    if not contract.get("png_export_consistency", False):
        warnings.append("13a png_export_consistency is False.")
    if not edit_pixel_count_match:
        warnings.append(
            "Edit ROI pixel count differs from 13a final_stats edit_pixels. "
            f"png={roi_pixels}, final_stats={expected_edit_pixels}"
        )
    if resize_applied:
        if is_api_source and not ALLOW_RESIZE_IF_NEEDED:
            warnings.append("Resize applied automatically for API source with dimension mismatch.")
        else:
            warnings.append("Resize applied to generated image due to dimension mismatch.")

    corr_status = str(highpass_similarity_metrics.get("highpass_correlation_status", "")).strip()
    if corr_status != "defined":
        warnings.append(
            "High-pass correlation is not numerically defined for this sample. "
            f"status={corr_status}"
        )

    warnings.extend(run_context_warnings)

    method_notes = {
        "m6_definition": (
            "M6 evaluates microstructural surface consistency in edit ROI relative to the original ROI."
        ),
        "roi_source_note": "ROI is mask_edit_metric exported by 13a.",
        "target_reference_note": "M6 is original-relative and not target-relative.",
        "texture_preprocessing_note": (
            "Texture metrics are computed on grayscale/luminance representation with optional local normalization."
        ),
        "highpass_note": "High-pass representation is computed by configured method and compared in ROI.",
    }

    canonical_metadata = metrics_cfg.build_canonical_metric_metadata(
        dataset_unit_name=dataset_unit_name,
        generated_image_path=generated_image_path,
        generated_image_name=generated_image_path.name,
        scene_id=str(region_meta.get("scene_id", scene_id)),
        camera_id=str(region_meta.get("camera_id", "")),
        task_id=str(region_meta.get("task_id", "")),
        mode=str(region_meta.get("mode", "")),
        run_metadata_context=run_context,
        explicit_fields={
            "source_generated_image_path": to_posix(generated_image_path),
        },
        auto_resolve_target_traceability=True,
        use_run_manifest_for_target=metrics_cfg.USE_RUN_MANIFEST_FOR_TARGET,
        use_color_dictionary=metrics_cfg.USE_COLOR_DICTIONARY,
        color_dictionary_path=metrics_cfg.INPUT_COLOR_DICTIONARY_JSON_PATH,
    )

    validation_messages: List[str] = []
    validation_messages.extend(contract_messages)
    validation_messages.extend(dim_messages)

    report: Dict[str, Any] = {
        "dataset_unit_name": dataset_unit_name,
        "generated_image_name": generated_image_path.name,
        "metric_regions_dir_name": metric_regions_dir.name,
        "scene_id": str(region_meta.get("scene_id", scene_id)),
        "camera_id": str(region_meta.get("camera_id", "")),
        "task_id": str(region_meta.get("task_id", "")),
        "mode": str(region_meta.get("mode", "")),
        "width": int(original_rgb.shape[1]),
        "height": int(original_rgb.shape[0]),
        "inputs": {
            "INPUT_DATASET_UNIT_DIR": to_posix(dataset_unit_dir),
            "INPUT_METRIC_REGIONS_DIR": to_posix(metric_regions_dir),
            "INPUT_RGB_PATH": to_posix(input_rgb_path),
            "INPUT_MASK_EDIT_METRIC_PATH": to_posix(input_mask_edit_metric_path),
            "INPUT_METRIC_VALIDATION_JSON_PATH": to_posix(input_metric_validation_json_path),
            "INPUT_GENERATED_IMAGE_PATH": to_posix(generated_image_path),
            "RUN_MANIFEST_PATH": str(run_context.get("run_manifest_path", "")),
        },
        "outputs": {
            "OUTPUT_DIR": to_posix(output_dir),
            "OUTPUT_TEXTURE_METRICS_JSON_PATH": to_posix(output_metrics_json_path),
            "OUTPUT_TEXTURE_PREVIEW_PATH": to_posix(output_texture_preview_path),
            "OUTPUT_TEXTURE_HIGHPASS_ORIGINAL_PATH": to_posix(output_texture_highpass_original_path),
            "OUTPUT_TEXTURE_HIGHPASS_GENERATED_PATH": to_posix(output_texture_highpass_generated_path),
            "OUTPUT_TEXTURE_DIFFERENCE_MAP_PATH": to_posix(output_texture_difference_map_path),
        },
        "parameters": {
            "MASK_BIN_THRESHOLD": int(MASK_BIN_THRESHOLD),
            "ALLOW_RESIZE_IF_NEEDED": bool(ALLOW_RESIZE_IF_NEEDED),
            "AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH": bool(
                AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH
            ),
            "RESIZE_MODE": str(RESIZE_MODE),
            "TEXTURE_GRAY_MODE": str(TEXTURE_GRAY_MODE),
            "ENABLE_LOCAL_NORMALIZATION": bool(ENABLE_LOCAL_NORMALIZATION),
            "LOCAL_NORMALIZATION_BLUR_KERNEL": int(ensure_odd_kernel_size(LOCAL_NORMALIZATION_BLUR_KERNEL)),
            "LOCAL_NORMALIZATION_EPSILON": float(LOCAL_NORMALIZATION_EPSILON),
            "HIGHPASS_METHOD": str(HIGHPASS_METHOD),
            "HIGHPASS_BLUR_KERNEL": int(ensure_odd_kernel_size(HIGHPASS_BLUR_KERNEL)),
            "HIGHPASS_LAPLACIAN_KSIZE": int(ensure_odd_kernel_size(HIGHPASS_LAPLACIAN_KSIZE)),
            "GRADIENT_OPERATOR": str(GRADIENT_OPERATOR),
            "GRADIENT_SOBEL_KSIZE": int(ensure_odd_kernel_size(GRADIENT_SOBEL_KSIZE)),
            "STATUS_THRESHOLDS": STATUS_THRESHOLDS,
            "SAVE_TEXTURE_PREVIEW": bool(SAVE_TEXTURE_PREVIEW),
            "SAVE_TEXTURE_HIGHPASS_ORIGINAL": bool(SAVE_TEXTURE_HIGHPASS_ORIGINAL),
            "SAVE_TEXTURE_HIGHPASS_GENERATED": bool(SAVE_TEXTURE_HIGHPASS_GENERATED),
            "SAVE_TEXTURE_DIFFERENCE_MAP": bool(SAVE_TEXTURE_DIFFERENCE_MAP),
            "resize_applied": bool(resize_applied),
        },
        "region_contract_from_13a": contract,
        "roi_info": {
            "roi_name": "mask_edit_metric",
            "roi_pixels_from_mask": int(roi_pixels),
            "roi_pixels_from_13a_final_stats_edit_pixels": int(expected_edit_pixels),
            "edit_pixel_count_match": bool(edit_pixel_count_match),
            "texture_reference": "original_relative",
            "texture_gray_mode": str(TEXTURE_GRAY_MODE),
            "local_normalization_enabled": bool(ENABLE_LOCAL_NORMALIZATION),
        },
        "texture_energy_metrics": texture_energy_metrics,
        "gradient_metrics": gradient_metrics,
        "highpass_similarity_metrics": highpass_similarity_metrics,
        "diagnostic_texture_interpretation": diagnostic_texture_interpretation,
        "method_notes": method_notes,
        "run_context": run_context,
        metrics_cfg.CANONICAL_METADATA_BLOCK_NAME: canonical_metadata,
        "validation_passed": bool(contract_ok),
        "validation_messages": validation_messages,
        "warnings": warnings,
        "saved_files": saved_files + [to_posix(output_metrics_json_path)],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    if any_nan_or_inf(report):
        raise ValueError("NaN or Inf detected in final surface texture report.")

    write_json(output_metrics_json_path, report)
    return report


# -----------------------------------------------------------------------------
# ARGUMENTS
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """
    Parse optional CLI overrides for reusable execution.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compute M6 surface texture consistency metrics in edit ROI using 13a metric regions. "
            "This module compares generated ROI microtexture against original ROI."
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

    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------


def main() -> None:
    """
    Run M6 texture metrics for one dataset unit and one or many generated images.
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

    input_rgb_path = dataset_unit_dir / "rgb.png"
    input_mask_edit_metric_path = metric_regions_dir / "mask_edit_metric.png"
    input_metric_validation_json_path = metric_regions_dir / "metric_regions_validation.json"

    validate_required_files(
        {
            "INPUT_RGB_PATH": input_rgb_path,
            "INPUT_MASK_EDIT_METRIC_PATH": input_mask_edit_metric_path,
            "INPUT_METRIC_VALIDATION_JSON_PATH": input_metric_validation_json_path,
        }
    )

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
    edit_mask_metric = load_edit_mask(input_mask_edit_metric_path, MASK_BIN_THRESHOLD)
    roi_pixels = int(np.count_nonzero(edit_mask_metric))
    if roi_pixels <= 0:
        raise ValueError("Edit ROI is empty. Surface texture metrics cannot be computed.")

    final_stats = contract.get("final_stats", {})
    expected_edit_pixels = int(final_stats.get("edit_pixels", roi_pixels))
    edit_pixel_count_match = expected_edit_pixels == roi_pixels
    if not edit_pixel_count_match and FAIL_IF_EDIT_PIXEL_COUNT_MISMATCH:
        raise ValueError(
            "Edit ROI pixel count mismatch between mask_edit_metric PNG and 13a final_stats. "
            f"png={roi_pixels}, final_stats={expected_edit_pixels}"
        )

    reports: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    for index, generated_image_path in enumerate(generated_image_paths, start=1):
        output_dir = resolve_output_dir(
            dataset_unit_name=active_dataset_unit_name,
            generated_image_path=generated_image_path,
            cli_output_dir=args.output_dir,
            multiple_images=multiple_images,
        )

        try:
            validate_required_files({"INPUT_GENERATED_IMAGE_PATH": generated_image_path})
            report = export_single_report(
                scene_id=scene_id,
                dataset_unit_name=active_dataset_unit_name,
                dataset_unit_dir=dataset_unit_dir,
                metric_regions_dir=metric_regions_dir,
                generated_image_path=generated_image_path,
                output_dir=output_dir,
                input_rgb_path=input_rgb_path,
                input_mask_edit_metric_path=input_mask_edit_metric_path,
                input_metric_validation_json_path=input_metric_validation_json_path,
                region_meta=region_meta,
                contract=contract,
                contract_ok=contract_ok,
                contract_messages=contract_messages,
                original_rgb=original_rgb,
                edit_mask_metric=edit_mask_metric,
                roi_pixels=roi_pixels,
                expected_edit_pixels=expected_edit_pixels,
            )
            reports.append(report)
            print(
                f"[{index}/{len(generated_image_paths)}] "
                f"{generated_image_path.name} -> validation={report['validation_passed']}"
            )
        except Exception as exc:
            failures.append(
                {
                    "generated_image_path": to_posix(generated_image_path),
                    "error": str(exc),
                }
            )
            print(f"[{index}/{len(generated_image_paths)}] {generated_image_path.name} -> error: {exc}")
            if not CONTINUE_BATCH_ON_IMAGE_ERROR:
                raise

    if not reports:
        raise RuntimeError(
            "No generated image was processed successfully. "
            "Check generated image input paths, dimensions, and validation parameters."
        )

    if multiple_images and SAVE_BATCH_SUMMARY_JSON:
        batch_summary_path = resolve_batch_summary_output_path(
            dataset_unit_name=active_dataset_unit_name,
            reference_generated_image_path=generated_image_paths[0],
            cli_output_dir=args.output_dir,
        )
        batch_summary = {
            "dataset_unit_name": active_dataset_unit_name,
            "scene_id": str(region_meta.get("scene_id", scene_id)),
            "input_generated_images_count": int(len(generated_image_paths)),
            "processed_success_count": int(len(reports)),
            "failed_count": int(len(failures)),
            "generated_images_processed": [
                to_posix(resolve_project_path(Path(r["inputs"]["INPUT_GENERATED_IMAGE_PATH"])))
                for r in reports
            ],
            "failed_images": failures,
            "report_json_paths": [str(r["outputs"]["OUTPUT_TEXTURE_METRICS_JSON_PATH"]) for r in reports],
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }
        write_json(batch_summary_path, batch_summary)
        print(f"Batch summary JSON: {batch_summary_path}")

    print("Surface texture metrics computation completed.")
    print(f"Dataset unit: {dataset_unit_dir}")
    print(f"Input images selected: {len(generated_image_paths)}")
    print(f"Successful reports: {len(reports)}")
    print(f"Failed reports: {len(failures)}")


if __name__ == "__main__":
    main()
