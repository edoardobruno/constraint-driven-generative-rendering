"""
Script: 13a_prepare_metric_regions.py

Purpose
- Prepare metric-ready regions from an already generated dataset unit.
- Reuse existing dataset masks instead of reconstructing them.
- Validate region coherence before downstream metric computation.

Methodological role
- This script is the entry point of the metric pipeline.
- It loads rgb, mask_edit, mask_border, and mask_protect from dataset_v1.
- It normalizes masks into robust binary metric regions.
- It writes validation artifacts for subsequent scripts in the 13_* series.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import metrics_config as metrics_cfg

try:
    from pipeline_config import OUTPUT_DATASET_V1_DIR as PIPELINE_OUTPUT_DATASET_V1_DIR
except Exception:
    PIPELINE_OUTPUT_DATASET_V1_DIR = Path("output")

try:
    from pipeline_config import RENDER_ID as PIPELINE_RENDER_ID
except Exception:
    PIPELINE_RENDER_ID = ""


# -----------------------------------------------------------------------------
# GENERIC PROJECT CONTEXT
# -----------------------------------------------------------------------------

PROJECT_ROOT = metrics_cfg.PROJECT_ROOT


def resolve_project_path(path_value: Path) -> Path:
    """
    Resolve a path against project root if it is relative.

    This helper keeps configuration portable across execution contexts.
    """
    return metrics_cfg.resolve_project_path(path_value)


def discover_dataset_unit_candidates(root_dir: Path) -> List[Path]:
    """
    Discover candidate dataset units by required file presence.

    The search criterion avoids scene-specific assumptions and supports
    multi-scene reuse with the same dataset naming convention.
    """
    if not root_dir.is_dir():
        return []

    required_names = {"rgb.png", "mask_edit.png", "mask_border.png", "mask_protect.png"}
    candidates: List[Path] = []

    for edit_path in root_dir.rglob("mask_edit.png"):
        dataset_unit = edit_path.parent
        if not dataset_unit.is_dir():
            continue
        has_required = all((dataset_unit / name).is_file() for name in required_names)
        if has_required:
            candidates.append(dataset_unit)

    return sorted(set(candidates))


PIPELINE_DATASET_ROOT = resolve_project_path(Path(PIPELINE_OUTPUT_DATASET_V1_DIR))
_DATASET_UNIT_CANDIDATES = discover_dataset_unit_candidates(PIPELINE_DATASET_ROOT)

DEFAULT_DATASET_UNIT = (
    _DATASET_UNIT_CANDIDATES[0]
    if _DATASET_UNIT_CANDIDATES
    else PIPELINE_DATASET_ROOT / "dataset_unit_missing"
)


def scene_dataset_v1_dir(scene_id: str) -> Path:
    """
    Build dataset_v1 directory path for a scene id.
    """
    return PROJECT_ROOT / "output" / f"{scene_id}_out" / metrics_cfg.DATASET_VERSION_DIRNAME


def derive_scene_output_dir_from_dataset_unit_dir(input_dataset_dir: Path) -> Path:
    """
    Derive the scene output directory from a dataset unit path.

    Expected canonical layout:
    output/<scene>_out/dataset_v1/<dataset_unit_name>
    """
    return metrics_cfg.derive_scene_output_dir_from_dataset_unit_dir(input_dataset_dir)


def resolve_input_dataset_dir_from_selection(
    scene_id: str,
    dataset_unit_name: str,
    input_dataset_dir_override: Path | None,
) -> Path:
    """
    Resolve dataset unit directory from explicit selection parameters.

    Resolution order:
    1. input_dataset_dir_override, if provided.
    2. scene_id + dataset_unit_name, if both provided.
    3. scene_id only, first valid dataset unit inside scene dataset_v1.
    4. dataset_unit_name only, unique match across discovered candidates.
    5. automatic fallback to first discovered dataset unit.
    """
    if input_dataset_dir_override is not None:
        return resolve_project_path(input_dataset_dir_override)

    scene_id_clean = scene_id.strip()
    dataset_unit_name_clean = dataset_unit_name.strip()

    if scene_id_clean and dataset_unit_name_clean:
        return metrics_cfg.resolve_dataset_unit_dir(
            scene_id=scene_id_clean,
            dataset_unit_name=dataset_unit_name_clean,
            input_dataset_unit_dir=None,
        )

    if scene_id_clean and not dataset_unit_name_clean:
        scene_root = scene_dataset_v1_dir(scene_id_clean)
        scene_candidates = discover_dataset_unit_candidates(scene_root)
        if scene_candidates:
            return scene_candidates[0]
        return scene_root / "dataset_unit_missing"

    if dataset_unit_name_clean and not scene_id_clean:
        return metrics_cfg.resolve_dataset_unit_dir(
            scene_id=metrics_cfg.SCENE_ID,
            dataset_unit_name=dataset_unit_name_clean,
            input_dataset_unit_dir=None,
        )

    return metrics_cfg.resolve_dataset_unit_dir(
        scene_id=metrics_cfg.SCENE_ID,
        dataset_unit_name=metrics_cfg.DATASET_UNIT_NAME,
        input_dataset_unit_dir=None,
    )


# -----------------------------------------------------------------------------
# INPUT AND OUTPUT CONFIGURATION
# -----------------------------------------------------------------------------

# Input dataset unit.
# The unit must contain at least:
# - rgb.png
# - mask_edit.png
# - mask_border.png
# - mask_protect.png
# These selectors support multi-scene and multi-mask dataset units.
#
# SELECTION CONFIGURATION (SET HERE)
# 1) Manual scene id. Example: "render_01"
#    This field is required unless INPUT_DATASET_DIR_OVERRIDE is provided.
SCENE_ID = metrics_cfg.SCENE_ID
#
# 2) Manual dataset unit name. Example:
#    "render_01__cam_01__material_walls_v1__layer"
#    This field is required unless INPUT_DATASET_DIR_OVERRIDE is provided.
DATASET_UNIT_NAME = metrics_cfg.DATASET_UNIT_NAME
#
# 3) Explicit input dataset unit directory override.
#    If not None, this has highest priority and bypasses scene+name selection.
INPUT_DATASET_DIR_OVERRIDE = None
#
# 4) Fallback behavior for scene selection.
#    If True and SCENE_ID is empty, RENDER_ID from pipeline_config.py is used.
USE_PIPELINE_RENDER_ID_FALLBACK = False

DEFAULT_SELECTION_SCENE_ID = (
    SCENE_ID.strip()
    if SCENE_ID.strip()
    else (PIPELINE_RENDER_ID if USE_PIPELINE_RENDER_ID_FALLBACK else "")
)

INPUT_DATASET_DIR = resolve_input_dataset_dir_from_selection(
    scene_id=DEFAULT_SELECTION_SCENE_ID,
    dataset_unit_name=DATASET_UNIT_NAME,
    input_dataset_dir_override=INPUT_DATASET_DIR_OVERRIDE,
)

# Explicit input paths required by the metric preparation step.
INPUT_RGB_PATH = INPUT_DATASET_DIR / "rgb.png"
INPUT_MASK_EDIT_PATH = INPUT_DATASET_DIR / "mask_edit.png"
INPUT_MASK_BORDER_PATH = INPUT_DATASET_DIR / "mask_border.png"
INPUT_MASK_PROTECT_PATH = INPUT_DATASET_DIR / "mask_protect.png"

# Output root and dataset-unit-specific output directory.
# Default behavior stores metric regions inside the scene folder:
# output/<scene>_out/metrics/metrics_regions_v1/<dataset_unit_name>
OUTPUT_ROOT_DIR = (
    derive_scene_output_dir_from_dataset_unit_dir(INPUT_DATASET_DIR)
    / metrics_cfg.METRICS_REGIONS_VERSION_DIRNAME
)
OUTPUT_DIR = OUTPUT_ROOT_DIR / metrics_cfg.resolve_metrics_dataset_unit_dirname(
    metrics_cfg.resolve_dataset_unit_identity(
        dataset_unit_dir=INPUT_DATASET_DIR,
        preferred_dataset_unit_name=DATASET_UNIT_NAME,
    )
)

# Output artifacts.
OUTPUT_MASK_EDIT_METRIC_PATH = OUTPUT_DIR / "mask_edit_metric.png"
OUTPUT_MASK_BORDER_METRIC_PATH = OUTPUT_DIR / "mask_border_metric.png"
OUTPUT_MASK_PROTECT_METRIC_PATH = OUTPUT_DIR / "mask_protect_metric.png"
OUTPUT_OVERLAY_ALL_REGIONS_PATH = OUTPUT_DIR / "overlay_all_regions.png"
OUTPUT_VALIDATION_JSON_PATH = OUTPUT_DIR / "metric_regions_validation.json"

# Processing parameters.
MASK_BIN_THRESHOLD = metrics_cfg.MASK_BIN_THRESHOLD

# Border usage policy:
# True means the border mask from dataset is treated as authoritative.
# False keeps the same loading/binarization path but marks this choice in metadata.
TREAT_BORDER_AS_FINAL_MASK = True

# Output toggles.
SAVE_NORMALIZED_MASK_COPIES = True
SAVE_OVERLAY = True

# Export encoding policy for metric masks.
# "soft_support":
# - Keeps original grayscale values from dataset masks within final metric support.
# - Preserves soft-edge quality produced upstream in 05a.
# "binary":
# - Exports strict 0/255 masks from final metric boolean regions.
EXPORT_METRIC_MASK_ENCODING = "soft_support"  # Allowed: "soft_support", "binary"

# Region normalization policy for metric usage.
# When enabled, metric regions are made disjoint by deterministic precedence.
ENFORCE_DISJOINT_METRIC_REGIONS = True
REMOVE_BORDER_FROM_EDIT = True
REMOVE_BORDER_FROM_PROTECT = True
EDIT_PRIORITY_OVER_PROTECT = True

# Validation tolerance for residual overlaps.
# Effective tolerance is max(pixel tolerance, ratio-based tolerance).
MAX_RESIDUAL_OVERLAP_PIXELS = 0
MAX_RESIDUAL_OVERLAP_RATIO = 0.0

# Optional strictness for empty regions.
RAISE_IF_EDIT_MASK_EMPTY = True

# Overlay visualization parameters.
OVERLAY_ALPHA_EDIT = 0.45
OVERLAY_ALPHA_BORDER = 0.45
OVERLAY_ALPHA_PROTECT = 0.40
OVERLAY_COLOR_EDIT_BGR = (0, 0, 255)      # Red
OVERLAY_COLOR_BORDER_BGR = (0, 255, 255)  # Yellow
OVERLAY_COLOR_PROTECT_BGR = (255, 0, 0)   # Blue


# -----------------------------------------------------------------------------
# I/O VALIDATION
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """
    Parse optional CLI arguments for dataset selection.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Prepare metric regions from an existing dataset unit. "
            "Selection can be driven by scene_id + dataset_unit_name "
            "or by an explicit input_dataset_dir."
        )
    )
    parser.add_argument(
        "--scene-id",
        default=DEFAULT_SELECTION_SCENE_ID,
        help="Scene identifier, for example render_06.",
    )
    parser.add_argument(
        "--dataset-unit-name",
        default=DATASET_UNIT_NAME,
        help=(
            "Dataset unit folder name, for example "
            "render_06__cam_01__material_walls_v1__layer."
        ),
    )
    parser.add_argument(
        "--input-dataset-dir",
        type=Path,
        default=INPUT_DATASET_DIR_OVERRIDE,
        help="Explicit dataset unit directory. Overrides scene-id and dataset-unit-name.",
    )
    parser.add_argument(
        "--output-root-dir",
        type=Path,
        default=None,
        help=(
            "Root directory where metric outputs will be stored. "
            "If omitted, default is output/<scene>_out/metrics/metrics_regions_v1."
        ),
    )
    return parser.parse_args()


def collect_input_paths(input_dataset_dir: Path) -> Dict[str, Path]:
    """
    Collect all required input files in a named mapping.
    """
    return {
        "rgb": input_dataset_dir / "rgb.png",
        "mask_edit": input_dataset_dir / "mask_edit.png",
        "mask_border": input_dataset_dir / "mask_border.png",
        "mask_protect": input_dataset_dir / "mask_protect.png",
    }


def validate_required_input_files(paths_map: Dict[str, Path]) -> None:
    """
    Verify that all required input files exist.

    A missing file indicates an incomplete dataset unit and is treated
    as a hard error because metric evaluation cannot proceed reliably.
    """
    missing = [f"{name}: {path}" for name, path in paths_map.items() if not path.is_file()]
    if missing:
        missing_text = "\n".join(missing)
        raise FileNotFoundError(
            "Required input files are missing. "
            "Metric region preparation cannot proceed.\n"
            f"{missing_text}"
        )


# -----------------------------------------------------------------------------
# IMAGE LOADING AND BINARY NORMALIZATION
# -----------------------------------------------------------------------------

def load_color_image_bgr(path: Path) -> np.ndarray:
    """
    Load a color image in BGR format using OpenCV.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Color image cannot be read: {path}")
    return image


def load_mask_gray_u8(path: Path) -> np.ndarray:
    """
    Load a mask as grayscale uint8.

    The function accepts grayscale, RGB, or RGBA PNG and always returns
    a 2D uint8 array to simplify subsequent binary logic.
    """
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Mask image cannot be read: {path}")

    if raw.ndim == 2:
        gray = raw
    elif raw.ndim == 3 and raw.shape[2] == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    elif raw.ndim == 3 and raw.shape[2] == 4:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(
            f"Unsupported mask format for {path}. "
            f"Received shape: {raw.shape}"
        )

    return gray.astype(np.uint8, copy=False)


def validate_image_dimensions(
    rgb_bgr: np.ndarray,
    mask_edit_gray: np.ndarray,
    mask_border_gray: np.ndarray,
    mask_protect_gray: np.ndarray,
) -> Tuple[int, int]:
    """
    Ensure that RGB and all masks share the same width and height.

    Dimension mismatch is a hard error because region-wise metrics require
    pixel-level correspondence.
    """
    rgb_height, rgb_width = rgb_bgr.shape[:2]
    expected_shape = (rgb_height, rgb_width)

    shape_map = {
        "mask_edit": mask_edit_gray.shape,
        "mask_border": mask_border_gray.shape,
        "mask_protect": mask_protect_gray.shape,
    }

    invalid = [f"{name}: {shape}" for name, shape in shape_map.items() if shape != expected_shape]
    if invalid:
        invalid_text = "\n".join(invalid)
        raise ValueError(
            "Dimension mismatch detected between rgb and masks.\n"
            f"rgb: {expected_shape}\n"
            f"{invalid_text}"
        )

    return rgb_width, rgb_height


def binarize_mask(mask_gray_u8: np.ndarray, threshold: int) -> np.ndarray:
    """
    Convert grayscale mask to binary bool array using strict thresholding.

    Threshold rule:
    - pixel > threshold  -> True (active)
    - pixel <= threshold -> False (inactive)
    """
    if threshold < 0 or threshold > 255:
        raise ValueError(f"MASK_BIN_THRESHOLD must be in [0, 255]. Received: {threshold}")
    return mask_gray_u8 > threshold


def prepare_metric_masks(
    mask_edit_gray: np.ndarray,
    mask_border_gray: np.ndarray,
    mask_protect_gray: np.ndarray,
    threshold: int,
    treat_border_as_final_mask: bool,
) -> Dict[str, np.ndarray]:
    """
    Build metric-ready binary regions from dataset masks.

    The script does not rebuild border geometry. It only binarizes the
    existing dataset border mask and keeps provenance explicit.
    """
    edit_metric = binarize_mask(mask_edit_gray, threshold)
    border_metric = binarize_mask(mask_border_gray, threshold)
    protect_metric = binarize_mask(mask_protect_gray, threshold)

    if treat_border_as_final_mask:
        border_metric_final = border_metric
    else:
        # The same mask is retained intentionally to avoid hidden geometric changes.
        # Downstream scripts can still inspect validation messages and overlap metrics.
        border_metric_final = border_metric.copy()

    return {
        "mask_edit_metric": edit_metric,
        "mask_border_metric": border_metric_final,
        "mask_protect_metric": protect_metric,
    }


def normalize_metric_regions_for_disjoint_use(
    mask_edit_raw: np.ndarray,
    mask_border_raw: np.ndarray,
    mask_protect_raw: np.ndarray,
    enforce_disjoint_metric_regions: bool,
    remove_border_from_edit: bool,
    remove_border_from_protect: bool,
    edit_priority_over_protect: bool,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """
    Normalize raw metric masks into disjoint regions for stable metric computation.

    The normalization is deterministic and does not reconstruct region geometry.
    It only resolves overlaps by precedence rules.
    """
    edit = mask_edit_raw.copy()
    border = mask_border_raw.copy()
    protect = mask_protect_raw.copy()

    if not enforce_disjoint_metric_regions:
        return (
            {
                "mask_edit_metric": edit,
                "mask_border_metric": border,
                "mask_protect_metric": protect,
            },
            {
                "removed_from_edit_by_border": 0,
                "removed_from_protect_by_border": 0,
                "removed_from_edit_by_protect": 0,
                "removed_from_protect_by_edit": 0,
            },
        )

    removed_from_edit_by_border = 0
    removed_from_protect_by_border = 0
    removed_from_edit_by_protect = 0
    removed_from_protect_by_edit = 0

    if remove_border_from_edit:
        removed_from_edit_by_border = count_active(edit & border)
        edit = edit & (~border)

    if remove_border_from_protect:
        removed_from_protect_by_border = count_active(protect & border)
        protect = protect & (~border)

    if edit_priority_over_protect:
        removed_from_protect_by_edit = count_active(protect & edit)
        protect = protect & (~edit)
    else:
        removed_from_edit_by_protect = count_active(edit & protect)
        edit = edit & (~protect)

    return (
        {
            "mask_edit_metric": edit,
            "mask_border_metric": border,
            "mask_protect_metric": protect,
        },
        {
            "removed_from_edit_by_border": removed_from_edit_by_border,
            "removed_from_protect_by_border": removed_from_protect_by_border,
            "removed_from_edit_by_protect": removed_from_edit_by_protect,
            "removed_from_protect_by_edit": removed_from_protect_by_edit,
        },
    )


# -----------------------------------------------------------------------------
# METRIC STATISTICS AND LOGICAL VALIDATION
# -----------------------------------------------------------------------------

def count_active(mask_bool: np.ndarray) -> int:
    """
    Count active pixels in a binary mask.
    """
    return int(np.count_nonzero(mask_bool))


def compute_region_statistics(
    width: int,
    height: int,
    mask_edit_metric: np.ndarray,
    mask_border_metric: np.ndarray,
    mask_protect_metric: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute pixel counts, ratios, overlaps, and frame coverage diagnostics.
    """
    total_pixels = int(width * height)

    edit_pixels = count_active(mask_edit_metric)
    border_pixels = count_active(mask_border_metric)
    protect_pixels = count_active(mask_protect_metric)

    overlap_edit_border_pixels = count_active(mask_edit_metric & mask_border_metric)
    overlap_edit_protect_pixels = count_active(mask_edit_metric & mask_protect_metric)
    overlap_border_protect_pixels = count_active(mask_border_metric & mask_protect_metric)

    assigned_pixels = count_active(mask_edit_metric | mask_border_metric | mask_protect_metric)
    uncovered_pixels = int(total_pixels - assigned_pixels)

    return {
        "width": width,
        "height": height,
        "total_pixels": total_pixels,
        "edit_pixels": edit_pixels,
        "border_pixels": border_pixels,
        "protect_pixels": protect_pixels,
        "edit_ratio": float(edit_pixels / total_pixels) if total_pixels else 0.0,
        "border_ratio": float(border_pixels / total_pixels) if total_pixels else 0.0,
        "protect_ratio": float(protect_pixels / total_pixels) if total_pixels else 0.0,
        "overlap_edit_border_pixels": overlap_edit_border_pixels,
        "overlap_edit_protect_pixels": overlap_edit_protect_pixels,
        "overlap_border_protect_pixels": overlap_border_protect_pixels,
        "uncovered_pixels": uncovered_pixels,
    }


def evaluate_validation_state(
    stats: Dict[str, Any],
    max_residual_overlap_pixels: int,
    max_residual_overlap_ratio: float,
    raise_if_edit_mask_empty: bool,
    treat_border_as_final_mask: bool,
) -> Tuple[bool, List[str], int]:
    """
    Evaluate logical consistency constraints for metric regions.
    """
    messages: List[str] = []
    validation_passed = True

    total_pixels = int(stats["total_pixels"])
    ratio_limit_pixels = int(total_pixels * max_residual_overlap_ratio)
    effective_overlap_tolerance = max(int(max_residual_overlap_pixels), ratio_limit_pixels)

    messages.append(
        "Validation used effective overlap tolerance "
        f"{effective_overlap_tolerance} px."
    )

    if treat_border_as_final_mask:
        messages.append("Border mask policy: dataset border treated as final source.")
    else:
        messages.append("Border mask policy: dataset border treated as non-final but not reconstructed.")

    if stats["overlap_edit_protect_pixels"] > effective_overlap_tolerance:
        validation_passed = False
        messages.append(
            "Constraint failure: overlap_edit_protect_pixels exceeds tolerance "
            f"({stats['overlap_edit_protect_pixels']} px)."
        )
    else:
        messages.append("Constraint passed: edit/protect overlap within tolerance.")

    if stats["overlap_border_protect_pixels"] > effective_overlap_tolerance:
        validation_passed = False
        messages.append(
            "Constraint failure: overlap_border_protect_pixels exceeds tolerance "
            f"({stats['overlap_border_protect_pixels']} px)."
        )
    else:
        messages.append("Constraint passed: border/protect overlap within tolerance.")

    if stats["overlap_edit_border_pixels"] > effective_overlap_tolerance:
        messages.append(
            "Diagnostic warning: edit/border overlap is non-zero "
            f"({stats['overlap_edit_border_pixels']} px)."
        )
    else:
        messages.append("Diagnostic check: edit/border overlap is within tolerance.")

    if stats["uncovered_pixels"] > 0:
        messages.append(
            "Coverage diagnostic: frame has uncovered pixels "
            f"({stats['uncovered_pixels']} px)."
        )
    else:
        messages.append("Coverage diagnostic: full frame is covered by metric regions.")

    if stats["edit_pixels"] == 0:
        msg = "Edit mask is empty."
        if raise_if_edit_mask_empty:
            validation_passed = False
            messages.append(f"Constraint failure: {msg}")
        else:
            messages.append(f"Diagnostic warning: {msg}")

    if stats["protect_pixels"] == 0:
        messages.append("Diagnostic warning: protect mask is empty.")

    if stats["border_pixels"] == 0:
        messages.append("Diagnostic warning: border mask is empty.")

    return validation_passed, messages, effective_overlap_tolerance


# -----------------------------------------------------------------------------
# OVERLAY DIAGNOSTICS
# -----------------------------------------------------------------------------

def apply_mask_overlay(
    image_bgr: np.ndarray,
    mask_bool: np.ndarray,
    overlay_bgr: Tuple[int, int, int],
    alpha: float,
) -> np.ndarray:
    """
    Blend one binary mask over an image using a constant color.
    """
    if alpha <= 0.0:
        return image_bgr

    out = image_bgr.copy()
    color = np.array(overlay_bgr, dtype=np.float32)
    mask_idx = mask_bool.astype(bool)
    if np.any(mask_idx):
        out_float = out.astype(np.float32)
        out_float[mask_idx] = (1.0 - alpha) * out_float[mask_idx] + alpha * color
        out = np.clip(out_float, 0.0, 255.0).astype(np.uint8)
    return out


def generate_overlay_all_regions(
    rgb_bgr: np.ndarray,
    mask_edit_metric: np.ndarray,
    mask_border_metric: np.ndarray,
    mask_protect_metric: np.ndarray,
) -> np.ndarray:
    """
    Build one global overlay for visual inspection of all regions.

    Color convention:
    - edit: red
    - border: yellow
    - protect: blue
    """
    overlay = rgb_bgr.copy()
    overlay = apply_mask_overlay(
        overlay,
        mask_protect_metric,
        OVERLAY_COLOR_PROTECT_BGR,
        OVERLAY_ALPHA_PROTECT,
    )
    overlay = apply_mask_overlay(
        overlay,
        mask_border_metric,
        OVERLAY_COLOR_BORDER_BGR,
        OVERLAY_ALPHA_BORDER,
    )
    overlay = apply_mask_overlay(
        overlay,
        mask_edit_metric,
        OVERLAY_COLOR_EDIT_BGR,
        OVERLAY_ALPHA_EDIT,
    )
    return overlay


# -----------------------------------------------------------------------------
# EXPORT HELPERS
# -----------------------------------------------------------------------------

def mask_bool_to_u8(mask_bool: np.ndarray) -> np.ndarray:
    """
    Convert bool mask to uint8 image with values 0 or 255.
    """
    return (mask_bool.astype(np.uint8) * 255)


def build_metric_export_images(
    mask_edit_gray: np.ndarray,
    mask_border_gray: np.ndarray,
    mask_protect_gray: np.ndarray,
    final_metric_masks: Dict[str, np.ndarray],
    export_metric_mask_encoding: str,
) -> Dict[str, np.ndarray]:
    """
    Build export-ready metric mask images from final validated regions.

    The function supports two encodings:
    - soft_support: preserves original grayscale inside final support.
    - binary: exports strict 0/255 masks.
    """
    mode = str(export_metric_mask_encoding).strip().lower()

    if mode not in {"soft_support", "binary"}:
        raise ValueError(
            "EXPORT_METRIC_MASK_ENCODING must be one of: "
            "'soft_support', 'binary'."
        )

    if mode == "binary":
        return {
            "mask_edit_metric": mask_bool_to_u8(final_metric_masks["mask_edit_metric"]),
            "mask_border_metric": mask_bool_to_u8(final_metric_masks["mask_border_metric"]),
            "mask_protect_metric": mask_bool_to_u8(final_metric_masks["mask_protect_metric"]),
        }

    # Soft-support export:
    # The upstream anti-aliasing and soft transitions are preserved where
    # the final metric region is active, while inactive pixels are forced to zero.
    return {
        "mask_edit_metric": np.where(
            final_metric_masks["mask_edit_metric"],
            mask_edit_gray,
            0,
        ).astype(np.uint8),
        "mask_border_metric": np.where(
            final_metric_masks["mask_border_metric"],
            mask_border_gray,
            0,
        ).astype(np.uint8),
        "mask_protect_metric": np.where(
            final_metric_masks["mask_protect_metric"],
            mask_protect_gray,
            0,
        ).astype(np.uint8),
    }


def ensure_dir(path_dir: Path) -> None:
    """
    Create directory tree if missing.
    """
    path_dir.mkdir(parents=True, exist_ok=True)


def write_png(path: Path, image: np.ndarray) -> None:
    """
    Save image as PNG and validate write success.
    """
    ensure_dir(path.parent)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise IOError(f"Unable to write PNG file: {path}")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """
    Save dictionary as formatted JSON.
    """
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_exported_metric_mask_bool(path: Path, threshold: int) -> np.ndarray:
    """
    Load an exported metric mask and convert it to bool.

    Exported masks can be binary or soft-support. Conversion to boolean uses
    the same metric threshold employed in the pipeline to preserve coherence.
    """
    arr = load_mask_gray_u8(path)
    return arr > int(threshold)


def verify_exported_metric_masks_consistency(
    width: int,
    height: int,
    final_metric_masks: Dict[str, np.ndarray],
    output_mask_edit_metric_path: Path,
    output_mask_border_metric_path: Path,
    output_mask_protect_metric_path: Path,
    final_stats: Dict[str, Any],
    metric_threshold: int,
) -> Dict[str, Any]:
    """
    Verify that exported PNG masks match the final validated metric regions.

    The function checks:
    - pixel-wise equality for each mask;
    - equality between final stats and stats recomputed from exported PNG files.
    """
    exported_edit = load_exported_metric_mask_bool(output_mask_edit_metric_path, metric_threshold)
    exported_border = load_exported_metric_mask_bool(output_mask_border_metric_path, metric_threshold)
    exported_protect = load_exported_metric_mask_bool(output_mask_protect_metric_path, metric_threshold)

    per_mask_matches = {
        "mask_edit_metric_match": bool(np.array_equal(exported_edit, final_metric_masks["mask_edit_metric"])),
        "mask_border_metric_match": bool(np.array_equal(exported_border, final_metric_masks["mask_border_metric"])),
        "mask_protect_metric_match": bool(np.array_equal(exported_protect, final_metric_masks["mask_protect_metric"])),
    }

    exported_stats = compute_region_statistics(
        width=width,
        height=height,
        mask_edit_metric=exported_edit,
        mask_border_metric=exported_border,
        mask_protect_metric=exported_protect,
    )

    stat_keys = [
        "edit_pixels",
        "border_pixels",
        "protect_pixels",
        "overlap_edit_border_pixels",
        "overlap_edit_protect_pixels",
        "overlap_border_protect_pixels",
        "uncovered_pixels",
    ]
    stats_match = all(int(exported_stats[k]) == int(final_stats[k]) for k in stat_keys)

    consistency_passed = bool(all(per_mask_matches.values()) and stats_match)

    messages: List[str] = []
    if per_mask_matches["mask_edit_metric_match"]:
        messages.append("Consistency check passed: exported edit mask matches final metric region.")
    else:
        messages.append("Consistency failure: exported edit mask differs from final metric region.")

    if per_mask_matches["mask_border_metric_match"]:
        messages.append("Consistency check passed: exported border mask matches final metric region.")
    else:
        messages.append("Consistency failure: exported border mask differs from final metric region.")

    if per_mask_matches["mask_protect_metric_match"]:
        messages.append("Consistency check passed: exported protect mask matches final metric region.")
    else:
        messages.append("Consistency failure: exported protect mask differs from final metric region.")

    if stats_match:
        messages.append("Consistency check passed: exported mask statistics match final validated statistics.")
    else:
        messages.append("Consistency failure: exported mask statistics differ from final validated statistics.")

    return {
        "consistency_passed": consistency_passed,
        "per_mask_matches": per_mask_matches,
        "stats_match": bool(stats_match),
        "consistency_binarization_threshold": int(metric_threshold),
        "exported_stats": exported_stats,
        "messages": messages,
    }


# -----------------------------------------------------------------------------
# METADATA EXTRACTION
# -----------------------------------------------------------------------------

def parse_sample_id_tokens(sample_id: str) -> Dict[str, str]:
    """
    Parse structured sample_id if it follows the expected naming convention:
    scene__camera__task__mode
    """
    tokens = sample_id.split("__")
    parsed: Dict[str, str] = {
        "scene_id": "",
        "camera_id": "",
        "task_id": "",
        "mode": "",
    }
    if len(tokens) >= 4:
        parsed["scene_id"] = tokens[0]
        parsed["camera_id"] = tokens[1]
        parsed["task_id"] = tokens[2]
        parsed["mode"] = tokens[3]
    return parsed


def read_optional_sample_json(input_dataset_dir: Path) -> Dict[str, Any]:
    """
    Read sample.json if available.
    """
    sample_json_path = input_dataset_dir / "sample.json"
    if not sample_json_path.is_file():
        return {}
    try:
        return json.loads(sample_json_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def collect_dataset_identity(input_dataset_dir: Path) -> Dict[str, Any]:
    """
    Collect metadata identifiers useful for multi-scene aggregation.
    """
    sample_meta = read_optional_sample_json(input_dataset_dir)
    resolved_dataset_identity = metrics_cfg.resolve_dataset_unit_identity(
        dataset_unit_dir=input_dataset_dir,
        preferred_dataset_unit_name=DATASET_UNIT_NAME,
    )
    dataset_unit_id = str(sample_meta.get("sample_id") or resolved_dataset_identity)

    token_meta = parse_sample_id_tokens(dataset_unit_id)
    scene_id = str(sample_meta.get("scene_id") or token_meta["scene_id"])
    camera_id = str(sample_meta.get("camera_id") or token_meta["camera_id"])
    task_id = str(sample_meta.get("task_id") or token_meta["task_id"])
    mode = str(sample_meta.get("mode") or token_meta["mode"])

    return {
        "dataset_unit_id": dataset_unit_id,
        "dataset_unit_name": resolved_dataset_identity,
        "scene_id": scene_id,
        "camera_id": camera_id,
        "task_id": task_id,
        "mode": mode,
        "source_sample_json_present": bool(sample_meta),
    }


# -----------------------------------------------------------------------------
# MAIN EXECUTION
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Run metric region preparation for one dataset unit.
    """
    args = parse_args()

    if not SAVE_NORMALIZED_MASK_COPIES:
        raise ValueError(
            "SAVE_NORMALIZED_MASK_COPIES must be True for metric pipeline contract. "
            "The script must export metric mask PNG files aligned with JSON validation."
        )
    if str(EXPORT_METRIC_MASK_ENCODING).strip().lower() not in {"soft_support", "binary"}:
        raise ValueError(
            "EXPORT_METRIC_MASK_ENCODING non valido. "
            "Valori ammessi: 'soft_support', 'binary'."
        )

    selected_scene_id = str(args.scene_id or "").strip()
    selected_dataset_unit_name = str(args.dataset_unit_name or "").strip()

    if args.input_dataset_dir is None and (not selected_scene_id or not selected_dataset_unit_name):
        raise ValueError(
            "Inserire la scena e il dataset unit. "
            "Impostare SCENE_ID e DATASET_UNIT_NAME nella sezione di configurazione, "
            "oppure usare --input-dataset-dir."
        )

    selected_input_dataset_dir = resolve_input_dataset_dir_from_selection(
        scene_id=selected_scene_id,
        dataset_unit_name=selected_dataset_unit_name,
        input_dataset_dir_override=args.input_dataset_dir,
    )
    if args.output_root_dir is not None:
        selected_output_root_dir = resolve_project_path(Path(args.output_root_dir))
    else:
        selected_output_root_dir = (
            derive_scene_output_dir_from_dataset_unit_dir(selected_input_dataset_dir)
            / metrics_cfg.METRICS_REGIONS_VERSION_DIRNAME
        )
    selected_output_dir = (
        selected_output_root_dir
        / metrics_cfg.resolve_metrics_dataset_unit_dirname(
            metrics_cfg.resolve_dataset_unit_identity(
                dataset_unit_dir=selected_input_dataset_dir,
                preferred_dataset_unit_name=selected_dataset_unit_name or DATASET_UNIT_NAME,
            )
        )
    )

    input_paths = collect_input_paths(selected_input_dataset_dir)
    validate_required_input_files(input_paths)

    input_rgb_path = input_paths["rgb"]
    input_mask_edit_path = input_paths["mask_edit"]
    input_mask_border_path = input_paths["mask_border"]
    input_mask_protect_path = input_paths["mask_protect"]

    rgb_bgr = load_color_image_bgr(input_rgb_path)
    mask_edit_gray = load_mask_gray_u8(input_mask_edit_path)
    mask_border_gray = load_mask_gray_u8(input_mask_border_path)
    mask_protect_gray = load_mask_gray_u8(input_mask_protect_path)

    width, height = validate_image_dimensions(
        rgb_bgr=rgb_bgr,
        mask_edit_gray=mask_edit_gray,
        mask_border_gray=mask_border_gray,
        mask_protect_gray=mask_protect_gray,
    )

    raw_metric_masks = prepare_metric_masks(
        mask_edit_gray=mask_edit_gray,
        mask_border_gray=mask_border_gray,
        mask_protect_gray=mask_protect_gray,
        threshold=MASK_BIN_THRESHOLD,
        treat_border_as_final_mask=TREAT_BORDER_AS_FINAL_MASK,
    )

    raw_stats = compute_region_statistics(
        width=width,
        height=height,
        mask_edit_metric=raw_metric_masks["mask_edit_metric"],
        mask_border_metric=raw_metric_masks["mask_border_metric"],
        mask_protect_metric=raw_metric_masks["mask_protect_metric"],
    )

    metric_masks, normalization_changes = normalize_metric_regions_for_disjoint_use(
        mask_edit_raw=raw_metric_masks["mask_edit_metric"],
        mask_border_raw=raw_metric_masks["mask_border_metric"],
        mask_protect_raw=raw_metric_masks["mask_protect_metric"],
        enforce_disjoint_metric_regions=ENFORCE_DISJOINT_METRIC_REGIONS,
        remove_border_from_edit=REMOVE_BORDER_FROM_EDIT,
        remove_border_from_protect=REMOVE_BORDER_FROM_PROTECT,
        edit_priority_over_protect=EDIT_PRIORITY_OVER_PROTECT,
    )

    stats = compute_region_statistics(
        width=width,
        height=height,
        mask_edit_metric=metric_masks["mask_edit_metric"],
        mask_border_metric=metric_masks["mask_border_metric"],
        mask_protect_metric=metric_masks["mask_protect_metric"],
    )

    validation_passed, validation_messages, effective_overlap_tolerance = evaluate_validation_state(
        stats=stats,
        max_residual_overlap_pixels=MAX_RESIDUAL_OVERLAP_PIXELS,
        max_residual_overlap_ratio=MAX_RESIDUAL_OVERLAP_RATIO,
        raise_if_edit_mask_empty=RAISE_IF_EDIT_MASK_EMPTY,
        treat_border_as_final_mask=TREAT_BORDER_AS_FINAL_MASK,
    )

    output_mask_edit_metric_path = selected_output_dir / OUTPUT_MASK_EDIT_METRIC_PATH.name
    output_mask_border_metric_path = selected_output_dir / OUTPUT_MASK_BORDER_METRIC_PATH.name
    output_mask_protect_metric_path = selected_output_dir / OUTPUT_MASK_PROTECT_METRIC_PATH.name
    output_overlay_all_regions_path = selected_output_dir / OUTPUT_OVERLAY_ALL_REGIONS_PATH.name
    output_validation_json_path = selected_output_dir / OUTPUT_VALIDATION_JSON_PATH.name

    ensure_dir(selected_output_dir)
    saved_files: List[Path] = []
    export_consistency: Dict[str, Any] = {
        "consistency_passed": False,
        "per_mask_matches": {
            "mask_edit_metric_match": False,
            "mask_border_metric_match": False,
            "mask_protect_metric_match": False,
        },
        "stats_match": False,
        "exported_stats": {},
        "messages": [
            "Consistency check not executed because metric masks were not exported."
        ],
    }

    if SAVE_NORMALIZED_MASK_COPIES:
        # Export always uses final metric regions that were validated.
        # The selected encoding controls whether soft quality is preserved.
        export_images = build_metric_export_images(
            mask_edit_gray=mask_edit_gray,
            mask_border_gray=mask_border_gray,
            mask_protect_gray=mask_protect_gray,
            final_metric_masks=metric_masks,
            export_metric_mask_encoding=EXPORT_METRIC_MASK_ENCODING,
        )

        write_png(output_mask_edit_metric_path, export_images["mask_edit_metric"])
        write_png(output_mask_border_metric_path, export_images["mask_border_metric"])
        write_png(output_mask_protect_metric_path, export_images["mask_protect_metric"])

        saved_files.extend(
            [
                output_mask_edit_metric_path,
                output_mask_border_metric_path,
                output_mask_protect_metric_path,
            ]
        )

        export_consistency = verify_exported_metric_masks_consistency(
            width=width,
            height=height,
            final_metric_masks=metric_masks,
            output_mask_edit_metric_path=output_mask_edit_metric_path,
            output_mask_border_metric_path=output_mask_border_metric_path,
            output_mask_protect_metric_path=output_mask_protect_metric_path,
            final_stats=stats,
            metric_threshold=MASK_BIN_THRESHOLD,
        )

        if not export_consistency["consistency_passed"]:
            raise RuntimeError(
                "Exported metric masks are not consistent with final validated regions. "
                "Consistency check failed before JSON export."
            )

    if SAVE_OVERLAY:
        overlay_all = generate_overlay_all_regions(
            rgb_bgr=rgb_bgr,
            mask_edit_metric=metric_masks["mask_edit_metric"],
            mask_border_metric=metric_masks["mask_border_metric"],
            mask_protect_metric=metric_masks["mask_protect_metric"],
        )
        write_png(output_overlay_all_regions_path, overlay_all)
        saved_files.append(output_overlay_all_regions_path)

    dataset_identity = collect_dataset_identity(selected_input_dataset_dir)

    validation_messages.insert(
        0,
        "Raw overlap diagnostics before normalization: "
        f"edit-border={raw_stats['overlap_edit_border_pixels']}, "
        f"edit-protect={raw_stats['overlap_edit_protect_pixels']}, "
        f"border-protect={raw_stats['overlap_border_protect_pixels']}.",
    )
    validation_messages.extend(export_consistency["messages"])

    report: Dict[str, Any] = {
        **dataset_identity,
        **stats,
        "raw_statistics": raw_stats,
        "final_statistics": stats,
        "raw_edit_pixels": raw_stats["edit_pixels"],
        "raw_border_pixels": raw_stats["border_pixels"],
        "raw_protect_pixels": raw_stats["protect_pixels"],
        "raw_edit_ratio": raw_stats["edit_ratio"],
        "raw_border_ratio": raw_stats["border_ratio"],
        "raw_protect_ratio": raw_stats["protect_ratio"],
        "raw_overlap_edit_border_pixels": raw_stats["overlap_edit_border_pixels"],
        "raw_overlap_edit_protect_pixels": raw_stats["overlap_edit_protect_pixels"],
        "raw_overlap_border_protect_pixels": raw_stats["overlap_border_protect_pixels"],
        "raw_uncovered_pixels": raw_stats["uncovered_pixels"],
        "validation_passed": bool(validation_passed),
        "validation_messages": validation_messages,
        "selection_scene_id": selected_scene_id,
        "selection_dataset_unit_name": selected_dataset_unit_name,
        "selection_input_dataset_dir_override": (
            str(args.input_dataset_dir).replace("\\", "/")
            if args.input_dataset_dir is not None
            else ""
        ),
        "input_dataset_dir": str(selected_input_dataset_dir).replace("\\", "/"),
        "input_rgb_path": str(input_rgb_path).replace("\\", "/"),
        "input_mask_edit_path": str(input_mask_edit_path).replace("\\", "/"),
        "input_mask_border_path": str(input_mask_border_path).replace("\\", "/"),
        "input_mask_protect_path": str(input_mask_protect_path).replace("\\", "/"),
        "output_dir": str(selected_output_dir).replace("\\", "/"),
        "output_mask_edit_metric_path": str(output_mask_edit_metric_path).replace("\\", "/"),
        "output_mask_border_metric_path": str(output_mask_border_metric_path).replace("\\", "/"),
        "output_mask_protect_metric_path": str(output_mask_protect_metric_path).replace("\\", "/"),
        "output_overlay_all_regions_path": str(output_overlay_all_regions_path).replace("\\", "/"),
        "mask_bin_threshold": int(MASK_BIN_THRESHOLD),
        "treat_border_as_final_mask": bool(TREAT_BORDER_AS_FINAL_MASK),
        "save_normalized_mask_copies": bool(SAVE_NORMALIZED_MASK_COPIES),
        "save_overlay": bool(SAVE_OVERLAY),
        "export_metric_mask_encoding": str(EXPORT_METRIC_MASK_ENCODING),
        "enforce_disjoint_metric_regions": bool(ENFORCE_DISJOINT_METRIC_REGIONS),
        "remove_border_from_edit": bool(REMOVE_BORDER_FROM_EDIT),
        "remove_border_from_protect": bool(REMOVE_BORDER_FROM_PROTECT),
        "edit_priority_over_protect": bool(EDIT_PRIORITY_OVER_PROTECT),
        "normalization_changes": normalization_changes,
        "exported_metric_masks_consistency": export_consistency,
        "exported_metric_pngs_match_final_validated_regions": bool(
            export_consistency["consistency_passed"]
        ),
        "max_residual_overlap_pixels": int(MAX_RESIDUAL_OVERLAP_PIXELS),
        "max_residual_overlap_ratio": float(MAX_RESIDUAL_OVERLAP_RATIO),
        "effective_overlap_tolerance_pixels": int(effective_overlap_tolerance),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "saved_files": [str(p).replace("\\", "/") for p in (saved_files + [output_validation_json_path])],
    }

    write_json(output_validation_json_path, report)
    saved_files.append(output_validation_json_path)

    print("Metric region preparation completed.")
    print(f"Input dataset unit: {selected_input_dataset_dir}")
    print(f"Output directory: {selected_output_dir}")
    print(f"Saved files: {len(saved_files)}")
    print(f"Width x Height: {report['width']} x {report['height']}")
    print(f"Edit pixels: {report['edit_pixels']} ({report['edit_ratio']:.6f})")
    print(f"Border pixels: {report['border_pixels']} ({report['border_ratio']:.6f})")
    print(f"Protect pixels: {report['protect_pixels']} ({report['protect_ratio']:.6f})")
    print(f"Raw overlap edit-border: {report['raw_overlap_edit_border_pixels']}")
    print(f"Raw overlap edit-protect: {report['raw_overlap_edit_protect_pixels']}")
    print(f"Raw overlap border-protect: {report['raw_overlap_border_protect_pixels']}")
    print(f"Overlap edit-border: {report['overlap_edit_border_pixels']}")
    print(f"Overlap edit-protect: {report['overlap_edit_protect_pixels']}")
    print(f"Overlap border-protect: {report['overlap_border_protect_pixels']}")
    print(f"Uncovered pixels: {report['uncovered_pixels']}")
    print(f"Export mask encoding: {report['export_metric_mask_encoding']}")
    print(
        "Exported metric PNGs match final validated regions: "
        f"{report['exported_metric_pngs_match_final_validated_regions']}"
    )
    print(f"Validation passed: {report['validation_passed']}")

    if not validation_passed:
        raise RuntimeError(
            "Metric region validation failed. "
            "See validation_messages in metric_regions_validation.json."
        )


if __name__ == "__main__":
    main()
