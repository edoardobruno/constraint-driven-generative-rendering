"""
Purpose
- Compute region-based metrics on one generated image or a scene-level batch from multiple roots.
- Use metric regions exported by 13a as primary geometric source.
- Produce one JSON report and optional diagnostic artifacts.

Methodological role
- This script is the first quantitative module of the metric pipeline.
- It evaluates one dataset unit and one or many generated output images.
- It separates measurements across edit, border, and protect regions.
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

# Coherent default paths derived from the same convention used by 13a.
# These defaults are aligned with:
# - dataset unit from 05a: output/<scene>_out/dataset_v1/<dataset_unit_name>
# - metric regions from 13a: output/<scene>_out/metrics/metrics_regions_v1/<dataset_unit_name>
DEFAULT_INPUT_DATASET_UNIT_DIR = metrics_cfg.DEFAULT_INPUT_DATASET_UNIT_DIR
DEFAULT_INPUT_METRIC_REGIONS_DIR = metrics_cfg.DEFAULT_METRIC_REGIONS_DIR

# Generated image selectors.
# The script supports three equivalent selection modes:
# 1) explicit file path (INPUT_GENERATED_IMAGE_PATH),
# 2) directory + exact file name (INPUT_GENERATED_IMAGE_DIR + INPUT_GENERATED_IMAGE_NAME),
# 3) scene-batch multi-root discovery via INPUT_GENERATED_IMAGE_ROOT_DIRS.
#
# In routine usage only two fields are typically edited:
# - INPUT_GENERATED_IMAGE_DIR
# - INPUT_GENERATED_IMAGE_NAME
#
# Example directory patterns:
# - output/<scene>_out/runs/<family>/<run_id>/<mode>
# - output/<scene>_out/runs_openai/<run_id>
# - output/<scene>_out/benchmark_gemini/single_turn/<model>
INPUT_GENERATED_IMAGE_DIR = (
    metrics_cfg.INPUT_GENERATED_IMAGE_DIR
)
INPUT_GENERATED_IMAGE_ROOT_DIRS = list(metrics_cfg.INPUT_GENERATED_IMAGE_ROOT_DIRS)
INPUT_GENERATED_IMAGE_NAME = metrics_cfg.INPUT_GENERATED_IMAGE_NAME
INPUT_GENERATED_IMAGE_GLOB = metrics_cfg.INPUT_GENERATED_IMAGE_GLOB
USE_SINGLE_GENERATED_IMAGE = metrics_cfg.USE_SINGLE_GENERATED_IMAGE
RECURSIVE_IMAGE_SEARCH = metrics_cfg.RECURSIVE_IMAGE_SEARCH

# Direct path overrides.
INPUT_DATASET_UNIT_DIR = DEFAULT_INPUT_DATASET_UNIT_DIR
INPUT_METRIC_REGIONS_DIR = Path("SET_METRIC_REGIONS_DIR_AUTOMATIC")
# Explicit file path of the generated image to evaluate.
# If placeholder-like, the script falls back to INPUT_GENERATED_IMAGE_DIR selection.
INPUT_GENERATED_IMAGE_PATH = metrics_cfg.INPUT_GENERATED_IMAGE_PATH

# Optional output override.
# If OUTPUT_DIR is placeholder-like, output path is derived by mirroring
# the generated image source structure under output/<scene>_out/metrics_single_v1.
OUTPUT_DIR = Path("SET_OUTPUT_DIR_AUTOMATIC")

# Required derived input files.
INPUT_RGB_PATH = INPUT_DATASET_UNIT_DIR / "rgb.png"
INPUT_MASK_EDIT_METRIC_PATH = INPUT_METRIC_REGIONS_DIR / "mask_edit_metric.png"
INPUT_MASK_BORDER_METRIC_PATH = INPUT_METRIC_REGIONS_DIR / "mask_border_metric.png"
INPUT_MASK_PROTECT_METRIC_PATH = INPUT_METRIC_REGIONS_DIR / "mask_protect_metric.png"
INPUT_METRIC_VALIDATION_JSON_PATH = INPUT_METRIC_REGIONS_DIR / "metric_regions_validation.json"

# Required output files.
OUTPUT_METRICS_JSON_PATH = OUTPUT_DIR / "region_metrics_single.json"
OUTPUT_DIFFMAP_EDIT_PATH = OUTPUT_DIR / "diffmap_edit.png"
OUTPUT_DIFFMAP_BORDER_PATH = OUTPUT_DIR / "diffmap_border.png"
OUTPUT_DIFFMAP_PROTECT_PATH = OUTPUT_DIR / "diffmap_protect.png"
OUTPUT_DIFFMAP_GLOBAL_HEAT_PATH = OUTPUT_DIR / "diffmap_global_heat.png"
OUTPUT_PREVIEW_PATH = OUTPUT_DIR / "preview_metrics_single.png"

# Required parameters.
MASK_BIN_THRESHOLD = metrics_cfg.MASK_BIN_THRESHOLD
PIXEL_CHANGE_THRESHOLD = metrics_cfg.PIXEL_CHANGE_THRESHOLD
ALLOW_RESIZE_IF_NEEDED = metrics_cfg.ALLOW_RESIZE_IF_NEEDED
RESIZE_MODE = metrics_cfg.RESIZE_MODE  # nearest, linear, area, cubic, lanczos
AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH = (
    metrics_cfg.AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH
)
FAIL_IF_REGION_VALIDATION_FAILED = metrics_cfg.FAIL_IF_REGION_VALIDATION_FAILED
FAIL_IF_PNG_JSON_COUNTS_MISMATCH = metrics_cfg.FAIL_IF_PNG_JSON_COUNTS_MISMATCH
SAVE_DIFFMAPS = True
SAVE_GLOBAL_DIFF_HEATMAP = True
SAVE_PREVIEW = True
EPSILON_RATIO = 1e-8
CONTINUE_BATCH_ON_IMAGE_ERROR = metrics_cfg.CONTINUE_BATCH_ON_IMAGE_ERROR
SAVE_BATCH_SUMMARY_JSON = True
BATCH_SUMMARY_JSON_NAME = "batch_region_metrics_summary.json"
USE_RUN_MANIFEST_FOR_METADATA = metrics_cfg.USE_RUN_MANIFEST_FOR_METADATA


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
    Load image in RGB order for metric computation.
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
    Validate the existence of all required files.
    """
    missing = [f"{name}: {path}" for name, path in paths_map.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required files are missing.\n" + "\n".join(missing))


def collect_generated_image_run_metadata(generated_image_path: Path) -> Tuple[Dict[str, Any], List[str]]:
    """
    Collect structured run metadata context for one generated image.

    Methodological note:
    - This context does not change metric computation in 13b.
    - It prepares robust traceability for downstream aggregation in 13d.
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
        warnings.append(
            "Local runs source detected but run_manifest.json was not found."
        )

    return {
        **context,
        **manifest_summary,
    }, warnings


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Run region metric computation on one or many generated images.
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
        cli_generated_image=args.generated_image_path,
        cli_generated_image_dir=args.generated_image_dir,
        cli_generated_image_name=args.generated_image_name,
        cli_generated_image_glob=args.generated_image_glob,
        cli_use_single_generated_image=cli_use_single_generated_image,
        cli_recursive_image_search=cli_recursive_image_search,
    )
    multiple_images = len(generated_image_paths) > 1

    input_rgb_path = dataset_unit_dir / "rgb.png"
    input_mask_edit_metric_path = metric_regions_dir / "mask_edit_metric.png"
    input_mask_border_metric_path = metric_regions_dir / "mask_border_metric.png"
    input_mask_protect_metric_path = metric_regions_dir / "mask_protect_metric.png"
    input_metric_validation_json_path = metric_regions_dir / "metric_regions_validation.json"

    required_shared_files = {
        "INPUT_RGB_PATH": input_rgb_path,
        "INPUT_MASK_EDIT_METRIC_PATH": input_mask_edit_metric_path,
        "INPUT_MASK_BORDER_METRIC_PATH": input_mask_border_metric_path,
        "INPUT_MASK_PROTECT_METRIC_PATH": input_mask_protect_metric_path,
        "INPUT_METRIC_VALIDATION_JSON_PATH": input_metric_validation_json_path,
    }
    validate_required_files(required_shared_files)

    region_meta = read_json(input_metric_validation_json_path)
    contract = extract_13a_contract(region_meta)
    contract_ok, contract_messages = validate_13a_contract(
        contract=contract,
        fail_if_region_validation_failed=FAIL_IF_REGION_VALIDATION_FAILED,
        fail_if_png_json_counts_mismatch=FAIL_IF_PNG_JSON_COUNTS_MISMATCH,
    )
    if not contract_ok:
        raise ValueError("Contract validation con 13a fallita:\n" + "\n".join(contract_messages))

    original_rgb = load_rgb_u8(input_rgb_path)
    masks = load_metric_masks_bool(
        edit_path=input_mask_edit_metric_path,
        border_path=input_mask_border_metric_path,
        protect_path=input_mask_protect_metric_path,
        threshold=MASK_BIN_THRESHOLD,
    )

    png_counts = compute_region_count_stats(masks)
    total_pixels = int(original_rgb.shape[0] * original_rgb.shape[1])
    counts_ok, counts_messages, counts_details = compare_png_counts_to_13a_final_stats(
        png_counts=png_counts,
        final_stats=contract["final_stats"],
        total_pixels=total_pixels,
        epsilon_ratio=EPSILON_RATIO,
    )

    if not counts_ok and FAIL_IF_PNG_JSON_COUNTS_MISMATCH:
        raise ValueError("Mismatch tra conteggi PNG metrici e final_stats del JSON 13a.")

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
            report = compute_and_export_single_image_report(
                scene_id=scene_id,
                dataset_unit_name=active_dataset_unit_name,
                dataset_unit_dir=dataset_unit_dir,
                metric_regions_dir=metric_regions_dir,
                generated_image_path=generated_image_path,
                output_dir=output_dir,
                input_rgb_path=input_rgb_path,
                input_mask_edit_metric_path=input_mask_edit_metric_path,
                input_mask_border_metric_path=input_mask_border_metric_path,
                input_mask_protect_metric_path=input_mask_protect_metric_path,
                input_metric_validation_json_path=input_metric_validation_json_path,
                region_meta=region_meta,
                contract=contract,
                contract_messages=contract_messages,
                original_rgb=original_rgb,
                masks=masks,
                png_counts=png_counts,
                total_pixels=total_pixels,
                counts_ok=counts_ok,
                counts_messages=counts_messages,
                counts_details=counts_details,
            )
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
            print(f"[{index}/{len(generated_image_paths)}] {generated_image_path.name} -> errore: {exc}")
            if not CONTINUE_BATCH_ON_IMAGE_ERROR:
                raise

    if not reports:
        raise RuntimeError(
            "Nessuna immagine elaborata con successo. "
            "Controllare input generated image, dimensioni e parametri di validazione."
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
                str(resolve_project_path(Path(r["inputs"]["INPUT_GENERATED_IMAGE_PATH"]))).replace("\\", "/")
                for r in reports
            ],
            "failed_images": failures,
            "report_json_paths": [str(r["outputs"]["OUTPUT_METRICS_JSON_PATH"]) for r in reports],
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }
        write_json(batch_summary_path, batch_summary)
        print(f"Batch summary JSON: {batch_summary_path}")

    print("Region metrics completed.")
    print(f"Dataset unit: {dataset_unit_dir}")
    print(f"Input images selected: {len(generated_image_paths)}")
    print(f"Successful reports: {len(reports)}")
    print(f"Failed reports: {len(failures)}")


def compute_and_export_single_image_report(
    scene_id: str,
    dataset_unit_name: str,
    dataset_unit_dir: Path,
    metric_regions_dir: Path,
    generated_image_path: Path,
    output_dir: Path,
    input_rgb_path: Path,
    input_mask_edit_metric_path: Path,
    input_mask_border_metric_path: Path,
    input_mask_protect_metric_path: Path,
    input_metric_validation_json_path: Path,
    region_meta: Dict[str, Any],
    contract: Dict[str, Any],
    contract_messages: List[str],
    original_rgb: np.ndarray,
    masks: Dict[str, np.ndarray],
    png_counts: Dict[str, int],
    total_pixels: int,
    counts_ok: bool,
    counts_messages: List[str],
    counts_details: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute metrics and export artifacts for one generated image.
    """
    if not generated_image_path.is_file():
        raise FileNotFoundError(f"INPUT_GENERATED_IMAGE_PATH non trovato: {generated_image_path}")

    output_metrics_json_path = output_dir / OUTPUT_METRICS_JSON_PATH.name
    output_diffmap_edit_path = output_dir / OUTPUT_DIFFMAP_EDIT_PATH.name
    output_diffmap_border_path = output_dir / OUTPUT_DIFFMAP_BORDER_PATH.name
    output_diffmap_protect_path = output_dir / OUTPUT_DIFFMAP_PROTECT_PATH.name
    output_diffmap_global_heat_path = output_dir / OUTPUT_DIFFMAP_GLOBAL_HEAT_PATH.name
    output_preview_path = output_dir / OUTPUT_PREVIEW_PATH.name
    run_metadata_context, run_context_warnings = collect_generated_image_run_metadata(generated_image_path)
    source_kind = str(run_metadata_context.get("source_kind", ""))
    is_api_source = source_kind in {"runs_openai", "runs_gemini", "benchmark_gemini"}

    generated_rgb = load_rgb_u8(generated_image_path)
    dim_ok, dim_messages = validate_dimensions(original_rgb, generated_rgb, masks)
    resize_applied = False
    if not dim_ok:
        h, w = original_rgb.shape[:2]
        allow_resize_for_this_image = bool(ALLOW_RESIZE_IF_NEEDED) or (
            bool(AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH) and is_api_source
        )
        if allow_resize_for_this_image and generated_rgb.shape[:2] != (h, w):
            generated_rgb = resize_generated_image(generated_rgb, w, h, RESIZE_MODE)
            resize_applied = True
            dim_ok_after, dim_messages_after = validate_dimensions(original_rgb, generated_rgb, masks)
            dim_messages.extend(["Resize generated image applied."] + dim_messages_after)
            if not dim_ok_after:
                raise ValueError("Dimension mismatch persiste anche dopo resize.")
        else:
            raise ValueError("Dimension mismatch rilevato e resize disabilitato.")

    abs_diff_rgb = compute_abs_diff_rgb(original_rgb, generated_rgb)
    sq_diff_rgb = np.square(generated_rgb.astype(np.float32) - original_rgb.astype(np.float32))
    changed_map = abs_diff_rgb.max(axis=2) > float(PIXEL_CHANGE_THRESHOLD)
    diff_global_heat_bgr = build_global_diff_heatmap(abs_diff_rgb)

    edit_metrics, msg_edit = compute_region_metrics(
        "edit", masks["edit"], abs_diff_rgb, sq_diff_rgb, changed_map, EPSILON_RATIO
    )
    border_metrics, msg_border = compute_region_metrics(
        "border", masks["border"], abs_diff_rgb, sq_diff_rgb, changed_map, EPSILON_RATIO
    )
    protect_metrics, msg_protect = compute_region_metrics(
        "protect", masks["protect"], abs_diff_rgb, sq_diff_rgb, changed_map, EPSILON_RATIO
    )

    aggregate_ratios = compute_aggregate_ratios(
        edit=edit_metrics,
        border=border_metrics,
        protect=protect_metrics,
        epsilon_ratio=EPSILON_RATIO,
    )
    ratio_status_messages = collect_ratio_status_messages(aggregate_ratios)

    ensure_dir(output_dir)
    saved_files: List[str] = []

    if SAVE_DIFFMAPS:
        diff_edit = build_region_diffmap(abs_diff_rgb, masks["edit"])
        diff_border = build_region_diffmap(abs_diff_rgb, masks["border"])
        diff_protect = build_region_diffmap(abs_diff_rgb, masks["protect"])
        imwrite_unicode(output_diffmap_edit_path, diff_edit)
        imwrite_unicode(output_diffmap_border_path, diff_border)
        imwrite_unicode(output_diffmap_protect_path, diff_protect)
        saved_files.extend([
            str(output_diffmap_edit_path).replace("\\", "/"),
            str(output_diffmap_border_path).replace("\\", "/"),
            str(output_diffmap_protect_path).replace("\\", "/"),
        ])

    if SAVE_GLOBAL_DIFF_HEATMAP:
        imwrite_unicode(output_diffmap_global_heat_path, diff_global_heat_bgr)
        saved_files.append(str(output_diffmap_global_heat_path).replace("\\", "/"))

    if SAVE_PREVIEW:
        preview = build_preview(original_rgb, generated_rgb, diff_global_heat_bgr)
        imwrite_unicode(output_preview_path, preview)
        saved_files.append(str(output_preview_path).replace("\\", "/"))

    warnings: List[str] = []
    if not contract["validation_passed"]:
        warnings.append("13a validation_passed risulta False.")
    if not contract["png_export_consistency"]:
        warnings.append("13a png_export_consistency risulta False.")
    if not counts_ok:
        warnings.append("Mismatch tra PNG metrici e final_stats del JSON 13a.")
    if resize_applied:
        if is_api_source and not ALLOW_RESIZE_IF_NEEDED:
            warnings.append(
                "Resize applicato automaticamente per sorgente API con dimensioni non allineate."
            )
        else:
            warnings.append("Resize applicato all'immagine generata.")
    warnings.extend(ratio_status_messages)
    warnings.extend(run_context_warnings)

    validation_messages: List[str] = []
    validation_messages.extend(contract_messages)
    validation_messages.extend(dim_messages)
    validation_messages.extend(counts_messages)
    validation_messages.extend(msg_edit)
    validation_messages.extend(msg_border)
    validation_messages.extend(msg_protect)
    validation_messages.extend(ratio_status_messages)

    validation_passed = bool(counts_ok)
    canonical_metadata = metrics_cfg.build_canonical_metric_metadata(
        dataset_unit_name=dataset_unit_name,
        generated_image_path=generated_image_path,
        generated_image_name=generated_image_path.name,
        scene_id=str(region_meta.get("scene_id", scene_id)),
        camera_id=str(region_meta.get("camera_id", "")),
        task_id=str(region_meta.get("task_id", "")),
        mode=str(region_meta.get("mode", "")),
        run_metadata_context=run_metadata_context,
        explicit_fields={
            "source_generated_image_path": str(generated_image_path).replace("\\", "/"),
        },
        auto_resolve_target_traceability=True,
        use_run_manifest_for_target=metrics_cfg.USE_RUN_MANIFEST_FOR_TARGET,
        use_color_dictionary=metrics_cfg.USE_COLOR_DICTIONARY,
        color_dictionary_path=metrics_cfg.INPUT_COLOR_DICTIONARY_JSON_PATH,
    )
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
        "total_pixels": int(total_pixels),
        "inputs": {
            "INPUT_DATASET_UNIT_DIR": str(dataset_unit_dir).replace("\\", "/"),
            "INPUT_METRIC_REGIONS_DIR": str(metric_regions_dir).replace("\\", "/"),
            "INPUT_RGB_PATH": str(input_rgb_path).replace("\\", "/"),
            "INPUT_MASK_EDIT_METRIC_PATH": str(input_mask_edit_metric_path).replace("\\", "/"),
            "INPUT_MASK_BORDER_METRIC_PATH": str(input_mask_border_metric_path).replace("\\", "/"),
            "INPUT_MASK_PROTECT_METRIC_PATH": str(input_mask_protect_metric_path).replace("\\", "/"),
            "INPUT_METRIC_VALIDATION_JSON_PATH": str(input_metric_validation_json_path).replace("\\", "/"),
            "INPUT_GENERATED_IMAGE_PATH": str(generated_image_path).replace("\\", "/"),
            "RUN_MANIFEST_PATH": str(run_metadata_context.get("run_manifest_path", "")),
        },
        "outputs": {
            "OUTPUT_DIR": str(output_dir).replace("\\", "/"),
            "OUTPUT_METRICS_JSON_PATH": str(output_metrics_json_path).replace("\\", "/"),
            "OUTPUT_DIFFMAP_EDIT_PATH": str(output_diffmap_edit_path).replace("\\", "/"),
            "OUTPUT_DIFFMAP_BORDER_PATH": str(output_diffmap_border_path).replace("\\", "/"),
            "OUTPUT_DIFFMAP_PROTECT_PATH": str(output_diffmap_protect_path).replace("\\", "/"),
            "OUTPUT_DIFFMAP_GLOBAL_HEAT_PATH": str(output_diffmap_global_heat_path).replace("\\", "/"),
            "OUTPUT_PREVIEW_PATH": str(output_preview_path).replace("\\", "/"),
        },
        "parameters": {
            "MASK_BIN_THRESHOLD": int(MASK_BIN_THRESHOLD),
            "PIXEL_CHANGE_THRESHOLD": float(PIXEL_CHANGE_THRESHOLD),
            "ALLOW_RESIZE_IF_NEEDED": bool(ALLOW_RESIZE_IF_NEEDED),
            "AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH": bool(
                AUTO_RESIZE_API_SOURCES_ON_DIMENSION_MISMATCH
            ),
            "RESIZE_MODE": str(RESIZE_MODE),
            "FAIL_IF_REGION_VALIDATION_FAILED": bool(FAIL_IF_REGION_VALIDATION_FAILED),
            "FAIL_IF_PNG_JSON_COUNTS_MISMATCH": bool(FAIL_IF_PNG_JSON_COUNTS_MISMATCH),
            "SAVE_DIFFMAPS": bool(SAVE_DIFFMAPS),
            "SAVE_GLOBAL_DIFF_HEATMAP": bool(SAVE_GLOBAL_DIFF_HEATMAP),
            "SAVE_PREVIEW": bool(SAVE_PREVIEW),
            "EPSILON_RATIO": float(EPSILON_RATIO),
            "resize_applied": bool(resize_applied),
        },
        "region_contract_from_13a": contract,
        "region_count_stats_from_png": png_counts,
        "png_json_count_consistency": {
            "passed": bool(counts_ok),
            "details": counts_details,
        },
        "edit_metrics": {
            "edit_mae": edit_metrics["mae"],
            "edit_mse": edit_metrics["mse"],
            "edit_rmse": edit_metrics["rmse"],
            "edit_pixels": edit_metrics["region_pixels"],
            "edit_changed_pixels": edit_metrics["changed_pixels"],
            "edit_changed_percent": edit_metrics["changed_percent"],
            "edit_mean_abs_diff_r": edit_metrics["mean_abs_diff_r"],
            "edit_mean_abs_diff_g": edit_metrics["mean_abs_diff_g"],
            "edit_mean_abs_diff_b": edit_metrics["mean_abs_diff_b"],
        },
        "border_metrics": {
            "border_mae": border_metrics["mae"],
            "border_mse": border_metrics["mse"],
            "border_rmse": border_metrics["rmse"],
            "border_pixels": border_metrics["region_pixels"],
            "border_changed_pixels": border_metrics["changed_pixels"],
            "border_changed_percent": border_metrics["changed_percent"],
            "border_mean_abs_diff_r": border_metrics["mean_abs_diff_r"],
            "border_mean_abs_diff_g": border_metrics["mean_abs_diff_g"],
            "border_mean_abs_diff_b": border_metrics["mean_abs_diff_b"],
        },
        "protect_metrics": {
            "protect_mae": protect_metrics["mae"],
            "protect_mse": protect_metrics["mse"],
            "protect_rmse": protect_metrics["rmse"],
            "protect_pixels": protect_metrics["region_pixels"],
            "protect_changed_pixels": protect_metrics["changed_pixels"],
            "protect_changed_percent": protect_metrics["changed_percent"],
            "protect_mean_abs_diff_r": protect_metrics["mean_abs_diff_r"],
            "protect_mean_abs_diff_g": protect_metrics["mean_abs_diff_g"],
            "protect_mean_abs_diff_b": protect_metrics["mean_abs_diff_b"],
        },
        "aggregate_support_metrics": aggregate_ratios,
        "run_context": run_metadata_context,
        metrics_cfg.CANONICAL_METADATA_BLOCK_NAME: canonical_metadata,
        "warnings": warnings,
        "validation_passed": validation_passed,
        "validation_messages": validation_messages,
        "saved_files": saved_files + [str(output_metrics_json_path).replace("\\", "/")],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    if any_nan_or_inf(report):
        raise ValueError("Rilevati valori NaN o Inf nelle metriche finali.")

    write_json(output_metrics_json_path, report)
    return report


# -----------------------------------------------------------------------------
# METRIC COMPUTATION
# -----------------------------------------------------------------------------

def compute_abs_diff_rgb(original_rgb: np.ndarray, generated_rgb: np.ndarray) -> np.ndarray:
    """
    Compute absolute RGB difference in float32.
    """
    orig_f32 = original_rgb.astype(np.float32)
    gen_f32 = generated_rgb.astype(np.float32)
    return np.abs(gen_f32 - orig_f32)


def compute_region_metrics(
    region_name: str,
    mask_bool: np.ndarray,
    abs_diff_rgb: np.ndarray,
    sq_diff_rgb: np.ndarray,
    changed_map: np.ndarray,
    epsilon_ratio: float,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Compute MAE, MSE, RMSE and change ratio for one region.

    Theory notes:
    - MAE: mean of absolute differences in the region.
    - MSE: mean of squared differences in the region.
    - RMSE: square root of MSE.
    """
    messages: List[str] = []
    eps = max(float(epsilon_ratio), 1e-12)

    region_pixels = int(np.count_nonzero(mask_bool))
    changed_pixels = int(np.count_nonzero(changed_map & mask_bool))
    changed_ratio = float(changed_pixels / (region_pixels + eps)) if region_pixels > 0 else 0.0
    changed_percent = float(changed_ratio * 100.0)

    if region_pixels == 0:
        messages.append(f"Warning: regione {region_name} vuota.")
        return {
            "region_pixels": 0,
            "changed_pixels": changed_pixels,
            "changed_ratio": changed_ratio,
            "changed_percent": changed_percent,
            "mae": 0.0,
            "mse": 0.0,
            "rmse": 0.0,
            "mean_abs_diff_r": 0.0,
            "mean_abs_diff_g": 0.0,
            "mean_abs_diff_b": 0.0,
        }, messages

    values_abs = abs_diff_rgb[mask_bool]
    values_sq = sq_diff_rgb[mask_bool]

    mae = float(values_abs.mean())
    mse = float(values_sq.mean())
    rmse = float(math.sqrt(mse))
    mean_abs_rgb = values_abs.mean(axis=0)

    return {
        "region_pixels": region_pixels,
        "changed_pixels": changed_pixels,
        "changed_ratio": changed_ratio,
        "changed_percent": changed_percent,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mean_abs_diff_r": float(mean_abs_rgb[0]),
        "mean_abs_diff_g": float(mean_abs_rgb[1]),
        "mean_abs_diff_b": float(mean_abs_rgb[2]),
    }, messages


def compute_safe_ratio(
    numerator: float,
    denominator: float,
    zero_tolerance: float,
) -> Dict[str, Any]:
    """
    Compute a ratio with semantic handling of zero denominators.

    Methodological note:
    - In masked editing workflows, protect region invariance is a valid outcome.
    - A zero denominator is therefore not a numerical bug to hide with epsilon.
    - The ratio is represented with explicit status metadata for interpretability.
    """
    num = float(numerator)
    den = float(denominator)
    tol = max(float(zero_tolerance), 0.0)

    num_zero = abs(num) <= tol
    den_zero = abs(den) <= tol

    if den_zero and num_zero:
        return {
            "value": None,
            "status": "both_zero",
            "numerator": num,
            "denominator": den,
        }
    if den_zero and not num_zero:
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


def compute_aggregate_ratios(
    edit: Dict[str, Any],
    border: Dict[str, Any],
    protect: Dict[str, Any],
    epsilon_ratio: float,
) -> Dict[str, Any]:
    """
    Compute support ratios between edit changes and non-edit changes.
    """
    tol = max(float(epsilon_ratio), 1e-12)

    ratio_edit_protect_pixels = compute_safe_ratio(
        numerator=float(edit["changed_pixels"]),
        denominator=float(protect["changed_pixels"]),
        zero_tolerance=tol,
    )
    ratio_edit_border_pixels = compute_safe_ratio(
        numerator=float(edit["changed_pixels"]),
        denominator=float(border["changed_pixels"]),
        zero_tolerance=tol,
    )
    ratio_edit_protect_ratio = compute_safe_ratio(
        numerator=float(edit["changed_ratio"]),
        denominator=float(protect["changed_ratio"]),
        zero_tolerance=tol,
    )
    ratio_edit_border_ratio = compute_safe_ratio(
        numerator=float(edit["changed_ratio"]),
        denominator=float(border["changed_ratio"]),
        zero_tolerance=tol,
    )

    # Compatibility note:
    # legacy scalar fields are preserved with stable names.
    # Undefined cases are exported as null (Python None), not large epsilon-based values.
    return {
        "edit_to_protect_changed_pixels_ratio": ratio_edit_protect_pixels["value"],
        "edit_to_border_changed_pixels_ratio": ratio_edit_border_pixels["value"],
        "edit_to_protect_changed_ratio_ratio": ratio_edit_protect_ratio["value"],
        "edit_to_border_changed_ratio_ratio": ratio_edit_border_ratio["value"],
        "edit_to_protect_changed_pixels_ratio_detail": ratio_edit_protect_pixels,
        "edit_to_border_changed_pixels_ratio_detail": ratio_edit_border_pixels,
        "edit_to_protect_changed_ratio_ratio_detail": ratio_edit_protect_ratio,
        "edit_to_border_changed_ratio_ratio_detail": ratio_edit_border_ratio,
    }


def collect_ratio_status_messages(aggregate_ratios: Dict[str, Any]) -> List[str]:
    """
    Build readable messages for undefined or degenerate ratio cases.
    """
    messages: List[str] = []

    detail_keys = [
        "edit_to_protect_changed_pixels_ratio_detail",
        "edit_to_border_changed_pixels_ratio_detail",
        "edit_to_protect_changed_ratio_ratio_detail",
        "edit_to_border_changed_ratio_ratio_detail",
    ]
    for key in detail_keys:
        detail = aggregate_ratios.get(key)
        if not isinstance(detail, dict):
            continue
        status = str(detail.get("status", ""))
        if status == "defined":
            continue
        if status == "undefined_denominator_zero":
            messages.append(f"{key}: undefined because denominator is zero.")
        elif status == "both_zero":
            messages.append(f"{key}: undefined because numerator and denominator are both zero.")
        else:
            messages.append(f"{key}: ratio status '{status}'.")

    return messages


def any_nan_or_inf(payload: Dict[str, Any]) -> bool:
    """
    Recursively detect NaN or Inf in float fields.
    """
    for v in payload.values():
        if isinstance(v, dict):
            if any_nan_or_inf(v):
                return True
        elif isinstance(v, float):
            if not math.isfinite(v):
                return True
    return False


# -----------------------------------------------------------------------------
# DIAGNOSTIC ARTIFACTS
# -----------------------------------------------------------------------------

def build_region_diffmap(abs_diff_rgb: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """
    Build grayscale diffmap restricted to one region.
    """
    intensity = abs_diff_rgb.mean(axis=2)
    diff = np.where(mask_bool, intensity, 0.0)
    return np.clip(diff, 0.0, 255.0).astype(np.uint8)


def build_global_diff_heatmap(abs_diff_rgb: np.ndarray) -> np.ndarray:
    """
    Build color heatmap of global RGB absolute difference.
    """
    diff_global = np.clip(abs_diff_rgb.mean(axis=2), 0.0, 255.0).astype(np.uint8)
    return cv2.applyColorMap(diff_global, cv2.COLORMAP_INFERNO)


def build_preview(
    original_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    diff_global_heat_bgr: np.ndarray,
) -> np.ndarray:
    """
    Build one preview panel with original, generated, and global diff heatmap.
    """
    original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
    generated_bgr = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2BGR)
    return np.concatenate([original_bgr, generated_bgr, diff_global_heat_bgr], axis=1)


# -----------------------------------------------------------------------------
# ARGUMENTS
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """
    Parse optional CLI overrides for reusable execution.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Compute region metrics using 13a metric regions on one image or a batch from one directory. "
            "Primary region source is mask_*_metric.png + metric_regions_validation.json."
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
# METRIC MASK PREPARATION AND COUNT VALIDATION
# -----------------------------------------------------------------------------

def load_metric_masks_bool(
    edit_path: Path,
    border_path: Path,
    protect_path: Path,
    threshold: int,
) -> Dict[str, np.ndarray]:
    """
    Load metric region PNGs from 13a and convert to boolean masks.

    The conversion threshold is configurable and recorded in the final JSON.
    """
    if threshold < 0 or threshold > 255:
        raise ValueError(f"MASK_BIN_THRESHOLD deve essere in [0,255]. Valore ricevuto: {threshold}")

    edit = load_gray_u8(edit_path) > int(threshold)
    border = load_gray_u8(border_path) > int(threshold)
    protect = load_gray_u8(protect_path) > int(threshold)

    return {
        "edit": edit,
        "border": border,
        "protect": protect,
    }


def count_active(mask_bool: np.ndarray) -> int:
    """
    Count active pixels in one boolean mask.
    """
    return int(np.count_nonzero(mask_bool))


def compute_region_count_stats(mask_map: Dict[str, np.ndarray]) -> Dict[str, int]:
    """
    Compute region counts and overlap diagnostics on boolean masks.
    """
    edit = mask_map["edit"]
    border = mask_map["border"]
    protect = mask_map["protect"]

    total_pixels = int(edit.size)
    uncovered = int(total_pixels - np.count_nonzero(edit | border | protect))

    return {
        "edit_pixels": count_active(edit),
        "border_pixels": count_active(border),
        "protect_pixels": count_active(protect),
        "overlap_edit_border_pixels": count_active(edit & border),
        "overlap_edit_protect_pixels": count_active(edit & protect),
        "overlap_border_protect_pixels": count_active(border & protect),
        "uncovered_pixels": uncovered,
    }


def compare_png_counts_to_13a_final_stats(
    png_counts: Dict[str, int],
    final_stats: Dict[str, Any],
    total_pixels: int,
    epsilon_ratio: float,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """
    Check consistency between metric mask PNG counts and 13a final_stats.

    Tolerance is controlled by EPSILON_RATIO and converted to pixel tolerance.
    """
    tolerance_pixels = max(0, int(total_pixels * max(float(epsilon_ratio), 0.0)))
    messages: List[str] = []
    details: Dict[str, Any] = {
        "tolerance_pixels": tolerance_pixels,
        "per_key": {},
    }

    keys = [
        "edit_pixels",
        "border_pixels",
        "protect_pixels",
        "overlap_edit_border_pixels",
        "overlap_edit_protect_pixels",
        "overlap_border_protect_pixels",
        "uncovered_pixels",
    ]

    ok = True
    for k in keys:
        observed = int(png_counts.get(k, -999999))
        expected = int(final_stats.get(k, -999998))
        delta = abs(observed - expected)
        within_tol = delta <= tolerance_pixels
        details["per_key"][k] = {
            "observed_png": observed,
            "expected_json": expected,
            "absolute_delta": delta,
            "within_tolerance": within_tol,
        }
        if not within_tol:
            ok = False
            messages.append(
                f"Mismatch PNG/JSON su {k}: observed={observed}, expected={expected}, delta={delta}."
            )

    if ok:
        messages.append("Coerenza PNG metrici vs final_stats: OK.")

    return ok, messages, details


# -----------------------------------------------------------------------------
# IMAGE VALIDATION AND PREPARATION
# -----------------------------------------------------------------------------

def validate_dimensions(
    original_rgb: np.ndarray,
    generated_rgb: np.ndarray,
    mask_map: Dict[str, np.ndarray],
) -> Tuple[bool, List[str]]:
    """
    Validate dimensional consistency among original, generated, and masks.
    """
    messages: List[str] = []
    ok = True

    h, w = original_rgb.shape[:2]

    if generated_rgb.shape[:2] != (h, w):
        ok = False
        messages.append(
            f"Dimension mismatch generated image: generated={generated_rgb.shape[:2]}, expected={(h, w)}"
        )

    for name, mask in mask_map.items():
        if mask.shape != (h, w):
            ok = False
            messages.append(
                f"Dimension mismatch mask {name}: mask={mask.shape}, expected={(h, w)}"
            )

    if ok:
        messages.append("Dimension check RGB/generated/masks: OK.")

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
        raise ValueError(
            "RESIZE_MODE non valido. Valori ammessi: nearest, linear, area, cubic, lanczos."
        )
    return cv2.resize(image_rgb, (target_w, target_h), interpolation=interpolation_map[mode_norm])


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
    Resolve 13a output directory.
    """
    configured_metric_dir = None if is_placeholder_path(INPUT_METRIC_REGIONS_DIR) else INPUT_METRIC_REGIONS_DIR
    return metrics_cfg.resolve_metric_regions_dir(
        dataset_unit_dir=dataset_unit_dir,
        dataset_unit_name=dataset_unit_name,
        input_metric_regions_dir=(
            cli_metric_regions_dir if cli_metric_regions_dir is not None else configured_metric_dir
        ),
    )


def is_specified_text(value: str | None) -> bool:
    """
    Check whether a string contains an explicit non-placeholder value.
    """
    if value is None:
        return False
    txt = str(value).strip()
    if not txt:
        return False
    if "SET_" in txt.upper():
        return False
    return True


def resolve_default_generated_image_dir() -> Path:
    """
    Resolve generated image directory from configuration.
    """
    return metrics_cfg.resolve_generated_image_dir(INPUT_GENERATED_IMAGE_DIR)


def resolve_generated_image_paths(
    cli_generated_image: Path | None,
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
        input_generated_image_path=cli_generated_image if cli_generated_image is not None else INPUT_GENERATED_IMAGE_PATH,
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
    cli_generated_image: Path | None,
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
        cli_generated_image=cli_generated_image,
        cli_generated_image_dir=cli_generated_image_dir,
        cli_generated_image_name=cli_generated_image_name,
        cli_generated_image_glob=cli_generated_image_glob,
        cli_use_single_generated_image=cli_use_single_generated_image,
        cli_recursive_image_search=cli_recursive_image_search,
    )[0]


def resolve_generated_image_paths_from_dir(
    generated_image_dir: Path,
    generated_image_name: str | None,
    generated_image_glob: str | None,
) -> List[Path]:
    """
    Resolve one or many generated images from a directory.

    Rule:
    - if name is specified, select only that file;
    - if name is not specified, select all files matching glob.
    """
    return metrics_cfg.discover_generated_image_paths(
        use_single_generated_image=True if is_specified_text(generated_image_name) else False,
        input_generated_image_path=None,
        input_generated_image_dir=generated_image_dir,
        input_generated_image_name=generated_image_name,
        input_generated_image_glob=generated_image_glob,
        recursive_image_search=False,
    )


def collect_generated_image_candidates(generated_image_dir: Path, pattern: str) -> List[Path]:
    """
    Collect image candidates from directory using one glob pattern.
    """
    return metrics_cfg.collect_generated_image_candidates(
        generated_image_dir=generated_image_dir,
        pattern=pattern,
        recursive=False,
    )

def resolve_output_dir(
    dataset_unit_name: str,
    generated_image_path: Path,
    cli_output_dir: Path | None,
    multiple_images: bool = False,
) -> Path:
    """
    Resolve output directory for this single-image metric run.
    """
    output_override = cli_output_dir if cli_output_dir is not None else OUTPUT_DIR
    return metrics_cfg.build_metric_output_dir_for_image(
        dataset_unit_name=dataset_unit_name,
        generated_image_path=generated_image_path,
        metrics_version_dirname=metrics_cfg.METRICS_SINGLE_VERSION_DIRNAME,
        output_dir_override=output_override,
        multiple_images=multiple_images,
    )


def derive_default_output_dir_from_generated_path(
    dataset_unit_name: str,
    generated_image_path: Path,
) -> Path:
    """
    Derive output directory by mirroring run structure of generated image.

    Preferred output structure:
    output/<scene>_out/metrics_single_v1/<mirrored_generated_parent>/<dataset_unit_name>/<image_stem>

    If the generated image is under output/<scene>_out/... the same subtree
    is preserved to keep multi-source experiments ordered and traceable.
    """
    parent_dir = derive_default_output_parent_dir_from_generated_path(dataset_unit_name, generated_image_path)
    generated_abs = resolve_project_path(generated_image_path)
    return parent_dir / generated_abs.stem


def derive_default_output_parent_dir_from_generated_path(
    dataset_unit_name: str,
    generated_image_path: Path,
) -> Path:
    """
    Derive parent output directory without image stem.
    """
    return metrics_cfg.derive_metric_output_parent_dir_from_generated_path(
        dataset_unit_name=dataset_unit_name,
        generated_image_path=generated_image_path,
        metrics_version_dirname=metrics_cfg.METRICS_SINGLE_VERSION_DIRNAME,
    )


def resolve_batch_summary_output_path(
    dataset_unit_name: str,
    reference_generated_image_path: Path,
    cli_output_dir: Path | None,
) -> Path:
    """
    Resolve the summary JSON path for batch execution.
    """
    output_override = cli_output_dir if cli_output_dir is not None else OUTPUT_DIR
    return metrics_cfg.build_metric_batch_summary_path(
        dataset_unit_name=dataset_unit_name,
        reference_generated_image_path=reference_generated_image_path,
        metrics_version_dirname=metrics_cfg.METRICS_SINGLE_VERSION_DIRNAME,
        summary_json_name=BATCH_SUMMARY_JSON_NAME,
        output_dir_override=output_override,
    )


# -----------------------------------------------------------------------------
# 13A CONTRACT VALIDATION
# -----------------------------------------------------------------------------

def extract_13a_contract(region_meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract mandatory contract fields from 13a JSON with alias handling.

    Required conceptual fields:
    - validation_passed
    - final_stats (or final_statistics)
    - png_export_consistency (or equivalent alias)
    - exported_files (or saved_files)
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

    exported_files = region_meta.get("exported_files")
    if exported_files is None:
        exported_files = region_meta.get("saved_files")
    if not isinstance(exported_files, list):
        exported_files = []

    return {
        "validation_passed": bool(region_meta.get("validation_passed", False)),
        "final_stats": final_stats,
        "png_export_consistency": bool(png_export_consistency),
        "exported_files": [str(x) for x in exported_files if isinstance(x, str)],
    }


def validate_13a_contract(
    contract: Dict[str, Any],
    fail_if_region_validation_failed: bool,
    fail_if_png_json_counts_mismatch: bool,
) -> Tuple[bool, List[str]]:
    """
    Validate mandatory 13a contract before metric computation.
    """
    messages: List[str] = []
    ok = True

    required_final_stat_keys = [
        "edit_pixels",
        "border_pixels",
        "protect_pixels",
        "overlap_edit_border_pixels",
        "overlap_edit_protect_pixels",
        "overlap_border_protect_pixels",
        "uncovered_pixels",
    ]
    missing_keys = [k for k in required_final_stat_keys if k not in contract["final_stats"]]
    if missing_keys:
        ok = False
        messages.append(
            "13a JSON non contiene tutte le chiavi in final_stats/final_statistics: "
            + ", ".join(missing_keys)
        )

    if not contract["validation_passed"]:
        msg = "13a validation_passed risulta False."
        if fail_if_region_validation_failed:
            ok = False
            messages.append(msg)
        else:
            messages.append("Warning: " + msg)

    if not contract["png_export_consistency"]:
        msg = "13a png_export_consistency risulta False."
        if fail_if_png_json_counts_mismatch:
            ok = False
            messages.append(msg)
        else:
            messages.append("Warning: " + msg)

    if not contract["exported_files"]:
        messages.append("Warning: exported_files/saved_files non presente o vuoto in 13a.")

    return ok, messages


if __name__ == "__main__":
    main()
