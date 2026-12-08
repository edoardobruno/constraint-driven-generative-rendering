"""
Script: 14b_metrics_presentation.py

Purpose
- Build a compact multi-scene presentation package from already-computed metrics.
- Do not recompute metrics: consume only existing aggregated/visual outputs.
- Produce presentation-ready cross-scene charts, curated visual galleries, and summaries.

Methodological scope
- Active metric families: M1, M2, M3, M4, M6.
- M5 is intentionally excluded.
- Scene-level aggregation uses robust median per submodel and metric.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Matplotlib cache redirected for WSL robustness.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib.pyplot as plt


# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = Path(".")
OUTPUT_DIR = PROJECT_ROOT / "output" / "multiscene_report"

SCENES = ["render_01", "render_02", "render_03", "render_04", "render_05", "render_06"]

MODEL_GROUPS = {
    "SD1.5": ["06_sd15_CN", "06_sd15_ui_loop_CN", "06b_sd15_CN_lora"],
    "SDXL": ["07_sdxl_CN", "07_sdxl_ui_loop_CN", "07b_sdxl_CN_lora"],
    "Gemini": ["gemini-2.5-flash-image", "gemini-3-pro-image-preview"],
    "OpenAI": ["gpt-image-1", "gpt-image-1.5", "gpt-image-1-mini"],
}

MODEL_DISPLAY_LABELS = {
    "06_sd15_CN": "SD1.5 CN",
    "06_sd15_ui_loop_CN": "SD1.5 Loop",
    "06b_sd15_CN_lora": "SD1.5 LoRA",
    "07_sdxl_CN": "SDXL CN",
    "07_sdxl_ui_loop_CN": "SDXL Loop",
    "07b_sdxl_CN_lora": "SDXL LoRA",
    "gemini-2.5-flash-image": "Gemini 2.5 Flash",
    "gemini-3-pro-image-preview": "Gemini 3 Pro",
    "gpt-image-1": "GPT-img-1",
    "gpt-image-1.5": "GPT-img-1.5",
    "gpt-image-1-mini": "GPT-img-mini",
}

SCENE_RUN_SELECTION = {
    "render_01": {
        "06_sd15_CN": "run_0001",
        "06_sd15_ui_loop_CN": "run_0001",
        "06b_sd15_CN_lora": "run_0001",
        "07_sdxl_CN": "run_0001",
        "07_sdxl_ui_loop_CN": "run_0001",
        "07b_sdxl_CN_lora": "run_0001",
        "gemini-2.5-flash-image": "single_turn_001",
        "gemini-3-pro-image-preview": "single_turn_001",
        "gpt-image-1": "run_openai_001",
        "gpt-image-1.5": "run_openai_001",
        "gpt-image-1-mini": "run_openai_001",
    },
    "render_02": {
        "06_sd15_CN": "run_0001",
        "06_sd15_ui_loop_CN": "run_0001",
        "06b_sd15_CN_lora": "run_0001",
        "07_sdxl_CN": "run_0001",
        "07_sdxl_ui_loop_CN": "run_0001",
        "07b_sdxl_CN_lora": "run_0001",
        "gemini-2.5-flash-image": "single_turn_001",
        "gemini-3-pro-image-preview": "single_turn_001",
        "gpt-image-1": "run_openai_001",
        "gpt-image-1.5": "run_openai_001",
        "gpt-image-1-mini": "run_openai_001",
    },
    "render_03": {
        "06_sd15_CN": "run_0001",
        "06_sd15_ui_loop_CN": "run_0001",
        "06b_sd15_CN_lora": "run_0001",
        "07_sdxl_CN": "run_0001",
        "07_sdxl_ui_loop_CN": "run_0001",
        "07b_sdxl_CN_lora": "run_0001",
        "gemini-2.5-flash-image": "single_turn_001",
        "gemini-3-pro-image-preview": "single_turn_001",
        "gpt-image-1": "run_openai_001",
        "gpt-image-1.5": "run_openai_001",
        "gpt-image-1-mini": "run_openai_001",
    },
    "render_04": {
        "06_sd15_CN": "run_0001",
        "06_sd15_ui_loop_CN": "run_0001",
        "06b_sd15_CN_lora": "run_0001",
        "07_sdxl_CN": "run_0001",
        "07_sdxl_ui_loop_CN": "run_0001",
        "07b_sdxl_CN_lora": "run_0001",
        "gemini-2.5-flash-image": "single_turn_001",
        "gemini-3-pro-image-preview": "single_turn_001",
        "gpt-image-1": "run_openai_001",
        "gpt-image-1.5": "run_openai_001",
        "gpt-image-1-mini": "run_openai_001",
    },
    "render_05": {
        "06_sd15_CN": "run_0001",
        "06_sd15_ui_loop_CN": "run_0001",
        "06b_sd15_CN_lora": "run_0001",
        "07_sdxl_CN": "run_0001",
        "07_sdxl_ui_loop_CN": "run_0001",
        "07b_sdxl_CN_lora": "run_0001",
        "gemini-2.5-flash-image": "single_turn_002",
        "gemini-3-pro-image-preview": "single_turn_002",
        "gpt-image-1": "run_openai_003",
        "gpt-image-1.5": "run_openai_003",
        "gpt-image-1-mini": "run_openai_003",
    },
    "render_06": {
        "06_sd15_CN": "run_0001",
        "06_sd15_ui_loop_CN": "run_0001",
        "06b_sd15_CN_lora": "run_0001",
        "07_sdxl_CN": "run_0001",
        "07_sdxl_ui_loop_CN": "run_0001",
        "07b_sdxl_CN_lora": "run_0001",
        "gemini-2.5-flash-image": "single_turn_001",
        "gemini-3-pro-image-preview": "single_turn_001",
        "gpt-image-1": "run_openai_001",
        "gpt-image-1.5": "run_openai_001",
        "gpt-image-1-mini": "run_openai_001",
    },
}

TOP_N_MODELS_GALLERY = 3

METRIC_SPECS = {
    "M1": {
        "column": "edit_changed_ratio",
        "direction": "max",
        "name": "ROI edit magnitude",
        "label": "M1 Edit (\u2191)",
        "fmt": "{:.3f}",
    },
    "M2": {
        "column": "protect_changed_ratio",
        "direction": "min",
        "name": "Protected region preservation",
        "label": "M2 Protect (\u2193)",
        "fmt": "{:.3f}",
    },
    "M3": {
        "column": "border_changed_ratio",
        "direction": "min",
        "name": "Border leakage",
        "label": "M3 Border (\u2193)",
        "fmt": "{:.3f}",
    },
    "M4": {
        "column": "distance_lab_generated_to_target",
        "direction": "min",
        "name": "Color accuracy",
        "label": "M4 Color (\u2193)",
        "fmt": "{:.2f}",
    },
    "M6": {
        "column": "highpass_correlation",
        "direction": "max",
        "name": "Surface texture consistency",
        "label": "M6 Texture (\u2191)",
        "fmt": "{:.3f}",
    },
}

METRIC_ORDER = ["M1", "M2", "M3", "M4", "M6"]
METRIC_WEIGHTS = {metric_id: 1.0 for metric_id in METRIC_ORDER}

GROUP_COLORS = {
    "SD1.5": "#1f77b4",
    "SDXL": "#ff7f0e",
    "Gemini": "#2ca02c",
    "OpenAI": "#d62728",
}

STABILITY_METRIC_ID = "M4"

PANEL_NAME_MAP = {
    "panel_overview": ("panel_overview_scene_*.png", "panel_overview"),
    "panel_m1": ("panel_m1_*.png", "panel_m1_roi"),
    "panel_m2": ("panel_m2_*.png", "panel_m2_protection"),
    "panel_m3": ("panel_m3_*.png", "panel_m3_border"),
    "panel_m4": ("panel_m4_*.png", "panel_m4_color"),
    "panel_m6": ("panel_m6_*.png", "panel_m6_texture"),
}

CHART_TOP_MODELS_MAP = {
    "M1": "chart_m1*_top_models_bar.png",
    "M2": "chart_m2*_top_models_bar.png",
    "M3": "chart_m3*_top_models_bar.png",
    "M4": "chart_m4*_top_models_bar.png",
    "M6": "chart_m6*_top_models_bar.png",
}


# =============================================================================
# UTILITIES
# =============================================================================


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def safe_slug(value: str) -> str:
    text = normalize_text(value).lower()
    if not text:
        return "na"
    out = []
    for ch in text:
        out.append(ch if ch.isalnum() or ch in {"-"} else "_")
    slug = "".join(out)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "na"


def ensure_dir(path_dir: Path) -> None:
    path_dir.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def detect_effective_project_root(config_root: Path) -> Path:
    """
    Prefer explicit drive path for production; fallback to local repo root when needed.
    """
    if config_root.exists():
        return config_root.resolve()
    local_root = Path(__file__).resolve().parent.parent
    return local_root.resolve()


def metric_value_format(metric_id: str, value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "na"
    fmt = METRIC_SPECS[metric_id]["fmt"]
    return fmt.format(float(value))


def metric_direction(metric_id: str) -> str:
    return str(METRIC_SPECS[metric_id]["direction"]).strip().lower()


def metric_column(metric_id: str) -> str:
    return str(METRIC_SPECS[metric_id]["column"]).strip()


def parse_gemini_identity(source_identity_path: str) -> Tuple[str, str]:
    """
    Parse gemini submodel and run identifier from source identity path.
    Example: runs_gemini/single_turn_001/gemini-2.5-flash-image
    """
    text = normalize_text(source_identity_path).replace("\\", "/")
    if not text:
        return "", ""
    match = re.search(r"runs_gemini/(single_turn_[^/]+)/([^/]+)", text)
    if match:
        return match.group(2).strip(), match.group(1).strip()
    return "", ""


def build_submodel_to_group(model_groups: Dict[str, List[str]]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for group_name, models in model_groups.items():
        for model in models:
            mapping[model] = group_name
    return mapping


def first_existing_by_glob(root_dir: Path, pattern: str) -> Optional[Path]:
    matches = sorted(root_dir.glob(pattern))
    return matches[0] if matches else None


def resolve_existing_path(project_root: Path, path_text: Any) -> Optional[Path]:
    """
    Resolve absolute/relative paths robustly across local (WSL) and Drive production paths.
    """
    raw = normalize_text(path_text)
    if not raw:
        return None

    text = raw.replace("\\", "/")
    candidates: List[Path] = []

    # Direct path candidate.
    candidates.append(Path(text))

    # Windows drive path mapped to /mnt/<drive>/...
    drive_match = re.match(r"^([A-Za-z]):/(.*)$", text)
    if drive_match:
        drive = drive_match.group(1).lower()
        rest = drive_match.group(2)
        candidates.append(Path(f"/mnt/{drive}/{rest}"))

    lower_text = text.lower()

    # Project-relative fallback via project folder marker.
    marker = "/constraint-driven-generative-rendering/"
    marker_idx = lower_text.find(marker)
    if marker_idx >= 0:
        rel = text[marker_idx + len(marker) :]
        candidates.append(project_root / Path(rel))

    # Fallback from /output/... absolute snippets.
    output_marker = "/output/"
    output_idx = lower_text.find(output_marker)
    if output_idx >= 0:
        rel_output = text[output_idx + len(output_marker) :]
        candidates.append(project_root / "output" / Path(rel_output))

    # Direct project-relative string.
    if text.lower().startswith("output/") or text.lower().startswith("src/"):
        candidates.append(project_root / Path(text))

    # Generic relative fallback.
    candidate_rel = Path(text)
    if not candidate_rel.is_absolute():
        candidates.append(project_root / candidate_rel)

    seen: set[str] = set()
    deduped: List[Path] = []
    for candidate in candidates:
        key = str(candidate).replace("\\", "/").lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)

    for candidate in deduped:
        if candidate.exists():
            return candidate.resolve()

    return None


def copy_file_if_exists(src: Optional[Path], dst: Path, warnings: List[str], warning_context: str) -> bool:
    if src is None:
        warnings.append(f"Missing source path: {warning_context}")
        return False
    if not src.is_file():
        warnings.append(f"File not found: {src} ({warning_context})")
        return False
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)
    return True


# =============================================================================
# DATA LOADING
# =============================================================================


def expand_scene_run_selection(scenes: Sequence[str]) -> Dict[str, Dict[str, str]]:
    expected_submodels = sorted({sub for models in MODEL_GROUPS.values() for sub in models})
    expanded: Dict[str, Dict[str, str]] = {}

    missing_scenes = [scene for scene in scenes if scene not in SCENE_RUN_SELECTION]
    if missing_scenes:
        raise ValueError(
            "SCENE_RUN_SELECTION must explicitly define all scenes. Missing: "
            + ", ".join(missing_scenes)
        )

    for scene in scenes:
        scene_selection = dict(SCENE_RUN_SELECTION[scene])
        missing_submodels = [sub for sub in expected_submodels if sub not in scene_selection]
        if missing_submodels:
            raise ValueError(
                f"SCENE_RUN_SELECTION[{scene}] is incomplete. Missing submodels: "
                + ", ".join(missing_submodels)
            )
        expanded[scene] = scene_selection

    return expanded


def load_scene_aggregated_rows(
    project_root: Path,
    scene_id: str,
    warnings: List[str],
) -> List[Dict[str, Any]]:
    json_path = (
        project_root
        / "output"
        / f"{scene_id}_out"
        / "metrics"
        / "metrics_aggregated_v1"
        / f"{scene_id}_v1"
        / "scene_metrics_aggregated.json"
    )
    csv_path = json_path.with_suffix(".csv")

    if json_path.is_file():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            rows = payload.get("rows", [])
            if isinstance(rows, list):
                return [row for row in rows if isinstance(row, dict)]
            warnings.append(f"Invalid JSON rows list in {json_path}")
            return []
        except Exception as exc:
            warnings.append(f"Failed reading JSON {json_path}: {exc}")

    if csv_path.is_file():
        try:
            df = pd.read_csv(csv_path)
            return df.to_dict(orient="records")
        except Exception as exc:
            warnings.append(f"Failed reading CSV fallback {csv_path}: {exc}")
            return []

    warnings.append(f"Missing aggregated source for scene {scene_id}: {json_path} / {csv_path}")
    return []


def load_and_filter_data(
    project_root: Path,
    scenes: Sequence[str],
    scene_run_selection: Dict[str, Dict[str, str]],
    warnings: List[str],
) -> pd.DataFrame:
    """
    Load aggregated rows and keep only selected run variants per scene/submodel.
    """
    submodel_to_group = build_submodel_to_group(MODEL_GROUPS)

    records: List[Dict[str, Any]] = []

    for scene_id in scenes:
        rows = load_scene_aggregated_rows(project_root=project_root, scene_id=scene_id, warnings=warnings)
        if not rows:
            continue

        selection = scene_run_selection.get(scene_id, {})

        for row in rows:
            source_group = normalize_text(row.get("source_group"))
            model_name = normalize_text(row.get("model_name"))
            source_run_id = normalize_text(row.get("source_run_id"))
            source_identity_path = normalize_text(row.get("source_identity_path"))

            submodel_key = ""
            effective_run_id = ""

            if source_group == "runs_gemini":
                gemini_model, gemini_run = parse_gemini_identity(source_identity_path)
                if not gemini_model:
                    warnings.append(
                        f"Cannot parse Gemini submodel from source_identity_path (scene={scene_id}): {source_identity_path}"
                    )
                    continue
                submodel_key = gemini_model
                effective_run_id = gemini_run or source_run_id
            else:
                submodel_key = model_name
                effective_run_id = source_run_id

            if submodel_key not in submodel_to_group:
                continue

            selected_run_id = normalize_text(selection.get(submodel_key))
            if not selected_run_id:
                warnings.append(f"Run selection missing for submodel={submodel_key}, scene={scene_id}")
                continue

            if effective_run_id and selected_run_id != effective_run_id:
                continue
            if not effective_run_id:
                warnings.append(
                    f"Missing effective_run_id for submodel={submodel_key}, scene={scene_id}; row skipped"
                )
                continue

            rec = dict(row)
            rec["scene_id"] = scene_id
            rec["submodel_key"] = submodel_key
            rec["group"] = submodel_to_group[submodel_key]
            rec["display_label"] = MODEL_DISPLAY_LABELS.get(submodel_key, submodel_key)
            rec["effective_run_id"] = effective_run_id
            records.append(rec)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)

    for metric_id in METRIC_ORDER:
        col = metric_column(metric_id)
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
            warnings.append(f"Metric column missing in filtered dataframe: {col}")

    df["row_uid"] = np.arange(len(df), dtype=np.int64)
    return df


# =============================================================================
# AGGREGATION AND SCORING
# =============================================================================


def build_scene_level_metrics(
    df_raw: pd.DataFrame,
    warnings: List[str],
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str, str], int]]:
    """
    Build robust scene-level metric table (median over images per scene/submodel).
    Also return representative row mapping for gallery extraction.
    """
    if df_raw.empty:
        return pd.DataFrame(), {}

    rows_out: List[Dict[str, Any]] = []
    representative_row_uid: Dict[Tuple[str, str, str], int] = {}

    grouped = df_raw.groupby(["scene_id", "submodel_key"], dropna=False)

    for (scene_id, submodel_key), chunk in grouped:
        group_name = normalize_text(chunk["group"].iloc[0])
        display_label = normalize_text(chunk["display_label"].iloc[0])

        for metric_id in METRIC_ORDER:
            col = metric_column(metric_id)
            series = pd.to_numeric(chunk[col], errors="coerce").dropna()
            if series.empty:
                continue

            median_value = float(series.median())
            mean_value = float(series.mean())
            std_value = float(series.std(ddof=0)) if len(series) > 1 else 0.0

            # Representative row: nearest value to the metric median.
            chunk_valid = chunk.loc[series.index].copy()
            chunk_valid["_abs_delta"] = (pd.to_numeric(chunk_valid[col], errors="coerce") - median_value).abs()
            chunk_valid = chunk_valid.sort_values(["_abs_delta", "generated_image_name"], ascending=[True, True])
            rep_uid = int(chunk_valid["row_uid"].iloc[0])
            representative_row_uid[(metric_id, scene_id, submodel_key)] = rep_uid

            rows_out.append(
                {
                    "scene_id": scene_id,
                    "submodel_key": submodel_key,
                    "group": group_name,
                    "display_label": display_label,
                    "metric_id": metric_id,
                    "metric_column": col,
                    "scene_metric_median": median_value,
                    "scene_metric_mean": mean_value,
                    "scene_metric_std": std_value,
                    "n_images_scene": int(len(series)),
                    "representative_row_uid": rep_uid,
                }
            )

    if not rows_out:
        warnings.append("No scene-level rows computed.")
        return pd.DataFrame(), representative_row_uid

    return pd.DataFrame(rows_out), representative_row_uid


def compute_cross_scene_scores(
    df_scene: pd.DataFrame,
    scenes: Sequence[str],
    warnings: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute cross-scene scores by submodel and metric, normalization, and overall ranking.

    Returns
    - df_cross_metric: one row per submodel x metric
    - df_overall: one row per submodel with composite score
    - df_group_metric_best: one row per group x metric (best submodel for that metric)
    - df_group_representative: one row per group (best overall submodel)
    """
    if df_scene.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df_cross_metric = (
        df_scene.groupby(["submodel_key", "group", "display_label", "metric_id"], as_index=False)
        .agg(
            metric_mean=("scene_metric_median", "mean"),
            metric_std=("scene_metric_median", lambda x: float(np.std(x, ddof=0)) if len(x) > 1 else 0.0),
            n_scenes=("scene_id", "nunique"),
            avg_images_per_scene=("n_images_scene", "mean"),
        )
        .copy()
    )

    df_cross_metric["metric_norm_score"] = np.nan

    for metric_id in METRIC_ORDER:
        mask = df_cross_metric["metric_id"] == metric_id
        values = pd.to_numeric(df_cross_metric.loc[mask, "metric_mean"], errors="coerce")
        if values.empty:
            warnings.append(f"No cross-scene values for metric {metric_id}")
            continue

        v_min = float(values.min())
        v_max = float(values.max())
        span = v_max - v_min
        direction = metric_direction(metric_id)

        if span <= 0:
            df_cross_metric.loc[mask, "metric_norm_score"] = 1.0
            continue

        if direction == "max":
            df_cross_metric.loc[mask, "metric_norm_score"] = (
                (df_cross_metric.loc[mask, "metric_mean"] - v_min) / span
            )
        else:
            df_cross_metric.loc[mask, "metric_norm_score"] = (
                (v_max - df_cross_metric.loc[mask, "metric_mean"]) / span
            )

    overall_rows: List[Dict[str, Any]] = []

    for (submodel_key, group_name, display_label), chunk in df_cross_metric.groupby(
        ["submodel_key", "group", "display_label"], as_index=False
    ):
        score_sum = 0.0
        weight_sum = 0.0

        metric_payload: Dict[str, Any] = {}

        for metric_id in METRIC_ORDER:
            part = chunk.loc[chunk["metric_id"] == metric_id]
            if part.empty:
                continue
            row = part.iloc[0]
            norm_score = row["metric_norm_score"]
            if pd.isna(norm_score):
                continue
            weight = float(METRIC_WEIGHTS.get(metric_id, 1.0))
            score_sum += float(norm_score) * weight
            weight_sum += weight
            metric_payload[metric_id] = {
                "mean": float(row["metric_mean"]),
                "std": float(row["metric_std"]),
                "n_scenes": int(row["n_scenes"]),
                "avg_images_per_scene": float(row["avg_images_per_scene"]),
                "norm_score": float(row["metric_norm_score"]),
            }

        if weight_sum <= 0:
            continue

        scene_coverages = [int(metric_payload[mid]["n_scenes"]) for mid in metric_payload.keys()]
        min_scene_coverage = min(scene_coverages) if scene_coverages else 0
        scene_coverage_ratio = float(min_scene_coverage) / float(max(len(scenes), 1))

        overall_rows.append(
            {
                "submodel_key": submodel_key,
                "group": group_name,
                "display_label": display_label,
                "composite_score": float(score_sum / weight_sum),
                "metrics_available": int(len(metric_payload)),
                "scene_coverage_min": int(min_scene_coverage),
                "scene_coverage_ratio": scene_coverage_ratio,
                "metric_payload": metric_payload,
            }
        )

    if not overall_rows:
        warnings.append("No overall composite rows computed.")
        return df_cross_metric, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df_overall = pd.DataFrame(overall_rows).sort_values("composite_score", ascending=False).reset_index(drop=True)
    df_overall["rank_overall"] = np.arange(1, len(df_overall) + 1)

    # Best submodel per group and metric (for grouped charts/heatmaps).
    group_metric_rows: List[Dict[str, Any]] = []
    for (group_name, metric_id), chunk in df_cross_metric.groupby(["group", "metric_id"], as_index=False):
        direction = metric_direction(metric_id)
        if direction == "max":
            best_idx = chunk["metric_mean"].idxmax()
        else:
            best_idx = chunk["metric_mean"].idxmin()
        best_row = chunk.loc[best_idx]
        group_metric_rows.append(
            {
                "group": group_name,
                "metric_id": metric_id,
                "submodel_key": normalize_text(best_row["submodel_key"]),
                "display_label": normalize_text(best_row["display_label"]),
                "metric_mean": float(best_row["metric_mean"]),
                "metric_std": float(best_row["metric_std"]),
                "metric_norm_score": float(best_row["metric_norm_score"]),
            }
        )

    df_group_metric_best = pd.DataFrame(group_metric_rows)

    # Best representative submodel per group by overall composite.
    group_rep_rows: List[Dict[str, Any]] = []
    for group_name, chunk in df_overall.groupby("group", as_index=False):
        best_row = chunk.sort_values("composite_score", ascending=False).iloc[0]
        group_rep_rows.append(
            {
                "group": group_name,
                "submodel_key": normalize_text(best_row["submodel_key"]),
                "display_label": normalize_text(best_row["display_label"]),
                "composite_score": float(best_row["composite_score"]),
            }
        )
    df_group_representative = pd.DataFrame(group_rep_rows)

    return df_cross_metric, df_overall, df_group_metric_best, df_group_representative


# =============================================================================
# PLOTTING
# =============================================================================


def save_figure(fig: plt.Figure, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_g1_heatmap_groups(df_group_metric_best: pd.DataFrame, out_path: Path, warnings: List[str]) -> None:
    """
    G1: Heatmap 4 groups x 5 metrics (principal slide).
    """
    if df_group_metric_best.empty:
        warnings.append("G1 skipped: group metric table is empty.")
        return

    groups = [g for g in MODEL_GROUPS.keys() if g in set(df_group_metric_best["group"])]
    metrics = list(METRIC_ORDER)

    score_matrix = np.full((len(groups), len(metrics)), np.nan, dtype=float)
    value_matrix = np.full((len(groups), len(metrics)), np.nan, dtype=float)
    label_matrix: List[List[str]] = [["" for _ in metrics] for _ in groups]

    for i, group_name in enumerate(groups):
        for j, metric_id in enumerate(metrics):
            part = df_group_metric_best[
                (df_group_metric_best["group"] == group_name) & (df_group_metric_best["metric_id"] == metric_id)
            ]
            if part.empty:
                continue
            row = part.iloc[0]
            score_matrix[i, j] = float(row["metric_norm_score"])
            value_matrix[i, j] = float(row["metric_mean"])
            label_matrix[i][j] = normalize_text(row["display_label"])

    fig, ax = plt.subplots(figsize=(11, 5.8))
    cmap = plt.get_cmap("RdYlGn")
    im = ax.imshow(score_matrix, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_yticks(np.arange(len(groups)))
    ax.set_xticklabels([METRIC_SPECS[mid]["label"] for mid in metrics], fontsize=10)
    ax.set_yticklabels(groups, fontsize=11)

    for i in range(len(groups)):
        for j in range(len(metrics)):
            if np.isnan(score_matrix[i, j]):
                txt = "na"
            else:
                metric_id = metrics[j]
                raw_txt = metric_value_format(metric_id, value_matrix[i, j])
                model_txt = label_matrix[i][j]
                txt = f"{raw_txt}\n{model_txt}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="black")

    ax.set_title("G1 - Group Heatmap (best submodel per group/metric)", fontsize=13, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.03)
    cbar.set_label("Normalized quality score (0-1)", fontsize=9)

    save_figure(fig, out_path)


def plot_g2_scatter_m2_vs_m4(
    df_cross_metric: pd.DataFrame,
    df_overall: pd.DataFrame,
    out_path: Path,
    warnings: List[str],
) -> None:
    """
    G2: Trade-off scatter M2 vs M4 on submodel means.
    """
    if df_cross_metric.empty:
        warnings.append("G2 skipped: cross metric table is empty.")
        return

    m2 = df_cross_metric[df_cross_metric["metric_id"] == "M2"][
        ["submodel_key", "group", "display_label", "metric_mean"]
    ].rename(columns={"metric_mean": "m2"})
    m4 = df_cross_metric[df_cross_metric["metric_id"] == "M4"][
        ["submodel_key", "metric_mean"]
    ].rename(columns={"metric_mean": "m4"})

    df = m2.merge(m4, on="submodel_key", how="inner")
    if df.empty:
        warnings.append("G2 skipped: M2/M4 merge is empty.")
        return

    fig, ax = plt.subplots(figsize=(9.8, 6.4))

    for group_name, chunk in df.groupby("group"):
        ax.scatter(
            chunk["m2"],
            chunk["m4"],
            s=90,
            alpha=0.9,
            label=group_name,
            color=GROUP_COLORS.get(group_name, "#666666"),
            edgecolors="white",
            linewidths=0.8,
        )
        for _, row in chunk.iterrows():
            ax.annotate(
                normalize_text(row["display_label"]),
                (float(row["m2"]), float(row["m4"])),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
            )

    if not df_overall.empty:
        best_sub = normalize_text(df_overall.sort_values("composite_score", ascending=False).iloc[0]["submodel_key"])
        best_row = df[df["submodel_key"] == best_sub]
        if not best_row.empty:
            bx = float(best_row.iloc[0]["m2"])
            by = float(best_row.iloc[0]["m4"])
            ax.scatter([bx], [by], s=220, facecolors="none", edgecolors="black", linewidths=2.0, zorder=5)
            ax.annotate("Best composite", (bx, by), textcoords="offset points", xytext=(8, -14), fontsize=8)

    med_x = float(df["m2"].median())
    med_y = float(df["m4"].median())
    ax.axvline(med_x, linestyle="--", linewidth=1.0, color="#555555", alpha=0.7)
    ax.axhline(med_y, linestyle="--", linewidth=1.0, color="#555555", alpha=0.7)

    ax.set_xlabel("M2 - protect_changed_ratio (lower is better)", fontsize=10)
    ax.set_ylabel("M4 - distance_lab_generated_to_target (lower is better)", fontsize=10)
    ax.set_title("G2 - Trade-off map: Protection vs Color Accuracy", fontsize=13)
    ax.grid(alpha=0.25)
    ax.legend(title="Groups", fontsize=9, title_fontsize=9, loc="upper right")

    # Ideal point guide.
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    ax.annotate(
        "Ideal zone",
        xy=(x_min + 0.03 * (x_max - x_min), y_min + 0.03 * (y_max - y_min)),
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#999999", alpha=0.9),
    )

    save_figure(fig, out_path)


def plot_g3_grouped_bars(df_group_metric_best: pd.DataFrame, out_path: Path, warnings: List[str]) -> None:
    """
    G3: Grouped bar chart (5 metric clusters x 4 groups) on normalized quality scores.
    """
    if df_group_metric_best.empty:
        warnings.append("G3 skipped: group metric table is empty.")
        return

    groups = list(MODEL_GROUPS.keys())
    metrics = list(METRIC_ORDER)

    bar_values = np.full((len(groups), len(metrics)), np.nan, dtype=float)
    bar_stds = np.full((len(groups), len(metrics)), np.nan, dtype=float)
    bar_model = [["" for _ in metrics] for _ in groups]

    # Range map for rough std normalization.
    range_map: Dict[str, float] = {}
    for metric_id in metrics:
        chunk = df_group_metric_best[df_group_metric_best["metric_id"] == metric_id]
        if chunk.empty:
            range_map[metric_id] = 0.0
            continue
        vals = pd.to_numeric(chunk["metric_mean"], errors="coerce")
        range_map[metric_id] = float(vals.max() - vals.min())

    for i, group_name in enumerate(groups):
        for j, metric_id in enumerate(metrics):
            part = df_group_metric_best[
                (df_group_metric_best["group"] == group_name) & (df_group_metric_best["metric_id"] == metric_id)
            ]
            if part.empty:
                continue
            row = part.iloc[0]
            bar_values[i, j] = float(row["metric_norm_score"])
            span = range_map.get(metric_id, 0.0)
            if span > 0:
                bar_stds[i, j] = float(row["metric_std"]) / span
            else:
                bar_stds[i, j] = 0.0
            bar_model[i][j] = normalize_text(row["display_label"])

    fig, ax = plt.subplots(figsize=(12.3, 6.1))
    x = np.arange(len(metrics))
    width = 0.18

    for i, group_name in enumerate(groups):
        offsets = x + (i - (len(groups) - 1) / 2.0) * width
        vals = bar_values[i]
        errs = np.nan_to_num(bar_stds[i], nan=0.0)

        ax.bar(
            offsets,
            np.nan_to_num(vals, nan=0.0),
            width=width,
            label=group_name,
            color=GROUP_COLORS.get(group_name, "#777777"),
            alpha=0.88,
            yerr=errs,
            ecolor="#333333",
            capsize=2,
            linewidth=0.5,
            edgecolor="white",
        )

    # Annotate winning bar per metric with best submodel label.
    for j, metric_id in enumerate(metrics):
        col = bar_values[:, j]
        if np.all(np.isnan(col)):
            continue
        winner_i = int(np.nanargmax(col))
        winner_x = x[j] + (winner_i - (len(groups) - 1) / 2.0) * width
        winner_y = float(col[winner_i])
        win_model = bar_model[winner_i][j]
        ax.annotate(
            win_model,
            (winner_x, winner_y),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
            rotation=0,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_SPECS[mid]["label"] for mid in metrics], fontsize=10)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Normalized quality score (higher is better)", fontsize=10)
    ax.set_title("G3 - Group comparison across metrics (best submodel per group)", fontsize=13)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, fontsize=9, frameon=True)

    save_figure(fig, out_path)


def plot_g4_radar_groups(
    df_cross_metric: pd.DataFrame,
    df_group_representative: pd.DataFrame,
    out_path: Path,
    warnings: List[str],
) -> None:
    """
    G4: Radar chart with one curve per group using best overall submodel in that group.
    """
    if df_cross_metric.empty or df_group_representative.empty:
        warnings.append("G4 skipped: missing cross/group representative data.")
        return

    metrics = list(METRIC_ORDER)
    theta = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    theta = np.concatenate([theta, [theta[0]]])

    fig = plt.figure(figsize=(8.2, 7.2))
    ax = fig.add_subplot(111, polar=True)

    for _, rep in df_group_representative.iterrows():
        group_name = normalize_text(rep["group"])
        submodel_key = normalize_text(rep["submodel_key"])
        label = normalize_text(rep["display_label"])

        vals: List[float] = []
        for metric_id in metrics:
            part = df_cross_metric[
                (df_cross_metric["submodel_key"] == submodel_key) & (df_cross_metric["metric_id"] == metric_id)
            ]
            if part.empty or pd.isna(part.iloc[0]["metric_norm_score"]):
                vals.append(0.0)
            else:
                vals.append(float(part.iloc[0]["metric_norm_score"]))
        vals = vals + [vals[0]]

        color = GROUP_COLORS.get(group_name, "#777777")
        ax.plot(theta, vals, linewidth=2.1, color=color, label=f"{group_name} ({label})")
        ax.fill(theta, vals, color=color, alpha=0.12)

    ax.set_xticks(theta[:-1])
    ax.set_xticklabels([METRIC_SPECS[mid]["label"] for mid in metrics], fontsize=9)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8)
    ax.set_title(
        "G4 - Radar by group representatives\nFixed axis order: M1 \u2192 M2 \u2192 M3 \u2192 M4 \u2192 M6",
        y=1.08,
        fontsize=12,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.33, 1.11), fontsize=8)

    save_figure(fig, out_path)


def plot_g5_stability_heatmap(
    df_scene: pd.DataFrame,
    df_overall: pd.DataFrame,
    out_path: Path,
    warnings: List[str],
) -> None:
    """
    G5: Stability heatmap 11 submodels x 6 scenes for one metric (default: M4).
    """
    metric_id = STABILITY_METRIC_ID
    if metric_id not in METRIC_SPECS:
        warnings.append(f"G5 skipped: unknown stability metric id {metric_id}")
        return

    chunk = df_scene[df_scene["metric_id"] == metric_id].copy()
    if chunk.empty:
        warnings.append("G5 skipped: empty scene metric data for stability metric.")
        return

    rank_order = list(df_overall["submodel_key"]) if not df_overall.empty else sorted(chunk["submodel_key"].unique())
    pivot = chunk.pivot_table(index="submodel_key", columns="scene_id", values="scene_metric_median", aggfunc="mean")

    for sub in rank_order:
        if sub not in pivot.index:
            pivot.loc[sub] = np.nan
    pivot = pivot.loc[rank_order]
    pivot = pivot.reindex(columns=SCENES)

    values = pivot.values.astype(float)
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        warnings.append("G5 skipped: no finite stability values.")
        return

    # Direction-aware color quality conversion.
    v_min = float(np.nanmin(values))
    v_max = float(np.nanmax(values))
    span = v_max - v_min

    score = np.full_like(values, np.nan)
    if span <= 0:
        score[np.isfinite(values)] = 1.0
    else:
        if metric_direction(metric_id) == "max":
            score = (values - v_min) / span
        else:
            score = (v_max - values) / span

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(color="#d9d9d9")
    im = ax.imshow(score, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(SCENES)))
    ax.set_yticks(np.arange(len(rank_order)))
    ax.set_xticklabels(SCENES, fontsize=9)
    ax.set_yticklabels([MODEL_DISPLAY_LABELS.get(sub, sub) for sub in rank_order], fontsize=8)

    for i in range(score.shape[0]):
        for j in range(score.shape[1]):
            if np.isnan(values[i, j]):
                txt = "na"
            else:
                txt = metric_value_format(metric_id, float(values[i, j]))
            ax.text(j, i, txt, ha="center", va="center", fontsize=7)

    ax.set_title("G5 - Stability heatmap by scene (M4 Color)", fontsize=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Direction-aware quality (green=better)", fontsize=8)

    save_figure(fig, out_path)


def plot_g6_heatmap_submodels(df_cross_metric: pd.DataFrame, df_overall: pd.DataFrame, out_path: Path, warnings: List[str]) -> None:
    """
    G6: Detailed appendix heatmap 11 submodels x 5 metrics.
    """
    if df_cross_metric.empty:
        warnings.append("G6 skipped: empty cross metric table.")
        return

    order = list(df_overall["submodel_key"]) if not df_overall.empty else sorted(df_cross_metric["submodel_key"].unique())

    raw_matrix = np.full((len(order), len(METRIC_ORDER)), np.nan)
    score_matrix = np.full((len(order), len(METRIC_ORDER)), np.nan)

    for i, submodel_key in enumerate(order):
        for j, metric_id in enumerate(METRIC_ORDER):
            part = df_cross_metric[
                (df_cross_metric["submodel_key"] == submodel_key) & (df_cross_metric["metric_id"] == metric_id)
            ]
            if part.empty:
                continue
            raw_matrix[i, j] = float(part.iloc[0]["metric_mean"])
            score_matrix[i, j] = float(part.iloc[0]["metric_norm_score"])

    fig, ax = plt.subplots(figsize=(12.0, 7.0))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(color="#d9d9d9")
    im = ax.imshow(score_matrix, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(METRIC_ORDER)))
    ax.set_yticks(np.arange(len(order)))
    ax.set_xticklabels([METRIC_SPECS[mid]["label"] for mid in METRIC_ORDER], fontsize=9)
    ax.set_yticklabels([MODEL_DISPLAY_LABELS.get(sub, sub) for sub in order], fontsize=8)

    for i in range(raw_matrix.shape[0]):
        for j in range(raw_matrix.shape[1]):
            if np.isnan(raw_matrix[i, j]):
                txt = "na"
            else:
                txt = metric_value_format(METRIC_ORDER[j], float(raw_matrix[i, j]))
            ax.text(j, i, txt, ha="center", va="center", fontsize=7)

    ax.set_title("G6 - Detailed heatmap by submodel", fontsize=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Direction-aware quality (green=better)", fontsize=8)

    save_figure(fig, out_path)


# =============================================================================
# ASSET COPYING
# =============================================================================


def copy_scene_panels(project_root: Path, scenes: Sequence[str], output_dir: Path, warnings: List[str]) -> None:
    dst_root = output_dir / "02_panel_per_scena"
    ensure_dir(dst_root)

    for scene_id in scenes:
        scene_visual = (
            project_root
            / "output"
            / f"{scene_id}_out"
            / "metrics"
            / "metrics_visual_report_v1"
            / f"{scene_id}_v1"
        )
        panels_dir = scene_visual / "panels"
        charts_dir = scene_visual / "charts"

        for _, (pattern, short_name) in PANEL_NAME_MAP.items():
            src = first_existing_by_glob(panels_dir, pattern)
            dst = dst_root / f"{scene_id}__{short_name}.png"
            copy_file_if_exists(src, dst, warnings, f"panel {scene_id} pattern={pattern}")

        for metric_id, pattern in CHART_TOP_MODELS_MAP.items():
            src = first_existing_by_glob(charts_dir, pattern)
            dst = dst_root / f"{scene_id}__chart_{metric_id.lower()}_top_models.png"
            copy_file_if_exists(src, dst, warnings, f"chart top-model {scene_id} metric={metric_id}")


def copy_scene_context_overlays(project_root: Path, scenes: Sequence[str], output_dir: Path, warnings: List[str]) -> None:
    dst_root = output_dir / "03_contesto_scene"
    ensure_dir(dst_root)

    for scene_id in scenes:
        src = (
            project_root
            / "output"
            / f"{scene_id}_out"
            / "metrics"
            / "metrics_regions_v1"
            / f"{scene_id}_v1"
            / "overlay_all_regions.png"
        )
        dst = dst_root / f"{scene_id}__overlay_regions.png"
        copy_file_if_exists(src, dst, warnings, f"overlay context {scene_id}")


def resolve_gallery_asset_path(
    project_root: Path,
    row: pd.Series,
    primary_column: str,
    fallback_json_column: str,
    fallback_filename: str,
) -> Optional[Path]:
    primary = resolve_existing_path(project_root, row.get(primary_column))
    if primary is not None:
        return primary

    metrics_json = resolve_existing_path(project_root, row.get(fallback_json_column))
    if metrics_json is not None:
        candidate = metrics_json.parent / fallback_filename
        if candidate.is_file():
            return candidate.resolve()

    return None


def build_gallery(
    project_root: Path,
    output_dir: Path,
    scenes: Sequence[str],
    df_raw: pd.DataFrame,
    df_cross_metric: pd.DataFrame,
    representative_row_uid: Dict[Tuple[str, str, str], int],
    scene_run_selection: Dict[str, Dict[str, str]],
    warnings: List[str],
    top_n_models: int,
) -> Dict[str, Any]:
    """
    Build family galleries for top-N submodels by metric.
    """
    gallery_root = output_dir / "04_best_models_gallery"
    ensure_dir(gallery_root)

    row_lookup = df_raw.set_index("row_uid", drop=False)

    gallery_manifest: Dict[str, Any] = {
        "families": {},
        "top_n": int(top_n_models),
    }

    for metric_id in METRIC_ORDER:
        spec = METRIC_SPECS[metric_id]
        family_slug = f"{metric_id}_{safe_slug(spec['name'])}"
        family_dir = gallery_root / family_slug
        ensure_dir(family_dir)

        metric_chunk = df_cross_metric[df_cross_metric["metric_id"] == metric_id].copy()
        if metric_chunk.empty:
            warnings.append(f"Gallery skipped family {metric_id}: no metric rows")
            continue

        direction = metric_direction(metric_id)
        metric_chunk = metric_chunk.sort_values("metric_mean", ascending=(direction == "min")).reset_index(drop=True)
        top_chunk = metric_chunk.head(top_n_models)

        family_entries: List[Dict[str, Any]] = []

        for rank_idx, (_, rank_row) in enumerate(top_chunk.iterrows(), start=1):
            submodel = normalize_text(rank_row["submodel_key"])
            runs_used = sorted(
                {
                    normalize_text(scene_run_selection.get(scene_id, {}).get(submodel))
                    for scene_id in scenes
                    if normalize_text(scene_run_selection.get(scene_id, {}).get(submodel))
                }
            )
            run_label = runs_used[0] if len(runs_used) == 1 else "mixed_runs"

            rank_dir = family_dir / f"rank_{rank_idx:02d}__{submodel}__{run_label}"
            ensure_dir(rank_dir)

            copied_items: List[Dict[str, Any]] = []

            for scene_id in scenes:
                rep_key = (metric_id, scene_id, submodel)
                if rep_key not in representative_row_uid:
                    warnings.append(f"Gallery representative missing: metric={metric_id}, scene={scene_id}, submodel={submodel}")
                    continue

                uid = representative_row_uid[rep_key]
                if uid not in row_lookup.index:
                    warnings.append(f"Gallery row uid not found: {uid}")
                    continue

                row = row_lookup.loc[uid]
                img_stem = Path(normalize_text(row.get("generated_image_name")) or f"{submodel}_{scene_id}").stem

                to_copy: List[Tuple[Optional[Path], str]] = []

                if metric_id in {"M1", "M2", "M3"}:
                    preview = resolve_gallery_asset_path(
                        project_root,
                        row,
                        primary_column="region_preview_path",
                        fallback_json_column="source_region_metrics_json_path",
                        fallback_filename="preview_metrics_single.png",
                    )
                    to_copy.append((preview, "preview"))

                elif metric_id == "M4":
                    color_preview = resolve_gallery_asset_path(
                        project_root,
                        row,
                        primary_column="color_preview_path",
                        fallback_json_column="source_color_metrics_json_path",
                        fallback_filename="color_adherence_preview.png",
                    )
                    color_swatch = resolve_gallery_asset_path(
                        project_root,
                        row,
                        primary_column="color_swatch_path",
                        fallback_json_column="source_color_metrics_json_path",
                        fallback_filename="color_swatch.png",
                    )
                    to_copy.append((color_preview, "color_preview"))
                    to_copy.append((color_swatch, "color_swatch"))

                elif metric_id == "M6":
                    texture_preview = resolve_gallery_asset_path(
                        project_root,
                        row,
                        primary_column="texture_preview_path",
                        fallback_json_column="source_texture_metrics_json_path",
                        fallback_filename="texture_preview.png",
                    )
                    texture_diff = resolve_gallery_asset_path(
                        project_root,
                        row,
                        primary_column="texture_difference_map_path",
                        fallback_json_column="source_texture_metrics_json_path",
                        fallback_filename="texture_difference_map.png",
                    )
                    to_copy.append((texture_preview, "texture_preview"))
                    to_copy.append((texture_diff, "texture_diffmap"))

                copied_scene_assets: List[str] = []
                for src_path, suffix in to_copy:
                    dst_name = f"{scene_id}__{img_stem}__{suffix}.png"
                    dst_path = rank_dir / dst_name
                    ok = copy_file_if_exists(
                        src_path,
                        dst_path,
                        warnings,
                        warning_context=f"gallery metric={metric_id} scene={scene_id} submodel={submodel} file={suffix}",
                    )
                    if ok:
                        copied_scene_assets.append(str(dst_path))

                if copied_scene_assets:
                    copied_items.append(
                        {
                            "scene_id": scene_id,
                            "image_stem": img_stem,
                            "assets": copied_scene_assets,
                        }
                    )

            family_entries.append(
                {
                    "rank": rank_idx,
                    "submodel_key": submodel,
                    "display_label": MODEL_DISPLAY_LABELS.get(submodel, submodel),
                    "run_label": run_label,
                    "metric_mean": float(rank_row["metric_mean"]),
                    "metric_std": float(rank_row["metric_std"]),
                    "metric_norm_score": float(rank_row["metric_norm_score"]),
                    "rank_dir": str(rank_dir),
                    "copied_scene_items": copied_items,
                }
            )

        gallery_manifest["families"][metric_id] = {
            "family_name": spec["name"],
            "ranked_models": family_entries,
        }

    return gallery_manifest


# =============================================================================
# SUMMARY EXPORT
# =============================================================================


def export_summary(
    output_dir: Path,
    scenes: Sequence[str],
    scene_run_selection: Dict[str, Dict[str, str]],
    df_scene: pd.DataFrame,
    df_cross_metric: pd.DataFrame,
    df_overall: pd.DataFrame,
    df_group_metric_best: pd.DataFrame,
    df_group_representative: pd.DataFrame,
    gallery_manifest: Dict[str, Any],
    warnings: List[str],
) -> None:
    summary_dir = output_dir / "05_summary"
    ensure_dir(summary_dir)

    best_by_metric: Dict[str, Dict[str, Any]] = {}
    for metric_id in METRIC_ORDER:
        chunk = df_cross_metric[df_cross_metric["metric_id"] == metric_id].copy()
        if chunk.empty:
            continue
        direction = metric_direction(metric_id)
        chunk = chunk.sort_values("metric_mean", ascending=(direction == "min"))
        row = chunk.iloc[0]
        best_by_metric[metric_id] = {
            "submodel": normalize_text(row["submodel_key"]),
            "display_label": normalize_text(row["display_label"]),
            "group": normalize_text(row["group"]),
            "value": float(row["metric_mean"]),
            "std": float(row["metric_std"]),
            "n_scenes": int(row["n_scenes"]),
        }

    overall_best = {}
    if not df_overall.empty:
        row = df_overall.sort_values("composite_score", ascending=False).iloc[0]
        overall_best = {
            "submodel": normalize_text(row["submodel_key"]),
            "display_label": normalize_text(row["display_label"]),
            "group": normalize_text(row["group"]),
            "composite_score": float(row["composite_score"]),
            "scene_coverage_ratio": float(row["scene_coverage_ratio"]),
        }

    # Structured score dictionary.
    scores_by_submodel: Dict[str, Any] = {}
    for _, row in df_overall.iterrows():
        sub = normalize_text(row["submodel_key"])
        payload = row["metric_payload"] if isinstance(row["metric_payload"], dict) else {}
        scores_by_submodel[sub] = {
            "display_label": normalize_text(row["display_label"]),
            "group": normalize_text(row["group"]),
            "composite_score": float(row["composite_score"]),
            "scene_coverage_min": int(row["scene_coverage_min"]),
            "scene_coverage_ratio": float(row["scene_coverage_ratio"]),
            "metrics": payload,
        }

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scenes_included": list(scenes),
        "metric_order": list(METRIC_ORDER),
        "metric_specs": METRIC_SPECS,
        "run_selection": scene_run_selection,
        "scores_by_submodel": scores_by_submodel,
        "best_by_metric": best_by_metric,
        "best_overall": overall_best,
        "group_representatives": df_group_representative.to_dict(orient="records"),
        "group_metric_best": df_group_metric_best.to_dict(orient="records"),
        "gallery_manifest": gallery_manifest,
        "warnings_count": len(warnings),
    }

    write_json(summary_dir / "multiscene_scores.json", payload)
    write_json(summary_dir / "run_selection_used.json", scene_run_selection)
    write_json(summary_dir / "warnings_report.json", {"warnings": warnings})

    # CSV exports for quick spreadsheet use.
    df_cross_metric.to_csv(summary_dir / "submodel_metric_scores.csv", index=False)
    df_overall.drop(columns=["metric_payload"], errors="ignore").to_csv(
        summary_dir / "submodel_overall_ranking.csv", index=False
    )
    df_scene.to_csv(summary_dir / "scene_level_metric_values.csv", index=False)

    # Markdown recap.
    lines: List[str] = []
    lines.append("## Best model per metrica (cross-scena)")
    lines.append("")
    lines.append("| Metrica | Best model | Valore medio | Gruppo |")
    lines.append("|---|---|---:|---|")

    for metric_id in METRIC_ORDER:
        best = best_by_metric.get(metric_id)
        if not best:
            continue
        value_txt = metric_value_format(metric_id, best["value"])
        lines.append(
            f"| {METRIC_SPECS[metric_id]['label']} | {best['display_label']} | {value_txt} | {best['group']} |"
        )

    lines.append("")
    lines.append("## Best model composito")
    lines.append("")
    if overall_best:
        lines.append(
            f"- **{overall_best['display_label']}** ({overall_best['group']}) con composite_score={overall_best['composite_score']:.3f}"
        )
    else:
        lines.append("- Non disponibile")

    lines.append("")
    lines.append("## Note metodologiche")
    lines.append("")
    lines.append("- M5 esclusa dal report (nessuna analisi multiseed).")
    lines.append("- Aggregazione scena: mediana su varianti immagine del sottomodello.")
    lines.append("- Aggregazione cross-scena: media sulle 6 scene (con std riportata nei summary).")
    lines.append("- M2 spesso guardrail con elevata saturazione verso 0 nei modelli mascherati.")

    write_text(summary_dir / "best_models_recap.md", "\n".join(lines) + "\n")


# =============================================================================
# MAIN
# =============================================================================


def build_output_tree(output_root: Path) -> Dict[str, Path]:
    dirs = {
        "root": output_root,
        "charts": output_root / "01_grafici_crossscena",
        "panels": output_root / "02_panel_per_scena",
        "context": output_root / "03_contesto_scene",
        "gallery": output_root / "04_best_models_gallery",
        "summary": output_root / "05_summary",
    }
    for path in dirs.values():
        ensure_dir(path)
    return dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build compact multi-scene presentation report from existing aggregated metrics. "
            "No metric recomputation is performed."
        )
    )
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-n-models-gallery", type=int, default=TOP_N_MODELS_GALLERY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    configured_root = args.project_root if args.project_root is not None else PROJECT_ROOT
    project_root = detect_effective_project_root(configured_root)
    output_dir = args.output_dir if args.output_dir is not None else (project_root / "output" / "multiscene_report")
    output_dir = output_dir.resolve()

    warnings: List[str] = []
    scene_run_selection = expand_scene_run_selection(SCENES)

    out_dirs = build_output_tree(output_dir)

    df_raw = load_and_filter_data(
        project_root=project_root,
        scenes=SCENES,
        scene_run_selection=scene_run_selection,
        warnings=warnings,
    )

    if df_raw.empty:
        raise RuntimeError("No filtered rows available. Check input scenes, runs, and paths.")

    df_scene, representative_row_uid = build_scene_level_metrics(df_raw=df_raw, warnings=warnings)
    if df_scene.empty:
        raise RuntimeError("No scene-level metrics were computed.")

    (
        df_cross_metric,
        df_overall,
        df_group_metric_best,
        df_group_representative,
    ) = compute_cross_scene_scores(df_scene=df_scene, scenes=SCENES, warnings=warnings)

    if df_cross_metric.empty or df_overall.empty:
        raise RuntimeError("Cross-scene score tables are empty.")

    # Cross-scene charts G1..G6.
    plot_g1_heatmap_groups(
        df_group_metric_best=df_group_metric_best,
        out_path=out_dirs["charts"] / "heatmap_gruppi_metriche.png",
        warnings=warnings,
    )
    plot_g2_scatter_m2_vs_m4(
        df_cross_metric=df_cross_metric,
        df_overall=df_overall,
        out_path=out_dirs["charts"] / "scatter_m2_vs_m4.png",
        warnings=warnings,
    )
    plot_g3_grouped_bars(
        df_group_metric_best=df_group_metric_best,
        out_path=out_dirs["charts"] / "grouped_bar_gruppi_metriche.png",
        warnings=warnings,
    )
    plot_g4_radar_groups(
        df_cross_metric=df_cross_metric,
        df_group_representative=df_group_representative,
        out_path=out_dirs["charts"] / "radar_gruppi.png",
        warnings=warnings,
    )
    plot_g5_stability_heatmap(
        df_scene=df_scene,
        df_overall=df_overall,
        out_path=out_dirs["charts"] / "heatmap_stabilita_m4_modelli_scene.png",
        warnings=warnings,
    )
    plot_g6_heatmap_submodels(
        df_cross_metric=df_cross_metric,
        df_overall=df_overall,
        out_path=out_dirs["charts"] / "heatmap_sottomodelli_metriche.png",
        warnings=warnings,
    )

    # Visual assets.
    copy_scene_panels(project_root=project_root, scenes=SCENES, output_dir=output_dir, warnings=warnings)
    copy_scene_context_overlays(project_root=project_root, scenes=SCENES, output_dir=output_dir, warnings=warnings)

    gallery_manifest = build_gallery(
        project_root=project_root,
        output_dir=output_dir,
        scenes=SCENES,
        df_raw=df_raw,
        df_cross_metric=df_cross_metric,
        representative_row_uid=representative_row_uid,
        scene_run_selection=scene_run_selection,
        warnings=warnings,
        top_n_models=max(1, int(args.top_n_models_gallery)),
    )

    export_summary(
        output_dir=output_dir,
        scenes=SCENES,
        scene_run_selection=scene_run_selection,
        df_scene=df_scene,
        df_cross_metric=df_cross_metric,
        df_overall=df_overall,
        df_group_metric_best=df_group_metric_best,
        df_group_representative=df_group_representative,
        gallery_manifest=gallery_manifest,
        warnings=warnings,
    )

    print("[OK] 14b_metrics_presentation completed")
    print(f"[OK] project_root={project_root}")
    print(f"[OK] output_dir={output_dir}")
    print(f"[OK] filtered_rows={len(df_raw)} scene_rows={len(df_scene)} cross_rows={len(df_cross_metric)}")
    print(f"[OK] warnings={len(warnings)}")


if __name__ == "__main__":
    main()
