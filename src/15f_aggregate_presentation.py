"""
Script: 15f_aggregate_presentation.py

Purpose
- Build a compact, presentation-ready package from judge outputs.
- Reuse outputs produced by 15c/15d/15e (no judge inference, no manifest generation).
- Export optimized charts, top image recaps, and traceable folder naming.

Scope
- Data source priority:
  1) global multi-scene aggregation from 15e (output/judge_global/aggregations/current),
  2) fallback merge of per-scene aggregations (render_*_out/judge_results/aggregations/current).
- Focus on concise, high-signal visuals (no dispersive statistical panels).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib.pyplot as plt

import Qwen3VL_judge_config as cfg


# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------

GLOBAL_AGGREGATION_REL = Path("output") / "judge_global" / "aggregations" / "current"
PER_SCENE_AGGREGATION_SUBPATH = Path("judge_results") / "aggregations" / "current"
PRESENTATION_OUTPUT_REL = Path("output") / "judge_global" / "presentation" / "current"

ACTIVE_CRITERIA: Tuple[str, ...] = tuple(getattr(cfg, "JUDGE_ACTIVE_CRITERIA", ("J1", "J2", "J3", "J4", "J5", "J6")))
EXPECTED_SCENES: Tuple[str, ...] = tuple(
    sorted(getattr(cfg, "SUPPORTED_SCENES", ("render_01", "render_02", "render_03", "render_04", "render_05", "render_06")))
)

CRITERION_LABELS: Dict[str, str] = {
    "J1": "Locality",
    "J2": "Structure",
    "J3": "Border Integration",
    "J4": "Color Fidelity",
    "J5": "Texture Plausibility",
    "J6": "Overall Credibility",
}

BAND_ORDER = [
    "professionally_credible",
    "acceptable_with_issues",
    "not_professionally_credible",
    "discard",
    "unknown",
]

BAND_COLORS = {
    "professionally_credible": "#2ca02c",
    "acceptable_with_issues": "#ffbf00",
    "not_professionally_credible": "#ff7f0e",
    "discard": "#d62728",
    "unknown": "#bdbdbd",
}

FAMILY_COLORS = {
    "06_sd15_CN": "#1f77b4",
    "06_sd15_ui_loop_CN": "#1f77b4",
    "06b_sd15_CN_lora": "#1f77b4",
    "07_sdxl_CN": "#ff7f0e",
    "07_sdxl_ui_loop_CN": "#ff7f0e",
    "07b_sdxl_CN_lora": "#ff7f0e",
    "runs_openai": "#d62728",
    "runs_gemini": "#2ca02c",
    "unknown": "#666666",
}


# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------


def log_info(message: str) -> None:
    print(f"[INFO] {message}")


def log_warning(message: str) -> None:
    print(f"[WARN] {message}")


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def safe_slug(value: str, max_len: int = 64) -> str:
    text = normalize_text(value).lower()
    if not text:
        return "na"
    out = []
    for ch in text:
        out.append(ch if (ch.isalnum() or ch in {"-"}) else "_")
    slug = "".join(out)
    while "__" in slug:
        slug = slug.replace("__", "_")
    slug = slug.strip("_") or "na"
    return slug[:max_len].rstrip("_")


def ensure_dir(path_dir: Path) -> None:
    path_dir.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def to_float_or_nan(value: Any) -> float:
    try:
        out = float(value)
        if np.isfinite(out):
            return out
        return float("nan")
    except Exception:
        return float("nan")


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not pd.isna(value):
        return bool(int(value))
    txt = normalize_text(value).lower()
    if txt in {"true", "1", "yes", "y"}:
        return True
    if txt in {"false", "0", "no", "n"}:
        return False
    return False


def detect_effective_project_root(configured: Optional[Path]) -> Path:
    if configured is not None and configured.exists():
        return configured.resolve()

    cfg_root = getattr(cfg, "PROJECT_ROOT", None)
    if isinstance(cfg_root, Path) and cfg_root.exists():
        return cfg_root.resolve()

    return Path(__file__).resolve().parent.parent


def extract_scene_id_from_output_dirname(dirname: str) -> str:
    name = normalize_text(dirname).lower()
    match = re.fullmatch(r"(render_[a-z0-9]+(?:_[a-z0-9]+)*)_out", name)
    return match.group(1) if match else ""


def build_variant_key(row: Mapping[str, Any]) -> str:
    parts = [
        normalize_text(row.get("run_family")) or "na_family",
        normalize_text(row.get("run_id")) or "na_run",
        normalize_text(row.get("source_type")) or "na_source",
        normalize_text(row.get("mode")) or "na_mode",
    ]
    return "|".join(parts)


def parse_variant_key(value: Any) -> Tuple[str, str, str, str]:
    txt = normalize_text(value)
    if not txt:
        return "", "", "", ""
    parts = txt.split("|")
    while len(parts) < 4:
        parts.append("")
    return parts[0], parts[1], parts[2], parts[3]


def resolve_existing_path(project_root: Path, path_text: Any) -> Optional[Path]:
    raw = normalize_text(path_text)
    if not raw:
        return None

    text = raw.replace("\\", "/")
    candidates: List[Path] = [Path(text)]

    drive_match = re.match(r"^([A-Za-z]):/(.*)$", text)
    if drive_match:
        drive = drive_match.group(1).lower()
        rest = drive_match.group(2)
        candidates.append(Path(f"/mnt/{drive}/{rest}"))

    lower_text = text.lower()

    marker = "/constraint-driven-generative-rendering/"
    idx = lower_text.find(marker)
    if idx >= 0:
        rel = text[idx + len(marker) :]
        candidates.append(project_root / Path(rel))

    out_marker = "/output/"
    out_idx = lower_text.find(out_marker)
    if out_idx >= 0:
        rel_output = text[out_idx + len(out_marker) :]
        candidates.append(project_root / "output" / Path(rel_output))

    if lower_text.startswith("output/") or lower_text.startswith("src/"):
        candidates.append(project_root / Path(text))

    if not Path(text).is_absolute():
        candidates.append(project_root / Path(text))

    deduped: List[Path] = []
    seen: set[str] = set()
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


def copy_file_if_exists(src: Optional[Path], dst: Path, warnings: List[str], context: str) -> bool:
    if src is None:
        warnings.append(f"Missing source path for {context}")
        return False
    if not src.is_file():
        warnings.append(f"Missing file for {context}: {src}")
        return False
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)
    return True


# -----------------------------------------------------------------------------
# INPUT LOADING
# -----------------------------------------------------------------------------


def discover_per_scene_aggregation_roots(input_root: Path, subpath: Path) -> List[Path]:
    roots: List[Path] = []
    if not input_root.exists():
        return roots

    for scene_out in sorted(input_root.glob("render_*_out")):
        if not scene_out.is_dir():
            continue
        candidate = scene_out / subpath
        if (candidate / "judge_items_aggregated.csv").is_file():
            roots.append(candidate)
    return roots


def load_items_csv(path: Path, source_tag: str, warnings: List[str]) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        warnings.append(f"Failed reading {path}: {exc}")
        return pd.DataFrame()

    if df.empty:
        warnings.append(f"Empty items csv: {path}")
        return df

    df["_source_items_csv"] = str(path)
    df["_source_tag"] = source_tag
    return df


def load_judge_inputs(
    project_root: Path,
    global_aggregation_root: Path,
    input_root: Path,
    scene_aggregation_subpath: Path,
    warnings: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Load item-level dataset and optional best-model table.

    Returns
    - df_items
    - df_best_model (optional, can be empty)
    - context metadata
    """
    items_global_path = global_aggregation_root / "judge_items_aggregated.csv"
    best_global_path = global_aggregation_root / "judge_best_model_ranking.csv"

    contexts: Dict[str, Any] = {
        "source_mode": "",
        "global_aggregation_root": str(global_aggregation_root),
        "per_scene_roots": [],
    }

    if items_global_path.is_file():
        df_items = load_items_csv(items_global_path, "global_15e", warnings)
        df_best_model = pd.DataFrame()
        if best_global_path.is_file():
            try:
                df_best_model = pd.read_csv(best_global_path)
            except Exception as exc:
                warnings.append(f"Failed reading best model ranking csv: {best_global_path} ({exc})")
        contexts["source_mode"] = "global_15e"
        contexts["global_items_csv"] = str(items_global_path)
        contexts["global_best_model_csv"] = str(best_global_path) if best_global_path.is_file() else ""
        return df_items, df_best_model, contexts

    per_scene_roots = discover_per_scene_aggregation_roots(input_root=input_root, subpath=scene_aggregation_subpath)
    contexts["source_mode"] = "fallback_per_scene"
    contexts["per_scene_roots"] = [str(path) for path in per_scene_roots]

    if not per_scene_roots:
        raise FileNotFoundError(
            "No judge_items_aggregated.csv found in global root or per-scene aggregation roots. "
            f"global={items_global_path}"
        )

    all_items: List[pd.DataFrame] = []
    for root in per_scene_roots:
        items_path = root / "judge_items_aggregated.csv"
        source_tag = f"scene::{root.parent.parent.parent.name}"
        df_scene = load_items_csv(items_path, source_tag, warnings)

        scene_hint = extract_scene_id_from_output_dirname(root.parent.parent.parent.name)
        if not df_scene.empty and "scene_id" in df_scene.columns:
            scene_series = df_scene["scene_id"].astype(str).str.strip()
            missing_mask = scene_series.eq("") | scene_series.str.lower().eq("nan")
            if scene_hint:
                df_scene.loc[missing_mask, "scene_id"] = scene_hint
        elif not df_scene.empty and scene_hint:
            df_scene["scene_id"] = scene_hint

        all_items.append(df_scene)

    df_items = pd.concat(all_items, ignore_index=True) if all_items else pd.DataFrame()
    return df_items, pd.DataFrame(), contexts


# -----------------------------------------------------------------------------
# DATA PREPARATION AND SCORING
# -----------------------------------------------------------------------------


def enrich_item_dataframe(df_items: pd.DataFrame, criteria: Sequence[str], warnings: List[str]) -> pd.DataFrame:
    if df_items.empty:
        return df_items

    df = df_items.copy()

    # Core identity columns
    for col in ["scene_id", "run_family", "run_id", "source_type", "mode", "item_id", "short_item_id"]:
        if col not in df.columns:
            df[col] = ""

    for col in ["overall_band", "recommended_use", "presentation_reason", "executive_summary", "main_strengths", "main_weaknesses"]:
        if col not in df.columns:
            df[col] = ""

    if "is_json_valid" not in df.columns:
        warnings.append("is_json_valid missing in items. Assuming True for all rows.")
        df["is_json_valid"] = True

    df["is_json_valid"] = df["is_json_valid"].map(to_bool)
    df["scene_id"] = df["scene_id"].astype(str).str.strip()

    if "variant_key" not in df.columns:
        df["variant_key"] = df.apply(build_variant_key, axis=1)
    else:
        df["variant_key"] = df["variant_key"].astype(str).str.strip()
        missing_variant = df["variant_key"].eq("") | df["variant_key"].str.lower().eq("nan")
        df.loc[missing_variant, "variant_key"] = df.loc[missing_variant].apply(build_variant_key, axis=1)

    # Parse variant fields from variant_key when missing.
    parsed = df["variant_key"].map(parse_variant_key)
    for idx, col in enumerate(["run_family", "run_id", "source_type", "mode"]):
        missing = df[col].astype(str).str.strip().eq("") | df[col].astype(str).str.lower().eq("nan")
        df.loc[missing, col] = parsed[missing].map(lambda t: t[idx])

    for cid in criteria:
        score_col = f"{cid}_score"
        fail_col = f"{cid}_failure_flag"

        if score_col not in df.columns:
            df[score_col] = np.nan
        if fail_col not in df.columns:
            df[fail_col] = False

        df[f"{cid}_score_num"] = pd.to_numeric(df[score_col], errors="coerce")
        df[f"{cid}_fail_bool"] = df[fail_col].map(to_bool)

    score_cols = [f"{cid}_score_num" for cid in criteria]
    fail_cols = [f"{cid}_fail_bool" for cid in criteria]

    df["support_mean"] = df[score_cols].mean(axis=1, skipna=True)
    df["criteria_count_with_score"] = df[score_cols].notna().sum(axis=1)
    df["failure_count"] = df[fail_cols].sum(axis=1)

    denom = np.maximum(df["criteria_count_with_score"].astype(float), 1.0)
    df["failure_rate"] = df["failure_count"].astype(float) / denom
    df["quality_index_item"] = df["support_mean"] * (1.0 - df["failure_rate"])

    df["overall_band"] = df["overall_band"].astype(str).str.strip().str.lower()
    df.loc[df["overall_band"].eq(""), "overall_band"] = "unknown"

    df["variant_label"] = (
        df["run_family"].astype(str).str.strip()
        + " | "
        + df["run_id"].astype(str).str.strip()
        + " | "
        + df["source_type"].astype(str).str.strip()
    )

    return df


def mode_or_unknown(values: Iterable[Any]) -> str:
    cleaned = [normalize_text(v).lower() for v in values if normalize_text(v)]
    if not cleaned:
        return "unknown"
    return Counter(cleaned).most_common(1)[0][0]


def build_variant_summary(df_items: pd.DataFrame, criteria: Sequence[str]) -> pd.DataFrame:
    if df_items.empty:
        return pd.DataFrame()

    valid = df_items[df_items["is_json_valid"] == True].copy()
    if valid.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    group_cols = ["variant_key", "run_family", "run_id", "source_type", "mode", "variant_label"]

    for keys, chunk in valid.groupby(group_cols, dropna=False):
        variant_key, run_family, run_id, source_type, mode, variant_label = keys
        scene_ids = sorted({normalize_text(x) for x in chunk["scene_id"].tolist() if normalize_text(x)})

        row: Dict[str, Any] = {
            "variant_key": normalize_text(variant_key),
            "run_family": normalize_text(run_family),
            "run_id": normalize_text(run_id),
            "source_type": normalize_text(source_type),
            "mode": normalize_text(mode),
            "variant_label": normalize_text(variant_label),
            "valid_items_count": int(len(chunk)),
            "scenes_covered_count": int(len(scene_ids)),
            "scene_ids_covered": ", ".join(scene_ids),
            "support_mean": float(pd.to_numeric(chunk["support_mean"], errors="coerce").mean()),
            "failure_rate_mean": float(pd.to_numeric(chunk["failure_rate"], errors="coerce").mean()),
            "quality_index_mean": float(pd.to_numeric(chunk["quality_index_item"], errors="coerce").mean()),
            "overall_band_mode": mode_or_unknown(chunk["overall_band"]),
            "recommended_use_mode": mode_or_unknown(chunk["recommended_use"]),
        }

        for cid in criteria:
            row[f"{cid}_score_mean"] = float(pd.to_numeric(chunk[f"{cid}_score_num"], errors="coerce").mean())
            row[f"{cid}_failure_rate"] = float(pd.to_numeric(chunk[f"{cid}_fail_bool"], errors="coerce").mean())

        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out = out.sort_values(
        ["quality_index_mean", "support_mean", "failure_rate_mean", "valid_items_count"],
        ascending=[False, False, True, False],
    ).reset_index(drop=True)
    out["rank_variant"] = np.arange(1, len(out) + 1)
    return out


def merge_best_model_table(df_variant: pd.DataFrame, df_best_model: pd.DataFrame) -> pd.DataFrame:
    if df_variant.empty or df_best_model.empty or "variant_key" not in df_best_model.columns:
        df_variant["rank_global_quality_15e"] = np.nan
        df_variant["quality_index_experimental_15e"] = np.nan
        df_variant["is_best_model_global_15e"] = False
        return df_variant

    best = df_best_model.copy()
    best["variant_key"] = best["variant_key"].astype(str).str.strip()

    keep_cols = [
        "variant_key",
        "rank_global_quality",
        "quality_index_experimental",
        "is_best_model_global",
        "is_eligible_for_best_model",
    ]
    keep_cols = [c for c in keep_cols if c in best.columns]
    best = best[keep_cols].copy()

    merged = df_variant.merge(best, on="variant_key", how="left")
    merged = merged.rename(
        columns={
            "rank_global_quality": "rank_global_quality_15e",
            "quality_index_experimental": "quality_index_experimental_15e",
            "is_best_model_global": "is_best_model_global_15e",
        }
    )

    if "is_best_model_global_15e" not in merged.columns:
        merged["is_best_model_global_15e"] = False
    else:
        merged["is_best_model_global_15e"] = merged["is_best_model_global_15e"].map(to_bool)

    if "rank_global_quality_15e" not in merged.columns:
        merged["rank_global_quality_15e"] = np.nan

    if "quality_index_experimental_15e" not in merged.columns:
        merged["quality_index_experimental_15e"] = np.nan

    return merged


# -----------------------------------------------------------------------------
# SCENE COVERAGE
# -----------------------------------------------------------------------------


def validate_scene_coverage(
    df_items: pd.DataFrame,
    expected_scenes: Sequence[str],
    strict: bool,
    warnings: List[str],
) -> Dict[str, Any]:
    expected = [normalize_text(s) for s in expected_scenes if normalize_text(s)]
    present = sorted({normalize_text(x) for x in df_items.get("scene_id", pd.Series(dtype=str)).tolist() if normalize_text(x)})

    expected_set = set(expected)
    present_set = set(present)

    missing = sorted(expected_set - present_set)
    extra = sorted(present_set - expected_set)

    if missing:
        msg = (
            "Missing expected scenes in loaded judge data: "
            + ", ".join(missing)
            + f" | present={', '.join(present) if present else 'none'}"
        )
        if strict:
            raise RuntimeError(msg)
        warnings.append(msg)

    if extra:
        warnings.append("Unexpected extra scenes found (kept only expected scenes in reporting): " + ", ".join(extra))

    return {
        "expected_scenes": expected,
        "present_scenes": present,
        "missing_scenes": missing,
        "extra_scenes": extra,
        "expected_count": len(expected),
        "present_count": len(present),
    }


# -----------------------------------------------------------------------------
# PLOTTING
# -----------------------------------------------------------------------------


def save_figure(fig: plt.Figure, path: Path) -> None:
    ensure_dir(path.parent)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_family_color(run_family: str) -> str:
    key = normalize_text(run_family)
    if key in FAMILY_COLORS:
        return FAMILY_COLORS[key]
    if key.startswith("gpt"):
        return FAMILY_COLORS.get("runs_openai", "#666666")
    if key.startswith("gemini"):
        return FAMILY_COLORS.get("runs_gemini", "#666666")
    return FAMILY_COLORS.get("unknown", "#666666")


def plot_g1_top_variants_ranking(df_top: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.0, 6.4))

    data = df_top.sort_values("quality_index_mean", ascending=True)
    y = np.arange(len(data))
    colors = [build_family_color(x) for x in data["run_family"]]

    ax.barh(y, data["quality_index_mean"], color=colors, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(data["variant_label"], fontsize=8)
    ax.set_xlabel("Quality index (item-level mean support * (1 - failure_rate))")
    ax.set_title("G1 - Top Variants Ranking (compact)", fontsize=12)
    ax.grid(axis="x", alpha=0.25)

    for i, (_, row) in enumerate(data.iterrows()):
        txt = (
            f"support={row['support_mean']:.2f} | fail={row['failure_rate_mean']:.2f} "
            f"| valid={int(row['valid_items_count'])} | scenes={int(row['scenes_covered_count'])}"
        )
        ax.text(float(row["quality_index_mean"]) + 0.02, i, txt, va="center", fontsize=7)

    save_figure(fig, out_path)


def plot_g2_heatmap_scores(df_top: pd.DataFrame, criteria: Sequence[str], out_path: Path) -> None:
    labels = [CRITERION_LABELS.get(cid, cid) for cid in criteria]
    matrix = np.full((len(df_top), len(criteria)), np.nan, dtype=float)

    for i, (_, row) in enumerate(df_top.iterrows()):
        for j, cid in enumerate(criteria):
            matrix[i, j] = float(row.get(f"{cid}_score_mean", np.nan))

    fig, ax = plt.subplots(figsize=(10.6, max(4.6, 0.55 * len(df_top) + 2.4)))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#d9d9d9")
    im = ax.imshow(matrix, cmap=cmap, vmin=1.0, vmax=5.0, aspect="auto")

    ax.set_xticks(np.arange(len(criteria)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks(np.arange(len(df_top)))
    ax.set_yticklabels(df_top["variant_label"], fontsize=8)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            txt = "na" if np.isnan(val) else f"{val:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7)

    ax.set_title("G2 - Criteria score heatmap (top variants)", fontsize=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    cbar.set_label("Mean criterion score (1-5)", fontsize=8)

    save_figure(fig, out_path)


def plot_g3_support_failure_scatter(df_variant: pd.DataFrame, out_path: Path, annotate_top: int = 8) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 6.4))

    x = df_variant["failure_rate_mean"].astype(float)
    y = df_variant["support_mean"].astype(float)
    s = np.maximum(df_variant["valid_items_count"].astype(float), 1.0) * 12.0
    c = [build_family_color(x) for x in df_variant["run_family"]]

    ax.scatter(x, y, s=s, c=c, alpha=0.85, edgecolors="white", linewidths=0.8)

    median_x = float(np.nanmedian(x))
    median_y = float(np.nanmedian(y))
    ax.axvline(median_x, linestyle="--", linewidth=1.0, color="#555555", alpha=0.65)
    ax.axhline(median_y, linestyle="--", linewidth=1.0, color="#555555", alpha=0.65)

    top = df_variant.sort_values("quality_index_mean", ascending=False).head(max(0, annotate_top))
    for _, row in top.iterrows():
        ax.annotate(
            normalize_text(row["run_family"]),
            (float(row["failure_rate_mean"]), float(row["support_mean"])),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
        )

    ax.set_xlabel("Mean failure rate across J1-J6 (lower is better)")
    ax.set_ylabel("Mean support score across J1-J6 (higher is better)")
    ax.set_title("G3 - Support vs Failure trade-off", fontsize=12)
    ax.grid(alpha=0.25)

    save_figure(fig, out_path)


def plot_g4_overall_band_distribution(df_valid_items: pd.DataFrame, df_top: pd.DataFrame, out_path: Path) -> None:
    top_keys = list(df_top["variant_key"])
    data = df_valid_items[df_valid_items["variant_key"].isin(top_keys)].copy()

    table = (
        data.groupby(["variant_key", "overall_band"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    pivot = table.pivot_table(index="variant_key", columns="overall_band", values="count", aggfunc="sum", fill_value=0)
    for band in BAND_ORDER:
        if band not in pivot.columns:
            pivot[band] = 0
    pivot = pivot[BAND_ORDER]

    # Normalize row-wise to percentage.
    row_sum = pivot.sum(axis=1).replace(0, np.nan)
    pct = pivot.div(row_sum, axis=0).fillna(0.0)

    # Keep top ordering.
    pct = pct.reindex(top_keys)

    labels_map = {row["variant_key"]: row["variant_label"] for _, row in df_top.iterrows()}
    y_labels = [labels_map.get(k, k) for k in pct.index]

    fig, ax = plt.subplots(figsize=(11.4, max(4.8, 0.55 * len(pct) + 2.2)))

    left = np.zeros(len(pct))
    y = np.arange(len(pct))

    for band in BAND_ORDER:
        vals = pct[band].values
        ax.barh(
            y,
            vals,
            left=left,
            color=BAND_COLORS.get(band, "#cccccc"),
            alpha=0.9,
            label=band,
        )
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Share of valid items")
    ax.set_title("G4 - Overall band composition (top variants)", fontsize=12)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8)

    save_figure(fig, out_path)


# -----------------------------------------------------------------------------
# ITEM SELECTION AND GALLERY
# -----------------------------------------------------------------------------


def select_top_items_with_diversity(
    df_items: pd.DataFrame,
    score_col: str,
    top_k: int,
    max_per_variant: int,
    ascending: bool = False,
    tiebreak_cols: Optional[List[Tuple[str, bool]]] = None,
) -> pd.DataFrame:
    if df_items.empty or score_col not in df_items.columns or top_k <= 0:
        return pd.DataFrame()

    df = df_items.copy()

    sort_cols = [score_col]
    ascending_list = [ascending]

    if tiebreak_cols:
        for col, asc in tiebreak_cols:
            if col in df.columns:
                sort_cols.append(col)
                ascending_list.append(bool(asc))

    df = df.sort_values(sort_cols, ascending=ascending_list).reset_index(drop=True)

    selected_idx: List[int] = []
    per_variant_count: Dict[str, int] = defaultdict(int)

    for idx, row in df.iterrows():
        variant_key = normalize_text(row.get("variant_key"))
        if per_variant_count[variant_key] >= max_per_variant:
            continue
        selected_idx.append(idx)
        per_variant_count[variant_key] += 1
        if len(selected_idx) >= top_k:
            break

    return df.loc[selected_idx].reset_index(drop=True)


def build_recap_markdown_for_item(row: pd.Series, criteria: Sequence[str]) -> str:
    lines: List[str] = []

    lines.append(f"# {normalize_text(row.get('short_item_id')) or normalize_text(row.get('item_id')) or 'item'}")
    lines.append("")
    lines.append("## Identity")
    lines.append("")
    lines.append(f"- scene_id: `{normalize_text(row.get('scene_id'))}`")
    lines.append(f"- run_family: `{normalize_text(row.get('run_family'))}`")
    lines.append(f"- run_id: `{normalize_text(row.get('run_id'))}`")
    lines.append(f"- source_type: `{normalize_text(row.get('source_type'))}`")
    lines.append(f"- mode: `{normalize_text(row.get('mode'))}`")
    lines.append(f"- variant_key: `{normalize_text(row.get('variant_key'))}`")
    lines.append("")

    lines.append("## Judge Summary")
    lines.append("")
    lines.append(f"- support_mean: `{to_float_or_nan(row.get('support_mean')):.3f}`")
    lines.append(f"- failure_rate: `{to_float_or_nan(row.get('failure_rate')):.3f}`")
    lines.append(f"- quality_index_item: `{to_float_or_nan(row.get('quality_index_item')):.3f}`")
    lines.append(f"- overall_band: `{normalize_text(row.get('overall_band'))}`")
    lines.append(f"- recommended_use: `{normalize_text(row.get('recommended_use'))}`")
    lines.append("")

    lines.append("## Criteria")
    lines.append("")
    for cid in criteria:
        score = to_float_or_nan(row.get(f"{cid}_score_num"))
        fail = bool(row.get(f"{cid}_fail_bool"))
        rationale = normalize_text(row.get(f"{cid}_rationale"))
        lines.append(f"- {cid} ({CRITERION_LABELS.get(cid, cid)}): score=`{score:.2f}` fail=`{fail}`")
        if rationale:
            lines.append(f"  rationale: {rationale}")
    lines.append("")

    executive = normalize_text(row.get("executive_summary"))
    reason = normalize_text(row.get("presentation_reason"))
    strengths = normalize_text(row.get("main_strengths"))
    weaknesses = normalize_text(row.get("main_weaknesses"))

    lines.append("## Narrative")
    lines.append("")
    if executive:
        lines.append(f"- executive_summary: {executive}")
    if reason:
        lines.append(f"- presentation_reason: {reason}")
    if strengths:
        lines.append(f"- main_strengths: {strengths}")
    if weaknesses:
        lines.append(f"- main_weaknesses: {weaknesses}")

    return "\n".join(lines).strip() + "\n"


def collect_optional_judge_artifacts(project_root: Path, row: pd.Series) -> Dict[str, Optional[Path]]:
    generated = resolve_existing_path(project_root, row.get("generated_image_path"))
    original = resolve_existing_path(project_root, row.get("original_image_path"))

    source_json = resolve_existing_path(project_root, row.get("_source_file_relative_path"))
    if source_json is None:
        source_json = resolve_existing_path(project_root, row.get("_source_file_path"))

    validation_json = None
    raw_txt = None
    if source_json is not None:
        parent = source_json.parent
        candidate_val = parent / "judge_validation_report.json"
        if candidate_val.is_file():
            validation_json = candidate_val.resolve()
        candidate_raw = parent / "judge_response_raw.txt"
        if candidate_raw.is_file():
            raw_txt = candidate_raw.resolve()

    return {
        "generated": generated,
        "original": original,
        "judge_item_output": source_json,
        "judge_validation_report": validation_json,
        "judge_response_raw": raw_txt,
    }


def copy_selected_items_with_recaps(
    project_root: Path,
    selected_df: pd.DataFrame,
    criteria: Sequence[str],
    dst_root: Path,
    warnings: List[str],
) -> pd.DataFrame:
    ensure_dir(dst_root)

    exported_rows: List[Dict[str, Any]] = []

    for rank, (_, row) in enumerate(selected_df.iterrows(), start=1):
        scene_id = safe_slug(normalize_text(row.get("scene_id")) or "na_scene", max_len=32)
        run_family = safe_slug(normalize_text(row.get("run_family")) or "na_family", max_len=40)
        run_id = safe_slug(normalize_text(row.get("run_id")) or "na_run", max_len=32)
        short_item = safe_slug(normalize_text(row.get("short_item_id")) or normalize_text(row.get("item_id")) or "na_item", max_len=40)

        item_dir = dst_root / f"rank_{rank:02d}__{scene_id}__{run_family}__{run_id}__{short_item}"
        ensure_dir(item_dir)

        assets = collect_optional_judge_artifacts(project_root, row)

        copied = {
            "generated": copy_file_if_exists(assets["generated"], item_dir / "image_generated.png", warnings, f"generated rank={rank}"),
            "original": copy_file_if_exists(assets["original"], item_dir / "image_original.png", warnings, f"original rank={rank}"),
            "judge_item_output": copy_file_if_exists(assets["judge_item_output"], item_dir / "judge_item_output.json", warnings, f"judge_output rank={rank}"),
            "judge_validation_report": copy_file_if_exists(assets["judge_validation_report"], item_dir / "judge_validation_report.json", warnings, f"judge_validation rank={rank}"),
            "judge_response_raw": copy_file_if_exists(assets["judge_response_raw"], item_dir / "judge_response_raw.txt", warnings, f"judge_raw rank={rank}"),
        }

        recap_text = build_recap_markdown_for_item(row, criteria)
        recap_path = item_dir / "recap.md"
        write_text(recap_path, recap_text)

        exported_rows.append(
            {
                "rank": rank,
                "scene_id": normalize_text(row.get("scene_id")),
                "variant_key": normalize_text(row.get("variant_key")),
                "variant_label": normalize_text(row.get("variant_label")),
                "item_id": normalize_text(row.get("item_id")),
                "short_item_id": normalize_text(row.get("short_item_id")),
                "quality_index_item": to_float_or_nan(row.get("quality_index_item")),
                "support_mean": to_float_or_nan(row.get("support_mean")),
                "failure_rate": to_float_or_nan(row.get("failure_rate")),
                "overall_band": normalize_text(row.get("overall_band")),
                "item_dir": str(item_dir),
                "recap_md": str(recap_path),
                "copied_generated": copied["generated"],
                "copied_original": copied["original"],
                "copied_judge_item_output": copied["judge_item_output"],
                "copied_judge_validation": copied["judge_validation_report"],
                "copied_judge_raw": copied["judge_response_raw"],
            }
        )

    return pd.DataFrame(exported_rows)


# -----------------------------------------------------------------------------
# SUMMARY EXPORT
# -----------------------------------------------------------------------------


def build_compact_markdown_summary(
    criteria: Sequence[str],
    df_variant_top: pd.DataFrame,
    df_items_overall: pd.DataFrame,
    criterion_tables: Dict[str, pd.DataFrame],
) -> str:
    lines: List[str] = []

    lines.append("## Judge Presentation Pack")
    lines.append("")
    lines.append("### Top Variants")
    lines.append("")
    lines.append("| Rank | Variant | Quality Index | Support | Failure Rate | Valid Items | Scenes |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")

    for _, row in df_variant_top.iterrows():
        lines.append(
            "| "
            f"{int(row.get('rank_variant', 0))} | "
            f"{normalize_text(row.get('variant_label'))} | "
            f"{to_float_or_nan(row.get('quality_index_mean')):.3f} | "
            f"{to_float_or_nan(row.get('support_mean')):.3f} | "
            f"{to_float_or_nan(row.get('failure_rate_mean')):.3f} | "
            f"{int(row.get('valid_items_count', 0))} | "
            f"{int(row.get('scenes_covered_count', 0))} |"
        )

    lines.append("")
    lines.append("### Best Items Overall")
    lines.append("")
    lines.append("| Rank | Scene | Variant | Item | Quality | Band |")
    lines.append("|---|---|---|---|---:|---|")
    for _, row in df_items_overall.iterrows():
        lines.append(
            "| "
            f"{int(row.get('rank', 0))} | "
            f"{normalize_text(row.get('scene_id'))} | "
            f"{normalize_text(row.get('variant_label'))} | "
            f"{normalize_text(row.get('short_item_id')) or normalize_text(row.get('item_id'))} | "
            f"{to_float_or_nan(row.get('quality_index_item')):.3f} | "
            f"{normalize_text(row.get('overall_band'))} |"
        )

    lines.append("")
    lines.append("### Best Items by Criterion")
    lines.append("")
    for cid in criteria:
        table = criterion_tables.get(cid)
        if table is None or table.empty:
            continue
        lines.append(f"- {cid} ({CRITERION_LABELS.get(cid, cid)}):")
        for _, row in table.head(3).iterrows():
            lines.append(
                f"  - {normalize_text(row.get('scene_id'))} | "
                f"{normalize_text(row.get('variant_label'))} | "
                f"{normalize_text(row.get('short_item_id')) or normalize_text(row.get('item_id'))} | "
                f"score={to_float_or_nan(row.get(f'{cid}_score_num')):.2f}"
            )

    return "\n".join(lines).strip() + "\n"


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build compact presentation package from judge aggregated outputs (15c/15d/15e)."
        )
    )
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--global-aggregation-root", type=Path, default=None)
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--scene-aggregation-subpath", type=Path, default=PER_SCENE_AGGREGATION_SUBPATH)
    parser.add_argument("--output-root", type=Path, default=None)

    parser.add_argument("--top-variants", type=int, default=8)
    parser.add_argument("--top-items-overall", type=int, default=18)
    parser.add_argument("--top-items-per-criterion", type=int, default=5)
    parser.add_argument("--max-items-per-variant", type=int, default=2)
    parser.add_argument(
        "--allow-partial-scenes",
        action="store_true",
        help=(
            "Allow running even if one or more expected scenes are missing. "
            "By default, the script is strict and requires all expected scenes."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    warnings: List[str] = []

    project_root = detect_effective_project_root(args.project_root)
    global_aggregation_root = (
        args.global_aggregation_root.resolve()
        if args.global_aggregation_root is not None
        else (project_root / GLOBAL_AGGREGATION_REL).resolve()
    )
    input_root = (
        args.input_root.resolve() if args.input_root is not None else (project_root / "output").resolve()
    )
    output_root = (
        args.output_root.resolve()
        if args.output_root is not None
        else (project_root / PRESENTATION_OUTPUT_REL).resolve()
    )

    out_charts = output_root / "01_grafici_ottimizzati"
    out_items = output_root / "02_migliori_output"
    out_summary = output_root / "03_summary"

    ensure_dir(out_charts)
    ensure_dir(out_items)
    ensure_dir(out_summary)

    df_items_raw, df_best_model_raw, load_context = load_judge_inputs(
        project_root=project_root,
        global_aggregation_root=global_aggregation_root,
        input_root=input_root,
        scene_aggregation_subpath=args.scene_aggregation_subpath,
        warnings=warnings,
    )

    if df_items_raw.empty:
        raise RuntimeError("No judge items were loaded.")

    df_items = enrich_item_dataframe(df_items_raw, ACTIVE_CRITERIA, warnings)

    scene_coverage = validate_scene_coverage(
        df_items=df_items,
        expected_scenes=EXPECTED_SCENES,
        strict=not bool(args.allow_partial_scenes),
        warnings=warnings,
    )

    if EXPECTED_SCENES:
        df_items = df_items[df_items["scene_id"].astype(str).isin(set(EXPECTED_SCENES))].copy()

    df_valid = df_items[df_items["is_json_valid"] == True].copy()

    if df_valid.empty:
        raise RuntimeError("All loaded judge items are invalid after filtering is_json_valid=True.")

    df_variant = build_variant_summary(df_items=df_items, criteria=ACTIVE_CRITERIA)
    df_variant = merge_best_model_table(df_variant=df_variant, df_best_model=df_best_model_raw)

    if df_variant.empty:
        raise RuntimeError("No variant summary rows were produced.")

    top_variants_n = max(1, int(args.top_variants))
    df_variant_top = df_variant.head(top_variants_n).copy()

    # Charts (optimized, compact)
    plot_g1_top_variants_ranking(df_top=df_variant_top, out_path=out_charts / "g1_top_variants_quality_index.png")
    plot_g2_heatmap_scores(
        df_top=df_variant_top,
        criteria=ACTIVE_CRITERIA,
        out_path=out_charts / "g2_heatmap_top_variants_j_scores.png",
    )
    plot_g3_support_failure_scatter(
        df_variant=df_variant,
        out_path=out_charts / "g3_support_vs_failure_scatter.png",
        annotate_top=min(8, len(df_variant)),
    )
    plot_g4_overall_band_distribution(
        df_valid_items=df_valid,
        df_top=df_variant_top,
        out_path=out_charts / "g4_overall_band_distribution_top_variants.png",
    )

    # Item selection - overall
    max_items_per_variant = max(1, int(args.max_items_per_variant))

    df_overall_selected = select_top_items_with_diversity(
        df_items=df_valid,
        score_col="quality_index_item",
        top_k=max(1, int(args.top_items_overall)),
        max_per_variant=max_items_per_variant,
        ascending=False,
        tiebreak_cols=[("support_mean", False), ("failure_rate", True), ("scene_id", True)],
    )

    overall_dir = out_items / "overall_top"
    df_overall_export = copy_selected_items_with_recaps(
        project_root=project_root,
        selected_df=df_overall_selected,
        criteria=ACTIVE_CRITERIA,
        dst_root=overall_dir,
        warnings=warnings,
    )

    # Item selection - by criterion
    criterion_exports: Dict[str, pd.DataFrame] = {}
    criterion_rows_for_csv: List[pd.DataFrame] = []

    for cid in ACTIVE_CRITERIA:
        score_col = f"{cid}_score_num"
        fail_col = f"{cid}_fail_bool"
        if score_col not in df_valid.columns:
            continue

        df_for_criterion = df_valid.copy()
        if fail_col in df_for_criterion.columns:
            # Prefer non-failure items for criterion showcases.
            df_for_criterion["_fail_priority"] = df_for_criterion[fail_col].map(lambda x: 1 if bool(x) else 0)
        else:
            df_for_criterion["_fail_priority"] = 0

        selected = select_top_items_with_diversity(
            df_items=df_for_criterion,
            score_col=score_col,
            top_k=max(1, int(args.top_items_per_criterion)),
            max_per_variant=max_items_per_variant,
            ascending=False,
            tiebreak_cols=[("_fail_priority", True), ("quality_index_item", False), ("failure_rate", True)],
        )

        crit_slug = safe_slug(f"{cid}_{CRITERION_LABELS.get(cid, cid)}", max_len=48)
        crit_dir = out_items / "per_criterio" / crit_slug
        exported = copy_selected_items_with_recaps(
            project_root=project_root,
            selected_df=selected,
            criteria=ACTIVE_CRITERIA,
            dst_root=crit_dir,
            warnings=warnings,
        )

        if not exported.empty:
            exported["criterion_id"] = cid
            criterion_rows_for_csv.append(exported)
        criterion_exports[cid] = selected

    df_criterion_export = pd.concat(criterion_rows_for_csv, ignore_index=True) if criterion_rows_for_csv else pd.DataFrame()

    # Summary exports
    best_variant_row = df_variant_top.iloc[0] if not df_variant_top.empty else None

    summary_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(project_root),
        "source_context": load_context,
        "criteria": list(ACTIVE_CRITERIA),
        "scene_coverage": scene_coverage,
        "scene_item_counts": {
            "all_items": {
                str(k): int(v) for k, v in df_items.groupby("scene_id").size().to_dict().items()
            },
            "valid_items": {
                str(k): int(v) for k, v in df_valid.groupby("scene_id").size().to_dict().items()
            },
        },
        "counts": {
            "items_loaded": int(len(df_items)),
            "items_valid": int(len(df_valid)),
            "variants_total": int(len(df_variant)),
            "variants_top": int(len(df_variant_top)),
            "overall_items_exported": int(len(df_overall_export)),
            "criterion_items_exported": int(len(df_criterion_export)),
            "warnings": int(len(warnings)),
        },
        "best_variant": (
            {
                "variant_key": normalize_text(best_variant_row.get("variant_key")),
                "variant_label": normalize_text(best_variant_row.get("variant_label")),
                "quality_index_mean": float(best_variant_row.get("quality_index_mean")),
                "support_mean": float(best_variant_row.get("support_mean")),
                "failure_rate_mean": float(best_variant_row.get("failure_rate_mean")),
                "valid_items_count": int(best_variant_row.get("valid_items_count")),
                "scenes_covered_count": int(best_variant_row.get("scenes_covered_count")),
                "rank_global_quality_15e": (
                    None
                    if pd.isna(best_variant_row.get("rank_global_quality_15e"))
                    else int(best_variant_row.get("rank_global_quality_15e"))
                ),
                "quality_index_experimental_15e": (
                    None
                    if pd.isna(best_variant_row.get("quality_index_experimental_15e"))
                    else float(best_variant_row.get("quality_index_experimental_15e"))
                ),
            }
            if best_variant_row is not None
            else None
        ),
    }

    write_json(out_summary / "aggregate_presentation_summary.json", summary_payload)
    write_json(out_summary / "run_context.json", load_context)
    write_json(out_summary / "warnings.json", {"warnings": warnings})

    df_variant.to_csv(out_summary / "best_variants_table.csv", index=False)
    df_overall_export.to_csv(out_summary / "best_items_overall.csv", index=False)
    if not df_criterion_export.empty:
        df_criterion_export.to_csv(out_summary / "best_items_by_criterion.csv", index=False)
    else:
        pd.DataFrame(columns=["criterion_id"]).to_csv(out_summary / "best_items_by_criterion.csv", index=False)

    recap_md = build_compact_markdown_summary(
        criteria=ACTIVE_CRITERIA,
        df_variant_top=df_variant_top,
        df_items_overall=df_overall_export,
        criterion_tables=criterion_exports,
    )
    write_text(out_summary / "aggregate_presentation_summary.md", recap_md)

    log_info("15f aggregate presentation completed.")
    log_info(f"project_root={project_root}")
    log_info(f"output_root={output_root}")
    log_info(f"items_loaded={len(df_items)} valid_items={len(df_valid)} variants={len(df_variant)}")
    log_info(f"warnings={len(warnings)}")


if __name__ == "__main__":
    main()
