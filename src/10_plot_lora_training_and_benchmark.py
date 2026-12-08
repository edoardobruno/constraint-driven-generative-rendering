"""
Script: 10_plot_lora_training_and_benchmark.py

Purpose
This script builds slide-ready plots and summary tables from training and inference CSV logs
produced by SD1.5 and SDXL LoRA training/inference scripts.
"""

from __future__ import annotations

# Technical note
# - Hugging Face standard sections: CSV-driven plotting that is agnostic to LoRA storage format.
# - Project custom sections: slide-ready report style, optional contact-sheet export.
# - Legacy fallback sections: no legacy load path; legacy-vs-standard distinctions are consumed from CSV metadata fields.

import csv
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v is not None and v != "" else default


def env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "y", "on"}


def resolve_project_root() -> Path:
    env_root = os.environ.get("PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root)

    colab_root = Path("/content/drive/MyDrive/constraint-driven-generative-rendering")
    if colab_root.exists():
        return colab_root

    return Path(".")


PROJECT_ROOT = resolve_project_root()
TRAIN_LOG_CSV_PATH_SD15 = Path(
    os.environ.get(
        "TRAIN_LOG_CSV_PATH_SD15",
        str(PROJECT_ROOT / "output" / "lora" / "lora_inpaint_sd15_wall_color300" / "training_log.csv"),
    )
)
TRAIN_LOG_CSV_PATH_SDXL = Path(
    os.environ.get(
        "TRAIN_LOG_CSV_PATH_SDXL",
        str(PROJECT_ROOT / "output" / "lora" / "lora_inpaint_sdxl_wall_color300" / "training_log.csv"),
    )
)
INFER_METRICS_CSV_PATH_SD15 = Path(
    os.environ.get(
        "INFER_METRICS_CSV_PATH_SD15",
        str(PROJECT_ROOT / "output" / "lora" / "lora_inpaint_sd15_wall_color_300_infer" / "multi_checkpoint" / "infer_metrics_all_checkpoints.csv"),
    )
)
INFER_METRICS_CSV_PATH_SDXL = Path(
    os.environ.get(
        "INFER_METRICS_CSV_PATH_SDXL",
        str(PROJECT_ROOT / "output" / "lora" / "lora_inpaint_sdxl_wall_color300_infer" / "multi_checkpoint" / "infer_metrics_all_checkpoints.csv"),
    )
)
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_ROOT / "output" / "lora" / "plots_lora")))
RUN_TAG = os.environ.get("RUN_TAG", "lora_plots")
ROLLING_WINDOW = env_int("ROLLING_WINDOW", 10)
EXCLUDE_STEP_ZERO = env_bool("EXCLUDE_STEP_ZERO", True)
SAVE_TRANSPARENT_PNG = env_bool("SAVE_TRANSPARENT_PNG", False)
PREFER_SAFETENSORS_FOR_SELECTION = env_bool("PREFER_SAFETENSORS_FOR_SELECTION", True)

# Optional contact sheet export.
EXPORT_CONTACT_SHEET = env_bool("EXPORT_CONTACT_SHEET", False)
CONTACT_SHEET_CASE_TAG = os.environ.get("CONTACT_SHEET_CASE_TAG", "").strip()
CONTACT_SHEET_MAX_IMAGES = env_int("CONTACT_SHEET_MAX_IMAGES", 8)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(r) for r in reader]


def to_float(v: object) -> float:
    try:
        out = float(v)  # type: ignore[arg-type]
    except Exception:
        return float("nan")
    return out


def to_int(v: object) -> int:
    try:
        return int(float(v))  # type: ignore[arg-type]
    except Exception:
        return -1


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size == 0:
        return values.copy()
    out = np.full(values.shape, np.nan, dtype=np.float64)
    for i in range(values.size):
        left = max(0, i - window + 1)
        chunk = values[left : i + 1]
        finite = chunk[np.isfinite(chunk)]
        if finite.size > 0:
            out[i] = float(np.mean(finite))
    return out


def _first_non_empty(rows: List[Dict[str, str]], key: str) -> str:
    for r in rows:
        v = str(r.get(key, "")).strip()
        if v:
            return v
    return ""


def _unique_non_empty(rows: List[Dict[str, str]], key: str) -> str:
    vals = sorted({str(r.get(key, "")).strip() for r in rows if str(r.get(key, "")).strip()})
    return "|".join(vals)


def _parse_checkpoint_step_from_row(row: Dict[str, str]) -> int:
    step = to_int(row.get("checkpoint_step", ""))
    if step >= 0:
        return step
    m = re.search(r"step(\d{1,9})", str(row.get("checkpoint_name", "")))
    if m:
        return int(m.group(1))
    return -1


def _checkpoint_ext(checkpoint_name: str) -> str:
    return Path(str(checkpoint_name)).suffix.lower()


def _is_safetensors_or_bin(checkpoint_name: str) -> bool:
    ext = _checkpoint_ext(checkpoint_name)
    return ext in {".safetensors", ".bin"}


def _apply_safetensors_preference(
    summary_rows: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    if not PREFER_SAFETENSORS_FOR_SELECTION:
        return summary_rows
    by_step: Dict[int, List[Dict[str, object]]] = {}
    for row in summary_rows:
        step = to_int(row.get("checkpoint_step", ""))
        by_step.setdefault(step, []).append(row)

    out: List[Dict[str, object]] = []
    for step in sorted(by_step.keys()):
        rows = by_step[step]
        safetensor_rows = [r for r in rows if to_int(r.get("is_safetensors_checkpoint", 0)) == 1]
        if safetensor_rows:
            out.extend(safetensor_rows)
        else:
            out.extend(rows)
    return out


def _write_checkpoint_ranking_csv(summary_rows: List[Dict[str, object]], model_family: str) -> None:
    ranked = sorted(
        summary_rows,
        key=lambda r: (
            to_float(r.get("mean_roi_mae_lora_vs_target", "")),
            -to_int(r.get("is_safetensors_checkpoint", 0)),
            to_int(r.get("checkpoint_step", "")),
            str(r.get("checkpoint_name", "")),
        ),
    )
    out_csv = OUTPUT_DIR / f"checkpoint_metric_ranking_{model_family}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "rank_by_roi_mae",
            "checkpoint_step",
            "checkpoint_name",
            "checkpoint_ext",
            "is_safetensors_checkpoint",
            "mean_roi_mae_lora_vs_target",
            "mean_protected_region_mae",
            "lora_format_mode",
            "lora_load_mode_used",
            "num_rows",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(ranked, start=1):
            writer.writerow(
                {
                    "rank_by_roi_mae": idx,
                    "checkpoint_step": row.get("checkpoint_step", ""),
                    "checkpoint_name": row.get("checkpoint_name", ""),
                    "checkpoint_ext": row.get("checkpoint_ext", ""),
                    "is_safetensors_checkpoint": row.get("is_safetensors_checkpoint", 0),
                    "mean_roi_mae_lora_vs_target": row.get("mean_roi_mae_lora_vs_target", ""),
                    "mean_protected_region_mae": row.get("mean_protected_region_mae", ""),
                    "lora_format_mode": row.get("lora_format_mode", ""),
                    "lora_load_mode_used": row.get("lora_load_mode_used", ""),
                    "num_rows": row.get("num_rows", ""),
                }
            )


def plot_training_curves(train_csv_path: Path, model_family: str) -> None:
    rows = read_csv_rows(train_csv_path)

    step_vals: List[int] = []
    loss_vals: List[float] = []
    grad_steps: List[int] = []
    grad_vals: List[float] = []

    for r in rows:
        step = to_int(r.get("global_step", ""))
        if EXCLUDE_STEP_ZERO and step == 0:
            continue

        loss = to_float(r.get("avg_loss", ""))
        grad = to_float(r.get("grad_norm", ""))

        if np.isfinite(loss):
            step_vals.append(step)
            loss_vals.append(loss)
        if np.isfinite(grad):
            grad_steps.append(step)
            grad_vals.append(grad)

    if not step_vals and not grad_steps:
        raise RuntimeError(f"No plottable rows found in training log: {train_csv_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if step_vals:
        x = np.asarray(step_vals, dtype=np.int64)
        y = np.asarray(loss_vals, dtype=np.float64)
        y_smooth = rolling_mean(y, window=ROLLING_WINDOW)

        plt.figure(figsize=(10, 5))
        plt.plot(x, y, label="loss_raw", alpha=0.55)
        plt.plot(x, y_smooth, label=f"loss_smooth_w{ROLLING_WINDOW}", linewidth=2.0)
        plt.xlabel("global_step")
        plt.ylabel("avg_loss")
        plt.title(f"{model_family.upper()} training loss")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{model_family}_loss_curve.png", dpi=160, transparent=SAVE_TRANSPARENT_PNG)
        plt.close()

    if grad_steps:
        xg = np.asarray(grad_steps, dtype=np.int64)
        yg = np.asarray(grad_vals, dtype=np.float64)
        yg_smooth = rolling_mean(yg, window=ROLLING_WINDOW)

        plt.figure(figsize=(10, 5))
        plt.plot(xg, yg, label="grad_norm_raw", alpha=0.55)
        plt.plot(xg, yg_smooth, label=f"grad_norm_smooth_w{ROLLING_WINDOW}", linewidth=2.0)
        plt.xlabel("global_step")
        plt.ylabel("grad_norm")
        plt.title(f"{model_family.upper()} gradient norm")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{model_family}_grad_norm_curve.png", dpi=160, transparent=SAVE_TRANSPARENT_PNG)
        plt.close()


def summarize_infer_checkpoints(infer_csv_path: Path, model_family: str) -> List[Dict[str, object]]:
    rows = read_csv_rows(infer_csv_path)

    grouped: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        if str(r.get("error", "")).strip():
            continue
        if to_int(r.get("is_no_lora_baseline", "0")) != 0:
            continue
        step = _parse_checkpoint_step_from_row(r)
        if step < 0:
            continue
        if EXCLUDE_STEP_ZERO and step == 0:
            continue
        checkpoint_name = str(r.get("checkpoint_name", "")).strip()
        if not checkpoint_name:
            checkpoint_name = f"checkpoint_step{step:06d}"
        grouped.setdefault(checkpoint_name, []).append(r)

    summary_rows: List[Dict[str, object]] = []
    for checkpoint_name in sorted(grouped.keys()):
        chunk = grouped[checkpoint_name]
        step = _parse_checkpoint_step_from_row(chunk[0])
        roi_vals = [to_float(r.get("roi_mae_lora_vs_target", "")) for r in chunk]
        prot_vals = [to_float(r.get("protected_region_mae", "")) for r in chunk]

        roi_vals = [v for v in roi_vals if np.isfinite(v)]
        prot_vals = [v for v in prot_vals if np.isfinite(v)]

        checkpoint_ext = _checkpoint_ext(checkpoint_name)
        is_safetensors_checkpoint = 1 if _is_safetensors_or_bin(checkpoint_name) else 0
        summary_rows.append(
            {
                "checkpoint_step": step,
                "checkpoint_name": checkpoint_name,
                "checkpoint_ext": checkpoint_ext,
                "is_safetensors_checkpoint": is_safetensors_checkpoint,
                "num_rows": len(chunk),
                "mean_roi_mae_lora_vs_target": float(np.mean(roi_vals)) if roi_vals else float("nan"),
                "mean_protected_region_mae": float(np.mean(prot_vals)) if prot_vals else float("nan"),
                "lora_format_mode": _first_non_empty(chunk, "lora_format_mode"),
                "lora_load_mode_used": _first_non_empty(chunk, "lora_load_mode_used"),
                "condition_group_values": _unique_non_empty(chunk, "condition_group"),
                "is_experimental_custom_values": _unique_non_empty(chunk, "is_experimental_custom"),
                "uses_original_croma_values": _unique_non_empty(chunk, "uses_original_croma"),
            }
        )

    if not summary_rows:
        raise RuntimeError(f"No plottable checkpoint rows found in: {infer_csv_path}")

    summary_rows = _apply_safetensors_preference(summary_rows)
    summary_rows = sorted(
        summary_rows,
        key=lambda r: (to_int(r.get("checkpoint_step", "")), str(r.get("checkpoint_name", ""))),
    )

    out_csv = OUTPUT_DIR / f"checkpoint_metric_summary_{model_family}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "checkpoint_step",
            "checkpoint_name",
            "checkpoint_ext",
            "is_safetensors_checkpoint",
            "num_rows",
            "mean_roi_mae_lora_vs_target",
            "mean_protected_region_mae",
            "lora_format_mode",
            "lora_load_mode_used",
            "condition_group_values",
            "is_experimental_custom_values",
            "uses_original_croma_values",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    _write_checkpoint_ranking_csv(summary_rows, model_family=model_family)

    return summary_rows


def plot_checkpoint_curves(summary_rows: List[Dict[str, object]], model_family: str) -> None:
    x = np.asarray([to_int(r.get("checkpoint_step", "")) for r in summary_rows], dtype=np.int64)
    y_roi = np.asarray([to_float(r.get("mean_roi_mae_lora_vs_target", "")) for r in summary_rows], dtype=np.float64)
    y_prot = np.asarray([to_float(r.get("mean_protected_region_mae", "")) for r in summary_rows], dtype=np.float64)

    plt.figure(figsize=(10, 5))
    plt.plot(x, y_roi, marker="o", label="mean_roi_mae_lora_vs_target")
    finite_prot = np.isfinite(y_prot)
    if finite_prot.any():
        plt.plot(x[finite_prot], y_prot[finite_prot], marker="s", label="mean_protected_region_mae")
    plt.xlabel("checkpoint_step")
    plt.ylabel("MAE")
    plt.title(f"{model_family.upper()} checkpoint metrics")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{model_family}_checkpoint_roi_mae.png", dpi=160, transparent=SAVE_TRANSPARENT_PNG)
    plt.close()


def export_contact_sheet_if_requested(infer_csv_path: Path) -> None:
    if not EXPORT_CONTACT_SHEET:
        return
    if not CONTACT_SHEET_CASE_TAG:
        raise RuntimeError("EXPORT_CONTACT_SHEET=true requires CONTACT_SHEET_CASE_TAG")

    rows = read_csv_rows(infer_csv_path)
    filtered = [r for r in rows if r.get("case_tag", "") == CONTACT_SHEET_CASE_TAG and not str(r.get("error", "")).strip()]
    filtered = [r for r in filtered if to_int(r.get("is_no_lora_baseline", "0")) == 0]
    filtered = sorted(filtered, key=lambda r: to_int(r.get("checkpoint_step", "")))
    if not filtered:
        raise RuntimeError(f"No rows found for case_tag={CONTACT_SHEET_CASE_TAG}")

    images: List[Image.Image] = []
    labels: List[str] = []
    for r in filtered[: max(1, CONTACT_SHEET_MAX_IMAGES)]:
        p = Path(str(r.get("output_lora_path", "")))
        if not p.exists():
            continue
        img = Image.open(p).convert("RGB")
        images.append(img)
        labels.append(f"step{to_int(r.get('checkpoint_step', -1)):06d}")

    if not images:
        raise RuntimeError("No image paths found for contact sheet")

    tile_h = min(im.height for im in images)
    resized = []
    for im in images:
        if im.height != tile_h:
            w = int(round(im.width * (tile_h / float(im.height))))
            im = im.resize((max(1, w), tile_h), resample=Image.BICUBIC)
        resized.append(im)

    widths = [im.width for im in resized]
    total_w = sum(widths)
    sheet = Image.new("RGB", (total_w, tile_h), color=(255, 255, 255))
    x = 0
    for im in resized:
        sheet.paste(im, (x, 0))
        x += im.width

    out_path = OUTPUT_DIR / f"comparison_grid_case_{CONTACT_SHEET_CASE_TAG}.png"
    sheet.save(out_path)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Il training log SD 1.5 viene processato solo se il file CSV esiste.
    # Questo consente di eseguire il plotter anche quando solo uno dei
    # due modelli e' stato addestrato nella repository corrente.
    if TRAIN_LOG_CSV_PATH_SD15.exists():
        plot_training_curves(TRAIN_LOG_CSV_PATH_SD15, model_family="sd15")
    else:
        print(f"training log SD15 non trovato, plot saltato: {TRAIN_LOG_CSV_PATH_SD15}")

    # Il training log SDXL viene processato solo se il file CSV esiste.
    if TRAIN_LOG_CSV_PATH_SDXL.exists():
        plot_training_curves(TRAIN_LOG_CSV_PATH_SDXL, model_family="sdxl")
    else:
        print(f"training log SDXL non trovato, plot saltato: {TRAIN_LOG_CSV_PATH_SDXL}")

    # Il CSV di inferenza SD 1.5 viene processato solo se esiste.
    if INFER_METRICS_CSV_PATH_SD15.exists():
        sd15_summary = summarize_infer_checkpoints(
            INFER_METRICS_CSV_PATH_SD15, model_family="sd15"
        )
        plot_checkpoint_curves(sd15_summary, model_family="sd15")
    else:
        print(f"inference metrics SD15 non trovati, plot saltato: {INFER_METRICS_CSV_PATH_SD15}")

    # Il CSV di inferenza SDXL viene processato solo se esiste.
    if INFER_METRICS_CSV_PATH_SDXL.exists():
        sdxl_summary = summarize_infer_checkpoints(
            INFER_METRICS_CSV_PATH_SDXL, model_family="sdxl"
        )
        plot_checkpoint_curves(sdxl_summary, model_family="sdxl")
        export_contact_sheet_if_requested(INFER_METRICS_CSV_PATH_SDXL)
    else:
        print(f"inference metrics SDXL non trovati, plot saltato: {INFER_METRICS_CSV_PATH_SDXL}")

    print(f"plot export completed in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
