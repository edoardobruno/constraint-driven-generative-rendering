"""
Script: 08a_train_lora_inpaint_sd15.py

Purpose
This script trains a LoRA adapter for Stable Diffusion 1.5 inpainting using a paired dataset:
- original (baseline) image for each scene
- edited target image for each variant
- binary mask for the edited region
- short caption in a sidecar .txt file
"""

from __future__ import annotations

# Technical note
# - Hugging Face standard sections: PEFT LoRA lifecycle, Diffusers-compatible LoRA save, explicit trained-components metadata.
# - Project custom sections: dataset pairing logic, ROI/mask diagnostics, benchmark-oriented structured logging.
# - Legacy fallback sections: optional .pt export kept as non-default unet_only_legacy_fallback for backward compatibility.

import csv
import json
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from peft.utils.save_and_load import get_peft_model_state_dict
from transformers import CLIPTextModel, CLIPTokenizer
try:
    from diffusers.utils.state_dict_utils import convert_state_dict_to_diffusers
except Exception:
    try:
        from diffusers.utils import convert_state_dict_to_diffusers  # type: ignore[attr-defined]
    except Exception:
        convert_state_dict_to_diffusers = None  # type: ignore[assignment]


def env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v is not None and v != "" else default


def env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v is not None and v != "" else default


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


# =============================================================================
# CONFIGURATION: PATHS
# =============================================================================

PROJECT_ROOT = resolve_project_root()
DATASET_DIR = Path(os.environ.get("DATASET_DIR", str(PROJECT_ROOT / "input" / "dataset_lora_vray_wall_color300")))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_ROOT / "output" / "lora" / "lora_inpaint_sd15_wall_color300")))
BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "runwayml/stable-diffusion-inpainting")
HF_TOKEN = os.environ.get("HF_TOKEN", "")


# =============================================================================
# CONFIGURATION: TRAINING HYPERPARAMETERS
# =============================================================================

SEED = env_int("SEED", 42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_TRAIN_RESOLUTION_COMPAT = env_int("TRAIN_RESOLUTION", 0)
if "TRAIN_WIDTH" in os.environ or "TRAIN_HEIGHT" in os.environ:
    TRAIN_WIDTH = env_int("TRAIN_WIDTH", 512)
    TRAIN_HEIGHT = env_int("TRAIN_HEIGHT", 344)
elif _TRAIN_RESOLUTION_COMPAT > 0:
    TRAIN_WIDTH = _TRAIN_RESOLUTION_COMPAT
    TRAIN_HEIGHT = _TRAIN_RESOLUTION_COMPAT
else:
    TRAIN_WIDTH = 512
    TRAIN_HEIGHT = 344
BATCH_SIZE = env_int("BATCH_SIZE", 1)
GRAD_ACCUM_STEPS = env_int("GRAD_ACCUM_STEPS", 4)
MAX_TRAIN_STEPS = env_int("MAX_TRAIN_STEPS", 2500)
LEARNING_RATE = env_float("LEARNING_RATE", 1e-4)
MAX_GRAD_NORM = env_float("MAX_GRAD_NORM", 1.0)
LORA_RANK = env_int("LORA_RANK", 16)
LORA_ALPHA = env_int("LORA_ALPHA", 16)
SAVE_EVERY_STEPS = env_int("SAVE_EVERY_STEPS", 250)
SAVE_AT_START = env_bool("SAVE_AT_START", True)
MIXED_PRECISION = os.environ.get("MIXED_PRECISION", "no")
ADAM_EPS = env_float("ADAM_EPS", 1e-8)
PREDICTION_TYPE_OVERRIDE = os.environ.get("PREDICTION_TYPE_OVERRIDE", "").strip().lower()

# Diffusers/PEFT standard LoRA targets.
LORA_TARGET_MODULES_UNET = ["to_q", "to_k", "to_v", "to_out.0"]
LORA_TARGET_MODULES_TEXT_ENCODER = ["q_proj", "k_proj", "v_proj", "out_proj"]
INIT_LORA_WEIGHTS = os.environ.get("INIT_LORA_WEIGHTS", "gaussian").strip() or "gaussian"
USE_DIFFUSERS_LORA_SAVE = env_bool("USE_DIFFUSERS_LORA_SAVE", True)
SAVE_LEGACY_PT_FALLBACK = env_bool("SAVE_LEGACY_PT_FALLBACK", False)
LORA_WEIGHT_NAME_TEMPLATE = os.environ.get("LORA_WEIGHT_NAME_TEMPLATE", "lora_step{step:06d}.safetensors")
LEGACY_PT_NAME_TEMPLATE = os.environ.get("LEGACY_PT_NAME_TEMPLATE", "lora_unet_step{step:06d}.pt")
TRAINED_COMPONENTS = ["unet", "text_encoder"]

# Diagnostics.
ENABLE_DATASET_REPORT = env_bool("ENABLE_DATASET_REPORT", True)
LOSS_LOG_EVERY = env_int("LOSS_LOG_EVERY", 50)
GRAD_NORM_LOG_EVERY = env_int("GRAD_NORM_LOG_EVERY", 50)
FAIL_IF_MASK_AREA_TOO_SMALL = env_bool("FAIL_IF_MASK_AREA_TOO_SMALL", True)
MIN_MASK_WHITE_RATIO = env_float("MIN_MASK_WHITE_RATIO", 0.001)

# Quick sanity mode.
SINGLE_SAMPLE_OVERFIT = env_bool("SINGLE_SAMPLE_OVERFIT", False)
OVERFIT_SAMPLE_NAME = os.environ.get("OVERFIT_SAMPLE_NAME", "")  # Example: wall_green_vray002.jpg

# Structured training log export.
RUN_TAG = os.environ.get("RUN_TAG", "sd15_lora_train")
MODEL_FAMILY = "sd15"
SAVE_TRAIN_LOGS = env_bool("SAVE_TRAIN_LOGS", True)
OVERWRITE_TRAIN_LOGS = env_bool("OVERWRITE_TRAIN_LOGS", False)
TRAIN_LOG_CSV_NAME = os.environ.get("TRAIN_LOG_CSV_NAME", "training_log.csv")
TRAIN_LOG_JSONL_NAME = os.environ.get("TRAIN_LOG_JSONL_NAME", "training_log.jsonl")

# Optional backfill parser for manually saved terminal logs.
ENABLE_TERMINAL_LOG_BACKFILL = env_bool("ENABLE_TERMINAL_LOG_BACKFILL", False)
TERMINAL_LOG_BACKFILL_ONLY = env_bool("TERMINAL_LOG_BACKFILL_ONLY", False)
TERMINAL_LOG_BACKFILL_PATH = os.environ.get("TERMINAL_LOG_BACKFILL_PATH", "").strip()
TERMINAL_LOG_BACKFILL_CSV_NAME = os.environ.get("TERMINAL_LOG_BACKFILL_CSV_NAME", "training_log_backfilled.csv")
TERMINAL_LOG_BACKFILL_JSONL_NAME = os.environ.get("TERMINAL_LOG_BACKFILL_JSONL_NAME", "training_log_backfilled.jsonl")


# =============================================================================
# CONFIGURATION: DATASET PARSING
# =============================================================================

EDITED_RE = re.compile(r"^wall_(?P<value>.+?)_vray(?P<scene_id>\d{3})\.(jpg|jpeg|png)$", re.IGNORECASE)
ORIGINAL_TEMPLATE = "wall_tnone_vray{scene_id}.jpg"
MASK_TEMPLATE = "wall_mask_vray{scene_id}.png"


# =============================================================================
# UTILITIES
# =============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_letterbox_transform(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Dict[str, int]:
    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    pad_left = (dst_w - new_w) // 2
    pad_top = (dst_h - new_h) // 2
    return {
        "src_w": src_w,
        "src_h": src_h,
        "dst_w": dst_w,
        "dst_h": dst_h,
        "new_w": new_w,
        "new_h": new_h,
        "pad_left": pad_left,
        "pad_top": pad_top,
    }


def apply_letterbox(img: Image.Image, tf: Dict[str, int], resample: int, fill: int) -> Image.Image:
    resized = img.resize((tf["new_w"], tf["new_h"]), resample=resample)
    canvas = Image.new(img.mode, (tf["dst_w"], tf["dst_h"]), color=fill)
    canvas.paste(resized, (tf["pad_left"], tf["pad_top"]))
    return canvas


def load_image_rgb(path: Path, width: int, height: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    tf = compute_letterbox_transform(img.width, img.height, width, height)
    img = apply_letterbox(img, tf, resample=Image.BICUBIC, fill=127)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_mask_binary(path: Path, width: int, height: int) -> torch.Tensor:
    m = Image.open(path).convert("L")
    tf = compute_letterbox_transform(m.width, m.height, width, height)
    m = apply_letterbox(m, tf, resample=Image.NEAREST, fill=0)
    arr = np.asarray(m, dtype=np.float32) / 255.0
    arr = (arr > 0.5).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def normalize_to_sd(x01: torch.Tensor) -> torch.Tensor:
    return x01 * 2.0 - 1.0


def mask_white_ratio(path: Path) -> float:
    m = Image.open(path).convert("L")
    arr = np.asarray(m, dtype=np.float32) / 255.0
    return float((arr > 0.5).mean())


def timestamp_iso() -> str:
    # This timestamp format is stable for CSV/JSONL export and plotting pipelines.
    return datetime.now().astimezone().isoformat(timespec="seconds")


TRAIN_LOG_FIELDNAMES = [
    "global_step",
    "avg_loss",
    "grad_norm",
    "learning_rate",
    "checkpoint_saved",
    "checkpoint_path",
    "timestamp_iso",
    "model_family",
    "base_model_id",
    "output_dir",
    "run_tag",
]


def ensure_log_file_header(path: Path, fieldnames: List[str], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and overwrite:
        path.unlink()
    if not path.exists():
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()


def append_train_log_event(csv_path: Path, jsonl_path: Path, event: Dict[str, object], write_jsonl: bool = True) -> None:
    row = {k: event.get(k, "") for k in TRAIN_LOG_FIELDNAMES}
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRAIN_LOG_FIELDNAMES)
        writer.writerow(row)

    if write_jsonl:
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_checkpoint_step_from_path(raw_path: str) -> int:
    m = re.search(r"step(\d{1,9})", raw_path)
    if m:
        return int(m.group(1))
    return -1


def backfill_training_log_from_terminal_txt(
    terminal_log_path: Path,
    out_csv_path: Path,
    out_jsonl_path: Path,
    model_family: str,
    base_model_id: str,
    output_dir: Path,
    run_tag: str,
    overwrite: bool,
) -> Dict[str, object]:
    # This parser reconstructs structured rows from historical terminal logs without touching live training logic.
    if not terminal_log_path.exists():
        raise FileNotFoundError(f"terminal log file not found: {terminal_log_path}")

    ensure_log_file_header(out_csv_path, TRAIN_LOG_FIELDNAMES, overwrite=overwrite)
    if out_jsonl_path.exists() and overwrite:
        out_jsonl_path.unlink()

    loss_re = re.compile(r"step=(?P<step>\d+)\s+loss=(?P<loss>[-+0-9.eE]+)")
    grad_re = re.compile(r"step=(?P<step>\d+)\s+lora_grad_norm=(?P<grad>[-+0-9.eE]+)")
    save_re = re.compile(
        r"(saved(?: initial checkpoint)?:)\s*(?P<path>.+(?:lora_step\d+\.safetensors|lora_unet_step\d+\.pt))"
    )

    events_written = 0
    for line in terminal_log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue

        m_loss = loss_re.search(line)
        if m_loss:
            append_train_log_event(
                out_csv_path,
                out_jsonl_path,
                {
                    "global_step": int(m_loss.group("step")),
                    "avg_loss": float(m_loss.group("loss")),
                    "grad_norm": "",
                    "learning_rate": "",
                    "checkpoint_saved": 0,
                    "checkpoint_path": "",
                    "timestamp_iso": timestamp_iso(),
                    "model_family": model_family,
                    "base_model_id": base_model_id,
                    "output_dir": str(output_dir),
                    "run_tag": run_tag,
                },
            )
            events_written += 1
            continue

        m_grad = grad_re.search(line)
        if m_grad:
            append_train_log_event(
                out_csv_path,
                out_jsonl_path,
                {
                    "global_step": int(m_grad.group("step")),
                    "avg_loss": "",
                    "grad_norm": float(m_grad.group("grad")),
                    "learning_rate": "",
                    "checkpoint_saved": 0,
                    "checkpoint_path": "",
                    "timestamp_iso": timestamp_iso(),
                    "model_family": model_family,
                    "base_model_id": base_model_id,
                    "output_dir": str(output_dir),
                    "run_tag": run_tag,
                },
            )
            events_written += 1
            continue

        m_save = save_re.search(line)
        if m_save:
            ckpt_path = m_save.group("path").strip()
            ckpt_step = parse_checkpoint_step_from_path(ckpt_path)
            append_train_log_event(
                out_csv_path,
                out_jsonl_path,
                {
                    "global_step": ckpt_step if ckpt_step >= 0 else "",
                    "avg_loss": "",
                    "grad_norm": "",
                    "learning_rate": "",
                    "checkpoint_saved": 1,
                    "checkpoint_path": ckpt_path,
                    "timestamp_iso": timestamp_iso(),
                    "model_family": model_family,
                    "base_model_id": base_model_id,
                    "output_dir": str(output_dir),
                    "run_tag": run_tag,
                },
            )
            events_written += 1

    return {
        "terminal_log_path": str(terminal_log_path),
        "training_log_csv_path": str(out_csv_path),
        "training_log_jsonl_path": str(out_jsonl_path),
        "events_written": events_written,
    }


@dataclass
class Sample:
    prompt: str
    value: str
    scene_id: str
    original_path: Path
    edited_path: Path
    mask_path: Path


class PairedInpaintDataset(Dataset):
    def __init__(self, dataset_dir: Path, width: int, height: int, overfit_sample_name: str = "") -> None:
        self.dataset_dir = dataset_dir
        self.width = width
        self.height = height
        self.overfit_sample_name = overfit_sample_name.strip().lower()
        self.samples: List[Sample] = self._index_samples()

        if not self.samples:
            raise RuntimeError(
                "No training samples found. Dataset requires edited images wall_<value>_vrayNNN + txt + baseline + mask."
            )

    def _index_samples(self) -> List[Sample]:
        samples: List[Sample] = []
        skipped_missing_txt = 0
        skipped_missing_original = 0
        skipped_missing_mask = 0
        skipped_empty_prompt = 0

        for p in sorted(self.dataset_dir.iterdir()):
            if not p.is_file():
                continue

            m = EDITED_RE.match(p.name)
            if not m:
                continue

            value = m.group("value").lower()
            scene_id = m.group("scene_id")

            if value in {"tnone", "none"}:
                continue

            if self.overfit_sample_name and p.name.lower() != self.overfit_sample_name:
                continue

            txt_path = self.dataset_dir / f"{p.stem}.txt"
            if not txt_path.exists():
                skipped_missing_txt += 1
                continue

            original_path = self.dataset_dir / ORIGINAL_TEMPLATE.format(scene_id=scene_id)
            mask_path = self.dataset_dir / MASK_TEMPLATE.format(scene_id=scene_id)
            if not original_path.exists():
                skipped_missing_original += 1
                continue
            if not mask_path.exists():
                skipped_missing_mask += 1
                continue

            prompt = txt_path.read_text(encoding="utf-8").strip()
            if not prompt:
                skipped_empty_prompt += 1
                continue

            samples.append(
                Sample(
                    prompt=prompt,
                    value=value,
                    scene_id=scene_id,
                    original_path=original_path,
                    edited_path=p,
                    mask_path=mask_path,
                )
            )

        print(
            "index report: "
            f"samples={len(samples)} "
            f"missing_txt={skipped_missing_txt} "
            f"missing_original={skipped_missing_original} "
            f"missing_mask={skipped_missing_mask} "
            f"empty_prompt={skipped_empty_prompt}"
        )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        s = self.samples[idx]

        original = normalize_to_sd(load_image_rgb(s.original_path, self.width, self.height))
        edited = normalize_to_sd(load_image_rgb(s.edited_path, self.width, self.height))
        mask = load_mask_binary(s.mask_path, self.width, self.height)

        return {"prompt": s.prompt, "original": original, "edited": edited, "mask": mask}


def collate_fn(batch: List[Dict[str, torch.Tensor | str]]) -> Dict[str, torch.Tensor | List[str]]:
    prompts = [b["prompt"] for b in batch]  # type: ignore[index]
    original = torch.stack([b["original"] for b in batch], dim=0)  # type: ignore[index]
    edited = torch.stack([b["edited"] for b in batch], dim=0)  # type: ignore[index]
    mask = torch.stack([b["mask"] for b in batch], dim=0)  # type: ignore[index]
    return {"prompts": prompts, "original": original, "edited": edited, "mask": mask}


def get_trainable_parameters(modules: List[torch.nn.Module]) -> List[torch.nn.Parameter]:
    params: List[torch.nn.Parameter] = []
    for module in modules:
        params.extend([p for p in module.parameters() if p.requires_grad])
    return params


def compute_grad_norm(params: List[torch.nn.Parameter]) -> float:
    total = 0.0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        total += float(torch.sum(g * g).item())
    return total ** 0.5


def save_lora_weights(unet: torch.nn.Module, text_encoder: torch.nn.Module, out_dir: Path, step: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Raw PEFT states are kept for legacy .pt fallback compatibility.
    unet_state_peft = get_peft_model_state_dict(unet)
    text_encoder_state_peft = get_peft_model_state_dict(text_encoder)

    # Diffusers-formatted states are used for standard .safetensors/.bin checkpoint save.
    unet_state = dict(unet_state_peft)
    text_encoder_state = dict(text_encoder_state_peft)
    if convert_state_dict_to_diffusers is not None:
        # This conversion keeps saved checkpoints compatible with diffusers load_lora_weights.
        unet_state = convert_state_dict_to_diffusers(unet_state)
        text_encoder_state = convert_state_dict_to_diffusers(text_encoder_state)
    else:
        print(
            "warning: convert_state_dict_to_diffusers unavailable; "
            "saved .safetensors may require legacy PEFT fallback at inference time."
        )

    out_path: Path
    if USE_DIFFUSERS_LORA_SAVE:
        weight_name = LORA_WEIGHT_NAME_TEMPLATE.format(step=step)
        StableDiffusionPipeline.save_lora_weights(
            save_directory=str(out_dir),
            unet_lora_layers=unet_state,
            text_encoder_lora_layers=text_encoder_state,
            weight_name=weight_name,
            safe_serialization=True,
        )
        out_path = out_dir / weight_name
    else:
        # Non-default legacy mode kept for backward compatibility with old .pt-only flows.
        legacy_name = LEGACY_PT_NAME_TEMPLATE.format(step=step)
        out_path = out_dir / legacy_name
        torch.save(unet_state_peft, out_path)

    legacy_path = None
    if SAVE_LEGACY_PT_FALLBACK and out_path.suffix.lower() != ".pt":
        legacy_name = LEGACY_PT_NAME_TEMPLATE.format(step=step)
        legacy_path = out_dir / legacy_name
        torch.save(unet_state_peft, legacy_path)

    is_standard_diffusers = out_path.suffix.lower() in {".safetensors", ".bin"}
    primary_checkpoint_format = "standard_diffusers_multi_component" if is_standard_diffusers else "legacy_pt_unet_only"
    meta = {
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_target_modules_unet": LORA_TARGET_MODULES_UNET,
        "lora_target_modules_text_encoder": LORA_TARGET_MODULES_TEXT_ENCODER,
        "lora_target_modules": LORA_TARGET_MODULES_UNET,
        "checkpoint_format": primary_checkpoint_format,
        "lora_format_mode": primary_checkpoint_format,
        "trained_components": TRAINED_COMPONENTS,
        "init_lora_weights": INIT_LORA_WEIGHTS,
        "primary_lora_format": "diffusers" if out_path.suffix.lower() in {".safetensors", ".bin"} else "legacy_pt",
        "primary_checkpoint_name": out_path.name,
        "legacy_checkpoint_name": legacy_path.name if legacy_path is not None else "",
        "legacy_fallback_mode": "legacy_pt_unet_only" if (legacy_path is not None or primary_checkpoint_format == "legacy_pt_unet_only") else "",
        "legacy_components_included": ["unet"] if (legacy_path is not None or primary_checkpoint_format == "legacy_pt_unet_only") else [],
        "legacy_is_partial_vs_standard": bool(legacy_path is not None or primary_checkpoint_format == "legacy_pt_unet_only"),
        "legacy_equivalent_to_standard": False if (legacy_path is not None or primary_checkpoint_format == "legacy_pt_unet_only") else None,
        "base_model_id": BASE_MODEL_ID,
        "train_width": TRAIN_WIDTH,
        "train_height": TRAIN_HEIGHT,
        "step": step,
    }
    (out_dir / f"{out_path.stem}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if legacy_path is not None:
        legacy_meta = dict(meta)
        legacy_meta["checkpoint_format"] = "legacy_pt_unet_only"
        legacy_meta["lora_format_mode"] = "legacy_pt_unet_only"
        legacy_meta["primary_lora_format"] = "legacy_pt"
        legacy_meta["primary_checkpoint_name"] = legacy_path.name
        legacy_meta["trained_components"] = ["unet"]
        legacy_meta["legacy_fallback_mode"] = "legacy_pt_unet_only"
        legacy_meta["legacy_components_included"] = ["unet"]
        legacy_meta["legacy_is_partial_vs_standard"] = True
        legacy_meta["legacy_equivalent_to_standard"] = False
        (out_dir / f"{legacy_path.stem}.meta.json").write_text(json.dumps(legacy_meta, indent=2), encoding="utf-8")
    return out_path


def validate_sample_tensors(sample: Dict[str, torch.Tensor | str], width: int, height: int) -> None:
    original = sample["original"]  # type: ignore[index]
    edited = sample["edited"]  # type: ignore[index]
    mask = sample["mask"]  # type: ignore[index]

    if tuple(original.shape) != (3, height, width):
        raise RuntimeError(f"invalid original shape: {tuple(original.shape)}")
    if tuple(edited.shape) != (3, height, width):
        raise RuntimeError(f"invalid edited shape: {tuple(edited.shape)}")
    if tuple(mask.shape) != (1, height, width):
        raise RuntimeError(f"invalid mask shape: {tuple(mask.shape)}")

    if original.min().item() < -1.01 or original.max().item() > 1.01:
        raise RuntimeError("original tensor outside [-1, 1]")
    if edited.min().item() < -1.01 or edited.max().item() > 1.01:
        raise RuntimeError("edited tensor outside [-1, 1]")

    unique_vals = torch.unique(mask)
    if not torch.all((unique_vals == 0) | (unique_vals == 1)):
        raise RuntimeError(f"mask not binary, unique={unique_vals.tolist()}")


def print_dataset_report(dataset: PairedInpaintDataset) -> None:
    value_counter = Counter()
    scene_ids = set()
    scene_to_ratios = defaultdict(list)
    img_sizes = set()
    mask_sizes = set()
    resize_applied_count = 0
    pad_only_count = 0

    for s in dataset.samples:
        value_counter[s.value] += 1
        scene_ids.add(s.scene_id)
        scene_to_ratios[s.scene_id].append(mask_white_ratio(s.mask_path))
        orig_size = Image.open(s.original_path).size
        edit_size = Image.open(s.edited_path).size
        mask_size = Image.open(s.mask_path).size
        img_sizes.add(orig_size)
        img_sizes.add(edit_size)
        mask_sizes.add(mask_size)

        for w, h in [orig_size, edit_size, mask_size]:
            tf = compute_letterbox_transform(w, h, TRAIN_WIDTH, TRAIN_HEIGHT)
            if tf["new_w"] != w or tf["new_h"] != h:
                resize_applied_count += 1
            else:
                pad_only_count += 1

    print(f"dataset samples: {len(dataset.samples)}")
    print(f"scene ids: {sorted(scene_ids)}")
    print(f"value distribution: {dict(sorted(value_counter.items()))}")
    print(f"original/edited image sizes found: {sorted(img_sizes)}")
    print(f"mask sizes found: {sorted(mask_sizes)}")
    print(
        f"transform stats (to {TRAIN_WIDTH}x{TRAIN_HEIGHT}): "
        f"pad_only={pad_only_count} resize_applied={resize_applied_count}"
    )
    if len(img_sizes) > 1 or len(mask_sizes) > 1:
        print("warning: inconsistent raw resolutions found, loader resize will be applied")

    print("mask white ratio by scene:")
    for scene_id in sorted(scene_to_ratios):
        ratios = scene_to_ratios[scene_id]
        mean_ratio = sum(ratios) / max(1, len(ratios))
        print(f"  scene {scene_id}: mean={mean_ratio:.4f} samples={len(ratios)}")
        if FAIL_IF_MASK_AREA_TOO_SMALL and mean_ratio < MIN_MASK_WHITE_RATIO:
            raise RuntimeError(
                f"mask area too small for scene {scene_id}: {mean_ratio:.6f} < {MIN_MASK_WHITE_RATIO:.6f}"
            )


# =============================================================================
# TRAINING LOOP
# =============================================================================

def main() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log_csv_path = OUTPUT_DIR / TRAIN_LOG_CSV_NAME
    log_jsonl_path = OUTPUT_DIR / TRAIN_LOG_JSONL_NAME
    if SAVE_TRAIN_LOGS:
        ensure_log_file_header(log_csv_path, TRAIN_LOG_FIELDNAMES, overwrite=OVERWRITE_TRAIN_LOGS)
        if log_jsonl_path.exists() and OVERWRITE_TRAIN_LOGS:
            log_jsonl_path.unlink()

    if ENABLE_TERMINAL_LOG_BACKFILL:
        if not TERMINAL_LOG_BACKFILL_PATH:
            raise RuntimeError("ENABLE_TERMINAL_LOG_BACKFILL=true requires TERMINAL_LOG_BACKFILL_PATH")
        backfill_info = backfill_training_log_from_terminal_txt(
            terminal_log_path=Path(TERMINAL_LOG_BACKFILL_PATH),
            out_csv_path=OUTPUT_DIR / TERMINAL_LOG_BACKFILL_CSV_NAME,
            out_jsonl_path=OUTPUT_DIR / TERMINAL_LOG_BACKFILL_JSONL_NAME,
            model_family=MODEL_FAMILY,
            base_model_id=BASE_MODEL_ID,
            output_dir=OUTPUT_DIR,
            run_tag=RUN_TAG,
            overwrite=OVERWRITE_TRAIN_LOGS,
        )
        print(f"backfill done: {json.dumps(backfill_info, ensure_ascii=False)}")
        if TERMINAL_LOG_BACKFILL_ONLY:
            return

    dtype = torch.float16 if (MIXED_PRECISION == "fp16" and DEVICE == "cuda") else torch.float32

    tokenizer = CLIPTokenizer.from_pretrained(BASE_MODEL_ID, subfolder="tokenizer", token=HF_TOKEN or None)
    text_encoder = CLIPTextModel.from_pretrained(BASE_MODEL_ID, subfolder="text_encoder", token=HF_TOKEN or None).to(
        DEVICE, dtype=dtype
    )
    vae = AutoencoderKL.from_pretrained(BASE_MODEL_ID, subfolder="vae", token=HF_TOKEN or None).to(DEVICE, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL_ID, subfolder="unet", token=HF_TOKEN or None).to(DEVICE, dtype=dtype)
    scheduler = DDPMScheduler.from_pretrained(BASE_MODEL_ID, subfolder="scheduler", token=HF_TOKEN or None)
    if PREDICTION_TYPE_OVERRIDE:
        if PREDICTION_TYPE_OVERRIDE not in {"epsilon", "v_prediction"}:
            raise RuntimeError(
                f"invalid PREDICTION_TYPE_OVERRIDE='{PREDICTION_TYPE_OVERRIDE}', expected 'epsilon' or 'v_prediction'"
            )
        scheduler.register_to_config(prediction_type=PREDICTION_TYPE_OVERRIDE)
        print(f"scheduler prediction_type override: {PREDICTION_TYPE_OVERRIDE}")

    effective_prediction_type = str(getattr(scheduler.config, "prediction_type", "epsilon")).strip().lower()
    if effective_prediction_type not in {"epsilon", "v_prediction"}:
        raise RuntimeError(
            f"unsupported scheduler prediction_type='{effective_prediction_type}', expected 'epsilon' or 'v_prediction'"
        )
    print(f"scheduler prediction_type effective: {effective_prediction_type}")

    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    unet.requires_grad_(False)

    if getattr(unet.config, "in_channels", None) != 9:
        raise RuntimeError(f"U-Net in_channels mismatch, expected 9, got {getattr(unet.config, 'in_channels', None)}")

    lora_config_unet = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES_UNET,
        init_lora_weights=INIT_LORA_WEIGHTS,
    )
    lora_config_text_encoder = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES_TEXT_ENCODER,
        init_lora_weights=INIT_LORA_WEIGHTS,
    )
    unet = get_peft_model(unet, lora_config_unet)
    text_encoder = get_peft_model(text_encoder, lora_config_text_encoder)

    trainable_params = get_trainable_parameters([unet, text_encoder])
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters found after get_peft_model")

    for p in trainable_params:
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, eps=ADAM_EPS)

    dataset = PairedInpaintDataset(
        DATASET_DIR,
        width=TRAIN_WIDTH,
        height=TRAIN_HEIGHT,
        overfit_sample_name=OVERFIT_SAMPLE_NAME if SINGLE_SAMPLE_OVERFIT else "",
    )
    if SINGLE_SAMPLE_OVERFIT and len(dataset.samples) > 1:
        dataset.samples = [dataset.samples[0]]
        print(f"single-sample overfit enabled: {dataset.samples[0].edited_path.name}")

    if ENABLE_DATASET_REPORT:
        print_dataset_report(dataset)
    validate_sample_tensors(dataset[0], TRAIN_WIDTH, TRAIN_HEIGHT)

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)

    global_step = 0
    accum_loss = 0.0
    logged_losses: List[float] = []
    num_grad_norm_points = 0
    num_checkpoints_saved = 0

    if SAVE_AT_START:
        out_path = save_lora_weights(unet, text_encoder, OUTPUT_DIR, step=0)
        print(f"saved initial checkpoint: {out_path}")
        num_checkpoints_saved += 1
        if SAVE_TRAIN_LOGS:
            append_train_log_event(
                log_csv_path,
                log_jsonl_path,
                {
                    "global_step": 0,
                    "avg_loss": "",
                    "grad_norm": "",
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "checkpoint_saved": 1,
                    "checkpoint_path": str(out_path),
                    "timestamp_iso": timestamp_iso(),
                    "model_family": MODEL_FAMILY,
                    "base_model_id": BASE_MODEL_ID,
                    "output_dir": str(OUTPUT_DIR),
                    "run_tag": RUN_TAG,
                },
            )

    unet.train()

    while global_step < MAX_TRAIN_STEPS:
        for batch in loader:
            if global_step >= MAX_TRAIN_STEPS:
                break

            prompts: List[str] = batch["prompts"]  # type: ignore[assignment]
            original = batch["original"].to(DEVICE, dtype=dtype)
            edited = batch["edited"].to(DEVICE, dtype=dtype)
            mask = batch["mask"].to(DEVICE, dtype=dtype)

            tok = tokenizer(
                prompts,
                padding="max_length",
                truncation=True,
                max_length=tokenizer.model_max_length,
                return_tensors="pt",
            )
            input_ids = tok.input_ids.to(DEVICE)
            text_emb = text_encoder(input_ids)[0]

            with torch.no_grad():
                latents_edited = vae.encode(edited).latent_dist.sample() * 0.18215
                masked_original = original * (1.0 - mask)
                latents_masked_original = vae.encode(masked_original).latent_dist.sample() * 0.18215

            bsz = latents_edited.shape[0]
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (bsz,), device=DEVICE).long()
            noise = torch.randn_like(latents_edited)
            noisy_latents = scheduler.add_noise(latents_edited, noise, timesteps)

            mask_latent = F.interpolate(mask, size=latents_edited.shape[-2:], mode="nearest")
            unet_input = torch.cat([noisy_latents, mask_latent, latents_masked_original], dim=1)
            if unet_input.shape[1] != 9:
                raise RuntimeError(f"invalid UNet conditioning shape: {tuple(unet_input.shape)}")

            noise_pred = unet(unet_input, timesteps, encoder_hidden_states=text_emb).sample
            if effective_prediction_type == "epsilon":
                target = noise
            else:
                target = scheduler.get_velocity(latents_edited, noise, timesteps)
            loss = F.mse_loss(noise_pred.float(), target.float(), reduction="mean") / GRAD_ACCUM_STEPS
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss detected at step={global_step + 1}")

            loss.backward()
            accum_loss += float(loss.item())
            grad_norm = compute_grad_norm(trainable_params)

            if (global_step + 1) % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            global_step += 1

            if global_step % LOSS_LOG_EVERY == 0:
                avg = accum_loss / float(LOSS_LOG_EVERY)
                accum_loss = 0.0
                print(f"step={global_step} loss={avg:.6f}")
                logged_losses.append(float(avg))
                if SAVE_TRAIN_LOGS:
                    append_train_log_event(
                        log_csv_path,
                        log_jsonl_path,
                        {
                            "global_step": global_step,
                            "avg_loss": float(avg),
                            "grad_norm": "",
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "checkpoint_saved": 0,
                            "checkpoint_path": "",
                            "timestamp_iso": timestamp_iso(),
                            "model_family": MODEL_FAMILY,
                            "base_model_id": BASE_MODEL_ID,
                            "output_dir": str(OUTPUT_DIR),
                            "run_tag": RUN_TAG,
                        },
                    )

            if global_step % GRAD_NORM_LOG_EVERY == 0:
                print(f"step={global_step} lora_grad_norm={grad_norm:.6f}")
                num_grad_norm_points += 1
                if SAVE_TRAIN_LOGS:
                    append_train_log_event(
                        log_csv_path,
                        log_jsonl_path,
                        {
                            "global_step": global_step,
                            "avg_loss": "",
                            "grad_norm": float(grad_norm),
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "checkpoint_saved": 0,
                            "checkpoint_path": "",
                            "timestamp_iso": timestamp_iso(),
                            "model_family": MODEL_FAMILY,
                            "base_model_id": BASE_MODEL_ID,
                            "output_dir": str(OUTPUT_DIR),
                            "run_tag": RUN_TAG,
                        },
                    )

            if global_step % SAVE_EVERY_STEPS == 0:
                out_path = save_lora_weights(unet, text_encoder, OUTPUT_DIR, global_step)
                print(f"saved: {out_path}")
                num_checkpoints_saved += 1
                if SAVE_TRAIN_LOGS:
                    append_train_log_event(
                        log_csv_path,
                        log_jsonl_path,
                        {
                            "global_step": global_step,
                            "avg_loss": "",
                            "grad_norm": "",
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "checkpoint_saved": 1,
                            "checkpoint_path": str(out_path),
                            "timestamp_iso": timestamp_iso(),
                            "model_family": MODEL_FAMILY,
                            "base_model_id": BASE_MODEL_ID,
                            "output_dir": str(OUTPUT_DIR),
                            "run_tag": RUN_TAG,
                        },
                    )

    out_path = save_lora_weights(unet, text_encoder, OUTPUT_DIR, global_step)
    print(f"training done, final saved: {out_path}")
    num_checkpoints_saved += 1
    if SAVE_TRAIN_LOGS:
        append_train_log_event(
            log_csv_path,
            log_jsonl_path,
            {
                "global_step": global_step,
                "avg_loss": "",
                "grad_norm": "",
                "learning_rate": optimizer.param_groups[0]["lr"],
                "checkpoint_saved": 1,
                "checkpoint_path": str(out_path),
                "timestamp_iso": timestamp_iso(),
                "model_family": MODEL_FAMILY,
                "base_model_id": BASE_MODEL_ID,
                "output_dir": str(OUTPUT_DIR),
                "run_tag": RUN_TAG,
            },
        )

    min_logged_loss = min(logged_losses) if logged_losses else None
    max_logged_loss = max(logged_losses) if logged_losses else None
    last_logged_loss = logged_losses[-1] if logged_losses else None
    mean_logged_loss = (sum(logged_losses) / float(len(logged_losses))) if logged_losses else None

    summary = {
        "final_step": global_step,
        "final_checkpoint": str(out_path),
        "dataset_dir": str(DATASET_DIR),
        "output_dir": str(OUTPUT_DIR),
        "base_model_id": BASE_MODEL_ID,
        "train_width": TRAIN_WIDTH,
        "train_height": TRAIN_HEIGHT,
        "device": DEVICE,
        "mixed_precision": MIXED_PRECISION,
        "prediction_type": effective_prediction_type,
        "prediction_type_override": PREDICTION_TYPE_OVERRIDE or "",
        "dataset_report": {"num_samples": len(dataset.samples)},
        "min_logged_loss": min_logged_loss,
        "max_logged_loss": max_logged_loss,
        "last_logged_loss": last_logged_loss,
        "mean_logged_loss": mean_logged_loss,
        "num_loss_points": len(logged_losses),
        "num_grad_norm_points": num_grad_norm_points,
        "num_checkpoints_saved": num_checkpoints_saved,
        "training_log_csv_path": str(log_csv_path if SAVE_TRAIN_LOGS else ""),
        "training_log_jsonl_path": str(log_jsonl_path if SAVE_TRAIN_LOGS else ""),
        "run_tag": RUN_TAG,
        "model_family": MODEL_FAMILY,
    }
    (OUTPUT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
