
"""
Script: 09a_train_lora_inpaint_sdxl.py

Purpose
This script trains a LoRA adapter for Stable Diffusion XL inpainting with paired supervision:
- original baseline image
- edited target image
- binary mask for the editable region
- sidecar text caption for each edited image

The training objective is localized editing behavior inside the masked area while preserving
scene geometry, camera framing, and non-masked content.
"""

from __future__ import annotations

# Technical note
# - Hugging Face standard sections: PEFT LoRA lifecycle, Diffusers-compatible LoRA save, explicit trained-components metadata.
# - Project custom sections: dataset pairing logic, SDXL time-id policy, benchmark-oriented diagnostics.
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
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from peft.utils.save_and_load import get_peft_model_state_dict
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
try:
    from diffusers.utils.state_dict_utils import convert_state_dict_to_diffusers
except Exception:
    try:
        from diffusers.utils import convert_state_dict_to_diffusers  # type: ignore[attr-defined]
    except Exception:
        convert_state_dict_to_diffusers = None  # type: ignore[assignment]


def env_int(name: str, default: int) -> int:
    # This helper keeps integer configuration fully controllable through environment variables.
    v = os.environ.get(name)
    return int(v) if v is not None and v != "" else default


def env_float(name: str, default: float) -> float:
    # This helper keeps float hyperparameters configurable without modifying source code.
    v = os.environ.get(name)
    return float(v) if v is not None and v != "" else default


def env_bool(name: str, default: bool) -> bool:
    # This helper normalizes common boolean text values used in shell environments.
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "y", "on"}


def safe_config_float(value: object, default: float) -> float:
    # This helper protects against config fields explicitly set to None in some model variants.
    if value is None:
        return float(default)
    try:
        return float(value)
    except Exception:
        return float(default)


def resolve_project_root() -> Path:
    # This resolver follows the same project-root fallback strategy already used in existing scripts.
    env_root = os.environ.get("PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root)

    colab_root = Path("/content/drive/MyDrive/constraint-driven-generative-rendering")
    if colab_root.exists():
        return colab_root

    return Path(".")


def infer_dataset_native_train_size(dataset_dir: Path) -> Tuple[int, int]:
    # This helper avoids hidden upscale assumptions by deriving defaults from real dataset geometry.
    def _snap8(x: int) -> int:
        return max(8, int(((int(x) + 7) // 8) * 8))

    patterns = [
        "wall_tnone_vray*.jpg",
        "wall_tnone_vray*.png",
        "wall_tnone_vray*.jpeg",
        "wall_*_vray*.jpg",
        "wall_*_vray*.png",
        "wall_*_vray*.jpeg",
    ]

    for patt in patterns:
        for p in sorted(dataset_dir.glob(patt)):
            try:
                with Image.open(p) as im:
                    return _snap8(im.width), _snap8(im.height)
            except Exception:
                continue

    return 512, 344


# =============================================================================
# CONFIGURATION: PATHS
# =============================================================================

PROJECT_ROOT = resolve_project_root()
DATASET_DIR = Path(os.environ.get("DATASET_DIR", str(PROJECT_ROOT / "input" / "dataset_lora_vray_wall_color300")))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_ROOT / "output" / "lora" / "lora_inpaint_sdxl_wall_color300")))
BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1")
HF_TOKEN = os.environ.get("HF_TOKEN", "")


# =============================================================================
# CONFIGURATION: TRAINING HYPERPARAMETERS
# =============================================================================

SEED = env_int("SEED", 42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Default behavior avoids forced upscaling and follows dataset-native geometry.
_DEFAULT_NATIVE_TRAIN_WIDTH, _DEFAULT_NATIVE_TRAIN_HEIGHT = infer_dataset_native_train_size(DATASET_DIR)
_TRAIN_RESOLUTION_COMPAT = env_int("TRAIN_RESOLUTION", 0)
if "TRAIN_WIDTH" in os.environ or "TRAIN_HEIGHT" in os.environ:
    TRAIN_WIDTH = env_int("TRAIN_WIDTH", _DEFAULT_NATIVE_TRAIN_WIDTH)
    TRAIN_HEIGHT = env_int("TRAIN_HEIGHT", _DEFAULT_NATIVE_TRAIN_HEIGHT)
elif _TRAIN_RESOLUTION_COMPAT > 0:
    TRAIN_WIDTH = _TRAIN_RESOLUTION_COMPAT
    TRAIN_HEIGHT = _TRAIN_RESOLUTION_COMPAT
else:
    TRAIN_WIDTH = _DEFAULT_NATIVE_TRAIN_WIDTH
    TRAIN_HEIGHT = _DEFAULT_NATIVE_TRAIN_HEIGHT

LETTERBOX_FILL_RGB = env_int("LETTERBOX_FILL_RGB", 127)
LETTERBOX_FILL_MASK = env_int("LETTERBOX_FILL_MASK", 0)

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

# SDXL-specific conditioning settings are exposed explicitly for controlled experiments.
TOKENIZER_MAX_LENGTH = env_int("TOKENIZER_MAX_LENGTH", 77)
SDXL_TIME_IDS_MODE = os.environ.get("SDXL_TIME_IDS_MODE", "train").strip().lower()  # "train" or "raw"
ENABLE_GRADIENT_CHECKPOINTING = env_bool("ENABLE_GRADIENT_CHECKPOINTING", False)
PREDICTION_TYPE_OVERRIDE = os.environ.get("PREDICTION_TYPE_OVERRIDE", "").strip().lower()  # "" | "epsilon" | "v_prediction"

# Diffusers/PEFT standard LoRA targets.
LORA_TARGET_MODULES_UNET = ["to_q", "to_k", "to_v", "to_out.0"]
LORA_TARGET_MODULES_TEXT_ENCODER = ["q_proj", "k_proj", "v_proj", "out_proj"]
LORA_TARGET_MODULES_TEXT_ENCODER_2 = ["q_proj", "k_proj", "v_proj", "out_proj"]
INIT_LORA_WEIGHTS = os.environ.get("INIT_LORA_WEIGHTS", "gaussian").strip() or "gaussian"
USE_DIFFUSERS_LORA_SAVE = env_bool("USE_DIFFUSERS_LORA_SAVE", True)
SAVE_LEGACY_PT_FALLBACK = env_bool("SAVE_LEGACY_PT_FALLBACK", False)
LORA_WEIGHT_NAME_TEMPLATE = os.environ.get("LORA_WEIGHT_NAME_TEMPLATE", "lora_step{step:06d}.safetensors")
LEGACY_PT_NAME_TEMPLATE = os.environ.get("LEGACY_PT_NAME_TEMPLATE", "lora_unet_step{step:06d}.pt")
TRAINED_COMPONENTS = ["unet", "text_encoder", "text_encoder_2"]

# Diagnostics and safety checks.
ENABLE_DATASET_REPORT = env_bool("ENABLE_DATASET_REPORT", True)
LOSS_LOG_EVERY = env_int("LOSS_LOG_EVERY", 50)
GRAD_NORM_LOG_EVERY = env_int("GRAD_NORM_LOG_EVERY", 50)
FAIL_IF_MASK_AREA_TOO_SMALL = env_bool("FAIL_IF_MASK_AREA_TOO_SMALL", True)
MIN_MASK_WHITE_RATIO = env_float("MIN_MASK_WHITE_RATIO", 0.001)
ALLOW_DATASET_UPSCALE = env_bool("ALLOW_DATASET_UPSCALE", False)

# Quick sanity mode for debugging.
SINGLE_SAMPLE_OVERFIT = env_bool("SINGLE_SAMPLE_OVERFIT", False)
OVERFIT_SAMPLE_NAME = os.environ.get("OVERFIT_SAMPLE_NAME", "")

# Structured training log export.
RUN_TAG = os.environ.get("RUN_TAG", "sdxl_lora_train")
MODEL_FAMILY = "sdxl"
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
    # This utility makes experiments reproducible across Python, Torch CPU, and Torch CUDA paths.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_letterbox_transform(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Dict[str, int]:
    # This transform preserves aspect ratio and adds symmetric padding to avoid geometric distortion.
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
    # This utility applies the precomputed letterbox transform to images and masks consistently.
    resized = img.resize((tf["new_w"], tf["new_h"]), resample=resample)
    canvas = Image.new(img.mode, (tf["dst_w"], tf["dst_h"]), color=fill)
    canvas.paste(resized, (tf["pad_left"], tf["pad_top"]))
    return canvas


def snap_to_multiple_of_8(x: int) -> int:
    # SD latent pipelines operate on /8 spatial steps, so dimensions are snapped to multiples of 8.
    return max(8, int(((x + 7) // 8) * 8))


def safe_open_image(path: Path) -> Image.Image:
    # This wrapper keeps image-open error reporting explicit with full path context.
    try:
        return Image.open(path)
    except Exception as e:
        raise RuntimeError(f"failed to open image: {path} ({e})") from e


def load_image_rgb(path: Path, width: int, height: int) -> torch.Tensor:
    # The model image loader normalizes to [0, 1] and preserves aspect ratio through letterbox.
    img = safe_open_image(path).convert("RGB")
    tf = compute_letterbox_transform(img.width, img.height, width, height)
    img = apply_letterbox(img, tf, resample=Image.BICUBIC, fill=LETTERBOX_FILL_RGB)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_mask_binary(path: Path, width: int, height: int) -> torch.Tensor:
    # The mask loader keeps nearest-neighbor resampling to avoid gray interpolation artifacts.
    m = safe_open_image(path).convert("L")
    tf = compute_letterbox_transform(m.width, m.height, width, height)
    m = apply_letterbox(m, tf, resample=Image.NEAREST, fill=LETTERBOX_FILL_MASK)
    arr = np.asarray(m, dtype=np.float32) / 255.0
    arr = (arr > 0.5).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def normalize_to_sd(x01: torch.Tensor) -> torch.Tensor:
    # Diffusion VAEs expect normalized image tensors in [-1, 1].
    return x01 * 2.0 - 1.0


def mask_white_ratio(path: Path) -> float:
    # This diagnostic helps detect near-empty masks before spending compute on invalid samples.
    m = safe_open_image(path).convert("L")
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


def find_path_with_fallbacks(base_dir: Path, base_name: str) -> Path | None:
    # This helper allows jpg/png/jpeg interoperability while preserving naming conventions.
    p = base_dir / base_name
    if p.exists():
        return p

    stem = Path(base_name).stem
    for ext in [".jpg", ".jpeg", ".png"]:
        candidate = base_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


@dataclass
class Sample:
    prompt: str
    value: str
    scene_id: str
    original_path: Path
    edited_path: Path
    mask_path: Path
    raw_width: int
    raw_height: int

class PairedInpaintDataset(Dataset):
    def __init__(self, dataset_dir: Path, width: int, height: int, overfit_sample_name: str = "") -> None:
        self.dataset_dir = dataset_dir
        self.width = width
        self.height = height
        self.overfit_sample_name = overfit_sample_name.strip().lower()
        self.samples: List[Sample] = self._index_samples()

        if not self.samples:
            raise RuntimeError(
                "No training samples found. Dataset requires wall_<value>_vrayNNN + sidecar .txt + baseline + mask."
            )

    def _index_samples(self) -> List[Sample]:
        # This indexing logic mirrors the SD1.5 script and keeps continuity in dataset naming behavior.
        samples: List[Sample] = []
        skipped_missing_txt = 0
        skipped_missing_original = 0
        skipped_missing_mask = 0
        skipped_empty_prompt = 0
        skipped_invalid_size = 0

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

            original_path = find_path_with_fallbacks(self.dataset_dir, ORIGINAL_TEMPLATE.format(scene_id=scene_id))
            mask_path = find_path_with_fallbacks(self.dataset_dir, MASK_TEMPLATE.format(scene_id=scene_id))
            if original_path is None:
                skipped_missing_original += 1
                continue
            if mask_path is None:
                skipped_missing_mask += 1
                continue

            prompt = txt_path.read_text(encoding="utf-8").strip()
            if not prompt:
                skipped_empty_prompt += 1
                continue

            raw_img = safe_open_image(original_path)
            if raw_img.width < 8 or raw_img.height < 8:
                skipped_invalid_size += 1
                continue

            samples.append(
                Sample(
                    prompt=prompt,
                    value=value,
                    scene_id=scene_id,
                    original_path=original_path,
                    edited_path=p,
                    mask_path=mask_path,
                    raw_width=raw_img.width,
                    raw_height=raw_img.height,
                )
            )

        print(
            "index report: "
            f"samples={len(samples)} "
            f"missing_txt={skipped_missing_txt} "
            f"missing_original={skipped_missing_original} "
            f"missing_mask={skipped_missing_mask} "
            f"empty_prompt={skipped_empty_prompt} "
            f"invalid_size={skipped_invalid_size}"
        )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        s = self.samples[idx]
        model_w = snap_to_multiple_of_8(self.width)
        model_h = snap_to_multiple_of_8(self.height)

        original = normalize_to_sd(load_image_rgb(s.original_path, model_w, model_h))
        edited = normalize_to_sd(load_image_rgb(s.edited_path, model_w, model_h))
        mask = load_mask_binary(s.mask_path, model_w, model_h)

        return {
            "prompt": s.prompt,
            "original": original,
            "edited": edited,
            "mask": mask,
            "raw_size_hw": torch.tensor([s.raw_height, s.raw_width], dtype=torch.int64),
        }


def collate_fn(batch: List[Dict[str, torch.Tensor | str]]) -> Dict[str, torch.Tensor | List[str]]:
    # This collate function keeps prompt lists and stacked tensors aligned by sample index.
    prompts = [b["prompt"] for b in batch]  # type: ignore[index]
    original = torch.stack([b["original"] for b in batch], dim=0)  # type: ignore[index]
    edited = torch.stack([b["edited"] for b in batch], dim=0)  # type: ignore[index]
    mask = torch.stack([b["mask"] for b in batch], dim=0)  # type: ignore[index]
    raw_size_hw = torch.stack([b["raw_size_hw"] for b in batch], dim=0)  # type: ignore[index]
    return {"prompts": prompts, "original": original, "edited": edited, "mask": mask, "raw_size_hw": raw_size_hw}


def get_trainable_parameters(modules: List[torch.nn.Module]) -> List[torch.nn.Parameter]:
    # This function isolates LoRA trainable parameters after adapters are attached.
    params: List[torch.nn.Parameter] = []
    for module in modules:
        params.extend([p for p in module.parameters() if p.requires_grad])
    return params


def compute_grad_norm(params: List[torch.nn.Parameter]) -> float:
    # This diagnostic reports global gradient norm for monitoring optimization stability.
    total = 0.0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        total += float(torch.sum(g * g).item())
    return total ** 0.5


def get_penultimate_hidden(output: object) -> torch.Tensor:
    # SDXL prompt embeddings use penultimate hidden states from both text encoders.
    hidden_states = getattr(output, "hidden_states", None)
    if hidden_states is None or len(hidden_states) < 2:
        raise RuntimeError("text encoder output does not include hidden_states for SDXL conditioning")
    return hidden_states[-2]


def get_pooled_prompt(output_2: object) -> torch.Tensor:
    # SDXL also requires pooled text conditioning from text encoder 2.
    pooled = getattr(output_2, "text_embeds", None)
    if pooled is not None:
        return pooled

    pooled = getattr(output_2, "pooler_output", None)
    if pooled is not None:
        return pooled

    last_hidden = getattr(output_2, "last_hidden_state", None)
    if last_hidden is None:
        try:
            last_hidden = output_2[0]  # type: ignore[index]
        except Exception as e:
            raise RuntimeError("unable to derive pooled prompt embeddings for SDXL") from e
    return last_hidden[:, 0]


def build_sdxl_time_ids(
    raw_size_hw: torch.Tensor,
    batch_size: int,
    target_height: int,
    target_width: int,
    dtype: torch.dtype,
    device: str,
) -> torch.Tensor:
    # SDXL U-Net requires size/crop conditioning even when no random crop is applied.
    if SDXL_TIME_IDS_MODE not in {"train", "raw"}:
        raise RuntimeError(f"invalid SDXL_TIME_IDS_MODE='{SDXL_TIME_IDS_MODE}', expected 'train' or 'raw'")

    rows: List[List[float]] = []
    for i in range(batch_size):
        if SDXL_TIME_IDS_MODE == "raw":
            orig_h = int(raw_size_hw[i, 0].item())
            orig_w = int(raw_size_hw[i, 1].item())
            orig_h = snap_to_multiple_of_8(orig_h)
            orig_w = snap_to_multiple_of_8(orig_w)
        else:
            orig_h = target_height
            orig_w = target_width

        rows.append([float(orig_h), float(orig_w), 0.0, 0.0, float(target_height), float(target_width)])

    return torch.tensor(rows, dtype=dtype, device=device)


def encode_prompts_sdxl(
    prompts: List[str],
    tokenizer: CLIPTokenizer,
    tokenizer_2: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    text_encoder_2: CLIPTextModelWithProjection,
    device: str,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # This function centralizes SDXL dual-encoder tokenization and embedding concatenation.
    tok_1 = tokenizer(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=TOKENIZER_MAX_LENGTH,
        return_tensors="pt",
    )
    tok_2 = tokenizer_2(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=TOKENIZER_MAX_LENGTH,
        return_tensors="pt",
    )

    input_ids_1 = tok_1.input_ids.to(device)
    input_ids_2 = tok_2.input_ids.to(device)

    out_1 = text_encoder(input_ids_1, output_hidden_states=True)
    out_2 = text_encoder_2(input_ids_2, output_hidden_states=True)

    prompt_1 = get_penultimate_hidden(out_1)
    prompt_2 = get_penultimate_hidden(out_2)
    pooled_2 = get_pooled_prompt(out_2)

    prompt_embeds = torch.cat([prompt_1, prompt_2], dim=-1).to(device=device, dtype=dtype)
    pooled_embeds = pooled_2.to(device=device, dtype=dtype)
    return prompt_embeds, pooled_embeds


def save_lora_weights(
    unet: torch.nn.Module,
    text_encoder: torch.nn.Module,
    text_encoder_2: torch.nn.Module,
    out_dir: Path,
    step: int,
) -> Path:
    # This checkpoint writer follows Diffusers-compatible save as default, with optional legacy PT fallback.
    out_dir.mkdir(parents=True, exist_ok=True)
    unet_state = get_peft_model_state_dict(unet)
    text_encoder_state = get_peft_model_state_dict(text_encoder)
    text_encoder_2_state = get_peft_model_state_dict(text_encoder_2)
    if convert_state_dict_to_diffusers is not None:
        # This conversion keeps saved checkpoints compatible with diffusers load_lora_weights.
        unet_state = convert_state_dict_to_diffusers(unet_state)
        text_encoder_state = convert_state_dict_to_diffusers(text_encoder_state)
        text_encoder_2_state = convert_state_dict_to_diffusers(text_encoder_2_state)
    else:
        print(
            "warning: convert_state_dict_to_diffusers unavailable; "
            "saved .safetensors may require legacy PEFT fallback at inference time."
        )

    out_path: Path
    if USE_DIFFUSERS_LORA_SAVE:
        weight_name = LORA_WEIGHT_NAME_TEMPLATE.format(step=step)
        StableDiffusionXLPipeline.save_lora_weights(
            save_directory=str(out_dir),
            unet_lora_layers=unet_state,
            text_encoder_lora_layers=text_encoder_state,
            text_encoder_2_lora_layers=text_encoder_2_state,
            weight_name=weight_name,
            safe_serialization=True,
        )
        out_path = out_dir / weight_name
    else:
        # Non-default legacy mode kept for backward compatibility with old .pt-only flows.
        legacy_name = LEGACY_PT_NAME_TEMPLATE.format(step=step)
        out_path = out_dir / legacy_name
        torch.save(unet_state, out_path)

    legacy_path = None
    if SAVE_LEGACY_PT_FALLBACK and out_path.suffix.lower() != ".pt":
        legacy_name = LEGACY_PT_NAME_TEMPLATE.format(step=step)
        legacy_path = out_dir / legacy_name
        torch.save(unet_state, legacy_path)

    is_standard_diffusers = out_path.suffix.lower() in {".safetensors", ".bin"}
    primary_checkpoint_format = "standard_diffusers_multi_component" if is_standard_diffusers else "legacy_pt_unet_only"
    meta = {
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_target_modules_unet": LORA_TARGET_MODULES_UNET,
        "lora_target_modules_text_encoder": LORA_TARGET_MODULES_TEXT_ENCODER,
        "lora_target_modules_text_encoder_2": LORA_TARGET_MODULES_TEXT_ENCODER_2,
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
        "TRAIN_HEIGHT": TRAIN_HEIGHT,
        "LETTERBOX_FILL_RGB": LETTERBOX_FILL_RGB,
        "LETTERBOX_FILL_MASK": LETTERBOX_FILL_MASK,
        "sdxl_time_ids_mode": SDXL_TIME_IDS_MODE,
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
    # This function validates tensor shape/range assumptions early to fail fast on bad inputs.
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


def print_dataset_report(dataset: PairedInpaintDataset, train_w: int, train_h: int) -> Dict[str, object]:
    # This report mirrors SD1.5 diagnostics and adds explicit visibility on SDXL resize behavior.
    value_counter = Counter()
    scene_ids = set()
    scene_to_ratios = defaultdict(list)
    img_sizes = set()
    mask_sizes = set()
    resize_applied_count = 0
    upscale_applied_count = 0
    downscale_applied_count = 0
    pad_only_count = 0

    for s in dataset.samples:
        value_counter[s.value] += 1
        scene_ids.add(s.scene_id)
        scene_to_ratios[s.scene_id].append(mask_white_ratio(s.mask_path))

        orig_size = safe_open_image(s.original_path).size
        edit_size = safe_open_image(s.edited_path).size
        mask_size = safe_open_image(s.mask_path).size
        img_sizes.add(orig_size)
        img_sizes.add(edit_size)
        mask_sizes.add(mask_size)

        for w, h in [orig_size, edit_size, mask_size]:
            tf = compute_letterbox_transform(w, h, train_w, train_h)
            if tf["new_w"] != w or tf["new_h"] != h:
                resize_applied_count += 1
                if tf["new_w"] > w or tf["new_h"] > h:
                    upscale_applied_count += 1
                else:
                    downscale_applied_count += 1
            else:
                pad_only_count += 1

    print(f"dataset samples: {len(dataset.samples)}")
    print(f"scene ids: {sorted(scene_ids)}")
    print(f"value distribution: {dict(sorted(value_counter.items()))}")
    print(f"image sizes found: {sorted(img_sizes)}")
    print(f"mask sizes found: {sorted(mask_sizes)}")
    print(f"transform stats (to {train_w}x{train_h}): pad_only={pad_only_count} resize_applied={resize_applied_count} upscale={upscale_applied_count} downscale={downscale_applied_count}")
    if len(img_sizes) > 1 or len(mask_sizes) > 1:
        print("warning: inconsistent raw resolutions found, loader letterbox will normalize dimensions")

    print("mask white ratio by scene:")
    for scene_id in sorted(scene_to_ratios):
        ratios = scene_to_ratios[scene_id]
        mean_ratio = sum(ratios) / max(1, len(ratios))
        print(f"  scene {scene_id}: mean={mean_ratio:.4f} samples={len(ratios)}")
        if FAIL_IF_MASK_AREA_TOO_SMALL and mean_ratio < MIN_MASK_WHITE_RATIO:
            raise RuntimeError(
                f"mask area too small for scene {scene_id}: {mean_ratio:.6f} < {MIN_MASK_WHITE_RATIO:.6f}"
            )

    return {
        "num_samples": len(dataset.samples),
        "scene_ids": sorted(scene_ids),
        "value_distribution": dict(sorted(value_counter.items())),
        "image_sizes": sorted([list(x) for x in img_sizes]),
        "mask_sizes": sorted([list(x) for x in mask_sizes]),
        "pad_only_count": pad_only_count,
        "resize_applied_count": resize_applied_count,
        "upscale_applied_count": upscale_applied_count,
        "downscale_applied_count": downscale_applied_count,
    }


def save_train_config(out_dir: Path) -> None:
    # This config snapshot keeps each training run self-describing and reproducible.
    cfg = {
        "PROJECT_ROOT": str(PROJECT_ROOT),
        "DATASET_DIR": str(DATASET_DIR),
        "OUTPUT_DIR": str(OUTPUT_DIR),
        "BASE_MODEL_ID": BASE_MODEL_ID,
        "SEED": SEED,
        "DEVICE": DEVICE,
        "TRAIN_WIDTH": TRAIN_WIDTH,
        "TRAIN_HEIGHT": TRAIN_HEIGHT,
        "LETTERBOX_FILL_RGB": LETTERBOX_FILL_RGB,
        "LETTERBOX_FILL_MASK": LETTERBOX_FILL_MASK,
        "BATCH_SIZE": BATCH_SIZE,
        "GRAD_ACCUM_STEPS": GRAD_ACCUM_STEPS,
        "MAX_TRAIN_STEPS": MAX_TRAIN_STEPS,
        "LEARNING_RATE": LEARNING_RATE,
        "MAX_GRAD_NORM": MAX_GRAD_NORM,
        "LORA_RANK": LORA_RANK,
        "LORA_ALPHA": LORA_ALPHA,
        "SAVE_EVERY_STEPS": SAVE_EVERY_STEPS,
        "SAVE_AT_START": SAVE_AT_START,
        "MIXED_PRECISION": MIXED_PRECISION,
        "ADAM_EPS": ADAM_EPS,
        "TOKENIZER_MAX_LENGTH": TOKENIZER_MAX_LENGTH,
        "SDXL_TIME_IDS_MODE": SDXL_TIME_IDS_MODE,
        "ENABLE_GRADIENT_CHECKPOINTING": ENABLE_GRADIENT_CHECKPOINTING,
        "PREDICTION_TYPE_OVERRIDE": PREDICTION_TYPE_OVERRIDE,
        "LORA_TARGET_MODULES_UNET": LORA_TARGET_MODULES_UNET,
        "LORA_TARGET_MODULES_TEXT_ENCODER": LORA_TARGET_MODULES_TEXT_ENCODER,
        "LORA_TARGET_MODULES_TEXT_ENCODER_2": LORA_TARGET_MODULES_TEXT_ENCODER_2,
        "TRAINED_COMPONENTS": TRAINED_COMPONENTS,
        "INIT_LORA_WEIGHTS": INIT_LORA_WEIGHTS,
        "USE_DIFFUSERS_LORA_SAVE": USE_DIFFUSERS_LORA_SAVE,
        "SAVE_LEGACY_PT_FALLBACK": SAVE_LEGACY_PT_FALLBACK,
        "ALLOW_DATASET_UPSCALE": ALLOW_DATASET_UPSCALE,
        "DEFAULT_NATIVE_TRAIN_WIDTH": _DEFAULT_NATIVE_TRAIN_WIDTH,
        "DEFAULT_NATIVE_TRAIN_HEIGHT": _DEFAULT_NATIVE_TRAIN_HEIGHT,
    }
    (out_dir / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


# =============================================================================
# TRAINING LOOP
# =============================================================================

def main() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_train_config(OUTPUT_DIR)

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

    model_w = snap_to_multiple_of_8(TRAIN_WIDTH)
    model_h = snap_to_multiple_of_8(TRAIN_HEIGHT)
    if (model_w, model_h) != (TRAIN_WIDTH, TRAIN_HEIGHT):
        print(f"warning: TRAIN_WIDTH/HEIGHT snapped to multiple-of-8 => {model_w}x{model_h}")

    if DEVICE == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    dtype = torch.float16 if (MIXED_PRECISION == "fp16" and DEVICE == "cuda") else torch.float32

    print(f"loading base model: {BASE_MODEL_ID}")
    tokenizer = CLIPTokenizer.from_pretrained(BASE_MODEL_ID, subfolder="tokenizer", token=HF_TOKEN or None)
    tokenizer_2 = CLIPTokenizer.from_pretrained(BASE_MODEL_ID, subfolder="tokenizer_2", token=HF_TOKEN or None)
    text_encoder = CLIPTextModel.from_pretrained(BASE_MODEL_ID, subfolder="text_encoder", token=HF_TOKEN or None).to(DEVICE, dtype=dtype)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        BASE_MODEL_ID, subfolder="text_encoder_2", token=HF_TOKEN or None
    ).to(DEVICE, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(BASE_MODEL_ID, subfolder="vae", token=HF_TOKEN or None).to(DEVICE, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL_ID, subfolder="unet", token=HF_TOKEN or None).to(DEVICE, dtype=dtype)
    scheduler = DDPMScheduler.from_pretrained(BASE_MODEL_ID, subfolder="scheduler", token=HF_TOKEN or None)

    if PREDICTION_TYPE_OVERRIDE in {"epsilon", "v_prediction"}:
        scheduler.register_to_config(prediction_type=PREDICTION_TYPE_OVERRIDE)
        print(f"scheduler prediction_type override: {PREDICTION_TYPE_OVERRIDE}")

    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    vae.requires_grad_(False)
    unet.requires_grad_(False)

    if getattr(unet.config, "in_channels", None) != 9:
        raise RuntimeError(f"U-Net in_channels mismatch, expected 9, got {getattr(unet.config, 'in_channels', None)}")

    if ENABLE_GRADIENT_CHECKPOINTING:
        unet.enable_gradient_checkpointing()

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
    lora_config_text_encoder_2 = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES_TEXT_ENCODER_2,
        init_lora_weights=INIT_LORA_WEIGHTS,
    )
    unet = get_peft_model(unet, lora_config_unet)
    text_encoder = get_peft_model(text_encoder, lora_config_text_encoder)
    text_encoder_2 = get_peft_model(text_encoder_2, lora_config_text_encoder_2)

    trainable_params = get_trainable_parameters([unet, text_encoder, text_encoder_2])
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters found after get_peft_model")

    for p in trainable_params:
        p.requires_grad_(True)

    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, eps=ADAM_EPS)

    dataset = PairedInpaintDataset(
        DATASET_DIR,
        width=model_w,
        height=model_h,
        overfit_sample_name=OVERFIT_SAMPLE_NAME if SINGLE_SAMPLE_OVERFIT else "",
    )
    if SINGLE_SAMPLE_OVERFIT and len(dataset.samples) > 1:
        dataset.samples = [dataset.samples[0]]
        print(f"single-sample overfit enabled: {dataset.samples[0].edited_path.name}")

    dataset_report: Dict[str, object] = {}
    if ENABLE_DATASET_REPORT:
        dataset_report = print_dataset_report(dataset, train_w=model_w, train_h=model_h)
        if (not ALLOW_DATASET_UPSCALE) and int(dataset_report.get("upscale_applied_count", 0)) > 0:
            raise RuntimeError(
                "Training resolution requires dataset upscaling. "
                "Set TRAIN_WIDTH/TRAIN_HEIGHT closer to source or set ALLOW_DATASET_UPSCALE=true explicitly."
            )
    validate_sample_tensors(dataset[0], model_w, model_h)

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)

    vae_scaling_factor = safe_config_float(getattr(vae.config, "scaling_factor", 1.0), 1.0)
    vae_shift_factor = safe_config_float(getattr(vae.config, "shift_factor", 0.0), 0.0)
    print(f"vae factors: scaling_factor={vae_scaling_factor} shift_factor={vae_shift_factor}")

    global_step = 0
    accum_loss = 0.0
    logged_losses: List[float] = []
    num_grad_norm_points = 0
    num_checkpoints_saved = 0

    if SAVE_AT_START:
        out_path = save_lora_weights(unet, text_encoder, text_encoder_2, OUTPUT_DIR, step=0)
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
    text_encoder.train()
    text_encoder_2.train()
    optimizer.zero_grad(set_to_none=True)

    while global_step < MAX_TRAIN_STEPS:
        for batch in loader:
            if global_step >= MAX_TRAIN_STEPS:
                break

            prompts: List[str] = batch["prompts"]  # type: ignore[assignment]
            original = batch["original"].to(DEVICE, dtype=dtype)
            edited = batch["edited"].to(DEVICE, dtype=dtype)
            mask = batch["mask"].to(DEVICE, dtype=dtype)
            raw_size_hw = batch["raw_size_hw"].to(DEVICE)  # type: ignore[assignment]

            prompt_embeds, pooled_prompt_embeds = encode_prompts_sdxl(
                prompts=prompts,
                tokenizer=tokenizer,
                tokenizer_2=tokenizer_2,
                text_encoder=text_encoder,
                text_encoder_2=text_encoder_2,
                device=DEVICE,
                dtype=dtype,
            )

            with torch.no_grad():
                latents_edited = (vae.encode(edited).latent_dist.sample() - vae_shift_factor) * vae_scaling_factor
                masked_original = original * (1.0 - mask)
                latents_masked_original = (
                    (vae.encode(masked_original).latent_dist.sample() - vae_shift_factor) * vae_scaling_factor
                )

            bsz = latents_edited.shape[0]
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (bsz,), device=DEVICE).long()
            noise = torch.randn_like(latents_edited)
            noisy_latents = scheduler.add_noise(latents_edited, noise, timesteps)

            mask_latent = F.interpolate(mask, size=latents_edited.shape[-2:], mode="nearest")
            unet_input = torch.cat([noisy_latents, mask_latent, latents_masked_original], dim=1)
            if unet_input.shape[1] != 9:
                raise RuntimeError(f"invalid UNet conditioning shape: {tuple(unet_input.shape)}")

            add_time_ids = build_sdxl_time_ids(
                raw_size_hw=raw_size_hw,
                batch_size=bsz,
                target_height=model_h,
                target_width=model_w,
                dtype=dtype,
                device=DEVICE,
            )

            added_cond_kwargs = {
                "text_embeds": pooled_prompt_embeds,
                "time_ids": add_time_ids,
            }

            noise_pred = unet(
                unet_input,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs=added_cond_kwargs,
            ).sample

            prediction_type = getattr(scheduler.config, "prediction_type", "epsilon")
            if prediction_type == "epsilon":
                target = noise
            elif prediction_type == "v_prediction":
                target = scheduler.get_velocity(latents_edited, noise, timesteps)
            else:
                raise RuntimeError(f"unsupported scheduler prediction_type: {prediction_type}")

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
                out_path = save_lora_weights(unet, text_encoder, text_encoder_2, OUTPUT_DIR, global_step)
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

    out_path = save_lora_weights(unet, text_encoder, text_encoder_2, OUTPUT_DIR, global_step)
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
        "train_width": model_w,
        "train_height": model_h,
        "device": DEVICE,
        "mixed_precision": MIXED_PRECISION,
        "prediction_type": getattr(scheduler.config, "prediction_type", "epsilon"),
        "dataset_report": dataset_report,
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


