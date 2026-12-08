
"""
Script: 09b_infer_lora_inpaint_sdxl.py

Purpose
This script loads a Stable Diffusion XL inpainting pipeline and applies a trained LoRA adapter.
It supports single-case and batch-style execution and can export diagnostic metrics to CSV.
"""

from __future__ import annotations

# Technical note
# - Hugging Face standard sections: Diffusers load_lora_weights/set_adapters path as default.
# - Project custom sections: SDXL size-conditioning controls, legacy .pt compatibility fallback, benchmark metrics.
# - Legacy fallback sections: .pt loading is explicitly marked as legacy_pt_unet_only and non-equivalent to standard multi-component.

import csv
import inspect
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageFilter

from diffusers import StableDiffusionXLInpaintPipeline
from peft import LoraConfig
from peft.utils.save_and_load import set_peft_model_state_dict
try:
    from safetensors.torch import load_file as safetensors_load_file
except Exception:
    safetensors_load_file = None


def env_int(name: str, default: int) -> int:
    # This helper keeps integer inference settings configurable from the shell environment.
    v = os.environ.get(name)
    return int(v) if v is not None and v != "" else default


def env_float(name: str, default: float) -> float:
    # This helper keeps float inference settings configurable without source edits.
    v = os.environ.get(name)
    return float(v) if v is not None and v != "" else default


def env_bool(name: str, default: bool) -> bool:
    # This helper normalizes common text representations of boolean values.
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_csv_list(name: str, default_item: str) -> List[str]:
    # This helper allows batch case lists to be passed as comma-separated strings.
    raw = os.environ.get(name, default_item)
    items = [x.strip() for x in raw.split(",") if x.strip()]
    return items or [default_item]


def env_csv_optional(name: str) -> List[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def resolve_project_root() -> Path:
    # This resolver follows the existing script convention for local and Colab environments.
    env_root = os.environ.get("PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root)

    colab_root = Path("/content/drive/MyDrive/constraint-driven-generative-rendering")
    if colab_root.exists():
        return colab_root

    return Path(".")


def _parse_checkpoint_step_from_name(name: str) -> int:
    m = re.search(r"step(\d{1,9})", str(name))
    return int(m.group(1)) if m else -1


def _discover_lora_weight_files(search_dir: Path) -> List[Path]:
    patterns = [
        "lora_step*.safetensors",
        "lora_step*.bin",
        "pytorch_lora_weights.safetensors",
        "lora_unet_step*.pt",
    ]
    all_ckpts: List[Path] = []
    for pattern in patterns:
        all_ckpts.extend(sorted(search_dir.glob(pattern)))
        all_ckpts.extend(sorted(search_dir.glob(f"checkpoint-*/{pattern}")))
    all_ckpts = sorted(
        list({p.resolve(): p for p in all_ckpts if p.is_file()}.values()),
        key=lambda p: (_parse_checkpoint_step_from_name(p.name), p.suffix.lower() != ".pt", p.name.lower()),
    )
    return all_ckpts


def _select_preferred_checkpoint(candidates: List[Path]) -> Path | None:
    if not candidates:
        return None
    nonzero = [p for p in candidates if _parse_checkpoint_step_from_name(p.name) != 0]
    pool = nonzero if nonzero else candidates
    return pool[-1]


def resolve_lora_weights_path(default_path: Path, train_output_dir: Path) -> Path:
    # This resolver keeps backward-compatible checkpoint discovery logic.
    explicit = os.environ.get("LORA_WEIGHTS_PATH", "").strip()
    if explicit:
        explicit_path = Path(explicit)
        if explicit_path.is_dir():
            discovered = _discover_lora_weight_files(explicit_path)
            selected = _select_preferred_checkpoint(discovered)
            if selected is not None:
                return selected
            raise FileNotFoundError(f"Nessun checkpoint LoRA trovato nella directory esplicita: {explicit_path}")
        return explicit_path
    if default_path.exists():
        return default_path

    all_ckpts = _discover_lora_weight_files(train_output_dir)
    selected = _select_preferred_checkpoint(all_ckpts)
    if selected is not None:
        return selected
    return default_path


# =============================================================================
# CONFIGURATION: PATHS
# =============================================================================

PROJECT_ROOT = resolve_project_root()
TRAIN_OUTPUT_DIR = Path(os.environ.get("TRAIN_OUTPUT_DIR", str(PROJECT_ROOT / "output" / "lora" / "lora_inpaint_sdxl_wall_color300")))
DATASET_DIR = Path(os.environ.get("DATASET_DIR", str(PROJECT_ROOT / "input" / "dataset_lora_vray_wall_color300")))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(PROJECT_ROOT / "output" / "lora" / "lora_inpaint_sdxl_wall_color300_infer")))
BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
_DEFAULT_LORA_WEIGHTS_PATH = TRAIN_OUTPUT_DIR / "lora_step002500.safetensors"
LORA_WEIGHTS_PATH = resolve_lora_weights_path(_DEFAULT_LORA_WEIGHTS_PATH, TRAIN_OUTPUT_DIR)


# =============================================================================
# CONFIGURATION: INFERENCE SETTINGS
# =============================================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

NUM_INFERENCE_STEPS = env_int("NUM_INFERENCE_STEPS", 35)
GUIDANCE_SCALE = env_float("GUIDANCE_SCALE", 5.5)
STRENGTH = env_float("STRENGTH", 0.65)
SEED = env_int("SEED", 1234)

RUN_MODE = os.environ.get("RUN_MODE", "dataset").strip().lower()  # "dataset" or "custom"
SCENE_ID = os.environ.get("SCENE_ID", "002")
VALUE = os.environ.get("VALUE", "green")
SCENE_IDS = env_csv_list("SCENE_IDS", SCENE_ID)
VALUES = env_csv_list("VALUES", VALUE)

INPUT_IMAGE_PATH = os.environ.get("INPUT_IMAGE_PATH", "").strip()
MASK_IMAGE_PATH = os.environ.get("MASK_IMAGE_PATH", "").strip()
TARGET_IMAGE_PATH = os.environ.get("TARGET_IMAGE_PATH", "").strip()
CUSTOM_CASE_TAG = os.environ.get("CUSTOM_CASE_TAG", "custom_case").strip() or "custom_case"

PROMPT_TEMPLATE = os.environ.get(
    "PROMPT_TEMPLATE",
    "pwarchviz, edit, target=wall, action=repaint, value={value}",
)
PROMPT_OVERRIDE = os.environ.get("PROMPT_OVERRIDE", "").strip()
PROMPT_2_OVERRIDE = os.environ.get("PROMPT_2_OVERRIDE", "").strip()
NEGATIVE_PROMPT = os.environ.get("NEGATIVE_PROMPT", "")
NEGATIVE_PROMPT_2 = os.environ.get("NEGATIVE_PROMPT_2", "")
USE_SIDECAR_PROMPT = env_bool("USE_SIDECAR_PROMPT", True)
PROMPT_TXT_PATH = os.environ.get("PROMPT_TXT_PATH", "").strip()

_RESOLUTION_COMPAT = env_int("RESOLUTION", 0)
if "RESOLUTION_WIDTH" in os.environ or "RESOLUTION_HEIGHT" in os.environ:
    RESOLUTION_WIDTH = env_int("RESOLUTION_WIDTH", 512)
    RESOLUTION_HEIGHT = env_int("RESOLUTION_HEIGHT", 344)
elif _RESOLUTION_COMPAT > 0:
    RESOLUTION_WIDTH = _RESOLUTION_COMPAT
    RESOLUTION_HEIGHT = _RESOLUTION_COMPAT
else:
    RESOLUTION_WIDTH = 512
    RESOLUTION_HEIGHT = 344

# Anti-stretch policy: by default inference model size follows input geometry,
# while letterbox + restore preserve the original aspect ratio end-to-end.
AUTO_MODEL_SIZE_FROM_INPUT = env_bool("AUTO_MODEL_SIZE_FROM_INPUT", False)
AUTO_RESOLUTION_FROM_LORA_META = env_bool("AUTO_RESOLUTION_FROM_LORA_META", True)
COMPARE_WITHOUT_LORA = env_bool("COMPARE_WITHOUT_LORA", True)
SAVE_DEBUG_INPUTS = env_bool("SAVE_DEBUG_INPUTS", True)
RESTORE_ORIGINAL_SIZE = env_bool("RESTORE_ORIGINAL_SIZE", True)
LETTERBOX_FILL_RGB = env_int("LETTERBOX_FILL_RGB", 127)
LETTERBOX_FILL_MASK = env_int("LETTERBOX_FILL_MASK", 0)
CHECK_RESIZE_IDENTITY = env_bool("CHECK_RESIZE_IDENTITY", True)
ENABLE_HARD_COMPOSITE = env_bool("ENABLE_HARD_COMPOSITE", True)
HARD_COMPOSITE_EDGE_BLUR_PX = env_int("HARD_COMPOSITE_EDGE_BLUR_PX", 0)
MODEL_MASK_BLUR_PX = env_float("MODEL_MASK_BLUR_PX", 1.0)
HARD_COMPOSITE_MASK_ERODE_PX = env_int("HARD_COMPOSITE_MASK_ERODE_PX", 1)
RETRY_ON_NUMERIC_ISSUE = env_bool("RETRY_ON_NUMERIC_ISSUE", True)
RETRY_GUIDANCE_SCALE = env_float("RETRY_GUIDANCE_SCALE", 4.5)
RETRY_STRENGTH = env_float("RETRY_STRENGTH", 0.55)
RETRY_STEPS = env_int("RETRY_STEPS", 28)

SAVE_METRICS_CSV = env_bool("SAVE_METRICS_CSV", True)
METRICS_CSV_NAME = os.environ.get("METRICS_CSV_NAME", "infer_metrics.csv")
COMPARE_TO_DATASET_TARGET = env_bool("COMPARE_TO_DATASET_TARGET", True)

# Multi-checkpoint benchmark mode.
RUN_MULTI_CHECKPOINT_BENCHMARK = env_bool("RUN_MULTI_CHECKPOINT_BENCHMARK", False) #False default - multicheckpoint##################################
MULTI_CHECKPOINT_EXCLUDE_ZERO = env_bool("MULTI_CHECKPOINT_EXCLUDE_ZERO", True)
MULTI_CHECKPOINT_MAX_COUNT = env_int("MULTI_CHECKPOINT_MAX_COUNT", 0)
MULTI_CHECKPOINT_WHITELIST = env_csv_optional("MULTI_CHECKPOINT_WHITELIST")
MULTI_CHECKPOINT_BLACKLIST = env_csv_optional("MULTI_CHECKPOINT_BLACKLIST")
MULTI_CHECKPOINT_METRICS_CSV_NAME = os.environ.get("MULTI_CHECKPOINT_METRICS_CSV_NAME", "infer_metrics_all_checkpoints.csv")
MULTI_CHECKPOINT_SUMMARY_JSON_NAME = os.environ.get("MULTI_CHECKPOINT_SUMMARY_JSON_NAME", "infer_summary.json")
MULTI_CHECKPOINT_OUTPUT_SUBDIR = os.environ.get("MULTI_CHECKPOINT_OUTPUT_SUBDIR", "multi_checkpoint")
OVERWRITE_OUTPUTS = env_bool("OVERWRITE_OUTPUTS", False)
RUN_TAG = os.environ.get("RUN_TAG", "sdxl_lora_infer")
MODEL_FAMILY = "sdxl"
ENABLE_EXTRA_METRICS = env_bool("ENABLE_EXTRA_METRICS", True)

LORA_RANK_DEFAULT = 16
LORA_ALPHA_DEFAULT = 16
LORA_TARGET_MODULES_UNET_DEFAULT = ["to_q", "to_k", "to_v", "to_out.0"]
LORA_TARGET_MODULES_TEXT_ENCODER_DEFAULT = ["q_proj", "k_proj", "v_proj", "out_proj"]
LORA_TARGET_MODULES_TEXT_ENCODER_2_DEFAULT = ["q_proj", "k_proj", "v_proj", "out_proj"]
LORA_TARGET_MODULES_DEFAULT = list(LORA_TARGET_MODULES_UNET_DEFAULT)
LORA_ADAPTER_SCALE = env_float("LORA_ADAPTER_SCALE", 1.0)
LORA_COMPONENTS_STANDARD_SDXL = ["unet", "text_encoder", "text_encoder_2"]
LORA_COMPONENTS_LEGACY_UNET_ONLY = ["unet"]
STRICT_LEGACY_PT_COMPONENT_MATCH = env_bool("STRICT_LEGACY_PT_COMPONENT_MATCH", False)


# =============================================================================
# FILENAME TEMPLATES
# =============================================================================

ORIGINAL_TEMPLATE = "wall_tnone_vray{scene_id}.jpg"
MASK_TEMPLATE = "wall_mask_vray{scene_id}.png"
TARGET_TEMPLATE = "wall_{value}_vray{scene_id}.jpg"


def compute_letterbox_transform(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Dict[str, int]:
    # This transform preserves aspect ratio and applies deterministic padding.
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


def snap_to_multiple_of_8(x: int) -> int:
    # SD latent models require dimensions aligned to multiples of 8.
    return max(8, int(((x + 7) // 8) * 8))


def apply_letterbox(img: Image.Image, tf: Dict[str, int], resample: int, fill: int) -> Image.Image:
    # This utility applies the same model-space transform to both image and mask.
    resized = img.resize((tf["new_w"], tf["new_h"]), resample=resample)
    canvas = Image.new(img.mode, (tf["dst_w"], tf["dst_h"]), color=fill)
    canvas.paste(resized, (tf["pad_left"], tf["pad_top"]))
    return canvas


def restore_from_letterbox(img: Image.Image, tf: Dict[str, int], restore_original_size: bool) -> Image.Image:
    # This function removes padding and optionally restores the original pre-letterbox dimensions.
    left = tf["pad_left"]
    top = tf["pad_top"]
    right = left + tf["new_w"]
    bottom = top + tf["new_h"]
    cropped = img.crop((left, top, right, bottom))
    if not restore_original_size:
        return cropped
    if (cropped.width, cropped.height) == (tf["src_w"], tf["src_h"]):
        return cropped
    return cropped.resize((tf["src_w"], tf["src_h"]), resample=Image.BICUBIC)


def infer_rank_from_state(state: Dict[str, torch.Tensor], default_rank: int = 16) -> int:
    # This heuristic infers LoRA rank from tensor shapes if metadata is unavailable.
    rank_candidates: List[int] = []
    for k, v in state.items():
        if not isinstance(v, torch.Tensor) or v.ndim < 2:
            continue
        key_l = k.lower()
        if ("lora_a" in key_l or ".down." in key_l) and v.shape[0] > 0:
            rank_candidates.append(int(v.shape[0]))
    if rank_candidates:
        return int(sorted(rank_candidates)[0])
    return default_rank


def load_meta_for_weights(weights_path: Path) -> Dict[str, object]:
    # Each checkpoint meta file is optional; this helper keeps loading robust.
    meta_path = weights_path.with_suffix(".meta.json")
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _list_from_meta(meta: Dict[str, object], key: str) -> List[str]:
    value = meta.get(key)
    if isinstance(value, list):
        return [str(x).strip().lower() for x in value if str(x).strip()]
    if isinstance(value, str) and value.strip():
        return [x.strip().lower() for x in re.split(r"[,\s]+", value) if x.strip()]
    return []


def _components_from_meta(meta: Dict[str, object], default_components: List[str]) -> List[str]:
    raw = _list_from_meta(meta, "trained_components")
    if not raw:
        raw = _list_from_meta(meta, "lora_components_expected")
    allowed = {"unet", "text_encoder", "text_encoder_2"}
    normalized: List[str] = []
    for item in raw:
        if item in allowed and item not in normalized:
            normalized.append(item)
    return normalized or list(default_components)


def _target_modules_from_meta(meta: Dict[str, object], key: str, default_modules: List[str]) -> List[str]:
    modules = _list_from_meta(meta, key)
    if not modules and key == "lora_target_modules_unet":
        modules = _list_from_meta(meta, "lora_target_modules")
    return modules or list(default_modules)


def _load_lora_state_dict(lora_path: Path) -> Dict[str, torch.Tensor]:
    suffix = lora_path.suffix.lower()
    if suffix == ".safetensors":
        if safetensors_load_file is None:
            raise RuntimeError(
                "safetensors loader unavailable while trying legacy PEFT fallback. "
                "Install safetensors or use a standard diffusers-compatible checkpoint."
            )
        raw_state = safetensors_load_file(str(lora_path), device="cpu")
    else:
        raw_state = torch.load(lora_path, map_location="cpu")
    if not isinstance(raw_state, dict):
        raise RuntimeError(f"LoRA checkpoint format invalid: expected dict state at {lora_path}")
    return {str(k): v for k, v in raw_state.items() if isinstance(v, torch.Tensor)}


def _strip_legacy_component_prefix(key: str) -> tuple[str, str]:
    # This helper normalizes component prefixes used by older PEFT export layouts.
    prefixes = [
        ("text_encoder_2.base_model.model.", "text_encoder_2"),
        ("text_encoder.base_model.model.", "text_encoder"),
        ("unet.base_model.model.", "unet"),
        ("base_model.model.text_encoder_2.", "text_encoder_2"),
        ("base_model.model.text_encoder.", "text_encoder"),
        ("base_model.model.unet.", "unet"),
        ("text_encoder_2.", "text_encoder_2"),
        ("text_encoder.", "text_encoder"),
        ("unet.", "unet"),
        ("base_model.model.", "unet"),
    ]
    for prefix, component in prefixes:
        if key.startswith(prefix):
            return component, key[len(prefix):]
    return "unet", key


def _normalize_legacy_lora_key_suffix(key: str) -> str:
    # This helper maps legacy lora.down/up and adapter-suffixed keys to canonical lora_A/B weights.
    normalized = key
    normalized = re.sub(r"\.lora\.down\.weight$", ".lora_A.weight", normalized)
    normalized = re.sub(r"\.lora\.up\.weight$", ".lora_B.weight", normalized)
    normalized = re.sub(
        r"\.lora_linear_layer(?:\.default(?:\.default)?)?\.down\.weight$",
        ".lora_A.weight",
        normalized,
    )
    normalized = re.sub(
        r"\.lora_linear_layer(?:\.default(?:\.default)?)?\.up\.weight$",
        ".lora_B.weight",
        normalized,
    )
    normalized = re.sub(r"\.lora_A\.default(?:\.default)?\.weight$", ".lora_A.weight", normalized)
    normalized = re.sub(r"\.lora_B\.default(?:\.default)?\.weight$", ".lora_B.weight", normalized)
    return normalized


def _split_legacy_state_by_component(
    state: Dict[str, torch.Tensor],
) -> tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    unet_state: Dict[str, torch.Tensor] = {}
    text_encoder_state: Dict[str, torch.Tensor] = {}
    text_encoder_2_state: Dict[str, torch.Tensor] = {}
    normalized_count = 0
    for key, value in state.items():
        component, key_no_component = _strip_legacy_component_prefix(key)
        normalized_key = _normalize_legacy_lora_key_suffix(key_no_component)
        if key_no_component != key or normalized_key != key_no_component:
            normalized_count += 1
        if component == "text_encoder_2":
            text_encoder_2_state[normalized_key] = value
        elif component == "text_encoder":
            text_encoder_state[normalized_key] = value
        else:
            # Legacy PEFT exports may contain unet keys without explicit component prefix.
            unet_state[normalized_key] = value
    if normalized_count > 0:
        print(f"info: normalized legacy LoRA keys for fallback: converted={normalized_count} total={len(state)}")
    return unet_state, text_encoder_state, text_encoder_2_state


def _normalize_state_adapter_suffix_style(
    state: Dict[str, torch.Tensor], include_adapter_name: bool
) -> Dict[str, torch.Tensor]:
    # This helper keeps fallback compatible across PEFT variants that differ on ".default" key suffixes.
    normalized_state: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        normalized_key = str(key)
        # Explicit replace handles legacy text-encoder PEFT keys robustly across minor naming variants.
        normalized_key = normalized_key.replace(".lora_linear_layer.default.default.down.weight", ".lora_A.weight")
        normalized_key = normalized_key.replace(".lora_linear_layer.default.default.up.weight", ".lora_B.weight")
        normalized_key = normalized_key.replace(".lora_linear_layer.default.down.weight", ".lora_A.weight")
        normalized_key = normalized_key.replace(".lora_linear_layer.default.up.weight", ".lora_B.weight")
        normalized_key = normalized_key.replace(".lora_linear_layer.down.weight", ".lora_A.weight")
        normalized_key = normalized_key.replace(".lora_linear_layer.up.weight", ".lora_B.weight")
        normalized_key = re.sub(
            r"\.lora_linear_layer(?:\.default(?:\.default)?)?\.down\.weight$",
            ".lora_A.weight",
            normalized_key,
        )
        normalized_key = re.sub(
            r"\.lora_linear_layer(?:\.default(?:\.default)?)?\.up\.weight$",
            ".lora_B.weight",
            normalized_key,
        )
        normalized_key = re.sub(r"\.lora_A\.default(?:\.default)?\.weight$", ".lora_A.weight", normalized_key)
        normalized_key = re.sub(r"\.lora_B\.default(?:\.default)?\.weight$", ".lora_B.weight", normalized_key)
        if include_adapter_name:
            normalized_key = re.sub(r"\.lora_A\.weight$", ".lora_A.default.weight", normalized_key)
            normalized_key = re.sub(r"\.lora_B\.weight$", ".lora_B.default.weight", normalized_key)
        normalized_state[normalized_key] = value
    return normalized_state


def _load_peft_state_with_compat(
    module: torch.nn.Module, state: Dict[str, torch.Tensor], component_name: str
) -> None:
    # This helper retries with alternate adapter suffix style when PEFT key expectations differ by version.
    attempts: List[tuple[str, Dict[str, torch.Tensor]]] = []
    base_state = _normalize_state_adapter_suffix_style(state, include_adapter_name=False)
    with_adapter_state = _normalize_state_adapter_suffix_style(state, include_adapter_name=True)
    attempts.append(("no_adapter_suffix", base_state))
    attempts.append(("with_adapter_suffix", with_adapter_state))

    last_missing: List[str] = []
    last_unexpected: List[str] = []
    last_mode = "no_adapter_suffix"
    for idx, (mode_name, attempt_state) in enumerate(attempts):
        last_mode = mode_name
        try:
            incompatible = set_peft_model_state_dict(module, attempt_state, adapter_name="default")
        except TypeError:
            incompatible = set_peft_model_state_dict(module, attempt_state)
        if incompatible is None:
            if idx > 0:
                print(f"info: legacy fallback PEFT key mode selected for {component_name}: {mode_name}")
            return
        missing = [k for k in getattr(incompatible, "missing_keys", []) if "lora" in str(k).lower()]
        unexpected = [k for k in getattr(incompatible, "unexpected_keys", []) if "lora" in str(k).lower()]
        if not missing and not unexpected:
            if idx > 0:
                print(f"info: legacy fallback PEFT key mode selected for {component_name}: {mode_name}")
            return
        last_missing = missing
        last_unexpected = unexpected

    raise RuntimeError(
        f"legacy PEFT fallback mismatch on {component_name}: "
        f"mode={last_mode} missing={len(last_missing)} unexpected={len(last_unexpected)} "
        f"first_missing={last_missing[:3]} first_unexpected={last_unexpected[:3]}"
    )


def _module_has_active_lora(module: object) -> bool:
    if module is None:
        return False
    try:
        if getattr(module, "peft_config", None):
            return True
    except Exception:
        pass
    try:
        for name, _ in module.named_parameters():
            n = str(name).lower()
            if "lora_" in n or ".lora." in n:
                return True
    except Exception:
        pass
    return False


def _collect_loaded_components_sdxl(pipe: StableDiffusionXLInpaintPipeline) -> List[str]:
    loaded: List[str] = []
    if _module_has_active_lora(getattr(pipe, "unet", None)):
        loaded.append("unet")
    if _module_has_active_lora(getattr(pipe, "text_encoder", None)):
        loaded.append("text_encoder")
    if _module_has_active_lora(getattr(pipe, "text_encoder_2", None)):
        loaded.append("text_encoder_2")
    return loaded


def _validate_loaded_components(expected: List[str], loaded: List[str], fail_on_missing: bool, context: str) -> None:
    missing = [c for c in expected if c not in loaded]
    if not missing:
        return
    msg = (
        f"{context}: missing expected LoRA components={missing}; loaded={loaded}. "
        "This checkpoint/load mode is not equivalent to standard multi-component behavior."
    )
    if fail_on_missing:
        raise RuntimeError(msg)
    print(f"warning: {msg}")


def save_infer_config(out_dir: Path) -> None:
    # This config snapshot records inference settings for repeatability.
    cfg = {
        "PROJECT_ROOT": str(PROJECT_ROOT),
        "TRAIN_OUTPUT_DIR": str(TRAIN_OUTPUT_DIR),
        "DATASET_DIR": str(DATASET_DIR),
        "OUTPUT_DIR": str(OUTPUT_DIR),
        "BASE_MODEL_ID": BASE_MODEL_ID,
        "LORA_WEIGHTS_PATH": str(LORA_WEIGHTS_PATH),
        "DEVICE": DEVICE,
        "NUM_INFERENCE_STEPS": NUM_INFERENCE_STEPS,
        "GUIDANCE_SCALE": GUIDANCE_SCALE,
        "STRENGTH": STRENGTH,
        "SEED": SEED,
        "RUN_MODE": RUN_MODE,
        "SCENE_IDS": SCENE_IDS,
        "VALUES": VALUES,
        "RESOLUTION_WIDTH": RESOLUTION_WIDTH,
        "RESOLUTION_HEIGHT": RESOLUTION_HEIGHT,
        "AUTO_MODEL_SIZE_FROM_INPUT": AUTO_MODEL_SIZE_FROM_INPUT,
        "AUTO_RESOLUTION_FROM_LORA_META": AUTO_RESOLUTION_FROM_LORA_META,
        "COMPARE_WITHOUT_LORA": COMPARE_WITHOUT_LORA,
        "SAVE_DEBUG_INPUTS": SAVE_DEBUG_INPUTS,
        "RESTORE_ORIGINAL_SIZE": RESTORE_ORIGINAL_SIZE,
        "LETTERBOX_FILL_RGB": LETTERBOX_FILL_RGB,
        "LETTERBOX_FILL_MASK": LETTERBOX_FILL_MASK,
        "LORA_ADAPTER_SCALE": LORA_ADAPTER_SCALE,
        "ENABLE_HARD_COMPOSITE": ENABLE_HARD_COMPOSITE,
        "HARD_COMPOSITE_EDGE_BLUR_PX": HARD_COMPOSITE_EDGE_BLUR_PX,
        "MODEL_MASK_BLUR_PX": MODEL_MASK_BLUR_PX,
        "HARD_COMPOSITE_MASK_ERODE_PX": HARD_COMPOSITE_MASK_ERODE_PX,
        "RUN_MULTI_CHECKPOINT_BENCHMARK": RUN_MULTI_CHECKPOINT_BENCHMARK,
        "MULTI_CHECKPOINT_EXCLUDE_ZERO": MULTI_CHECKPOINT_EXCLUDE_ZERO,
        "MULTI_CHECKPOINT_MAX_COUNT": MULTI_CHECKPOINT_MAX_COUNT,
        "MULTI_CHECKPOINT_WHITELIST": MULTI_CHECKPOINT_WHITELIST,
        "MULTI_CHECKPOINT_BLACKLIST": MULTI_CHECKPOINT_BLACKLIST,
        "MULTI_CHECKPOINT_OUTPUT_SUBDIR": MULTI_CHECKPOINT_OUTPUT_SUBDIR,
        "RUN_TAG": RUN_TAG,
        "ENABLE_EXTRA_METRICS": ENABLE_EXTRA_METRICS,
    }
    (out_dir / "infer_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def apply_lora_scale(pipe: StableDiffusionXLInpaintPipeline, scale: float) -> None:
    # This optional scaling reduces LoRA dominance when outputs become overly stylized.
    if abs(float(scale) - 1.0) <= 1e-6:
        return
    scaled = False
    if hasattr(pipe, "set_adapters"):
        try:
            pipe.set_adapters(["default"], adapter_weights=[float(scale)])
            scaled = True
        except Exception:
            try:
                pipe.set_adapters("default", adapter_weights=float(scale))
                scaled = True
            except Exception:
                scaled = False
    if (not scaled) and hasattr(pipe.unet, "set_adapters"):
        try:
            pipe.unet.set_adapters(["default"], [float(scale)])
            scaled = True
        except Exception:
            try:
                pipe.unet.set_adapters("default", float(scale))
                scaled = True
            except Exception:
                scaled = False
    print(f"LoRA adapter scale requested={scale} applied={scaled}")


def _apply_legacy_state_to_module(
    module: torch.nn.Module,
    state: Dict[str, torch.Tensor],
    rank: int,
    alpha: int,
    target_modules: List[str],
    component_name: str,
) -> None:
    if not state:
        return
    lora_cfg = LoraConfig(
        r=int(rank),
        lora_alpha=int(alpha),
        target_modules=list(target_modules),
        init_lora_weights=False,
    )
    module.add_adapter(lora_cfg)
    _load_peft_state_with_compat(module, state, component_name)


def apply_lora_legacy_state_dict_fallback(
    pipe: StableDiffusionXLInpaintPipeline,
    lora_path: Path,
    meta: Dict[str, object],
) -> Dict[str, object]:
    # This fallback supports older PEFT-style state-dict checkpoints serialized as safetensors/bin.
    state = _load_lora_state_dict(lora_path)
    if not state:
        raise RuntimeError(f"Empty LoRA state dict in checkpoint: {lora_path}")

    rank = int(meta.get("lora_rank", infer_rank_from_state(state, default_rank=LORA_RANK_DEFAULT)))
    alpha = int(meta.get("lora_alpha", rank if rank > 0 else LORA_ALPHA_DEFAULT))
    unet_state, text_encoder_state, text_encoder_2_state = _split_legacy_state_by_component(state)

    unet_target_modules = _target_modules_from_meta(meta, "lora_target_modules_unet", LORA_TARGET_MODULES_UNET_DEFAULT)
    text_encoder_target_modules = _target_modules_from_meta(
        meta, "lora_target_modules_text_encoder", LORA_TARGET_MODULES_TEXT_ENCODER_DEFAULT
    )
    text_encoder_2_target_modules = _target_modules_from_meta(
        meta, "lora_target_modules_text_encoder_2", LORA_TARGET_MODULES_TEXT_ENCODER_2_DEFAULT
    )

    _apply_legacy_state_to_module(pipe.unet, unet_state, rank, alpha, unet_target_modules, "unet")
    if text_encoder_state:
        _apply_legacy_state_to_module(
            pipe.text_encoder, text_encoder_state, rank, alpha, text_encoder_target_modules, "text_encoder"
        )
    if text_encoder_2_state:
        _apply_legacy_state_to_module(
            pipe.text_encoder_2, text_encoder_2_state, rank, alpha, text_encoder_2_target_modules, "text_encoder_2"
        )

    apply_lora_scale(pipe, LORA_ADAPTER_SCALE)
    loaded_components = _collect_loaded_components_sdxl(pipe)
    expected_default = (
        list(LORA_COMPONENTS_STANDARD_SDXL)
        if (text_encoder_state or text_encoder_2_state)
        else list(LORA_COMPONENTS_LEGACY_UNET_ONLY)
    )
    declared_components = _components_from_meta(meta, expected_default)
    _validate_loaded_components(
        expected=declared_components,
        loaded=loaded_components,
        fail_on_missing=True,
        context="legacy_peft_state_dict_fallback",
    )
    format_mode = (
        "legacy_peft_state_dict_fallback_multi_component"
        if any(c in loaded_components for c in ["text_encoder", "text_encoder_2"])
        else "legacy_pt_unet_only"
    )
    print(
        "warning: load_lora_weights fallback activated for PEFT-style checkpoint serialization. "
        f"mode={format_mode} loaded={loaded_components}"
    )
    return {
        "meta": meta,
        "lora_format_mode": format_mode,
        "lora_load_mode_used": "legacy_peft_state_dict_fallback",
        "lora_load_path_used": str(lora_path),
        "lora_components_expected": declared_components,
        "lora_components_loaded": loaded_components,
        "lora_components_declared_in_meta": declared_components,
    }


def apply_lora_legacy_pt_to_pipeline(pipe: StableDiffusionXLInpaintPipeline, lora_path: Path) -> Dict[str, object]:
    state = torch.load(lora_path, map_location="cpu")
    if not isinstance(state, dict):
        raise RuntimeError("LoRA .pt file format is invalid: expected dict state")

    meta = load_meta_for_weights(lora_path)
    rank = int(meta.get("lora_rank", infer_rank_from_state(state, default_rank=LORA_RANK_DEFAULT)))
    alpha = int(meta.get("lora_alpha", rank if rank > 0 else LORA_ALPHA_DEFAULT))
    target_modules = meta.get("lora_target_modules", LORA_TARGET_MODULES_DEFAULT)
    if not isinstance(target_modules, list) or not target_modules:
        target_modules = LORA_TARGET_MODULES_DEFAULT

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=target_modules,
        init_lora_weights=False,
    )

    pipe.unet.add_adapter(lora_cfg)
    try:
        incompatible = set_peft_model_state_dict(pipe.unet, state, adapter_name="default")
    except TypeError:
        incompatible = set_peft_model_state_dict(pipe.unet, state)

    if incompatible is not None:
        missing = list(getattr(incompatible, "missing_keys", []))
        unexpected = list(getattr(incompatible, "unexpected_keys", []))
        missing_rel = [k for k in missing if ("lora" in k.lower() or "adapter" in k.lower())]
        unexpected_rel = [k for k in unexpected if ("lora" in k.lower() or "adapter" in k.lower())]
        if missing_rel or unexpected_rel:
            raise RuntimeError(
                f"LoRA .pt load mismatch. missing_rel={len(missing_rel)} unexpected_rel={len(unexpected_rel)} "
                f"first_missing_rel={missing_rel[:3]} first_unexpected_rel={unexpected_rel[:3]}"
            )
        if missing:
            print(f"info: ignoring non-LoRA missing base keys while loading adapter: {len(missing)}")

    apply_lora_scale(pipe, LORA_ADAPTER_SCALE)
    loaded_components = _collect_loaded_components_sdxl(pipe)
    _validate_loaded_components(
        expected=LORA_COMPONENTS_LEGACY_UNET_ONLY,
        loaded=loaded_components,
        fail_on_missing=True,
        context="legacy_pt_unet_only",
    )

    declared_components = _components_from_meta(meta, LORA_COMPONENTS_LEGACY_UNET_ONLY)
    declared_missing = [c for c in declared_components if c not in loaded_components]
    if declared_missing:
        mismatch_msg = (
            f"legacy .pt checkpoint declares components {declared_components} but fallback loaded only {loaded_components}. "
            "Legacy fallback remains partial and not equivalent to standard multi-component checkpoints."
        )
        if STRICT_LEGACY_PT_COMPONENT_MATCH:
            raise RuntimeError(mismatch_msg)
        print(f"warning: {mismatch_msg}")

    print(f"loaded LoRA legacy .pt: rank={rank} alpha={alpha} target_modules={target_modules}")
    print(f"LoRA load report: mode=legacy_pt_unet_only expected={LORA_COMPONENTS_LEGACY_UNET_ONLY} loaded={loaded_components}")
    return {
        "meta": meta,
        "lora_format_mode": "legacy_pt_unet_only",
        "lora_load_mode_used": "legacy_pt_unet_only",
        "lora_load_path_used": str(lora_path),
        "lora_components_expected": list(LORA_COMPONENTS_LEGACY_UNET_ONLY),
        "lora_components_loaded": loaded_components,
        "lora_components_declared_in_meta": declared_components,
    }


def apply_lora_to_pipeline(pipe: StableDiffusionXLInpaintPipeline, lora_path: Path) -> Dict[str, object]:
    # This loader uses standard diffusers LoRA loading as default and keeps .pt PEFT loading as legacy fallback.
    if not lora_path.exists():
        raise FileNotFoundError(f"LoRA weights not found: {lora_path}")

    meta = load_meta_for_weights(lora_path)
    if lora_path.suffix.lower() == ".pt":
        print("info: using legacy PEFT .pt LoRA load path (fallback mode)")
        return apply_lora_legacy_pt_to_pipeline(pipe, lora_path)

    try:
        pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
    except ValueError as exc:
        msg = str(exc)
        if "Target modules" in msg and "not found in the base model" in msg:
            return apply_lora_legacy_state_dict_fallback(pipe, lora_path, meta)
        raise
    apply_lora_scale(pipe, LORA_ADAPTER_SCALE)
    loaded_components = _collect_loaded_components_sdxl(pipe)
    _validate_loaded_components(
        expected=LORA_COMPONENTS_STANDARD_SDXL,
        loaded=loaded_components,
        fail_on_missing=True,
        context="standard_diffusers_multi_component",
    )
    declared_components = _components_from_meta(meta, LORA_COMPONENTS_STANDARD_SDXL)
    if declared_components != LORA_COMPONENTS_STANDARD_SDXL:
        print(
            "warning: checkpoint metadata trained_components differs from SDXL standard expectation "
            f"{LORA_COMPONENTS_STANDARD_SDXL}; meta={declared_components}"
        )
    print(f"loaded LoRA standard diffusers: {lora_path.name}")
    print(f"LoRA load report: mode=standard_diffusers_multi_component expected={LORA_COMPONENTS_STANDARD_SDXL} loaded={loaded_components}")
    return {
        "meta": meta,
        "lora_format_mode": "standard_diffusers_multi_component",
        "lora_load_mode_used": "diffusers_load_lora_weights",
        "lora_load_path_used": str(lora_path),
        "lora_components_expected": list(LORA_COMPONENTS_STANDARD_SDXL),
        "lora_components_loaded": loaded_components,
        "lora_components_declared_in_meta": declared_components,
    }


def find_path_with_fallbacks(base_dir: Path, base_name: str) -> Path | None:
    # This helper supports jpg/png/jpeg variants while preserving naming templates.
    p = base_dir / base_name
    if p.exists():
        return p

    stem = Path(base_name).stem
    for ext in [".jpg", ".jpeg", ".png"]:
        candidate = base_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def find_target_path(scene_id: str, value: str) -> Path | None:
    # This helper resolves edited targets using the same dataset naming convention as training.
    p1 = DATASET_DIR / TARGET_TEMPLATE.format(value=value, scene_id=scene_id)
    if p1.exists():
        return p1
    p2 = DATASET_DIR / f"wall_{value}_vray{scene_id}.png"
    if p2.exists():
        return p2
    p3 = DATASET_DIR / f"wall_{value}_vray{scene_id}.jpeg"
    if p3.exists():
        return p3
    return None


def resolve_prompt(scene_id: str, value: str, target_path: Path | None) -> str:
    # Prompt precedence keeps manual overrides explicit while still reusing sidecar captions by default.
    if PROMPT_OVERRIDE:
        return PROMPT_OVERRIDE

    if PROMPT_TXT_PATH:
        p = Path(PROMPT_TXT_PATH)
        if p.exists():
            txt = p.read_text(encoding="utf-8").strip()
            if txt:
                return txt

    if USE_SIDECAR_PROMPT and target_path is not None:
        sidecar = target_path.with_suffix(".txt")
        if sidecar.exists():
            txt = sidecar.read_text(encoding="utf-8").strip()
            if txt:
                return txt

    return PROMPT_TEMPLATE.format(value=value, scene_id=scene_id)


def choose_model_size(raw_init: Image.Image, lora_meta: Dict[str, object]) -> tuple[int, int]:
    # This function centralizes size selection and keeps SDXL resolution handling explicit.
    if AUTO_RESOLUTION_FROM_LORA_META:
        meta_w = int(lora_meta.get("train_width", 0) or 0)
        meta_h = int(lora_meta.get("train_height", lora_meta.get("TRAIN_HEIGHT", 0)) or 0)
        if meta_w > 0 and meta_h > 0:
            return snap_to_multiple_of_8(meta_w), snap_to_multiple_of_8(meta_h)

    if AUTO_MODEL_SIZE_FROM_INPUT:
        return snap_to_multiple_of_8(raw_init.width), snap_to_multiple_of_8(raw_init.height)

    return snap_to_multiple_of_8(RESOLUTION_WIDTH), snap_to_multiple_of_8(RESOLUTION_HEIGHT)


def build_sdxl_size_kwargs(raw_init: Image.Image, init_image: Image.Image, lora_meta: Dict[str, object]) -> Dict[str, tuple[int, int]]:
    # This helper makes SDXL size conditioning explicit and aligned with training metadata.
    mode = str(lora_meta.get("sdxl_time_ids_mode", "train")).strip().lower()

    target_h = int(init_image.height)
    target_w = int(init_image.width)

    if mode == "raw":
        orig_h = snap_to_multiple_of_8(int(raw_init.height))
        orig_w = snap_to_multiple_of_8(int(raw_init.width))
    else:
        orig_h = target_h
        orig_w = target_w

    kwargs: Dict[str, tuple[int, int]] = {
        "original_size": (orig_h, orig_w),
        "target_size": (target_h, target_w),
        "crops_coords_top_left": (0, 0),
        "negative_original_size": (orig_h, orig_w),
        "negative_target_size": (target_h, target_w),
        "negative_crops_coords_top_left": (0, 0),
    }
    return kwargs


def filter_supported_pipe_kwargs(pipe: StableDiffusionXLInpaintPipeline, kwargs: Dict[str, tuple[int, int]]) -> Dict[str, tuple[int, int]]:
    # This helper keeps compatibility across diffusers versions with different __call__ signatures.
    try:
        params = inspect.signature(pipe.__call__).parameters
    except Exception:
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def run_pipe_once(
    pipe: StableDiffusionXLInpaintPipeline,
    prompt: str,
    init_image: Image.Image,
    mask_image: Image.Image,
    sdxl_size_kwargs: Dict[str, tuple[int, int]],
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
    strength: float,
) -> Image.Image:
    # This wrapper keeps one deterministic forward pass with numerical validity checks.
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)

    call_kwargs = filter_supported_pipe_kwargs(pipe, sdxl_size_kwargs)

    out = pipe(
        prompt=prompt,
        prompt_2=PROMPT_2_OVERRIDE if PROMPT_2_OVERRIDE else None,
        negative_prompt=NEGATIVE_PROMPT if NEGATIVE_PROMPT else None,
        negative_prompt_2=NEGATIVE_PROMPT_2 if NEGATIVE_PROMPT_2 else None,
        image=init_image,
        mask_image=mask_image,
        width=init_image.width,
        height=init_image.height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        strength=strength,
        generator=generator,
        output_type="np",
        **call_kwargs,
    ).images[0]

    if not np.isfinite(out).all():
        raise RuntimeError("non-finite values detected in pipeline output")
    out = np.clip(out, 0.0, 1.0)
    out_u8 = (out * 255.0).round().astype(np.uint8)
    return Image.fromarray(out_u8)


def mean_abs_diff(a: Image.Image, b: Image.Image) -> float:
    # This utility measures overall divergence between two model outputs.
    arr_a = np.asarray(a.convert("RGB"), dtype=np.float32)
    arr_b = np.asarray(b.convert("RGB"), dtype=np.float32)
    return float(np.mean(np.abs(arr_a - arr_b)))


def roi_mae(a: Image.Image, b: Image.Image, mask: Image.Image) -> float:
    # This metric measures error only inside the editable region defined by the mask.
    arr_a = np.asarray(a.convert("RGB"), dtype=np.float32)
    if b.size != a.size:
        b = b.resize(a.size, resample=Image.BICUBIC)
    if mask.size != a.size:
        mask = mask.resize(a.size, resample=Image.NEAREST)
    arr_b = np.asarray(b.convert("RGB"), dtype=np.float32)
    m = (np.asarray(mask.convert("L"), dtype=np.float32) > 127.0)
    if m.sum() == 0:
        return float("nan")
    diff = np.abs(arr_a - arr_b).mean(axis=2)
    return float(diff[m].mean())


def image_mae(a: Image.Image, b: Image.Image) -> float:
    # This metric measures full-image absolute error for resize sanity checks.
    if b.size != a.size:
        b = b.resize(a.size, resample=Image.BICUBIC)
    arr_a = np.asarray(a.convert("RGB"), dtype=np.float32)
    arr_b = np.asarray(b.convert("RGB"), dtype=np.float32)
    return float(np.mean(np.abs(arr_a - arr_b)))


def build_pipe() -> StableDiffusionXLInpaintPipeline:
    # This builder creates an SDXL inpainting pipeline without changing model internals.
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        BASE_MODEL_ID,
        token=HF_TOKEN or None,
        torch_dtype=DTYPE,
    ).to(DEVICE)

    if getattr(pipe.unet.config, "in_channels", None) != 9:
        raise RuntimeError(
            f"U-Net in_channels mismatch: expected 9 for inpainting, got {getattr(pipe.unet.config, 'in_channels', None)}"
        )
    return pipe


def hard_composite_with_mask(base_rgb: Image.Image, edited_rgb: Image.Image, mask_l: Image.Image) -> Image.Image:
    # This helper enforces exact preservation outside the edit mask to avoid style leakage.
    if base_rgb.size != edited_rgb.size or base_rgb.size != mask_l.size:
        raise ValueError(
            f"size mismatch in hard composite: base={base_rgb.size}, edited={edited_rgb.size}, mask={mask_l.size}"
        )

    base_arr = np.asarray(base_rgb.convert("RGB"), dtype=np.float32)
    edit_arr = np.asarray(edited_rgb.convert("RGB"), dtype=np.float32)

    edge_blur = int(max(0, HARD_COMPOSITE_EDGE_BLUR_PX))
    if edge_blur > 0:
        mask_soft = mask_l.filter(ImageFilter.GaussianBlur(radius=float(edge_blur)))
        alpha = np.asarray(mask_soft.convert("L"), dtype=np.float32) / 255.0
    else:
        alpha = (np.asarray(mask_l.convert("L"), dtype=np.uint8) > 127).astype(np.float32)

    alpha = alpha[:, :, None]
    out = edit_arr * alpha + base_arr * (1.0 - alpha)
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _soften_model_mask(mask_l: Image.Image) -> Image.Image:
    blur_px = float(max(0.0, MODEL_MASK_BLUR_PX))
    if blur_px <= 0.0:
        return mask_l
    return mask_l.filter(ImageFilter.GaussianBlur(radius=blur_px))


def _erode_mask(mask_l: Image.Image, px: int) -> Image.Image:
    # Erode using repeated 3x3 min-filter passes to avoid sharp compositing seams.
    out = mask_l.convert("L")
    n = int(max(0, px))
    for _ in range(n):
        out = out.filter(ImageFilter.MinFilter(3))
    return out


def timestamp_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_checkpoint_step(name: str) -> int:
    return _parse_checkpoint_step_from_name(name)


def _token_matches_checkpoint(token: str, ckpt_name: str, ckpt_step: int) -> bool:
    token = token.strip().lower()
    if not token:
        return False
    if token == ckpt_name.lower():
        return True
    if token.isdigit() and int(token) == ckpt_step:
        return True
    if token.startswith("step") and token[4:].isdigit() and int(token[4:]) == ckpt_step:
        return True
    return False


def discover_lora_checkpoints(train_output_dir: Path) -> List[Path]:
    checkpoints = [
        p for p in _discover_lora_weight_files(train_output_dir)
        if parse_checkpoint_step(p.name) >= 0
    ]
    filtered: List[Path] = []
    for p in checkpoints:
        step = parse_checkpoint_step(p.name)
        if MULTI_CHECKPOINT_EXCLUDE_ZERO and step == 0:
            continue
        if MULTI_CHECKPOINT_WHITELIST and not any(_token_matches_checkpoint(t, p.name, step) for t in MULTI_CHECKPOINT_WHITELIST):
            continue
        if MULTI_CHECKPOINT_BLACKLIST and any(_token_matches_checkpoint(t, p.name, step) for t in MULTI_CHECKPOINT_BLACKLIST):
            continue
        filtered.append(p)

    if MULTI_CHECKPOINT_MAX_COUNT > 0:
        filtered = filtered[:MULTI_CHECKPOINT_MAX_COUNT]
    return filtered


def protected_region_mae(a: Image.Image, b: Image.Image, mask: Image.Image) -> float:
    arr_a = np.asarray(a.convert("RGB"), dtype=np.float32)
    if b.size != a.size:
        b = b.resize(a.size, resample=Image.BICUBIC)
    if mask.size != a.size:
        mask = mask.resize(a.size, resample=Image.NEAREST)
    arr_b = np.asarray(b.convert("RGB"), dtype=np.float32)
    m = (np.asarray(mask.convert("L"), dtype=np.float32) > 127.0)
    protected = ~m
    if protected.sum() == 0:
        return float("nan")
    diff = np.abs(arr_a - arr_b).mean(axis=2)
    return float(diff[protected].mean())


def build_case_specs() -> List[Dict[str, object]]:
    cases: List[Dict[str, object]] = []
    if RUN_MODE == "custom":
        if not INPUT_IMAGE_PATH or not MASK_IMAGE_PATH:
            raise RuntimeError("custom mode requires INPUT_IMAGE_PATH and MASK_IMAGE_PATH")
        cases.append(
            {
                "case_tag": CUSTOM_CASE_TAG,
                "scene_id": "custom",
                "value": VALUE,
                "init_path": Path(INPUT_IMAGE_PATH),
                "mask_path": Path(MASK_IMAGE_PATH),
                "target_path": Path(TARGET_IMAGE_PATH) if TARGET_IMAGE_PATH else None,
            }
        )
        return cases

    if RUN_MODE != "dataset":
        raise RuntimeError(f"Invalid RUN_MODE='{RUN_MODE}'. Expected 'dataset' or 'custom'.")

    for scene_id in SCENE_IDS:
        original_path = find_path_with_fallbacks(DATASET_DIR, ORIGINAL_TEMPLATE.format(scene_id=scene_id))
        mask_path = find_path_with_fallbacks(DATASET_DIR, MASK_TEMPLATE.format(scene_id=scene_id))
        if original_path is None:
            raise FileNotFoundError(f"Original image not found for scene {scene_id}")
        if mask_path is None:
            raise FileNotFoundError(f"Mask image not found for scene {scene_id}")

        for value in VALUES:
            target_path = find_target_path(scene_id, value)
            cases.append(
                {
                    "case_tag": f"scene{scene_id}_value{value}",
                    "scene_id": scene_id,
                    "value": value,
                    "init_path": original_path,
                    "mask_path": mask_path,
                    "target_path": target_path,
                }
            )
    return cases


def run_case(
    pipe_base: StableDiffusionXLInpaintPipeline | None,
    pipe_lora: StableDiffusionXLInpaintPipeline,
    case_tag: str,
    init_path: Path,
    mask_path: Path,
    target_path: Path | None,
    scene_id: str,
    value: str,
    lora_runtime: Dict[str, object],
    output_dir: Path,
    checkpoint_path: Path,
    checkpoint_step: int,
) -> Dict[str, object]:
    if not init_path.exists():
        raise FileNotFoundError(f"Original image not found: {init_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask image not found: {mask_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    raw_init = Image.open(init_path).convert("RGB")
    raw_mask = Image.open(mask_path).convert("L")
    lora_meta = dict(lora_runtime.get("meta", {}))
    model_w, model_h = choose_model_size(raw_init, lora_meta)

    tf = compute_letterbox_transform(raw_init.width, raw_init.height, model_w, model_h)
    init_image = apply_letterbox(raw_init, tf, resample=Image.BICUBIC, fill=LETTERBOX_FILL_RGB)
    mask_image_base = apply_letterbox(raw_mask, tf, resample=Image.NEAREST, fill=LETTERBOX_FILL_MASK)
    mask_image = _soften_model_mask(mask_image_base)
    prompt = resolve_prompt(scene_id=scene_id, value=value, target_path=target_path)

    mask_arr = np.asarray(mask_image_base, dtype=np.float32) / 255.0
    white_ratio = float((mask_arr > 0.5).mean())

    if SAVE_DEBUG_INPUTS:
        raw_init.save(output_dir / f"{case_tag}_init_raw_debug.png")
        init_image.save(output_dir / f"{case_tag}_init_model_input_debug.png")
        raw_mask.save(output_dir / f"{case_tag}_mask_raw_debug.png")
        mask_image.save(output_dir / f"{case_tag}_mask_model_input_debug.png")
        mask_image_base.save(output_dir / f"{case_tag}_mask_model_binary_debug.png")

    if CHECK_RESIZE_IDENTITY:
        restored_check = restore_from_letterbox(init_image, tf, restore_original_size=True)
        mae_check = image_mae(raw_init, restored_check)
        print(f"resize identity check {case_tag}: mae_raw_vs_restored={mae_check:.6f}")

    sdxl_size_kwargs = build_sdxl_size_kwargs(raw_init=raw_init, init_image=init_image, lora_meta=lora_meta)

    out_no_lora = None
    out_no_lora_path = ""
    if pipe_base is not None:
        out_no_lora = run_pipe_once(
            pipe_base,
            prompt,
            init_image,
            mask_image,
            sdxl_size_kwargs=sdxl_size_kwargs,
            seed=SEED,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            strength=STRENGTH,
        )
        out_no_lora_save = restore_from_letterbox(out_no_lora, tf, RESTORE_ORIGINAL_SIZE)
        base_for_composite = raw_init if RESTORE_ORIGINAL_SIZE else init_image
        mask_for_composite = raw_mask if RESTORE_ORIGINAL_SIZE else mask_image_base
        mask_for_composite = _erode_mask(mask_for_composite, HARD_COMPOSITE_MASK_ERODE_PX)
        if ENABLE_HARD_COMPOSITE:
            out_no_lora_save = hard_composite_with_mask(base_for_composite, out_no_lora_save, mask_for_composite)

        out_no_file = output_dir / (
            f"{case_tag}_seed{SEED}_nolora_steps{NUM_INFERENCE_STEPS}_g{GUIDANCE_SCALE:.2f}_s{STRENGTH:.2f}.png"
        )
        out_no_lora_save.save(out_no_file)
        out_no_lora_path = str(out_no_file)

    try:
        out_lora = run_pipe_once(
            pipe_lora,
            prompt,
            init_image,
            mask_image,
            sdxl_size_kwargs=sdxl_size_kwargs,
            seed=SEED,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            strength=STRENGTH,
        )
        lora_steps = NUM_INFERENCE_STEPS
        lora_guidance = GUIDANCE_SCALE
        lora_strength = STRENGTH
    except RuntimeError as e:
        if not RETRY_ON_NUMERIC_ISSUE:
            raise
        print(f"warning: primary LoRA inference failed ({e}), retrying with safer settings")
        out_lora = run_pipe_once(
            pipe_lora,
            prompt,
            init_image,
            mask_image,
            sdxl_size_kwargs=sdxl_size_kwargs,
            seed=SEED,
            num_inference_steps=RETRY_STEPS,
            guidance_scale=RETRY_GUIDANCE_SCALE,
            strength=RETRY_STRENGTH,
        )
        lora_steps = RETRY_STEPS
        lora_guidance = RETRY_GUIDANCE_SCALE
        lora_strength = RETRY_STRENGTH

    out_lora_save = restore_from_letterbox(out_lora, tf, RESTORE_ORIGINAL_SIZE)
    base_for_composite = raw_init if RESTORE_ORIGINAL_SIZE else init_image
    mask_for_composite = raw_mask if RESTORE_ORIGINAL_SIZE else mask_image_base
    mask_for_composite = _erode_mask(mask_for_composite, HARD_COMPOSITE_MASK_ERODE_PX)
    if ENABLE_HARD_COMPOSITE:
        out_lora_save = hard_composite_with_mask(base_for_composite, out_lora_save, mask_for_composite)

    out_lora_file = output_dir / (
        f"{case_tag}_seed{SEED}_lora_steps{lora_steps}_g{lora_guidance:.2f}_s{lora_strength:.2f}.png"
    )
    out_lora_save.save(out_lora_file)

    diff_lora_vs_nolora = float("nan")
    if out_no_lora is not None:
        no_eval = Image.open(out_no_lora_path).convert("RGB") if out_no_lora_path else out_lora_save
        diff_lora_vs_nolora = mean_abs_diff(no_eval, out_lora_save)

    roi_mae_nolora_vs_target = float("nan")
    roi_mae_lora_vs_target = float("nan")
    protected_region = float("nan")
    full_image_mae_no = float("nan")
    full_image_mae_lora = float("nan")

    if COMPARE_TO_DATASET_TARGET and target_path is not None and target_path.exists():
        raw_target = Image.open(target_path).convert("RGB")
        target_image = apply_letterbox(raw_target, tf, resample=Image.BICUBIC, fill=LETTERBOX_FILL_RGB)
        target_eval = restore_from_letterbox(target_image, tf, RESTORE_ORIGINAL_SIZE)
        mask_eval = raw_mask if RESTORE_ORIGINAL_SIZE else mask_image_base

        if out_no_lora_path:
            no_eval = Image.open(out_no_lora_path).convert("RGB")
            roi_mae_nolora_vs_target = roi_mae(no_eval, target_eval, mask_eval)
            if ENABLE_EXTRA_METRICS:
                full_image_mae_no = image_mae(no_eval, target_eval)

        roi_mae_lora_vs_target = roi_mae(out_lora_save, target_eval, mask_eval)
        if ENABLE_EXTRA_METRICS:
            protected_region = protected_region_mae(out_lora_save, target_eval, mask_eval)
            full_image_mae_lora = image_mae(out_lora_save, target_eval)

    lora_components_expected = list(lora_runtime.get("lora_components_expected", []))
    lora_components_loaded = list(lora_runtime.get("lora_components_loaded", []))
    return {
        "model_family": MODEL_FAMILY,
        "case_tag": case_tag,
        "scene_id": scene_id,
        "value": value,
        "prompt": prompt,
        "checkpoint_step": checkpoint_step,
        "checkpoint_name": checkpoint_path.name,
        "checkpoint_path": str(checkpoint_path),
        "is_no_lora_baseline": 0,
        "mask_white_ratio": white_ratio,
        "on_off_mean_abs_diff": diff_lora_vs_nolora,
        "roi_mae_no_lora_vs_target": roi_mae_nolora_vs_target,
        "roi_mae_lora_vs_target": roi_mae_lora_vs_target,
        "protected_region_mae": protected_region,
        "full_image_mae_no_lora_vs_target": full_image_mae_no,
        "full_image_mae_lora_vs_target": full_image_mae_lora,
        "output_no_lora_path": out_no_lora_path,
        "output_lora_path": str(out_lora_file),
        "no_lora_path": out_no_lora_path,
        "lora_path": str(out_lora_file),
        "init_path": str(init_path),
        "mask_path": str(mask_path),
        "target_path": str(target_path) if target_path is not None else "",
        "seed": SEED,
        "num_inference_steps": lora_steps,
        "guidance_scale": lora_guidance,
        "strength": lora_strength,
        "timestamp_iso": timestamp_iso(),
        "run_tag": RUN_TAG,
        "lora_weights_path": str(checkpoint_path),
        "lora_format_mode": str(lora_runtime.get("lora_format_mode", "")),
        "lora_components_expected": ",".join([str(x) for x in lora_components_expected]),
        "lora_components_loaded": ",".join([str(x) for x in lora_components_loaded]),
        "lora_load_path_used": str(lora_runtime.get("lora_load_path_used", str(checkpoint_path))),
        "lora_load_mode_used": str(lora_runtime.get("lora_load_mode_used", "")),
        "error": "",
    }


INFER_METRICS_FIELDNAMES = [
    "model_family",
    "case_tag",
    "scene_id",
    "value",
    "prompt",
    "checkpoint_step",
    "checkpoint_name",
    "checkpoint_path",
    "is_no_lora_baseline",
    "mask_white_ratio",
    "on_off_mean_abs_diff",
    "roi_mae_no_lora_vs_target",
    "roi_mae_lora_vs_target",
    "protected_region_mae",
    "full_image_mae_no_lora_vs_target",
    "full_image_mae_lora_vs_target",
    "output_no_lora_path",
    "output_lora_path",
    "no_lora_path",
    "lora_path",
    "init_path",
    "mask_path",
    "target_path",
    "seed",
    "num_inference_steps",
    "guidance_scale",
    "strength",
    "timestamp_iso",
    "run_tag",
    "lora_weights_path",
    "lora_format_mode",
    "lora_components_expected",
    "lora_components_loaded",
    "lora_load_path_used",
    "lora_load_mode_used",
    "error",
]


def write_metrics_csv(rows: List[Dict[str, object]], out_path: Path) -> None:
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INFER_METRICS_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in INFER_METRICS_FIELDNAMES})


def build_no_lora_baseline_row(row: Dict[str, object]) -> Dict[str, object]:
    baseline = dict(row)
    baseline["is_no_lora_baseline"] = 1
    baseline["checkpoint_step"] = -1
    baseline["checkpoint_name"] = "no_lora_baseline"
    baseline["checkpoint_path"] = ""
    baseline["output_lora_path"] = str(row.get("output_no_lora_path", ""))
    baseline["lora_path"] = str(row.get("output_no_lora_path", ""))
    baseline["roi_mae_lora_vs_target"] = row.get("roi_mae_no_lora_vs_target", "")
    baseline["full_image_mae_lora_vs_target"] = row.get("full_image_mae_no_lora_vs_target", "")
    baseline["on_off_mean_abs_diff"] = 0.0
    baseline["timestamp_iso"] = timestamp_iso()
    baseline["lora_format_mode"] = "no_lora_baseline"
    baseline["lora_components_expected"] = ""
    baseline["lora_components_loaded"] = ""
    baseline["lora_load_path_used"] = ""
    baseline["lora_load_mode_used"] = ""
    baseline["error"] = ""
    return baseline


def _safe_float(x: object) -> float:
    try:
        v = float(x)
    except Exception:
        return float("nan")
    return v


def write_infer_summary(rows: List[Dict[str, object]], out_path: Path) -> None:
    lora_rows = [r for r in rows if int(r.get("is_no_lora_baseline", 0) or 0) == 0 and not r.get("error")]
    by_ckpt: Dict[str, List[Dict[str, object]]] = {}
    for r in lora_rows:
        by_ckpt.setdefault(str(r.get("checkpoint_name", "")), []).append(r)

    mean_roi_by_ckpt: Dict[str, float] = {}
    mean_protected_by_ckpt: Dict[str, float] = {}
    for ck, ck_rows in by_ckpt.items():
        roi_vals = [_safe_float(x.get("roi_mae_lora_vs_target", float("nan"))) for x in ck_rows]
        prot_vals = [_safe_float(x.get("protected_region_mae", float("nan"))) for x in ck_rows]
        roi_vals = [v for v in roi_vals if np.isfinite(v)]
        prot_vals = [v for v in prot_vals if np.isfinite(v)]
        mean_roi_by_ckpt[ck] = float(np.mean(roi_vals)) if roi_vals else float("nan")
        mean_protected_by_ckpt[ck] = float(np.mean(prot_vals)) if prot_vals else float("nan")

    finite_roi = {k: v for k, v in mean_roi_by_ckpt.items() if np.isfinite(v)}
    best_ckpt = min(finite_roi, key=finite_roi.get) if finite_roi else ""
    worst_ckpt = max(finite_roi, key=finite_roi.get) if finite_roi else ""

    all_roi_vals = [_safe_float(x.get("roi_mae_lora_vs_target", float("nan"))) for x in lora_rows]
    all_roi_vals = [v for v in all_roi_vals if np.isfinite(v)]
    all_prot_vals = [_safe_float(x.get("protected_region_mae", float("nan"))) for x in lora_rows]
    all_prot_vals = [v for v in all_prot_vals if np.isfinite(v)]

    summary = {
        "num_cases": len({str(r.get("case_tag", "")) for r in lora_rows}),
        "num_checkpoints": len(by_ckpt),
        "mean_roi_mae_lora_vs_target": float(np.mean(all_roi_vals)) if all_roi_vals else float("nan"),
        "std_roi_mae_lora_vs_target": float(np.std(all_roi_vals)) if all_roi_vals else float("nan"),
        "mean_protected_region_mae": float(np.mean(all_prot_vals)) if all_prot_vals else float("nan"),
        "best_checkpoint_by_roi_mae": {"checkpoint_name": best_ckpt, "mean_roi_mae": finite_roi.get(best_ckpt, None)},
        "worst_checkpoint_by_roi_mae": {"checkpoint_name": worst_ckpt, "mean_roi_mae": finite_roi.get(worst_ckpt, None)},
        "mean_roi_mae_per_checkpoint": mean_roi_by_ckpt,
        "mean_protected_region_mae_per_checkpoint": mean_protected_by_ckpt,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []

    if RUN_MULTI_CHECKPOINT_BENCHMARK:
        benchmark_dir = OUTPUT_DIR / MULTI_CHECKPOINT_OUTPUT_SUBDIR
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        save_infer_config(benchmark_dir)

        checkpoints = discover_lora_checkpoints(TRAIN_OUTPUT_DIR)
        if not checkpoints:
            raise RuntimeError(f"No checkpoints discovered in {TRAIN_OUTPUT_DIR}")

        cases = build_case_specs()

        for checkpoint_path in checkpoints:
            ckpt_step = parse_checkpoint_step(checkpoint_path.name)
            ckpt_dir = benchmark_dir / f"checkpoint_step{ckpt_step:06d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            try:
                pipe_base = build_pipe() if COMPARE_WITHOUT_LORA else None
                pipe_lora = build_pipe()
                lora_runtime = apply_lora_to_pipeline(pipe_lora, checkpoint_path)
            except Exception as e:
                err_row = {k: "" for k in INFER_METRICS_FIELDNAMES}
                err_row.update(
                    {
                        "model_family": MODEL_FAMILY,
                        "checkpoint_step": ckpt_step,
                        "checkpoint_name": checkpoint_path.name,
                        "checkpoint_path": str(checkpoint_path),
                        "is_no_lora_baseline": 0,
                        "timestamp_iso": timestamp_iso(),
                        "run_tag": RUN_TAG,
                        "lora_format_mode": "legacy_pt_unet_only" if checkpoint_path.suffix.lower() == ".pt" else "standard_diffusers_multi_component",
                        "lora_load_mode_used": "checkpoint_load_failed",
                        "lora_load_path_used": str(checkpoint_path),
                        "error": f"checkpoint_load_failed: {e}",
                    }
                )
                rows.append(err_row)
                print(f"warning: failed checkpoint load {checkpoint_path}: {e}")
                continue

            for case in cases:
                try:
                    row = run_case(
                        pipe_base=pipe_base,
                        pipe_lora=pipe_lora,
                        case_tag=str(case["case_tag"]),
                        init_path=Path(case["init_path"]),
                        mask_path=Path(case["mask_path"]),
                        target_path=Path(case["target_path"]) if case["target_path"] is not None else None,
                        scene_id=str(case["scene_id"]),
                        value=str(case["value"]),
                        lora_runtime=lora_runtime,
                        output_dir=ckpt_dir,
                        checkpoint_path=checkpoint_path,
                        checkpoint_step=ckpt_step,
                    )
                    rows.append(row)
                    if str(row.get("output_no_lora_path", "")).strip():
                        rows.append(build_no_lora_baseline_row(row))
                except Exception as e:
                    err_row = {k: "" for k in INFER_METRICS_FIELDNAMES}
                    err_row.update(
                        {
                            "model_family": MODEL_FAMILY,
                            "case_tag": str(case["case_tag"]),
                            "scene_id": str(case["scene_id"]),
                            "value": str(case["value"]),
                            "checkpoint_step": ckpt_step,
                            "checkpoint_name": checkpoint_path.name,
                            "checkpoint_path": str(checkpoint_path),
                            "is_no_lora_baseline": 0,
                            "timestamp_iso": timestamp_iso(),
                            "run_tag": RUN_TAG,
                            "lora_format_mode": "legacy_pt_unet_only" if checkpoint_path.suffix.lower() == ".pt" else "standard_diffusers_multi_component",
                            "lora_load_mode_used": "case_failed_after_load",
                            "lora_load_path_used": str(checkpoint_path),
                            "error": f"case_failed: {e}",
                        }
                    )
                    rows.append(err_row)
                    print(f"warning: failed case {case['case_tag']} for {checkpoint_path.name}: {e}")

        csv_path = benchmark_dir / MULTI_CHECKPOINT_METRICS_CSV_NAME
        summary_path = benchmark_dir / MULTI_CHECKPOINT_SUMMARY_JSON_NAME
        if csv_path.exists() and (not OVERWRITE_OUTPUTS):
            raise RuntimeError(f"output exists and OVERWRITE_OUTPUTS=false: {csv_path}")
        write_metrics_csv(rows, csv_path)
        write_infer_summary(rows, summary_path)
        print(f"saved benchmark metrics: {csv_path}")
        print(f"saved benchmark summary: {summary_path}")
        return

    save_infer_config(OUTPUT_DIR)

    if "step000000" in LORA_WEIGHTS_PATH.name:
        print("warning: using step000000 LoRA weights (training may have failed before learning).")

    pipe_base = build_pipe() if COMPARE_WITHOUT_LORA else None
    pipe_lora = build_pipe()
    lora_runtime = apply_lora_to_pipeline(pipe_lora, LORA_WEIGHTS_PATH)

    for case in build_case_specs():
        row = run_case(
                pipe_base=pipe_base,
                pipe_lora=pipe_lora,
                case_tag=str(case["case_tag"]),
                init_path=Path(case["init_path"]),
                mask_path=Path(case["mask_path"]),
                target_path=Path(case["target_path"]) if case["target_path"] is not None else None,
                scene_id=str(case["scene_id"]),
                value=str(case["value"]),
                lora_runtime=lora_runtime,
                output_dir=OUTPUT_DIR,
                checkpoint_path=LORA_WEIGHTS_PATH,
                checkpoint_step=parse_checkpoint_step(LORA_WEIGHTS_PATH.name),
            )
        rows.append(row)
        if str(row.get("output_no_lora_path", "")).strip():
            rows.append(build_no_lora_baseline_row(row))

    if SAVE_METRICS_CSV:
        csv_path = OUTPUT_DIR / METRICS_CSV_NAME
        if csv_path.exists() and (not OVERWRITE_OUTPUTS):
            raise RuntimeError(f"output exists and OVERWRITE_OUTPUTS=false: {csv_path}")
        write_metrics_csv(rows, csv_path)
        print(f"saved metrics: {csv_path}")


if __name__ == "__main__":
    main()



