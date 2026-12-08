"""
Script per Benchmark SDXL"
==================================================================

- Modalità `original_croma` con colore desunto dal prompt.

COLAB: L4 GPU
"""

from __future__ import annotations

# Technical note
# - Hugging Face standard sections: Diffusers-native backbones, scheduler-from-config, and explicit SDXL size conditioning.
# - Project custom sections: custom protocol over Diffusers-compatible base (step-by-step loop and optional original_croma ablation).
# - Legacy fallback sections: none in this custom-loop benchmark script.

# =============================================================================
# IMPORTS
# =============================================================================

import json
import inspect
import os
import re
import shutil
import time
import traceback
import colorsys
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from diffusers import (
    ControlNetModel,
    StableDiffusionXLControlNetImg2ImgPipeline,
    StableDiffusionXLControlNetInpaintPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLInpaintPipeline,
)
from diffusers.schedulers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    HeunDiscreteScheduler,
    LMSDiscreteScheduler,
)

# Path assoluto al dizionario colori condiviso.
COLOR_DICTIONARY_PATH = (
    Path(__file__).resolve().parent / "colors_dictionary" / "colors_dictionary_300.json"
)


def _load_named_colors_from_json(path: Path) -> Dict[str, Tuple[int, int, int]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Color dictionary JSON non trovato: {path}"
        )
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[str, Tuple[int, int, int]] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, list) and len(value) == 3:
            out[key.lower()] = (int(value[0]), int(value[1]), int(value[2]))
    return out


NAMED_COLORS = _load_named_colors_from_json(COLOR_DICTIONARY_PATH)
NAMED_COLOR_KEYS_SORTED = sorted(NAMED_COLORS.keys(), key=len, reverse=True)

# =============================================================================
# SECTION 1+2: RUNTIME AND PATH CONFIGURATION  (-> sdxl_config.py)
# =============================================================================
from sdxl_config import (
    RUNTIME_MODE, ENABLE_COLAB_DRIVE_MOUNT,
    LOCAL_PROJECT_ROOT_DIR, COLAB_DRIVE_ROOT_DIR, COLAB_PROJECT_ROOT_DIR,
    LOCAL_HF_CACHE_DIR, COLAB_HF_CACHE_DIR, HF_TOKEN_FILE,
    DATASET_SAMPLE_REL, RUNS_ROOT_REL_07_UI as RUNS_ROOT_REL,
    RGB_FILENAME, EDIT_MASK_FILENAME,
    ZDEPTH_EXR_DIR_REL, ZDEPTH_EXR_FILENAME,
    EDGE_MAP_REL_PATH, MASK_SEGMENTATION_REL_PATH,
    PROMPT, NEGATIVE_PROMPT,
    Condition, CONDITIONS,
    NUM_IMAGES_PER_CONDITION, SEED_START,
    USE_SAME_SEEDS_ACROSS_CONDITIONS, ENABLE_PROMPT_ONLY,
)

# =============================================================================
# SECTION 3: MODEL CONFIGURATION
# =============================================================================

# SDXL_BASE_ID
SDXL_BASE_ID = "stabilityai/stable-diffusion-xl-base-1.0"

# SDXL_INPAINT_ID
SDXL_INPAINT_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

# CONTROLNET_DEPTH_ID
# Modello ControlNet Depth SDXL per preservare geometria.
CONTROLNET_DEPTH_ID = "diffusers/controlnet-depth-sdxl-1.0"

# CONTROLNET_SEG_ID
# Modello ControlNet Segmentation SDXL.
CONTROLNET_SEG_ID = "SargeZT/sdxl-controlnet-seg"

# CONTROLNET_TILE_ID
# Modello ControlNet Tile SDXL.
CONTROLNET_TILE_ID = "xinsir/controlnet-tile-sdxl-1.0"

# CONTROLNET_CANNY_ID
# Modello ControlNet Canny SDXL per edge conditioning.
CONTROLNET_CANNY_ID = "xinsir/controlnet-canny-sdxl-1.0"

# DISABLE_SAFETY_CHECKER
# Se True, disabilita safety checker e feature extractor (benchmark tecnico).
DISABLE_SAFETY_CHECKER = True

# ENABLE_CONTROLNET_DEPTH
# Se True, abilita ControlNet Depth in prompt-only e masked inpaint.
ENABLE_CONTROLNET_DEPTH = True

# ENABLE_CONTROLNET_SEG
# Se True, abilita ControlNet Segmentation in prompt-only e masked inpaint.
ENABLE_CONTROLNET_SEG = True

# ENABLE_CONTROLNET_TILE
# Se True, abilita ControlNet Tile in prompt-only e masked inpaint.
ENABLE_CONTROLNET_TILE = True

# ENABLE_CONTROLNET_EDGE
# Se True, abilita ControlNet Canny Edge in prompt-only e masked inpaint.
ENABLE_CONTROLNET_EDGE = True

# CONTROLNET_DEPTH_CONDITIONING_SCALE
CONTROLNET_DEPTH_CONDITIONING_SCALE = 0.90

# CONTROLNET_SEG_CONDITIONING_SCALE
CONTROLNET_SEG_CONDITIONING_SCALE = 0.80

# CONTROLNET_TILE_CONDITIONING_SCALE
CONTROLNET_TILE_CONDITIONING_SCALE = 0.15 #0.40

# CONTROLNET_EDGE_CONDITIONING_SCALE
CONTROLNET_EDGE_CONDITIONING_SCALE = 0.50

# ZDEPTH normalizzazione robusta
ZDEPTH_CLIP_LOW_PCT = 2.0
ZDEPTH_CLIP_HIGH_PCT = 98.0
ZDEPTH_INVERT = False
ZDEPTH_CHANNEL_CANDIDATES = ["Z", "Depth", "R", "G", "B"]

# =============================================================================
# SECTION 6: RESOLUTION AND STABILITY
# =============================================================================

# FORCE_MULTIPLE_OF_8
# Se True, forza la risoluzione di lavoro a multipli di 8.
# SDXL richiede tipicamente dimensioni multiple di 8 per VAE e UNet.
FORCE_MULTIPLE_OF_8 = True

# ENABLE_SDXL_LONG_SIDE_RESIZE
# Se True, porta l'input a una risoluzione "SDXL-like" preservando aspect ratio.
ENABLE_SDXL_LONG_SIDE_RESIZE = True

# SDXL_TARGET_LONG_SIDE
# Long side target usata per il preprocessing SDXL (tipicamente 1024).
SDXL_TARGET_LONG_SIDE = 1024

# SDXL_RESIZE_ONLY_UPSCALE
# Se True, applica il resize solo se la long side originale e' inferiore al target.
SDXL_RESIZE_ONLY_UPSCALE = True

# SDXL_TIME_IDS_MODE
# Modalita di conditioning size SDXL:
# - "train": original_size uguale alla size di lavoro della pipeline
# - "raw": original_size derivata dalla risoluzione sorgente (multipli di 8)
SDXL_TIME_IDS_MODE = "train" #train

# ALWAYS_RESTORE_ORIGINAL_RESOLUTION
# Se True, riporta l'output alla risoluzione originale dopo l'inferenza.
ALWAYS_RESTORE_ORIGINAL_RESOLUTION = True

# Se True, usa GPU CUDA quando disponibile.
USE_CUDA_IF_AVAILABLE = True

# Se True, forza float32 anche su GPU.
# In Colab (GPU ~15GB) con SDXL+ControlNet può causare OOM: default False.
FORCE_FP32 = False

# Se True, genera il rumore con un generator su CPU per riproducibilità cross-device.
FORCE_CPU_GENERATOR = True

# =============================================================================
# SECTION 7: MEMORY OPTIMIZATIONS
# =============================================================================

# SEQUENTIAL_PIPELINE_EXECUTION
# Se True, esegue Img2Img e Inpaint in sequenza e libera memoria tra le fasi.
SEQUENTIAL_PIPELINE_EXECUTION = True

# ENABLE_MODEL_CPU_OFFLOAD
# Se True, abilita offload CPU per ridurre uso VRAM.
# Su Colab L4 conviene tenerlo False (piu veloce) mantenendo FP16.
ENABLE_MODEL_CPU_OFFLOAD = False

# ENABLE_ATTENTION_SLICING
# Se True, abilita attention slicing per ridurre VRAM.
ENABLE_ATTENTION_SLICING = True

# ENABLE_VAE_TILING
# Se True, abilita VAE tiling (se disponibile) per ridurre VRAM su decodifica/encode.
ENABLE_VAE_TILING = True

# ENABLE_XFORMERS
# Se True, prova ad abilitare xFormers per memory efficient attention.
ENABLE_XFORMERS = True

# PYTORCH_ALLOC_CONF
# Configurazione allocatore PyTorch; utile in alcuni contesti per ridurre frammentazione.
PYTORCH_ALLOC_CONF = "expandable_segments:True"

# PYTORCH_CUDA_ALLOC_CONF
# Alias spesso usato per la stessa configurazione, mantenuto per compatibilità.
PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

# =============================================================================
# SECTION 8: MASK DIAGNOSTICS AND ENGINEERING
# =============================================================================

# MASK_BINARIZE_THRESHOLD
# Soglia di binarizzazione della maschera in scala di grigi.
# Range ammesso: 0-255.
MASK_BINARIZE_THRESHOLD = 80

# MASK_COVERAGE_MIN
# Coverage minimo accettabile della maschera.
# Range ammesso: 0.0-1.0.
MASK_COVERAGE_MIN = 0.001

# MASK_COVERAGE_MAX
# Coverage massimo accettabile della maschera.
# Range ammesso: 0.0-1.0.
MASK_COVERAGE_MAX = 0.95

# SAVE_MASK_DEBUG_VARIANTS
# Se True, salva nel debug la maschera effettiva usata dal loop.
SAVE_MASK_DEBUG_VARIANTS = True

# OUTPUT_COMPOSITE_EDGE_BLUR_PX
# Blur leggero del bordo maschera nel compositing finale (0 = compositing hard puro).
# Utile per ridurre seam/bordi segmentati dopo il loop custom.
OUTPUT_COMPOSITE_EDGE_BLUR_PX = 0

# HARD_MASK_LATENTS
# Se True, forza la maschera (in spazio immagine) a valori 0 o 1 prima dell'inpaint.
# Questa scelta può ridurre bleeding cromatico, ma può aumentare seams se la maschera è troppo netta.
HARD_MASK_LATENTS = False

# HARD_MASK_THRESHOLD
# Soglia usata per rendere hard la maschera quando HARD_MASK_LATENTS è True.
# Range ammesso: 0.0-1.0.
HARD_MASK_THRESHOLD = 0.5

# ORIGINAL_CHROMA_HINT_STRENGTH
# Intensità del hint cromatico in pixel-space per la modalità "original_croma".
# 0.0 = nessun hint, 1.0 = hue/sat completamente forzate al target.
ORIGINAL_CHROMA_HINT_STRENGTH = 0.85 #0.75

# ORIGINAL_CHROMA_LATENT_BLEND
# Mix tra latente originale e latente "original_croma" per masked_ref_latents.
# 0.0 = solo originale, 1.0 = solo hint cromatico.
ORIGINAL_CHROMA_LATENT_BLEND = 0.75 #0.65

# ACHROMATIC_SAT_THRESHOLD
# Soglia di saturazione HSV (scala 0-255) sotto la quale un pixel viene
# considerato acromatico. Per tali pixel l'interpolazione HSV e' instabile
# perche' la Hue non e' definita in modo univoco; si usa un blend diretto
# in spazio RGB come fallback. Valore 30 corrisponde a saturazione < 12%.
ACHROMATIC_SAT_THRESHOLD = 30.0

# ACHROMATIC_BLEND_STRENGTH
# Forza del blend RGB diretto applicato ai pixel acromatici nella funzione
# _make_original_croma_image_rgb. 1.0 sostituisce il pixel interamente con
# il colore target; 0.0 lascia il pixel invariato.
ACHROMATIC_BLEND_STRENGTH = 0.70

# ENABLE_OUTPUT_DENOISE_BLUR
# Se True, applica un Gaussian blur all'immagine inpainted (dopo il downscale
# alla risoluzione originale, prima del composite) per attenuare la grana
# ad alta frequenza introdotta dal prior SDXL a 1024px.
# Solo i pixel dentro la maschera finiscono nel composite finale.
ENABLE_OUTPUT_DENOISE_BLUR = False

# OUTPUT_DENOISE_BLUR_RADIUS
# Raggio del Gaussian blur in pixel (alla risoluzione originale ~512px).
# Valori consigliati: 0.8–1.5. Valori > 2.0 ammorbidiscono eccessivamente.
OUTPUT_DENOISE_BLUR_RADIUS = 1.0

def _condition_group(cond: Condition) -> str:
    masked_content_name = str(cond.inpaint_masked_content).lower().strip()
    if masked_content_name == "original_croma":
        return "experimental_custom"
    return "standard"


def _uses_original_croma(cond: Condition) -> bool:
    masked_content_name = str(cond.inpaint_masked_content).lower().strip()
    return masked_content_name == "original_croma"
# =============================================================================
# SECTION 10: INTERNAL DATA STRUCTURES
# =============================================================================


@dataclass(frozen=True)
class PreparedInputs:
    rgb_orig: Image.Image
    mask_orig: Image.Image
    depth_orig: Optional[Image.Image]
    seg_orig: Optional[Image.Image]
    rgb_work: Image.Image
    mask_work: Image.Image
    depth_work: Image.Image
    seg_work: Image.Image
    tile_work: Image.Image
    edge_work: Image.Image
    orig_size: Tuple[int, int]
    work_size: Tuple[int, int]


# =============================================================================
# GENERIC UTILITIES
# =============================================================================


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _write_json(p: Path, data: Dict) -> None:
    _safe_mkdir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"File sorgente non trovato: {src}")
    _safe_mkdir(dst.parent)
    shutil.copy2(src, dst)


def _round_down_to_multiple_of_8(x: int) -> int:
    return (x // 8) * 8


def _round_up_to_multiple_of_8(x: int) -> int:
    return ((x + 7) // 8) * 8


def _round_to_nearest_multiple_of_8(x: int) -> int:
    return max(8, int(round(float(x) / 8.0) * 8))


def _compute_sdxl_work_size(orig_size: Tuple[int, int]) -> Tuple[int, int]:
    w, h = int(orig_size[0]), int(orig_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Dimensioni originali non valide: {orig_size}")

    target_long = int(max(8, SDXL_TARGET_LONG_SIDE))
    long_side = max(w, h)

    scale = 1.0
    if ENABLE_SDXL_LONG_SIDE_RESIZE:
        if (not SDXL_RESIZE_ONLY_UPSCALE) or (long_side < target_long):
            scale = float(target_long) / float(long_side)

    w2 = max(8, int(round(w * scale)))
    h2 = max(8, int(round(h * scale)))

    if FORCE_MULTIPLE_OF_8:
        w2 = _round_to_nearest_multiple_of_8(w2)
        h2 = _round_to_nearest_multiple_of_8(h2)

    return (w2, h2)


def _build_sdxl_size_kwargs(
    raw_image: Image.Image,
    work_image: Image.Image,
    sdxl_time_ids_mode: str,
) -> Dict[str, Tuple[int, int]]:
    mode = str(sdxl_time_ids_mode).strip().lower()
    target_size = (int(work_image.height), int(work_image.width))
    if mode == "raw":
        original_size = (
            _round_up_to_multiple_of_8(int(raw_image.height)),
            _round_up_to_multiple_of_8(int(raw_image.width)),
        )
    else:
        original_size = target_size
    return {
        "original_size": original_size,
        "target_size": target_size,
        "crops_coords_top_left": (0, 0),
        "negative_original_size": original_size,
        "negative_target_size": target_size,
        "negative_crops_coords_top_left": (0, 0),
    }


def _build_sdxl_added_cond_kwargs(
    pipe,
    prompt_embeds: torch.Tensor,
    add_text_embeds: torch.Tensor,
    device: torch.device,
    sdxl_size_kwargs: Dict[str, Tuple[int, int]],
) -> Dict[str, torch.Tensor]:
    text_encoder_projection_dim = None
    if getattr(pipe, "text_encoder_2", None) is not None:
        text_encoder_projection_dim = getattr(pipe.text_encoder_2.config, "projection_dim", None)

    sig_params = set(inspect.signature(pipe._get_add_time_ids).parameters.keys())
    all_kwargs = {
        "original_size": sdxl_size_kwargs["original_size"],
        "crops_coords_top_left": sdxl_size_kwargs["crops_coords_top_left"],
        "target_size": sdxl_size_kwargs["target_size"],
        "negative_original_size": sdxl_size_kwargs["negative_original_size"],
        "negative_crops_coords_top_left": sdxl_size_kwargs["negative_crops_coords_top_left"],
        "negative_target_size": sdxl_size_kwargs["negative_target_size"],
        "aesthetic_score": float(getattr(pipe, "aesthetic_score", 6.0)),
        "negative_aesthetic_score": float(getattr(pipe, "negative_aesthetic_score", 2.5)),
        "dtype": prompt_embeds.dtype,
        "text_encoder_projection_dim": text_encoder_projection_dim,
    }
    call_kwargs = {k: v for k, v in all_kwargs.items() if k in sig_params and v is not None}
    add_time_ids_out = pipe._get_add_time_ids(**call_kwargs)
    if isinstance(add_time_ids_out, tuple) and len(add_time_ids_out) >= 2:
        add_time_ids_pos = add_time_ids_out[0].to(device=device)
        add_time_ids_neg = add_time_ids_out[1].to(device=device)
        add_time_ids = torch.cat([add_time_ids_neg, add_time_ids_pos], dim=0)
    else:
        add_time_ids_single = add_time_ids_out.to(device=device)
        add_time_ids = torch.cat([add_time_ids_single, add_time_ids_single], dim=0)
    return {"text_embeds": add_text_embeds, "time_ids": add_time_ids}


def _filter_supported_pipe_kwargs(pipe, kwargs: Dict[str, object]) -> Dict[str, object]:
    try:
        params = inspect.signature(pipe.__call__).parameters
    except Exception:
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


def _restore_original_resolution_if_needed(img: Image.Image, target_size: Tuple[int, int]) -> Image.Image:
    if not ALWAYS_RESTORE_ORIGINAL_RESOLUTION:
        return img
    if img.size == target_size:
        return img
    # Evita crop top-left: con preprocessing SDXL upscaled porterebbe
    # a "porzioni" disallineate quando si torna alla size originale.
    return img.resize(target_size, resample=Image.LANCZOS)


def _hard_composite_with_mask(base_rgb: Image.Image, edited_rgb: Image.Image, mask_l: Image.Image) -> Image.Image:
    if base_rgb.size != edited_rgb.size or base_rgb.size != mask_l.size:
        raise ValueError(
            f"Dimensioni incoerenti nel compositing: base={base_rgb.size}, "
            f"edited={edited_rgb.size}, mask={mask_l.size}"
        )
    base_arr = np.array(base_rgb, dtype=np.float32)
    edit_arr = np.array(edited_rgb, dtype=np.float32)

    mask_edge_blur = int(max(0, OUTPUT_COMPOSITE_EDGE_BLUR_PX))
    if mask_edge_blur > 0:
        mask_soft = mask_l.filter(ImageFilter.GaussianBlur(radius=float(mask_edge_blur)))
        alpha = np.array(mask_soft, dtype=np.float32) / 255.0
    else:
        alpha = (np.array(mask_l, dtype=np.uint8) > 0).astype(np.float32)

    alpha = alpha[:, :, None]
    out = edit_arr * alpha + base_arr * (1.0 - alpha)
    return Image.fromarray(np.clip(out, 0.0, 255.0).round().astype(np.uint8), mode="RGB")


def _maybe_mount_drive() -> None:
    if RUNTIME_MODE != "colab" or not ENABLE_COLAB_DRIVE_MOUNT:
        return

    drive_mount_point = Path("/content/drive")
    if drive_mount_point.exists():
        return

    try:
        from google.colab import drive  # type: ignore

        drive.mount(str(drive_mount_point))
    except ImportError:
        pass


def _resolve_roots() -> Tuple[Path, Optional[Path]]:
    if RUNTIME_MODE == "local":
        return LOCAL_PROJECT_ROOT_DIR, LOCAL_HF_CACHE_DIR
    if RUNTIME_MODE == "colab":
        return COLAB_PROJECT_ROOT_DIR, COLAB_HF_CACHE_DIR
    raise ValueError(f"RUNTIME_MODE non valido: {RUNTIME_MODE}")


def _ensure_cache_dir_exists(cache_dir: Optional[Path]) -> None:
    if cache_dir is not None:
        _safe_mkdir(cache_dir)


def _make_run_dir(runs_root: Path) -> Path:
    _safe_mkdir(runs_root)
    existing = [p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith("run_")]

    nums: List[int] = []
    for p in existing:
        try:
            nums.append(int(p.name.replace("run_", "")))
        except Exception:
            pass

    next_id = (max(nums) + 1) if nums else 1
    run_dir = runs_root / f"run_{next_id:04d}"
    _safe_mkdir(run_dir)
    return run_dir


def _load_dataset_paths(sample_dir: Path) -> Tuple[Path, Path]:
    rgb_path = sample_dir / RGB_FILENAME
    mask_path = sample_dir / EDIT_MASK_FILENAME
    if not rgb_path.exists():
        raise FileNotFoundError(f"Immagine RGB mancante: {rgb_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Maschera mancante: {mask_path}")
    return rgb_path, mask_path


def _mask_to_binary(mask_l: Image.Image, thresh: int) -> Image.Image:
    arr = np.array(mask_l, dtype=np.uint8)
    arr = np.where(arr >= int(thresh), 255, 0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def _mask_coverage(mask_l: Image.Image) -> float:
    arr = np.array(mask_l, dtype=np.uint8)
    covered = float((arr > 0).sum())
    total = float(arr.size)
    if total <= 0:
        return 0.0
    return covered / total


def _validate_mask_coverage(mask_l: Image.Image) -> None:
    cov = _mask_coverage(mask_l)
    if cov < float(MASK_COVERAGE_MIN):
        raise ValueError(
            f"Mask coverage troppo basso: {cov:.6f}. "
            f"Minimo richiesto: {float(MASK_COVERAGE_MIN):.6f}."
        )
    if cov > float(MASK_COVERAGE_MAX):
        raise ValueError(
            f"Mask coverage troppo alto: {cov:.6f}. "
            f"Massimo richiesto: {float(MASK_COVERAGE_MAX):.6f}."
        )


def _normalize_depth_to_uint8(
    depth_f32: np.ndarray,
    clip_low_pct: float = 2.0,
    clip_high_pct: float = 98.0,
    invert: bool = False,
) -> np.ndarray:
    low = np.percentile(depth_f32, clip_low_pct)
    high = np.percentile(depth_f32, clip_high_pct)
    depth_clipped = np.clip(depth_f32, low, high)
    if high > low:
        depth_norm = (depth_clipped - low) / (high - low)
    else:
        depth_norm = np.zeros_like(depth_clipped)
    if invert:
        depth_norm = 1.0 - depth_norm
    return (depth_norm * 255.0).astype(np.uint8)


def _load_zdepth_from_exr(exr_path: Path) -> np.ndarray:
    if not exr_path.exists():
        raise FileNotFoundError(f"Depth EXR non trovato: {exr_path}")
    try:
        import Imath  # type: ignore
        import OpenEXR  # type: ignore
    except Exception as e:
        raise RuntimeError("Lettura EXR non disponibile: installa OpenEXR/Imath.") from e

    exr_file = OpenEXR.InputFile(str(exr_path))
    header = exr_file.header()
    dw = header["dataWindow"]
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1

    channels = header["channels"].keys()
    depth_channel = None
    for candidate in ZDEPTH_CHANNEL_CANDIDATES:
        if candidate in channels:
            depth_channel = candidate
            break

    if depth_channel is None:
        raise RuntimeError(
            f"Nessun canale depth trovato in {exr_path}. Disponibili: {list(channels)}"
        )

    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    depth_str = exr_file.channel(depth_channel, pt)
    depth_arr = np.frombuffer(depth_str, dtype=np.float32).reshape((height, width))
    return depth_arr


def _load_depth_source(project_root: Path) -> Tuple[Path, Image.Image]:
    depth_path = project_root / ZDEPTH_EXR_DIR_REL / ZDEPTH_EXR_FILENAME
    depth_f32 = _load_zdepth_from_exr(depth_path)
    depth_u8 = _normalize_depth_to_uint8(
        depth_f32,
        clip_low_pct=ZDEPTH_CLIP_LOW_PCT,
        clip_high_pct=ZDEPTH_CLIP_HIGH_PCT,
        invert=ZDEPTH_INVERT,
    )
    return depth_path, Image.fromarray(depth_u8, mode="L")


def _load_segmentation_source(project_root: Path) -> Tuple[Path, Image.Image]:
    seg_rel = Path(str(MASK_SEGMENTATION_REL_PATH).replace("\\", "/"))
    seg_path = project_root / seg_rel
    if not seg_path.exists():
        raise FileNotFoundError(f"Mask segmentation non trovata: {seg_path}")
    seg_img = Image.open(seg_path).convert("RGB")
    return seg_path, seg_img


def _load_edge_source(project_root: Path) -> Tuple[Path, Image.Image]:
    edge_rel = Path(str(EDGE_MAP_REL_PATH).replace("\\", "/"))
    edge_path = project_root / edge_rel
    if not edge_path.exists():
        raise FileNotFoundError(f"Edge map non trovata: {edge_path}")
    edge_img = Image.open(edge_path).convert("RGB")
    return edge_path, edge_img


def _prepare_inputs(
    rgb_path: Path,
    mask_path: Path,
    depth_img: Optional[Image.Image] = None,
    seg_img: Optional[Image.Image] = None,
    edge_img: Optional[Image.Image] = None,
) -> PreparedInputs:
    rgb_orig = Image.open(rgb_path).convert("RGB")
    mask_orig = Image.open(mask_path).convert("L")

    orig_size = rgb_orig.size

    mask_orig = _mask_to_binary(mask_orig, thresh=int(MASK_BINARIZE_THRESHOLD))
    _validate_mask_coverage(mask_orig)

    if seg_img is None:
        seg_img = Image.new("RGB", rgb_orig.size, (0, 0, 0))

    work_size = _compute_sdxl_work_size(orig_size)
    rgb_work = rgb_orig.resize(work_size, resample=Image.LANCZOS)
    mask_work = mask_orig.resize(work_size, resample=Image.NEAREST)
    seg_work_rgb = seg_img.convert("RGB").resize(work_size, resample=Image.NEAREST)
    if depth_img is not None:
        depth_work_l = depth_img.resize(work_size, resample=Image.BICUBIC)
    else:
        depth_work_l = Image.new("L", work_size, 128)

    if rgb_work.size != mask_work.size:
        raise ValueError(
            f"Dimensioni incoerenti tra RGB e maschera: {rgb_work.size} vs {mask_work.size}"
        )

    if rgb_work.size != seg_work_rgb.size:
        raise ValueError(
            f"Dimensioni incoerenti tra RGB e seg: {rgb_work.size} vs {seg_work_rgb.size}"
        )

    depth_work = depth_work_l.convert("RGB")
    tile_work = rgb_work.copy()
    if edge_img is not None:
        edge_work = edge_img.convert("RGB").resize(work_size, resample=Image.NEAREST)
    else:
        edge_work = Image.new("RGB", work_size, (0, 0, 0))

    return PreparedInputs(
        rgb_orig=rgb_orig,
        mask_orig=mask_orig,
        depth_orig=depth_img,
        seg_orig=seg_img,
        rgb_work=rgb_work,
        mask_work=mask_work,
        depth_work=depth_work,
        seg_work=seg_work_rgb,
        tile_work=tile_work,
        edge_work=edge_work,
        orig_size=orig_size,
        work_size=work_size,
    )


def _get_device_and_dtype() -> Tuple[torch.device, torch.dtype]:
    if USE_CUDA_IF_AVAILABLE and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if FORCE_FP32:
        dtype = torch.float32
    else:
        dtype = torch.float16 if device.type == "cuda" else torch.float32

    return device, dtype


def _get_generator(device: torch.device) -> torch.Generator:
    if FORCE_CPU_GENERATOR:
        return torch.Generator(device="cpu")
    return torch.Generator(device=device)


def _cleanup_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        import gc

        gc.collect()


def _configure_memory_optimizations(pipe, device: torch.device) -> None:
    if device.type == "cuda" and ENABLE_MODEL_CPU_OFFLOAD:
        pipe.enable_model_cpu_offload()

    if ENABLE_ATTENTION_SLICING:
        pipe.enable_attention_slicing()

    if ENABLE_VAE_TILING and hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()

    if ENABLE_XFORMERS:
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass


def _get_hf_token() -> Optional[str]:
    if not HF_TOKEN_FILE.exists():
        return None
    token = HF_TOKEN_FILE.read_text(encoding="utf-8").strip()
    if token == "":
        return None
    return token


def _disable_safety(pipe) -> None:
    if not DISABLE_SAFETY_CHECKER:
        return
    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "feature_extractor"):
        pipe.feature_extractor = None


def _apply_scheduler_by_name(pipe, scheduler_name: str) -> None:
    name = str(scheduler_name).lower().strip()

    if name == "ddim":
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        return

    if name == "euler_a":
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        return

    if name == "euler":
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
        return

    if name == "heun":
        pipe.scheduler = HeunDiscreteScheduler.from_config(pipe.scheduler.config)
        return

    if name == "lms":
        pipe.scheduler = LMSDiscreteScheduler.from_config(pipe.scheduler.config)
        return

    if name == "dpmpp_2m":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        return

    raise ValueError(f"scheduler_name non valido: {scheduler_name}")


def _load_img2img_pipeline(
    device: torch.device,
    dtype: torch.dtype,
    cache_dir: Optional[Path],
    scheduler_name: str,
) -> StableDiffusionXLImg2ImgPipeline:
    token = _get_hf_token()

    load_kwargs = {
        "token": token,
        "torch_dtype": dtype,
        "cache_dir": str(cache_dir) if cache_dir else None,
        "use_safetensors": True,
    }
    try:
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            SDXL_BASE_ID,
            **load_kwargs,
        )
    except OSError as e:
        # Cache spesso incompleta in Colab: ritenta forzando un download pulito.
        print(f"[WARN] Load Img2Img fallito, retry force_download. Dettaglio: {e}")
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            SDXL_BASE_ID,
            force_download=True,
            **load_kwargs,
        )

    _disable_safety(pipe)
    _apply_scheduler_by_name(pipe, scheduler_name=str(scheduler_name))

    if not (device.type == "cuda" and ENABLE_MODEL_CPU_OFFLOAD):
        pipe.to(device)

    pipe.vae.to(torch.float32)
    _configure_memory_optimizations(pipe, device)
    return pipe


def _load_inpaint_pipeline(
    device: torch.device,
    dtype: torch.dtype,
    cache_dir: Optional[Path],
    scheduler_name: str,
) -> StableDiffusionXLInpaintPipeline:
    token = _get_hf_token()

    load_kwargs = {
        "token": token,
        "torch_dtype": dtype,
        "cache_dir": str(cache_dir) if cache_dir else None,
        "use_safetensors": True,
    }
    try:
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            SDXL_INPAINT_ID,
            **load_kwargs,
        )
    except OSError as e:
        print(f"[WARN] Load Inpaint fallito, retry force_download. Dettaglio: {e}")
        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            SDXL_INPAINT_ID,
            force_download=True,
            **load_kwargs,
        )

    _disable_safety(pipe)
    _apply_scheduler_by_name(pipe, scheduler_name=str(scheduler_name))

    if not (device.type == "cuda" and ENABLE_MODEL_CPU_OFFLOAD):
        pipe.to(device)

    pipe.vae.to(torch.float32)
    _configure_memory_optimizations(pipe, device)
    return pipe


def _load_controlnet_model_with_fallback(
    model_id: str,
    token: Optional[str],
    dtype: torch.dtype,
    cache_dir: Optional[Path],
) -> ControlNetModel:
    load_kwargs = {
        "token": token,
        "torch_dtype": dtype,
        "cache_dir": str(cache_dir) if cache_dir else None,
        "use_safetensors": True,
    }
    try:
        return ControlNetModel.from_pretrained(model_id, **load_kwargs)
    except OSError:
        pass
    # Some models only expose fp16 variant safetensors
    variant = "fp16" if dtype == torch.float16 else "bf16" if dtype == torch.bfloat16 else None
    if variant is not None:
        try:
            return ControlNetModel.from_pretrained(model_id, variant=variant, **load_kwargs)
        except OSError:
            pass
    print(f"[WARN] '{model_id}' safetensors non disponibile, fallback a pesi non-safetensors.")
    fallback_kwargs = dict(load_kwargs)
    fallback_kwargs["use_safetensors"] = False
    return ControlNetModel.from_pretrained(model_id, **fallback_kwargs)


def _load_controlnet_inpaint_pipeline(
    device: torch.device,
    dtype: torch.dtype,
    cache_dir: Optional[Path],
    scheduler_name: str,
) -> Tuple[StableDiffusionXLControlNetInpaintPipeline, List[str]]:
    token = _get_hf_token()
    controlnet_list: List[ControlNetModel] = []
    controlnet_names: List[str] = []

    if ENABLE_CONTROLNET_DEPTH:
        cn_depth = _load_controlnet_model_with_fallback(
            CONTROLNET_DEPTH_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_depth)
        controlnet_names.append("depth")

    if ENABLE_CONTROLNET_SEG:
        cn_seg = _load_controlnet_model_with_fallback(
            CONTROLNET_SEG_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_seg)
        controlnet_names.append("seg")

    if ENABLE_CONTROLNET_TILE:
        cn_tile = _load_controlnet_model_with_fallback(
            CONTROLNET_TILE_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_tile)
        controlnet_names.append("tile")

    if ENABLE_CONTROLNET_EDGE:
        cn_edge = _load_controlnet_model_with_fallback(
            CONTROLNET_CANNY_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_edge)
        controlnet_names.append("edge")

    if not controlnet_list:
        raise ValueError(
            "Almeno un ControlNet deve essere abilitato: "
            "ENABLE_CONTROLNET_DEPTH, ENABLE_CONTROLNET_SEG, "
            "ENABLE_CONTROLNET_TILE o ENABLE_CONTROLNET_EDGE."
        )

    controlnet_arg = controlnet_list[0] if len(controlnet_list) == 1 else controlnet_list
    load_kwargs = {
        "controlnet": controlnet_arg,
        "token": token,
        "torch_dtype": dtype,
        "cache_dir": str(cache_dir) if cache_dir else None,
        "use_safetensors": True,
    }
    try:
        pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
            SDXL_INPAINT_ID,
            **load_kwargs,
        )
    except OSError as e:
        print(f"[WARN] Load ControlNet Inpaint fallito, retry force_download. Dettaglio: {e}")
        try:
            pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
                SDXL_INPAINT_ID,
                force_download=True,
                **load_kwargs,
            )
        except OSError:
            fallback_kwargs = dict(load_kwargs)
            fallback_kwargs["use_safetensors"] = False
            pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
                SDXL_INPAINT_ID,
                force_download=True,
                **fallback_kwargs,
            )

    _disable_safety(pipe)
    _apply_scheduler_by_name(pipe, scheduler_name=str(scheduler_name))
    if not (device.type == "cuda" and ENABLE_MODEL_CPU_OFFLOAD):
        pipe.to(device)
    pipe.vae.to(torch.float32)
    _configure_memory_optimizations(pipe, device)
    return pipe, controlnet_names


def _load_controlnet_img2img_pipeline(
    device: torch.device,
    dtype: torch.dtype,
    cache_dir: Optional[Path],
    scheduler_name: str,
) -> Tuple[StableDiffusionXLControlNetImg2ImgPipeline, List[str]]:
    token = _get_hf_token()
    controlnet_list: List[ControlNetModel] = []
    controlnet_names: List[str] = []

    if ENABLE_CONTROLNET_DEPTH:
        cn_depth = _load_controlnet_model_with_fallback(
            CONTROLNET_DEPTH_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_depth)
        controlnet_names.append("depth")

    if ENABLE_CONTROLNET_SEG:
        cn_seg = _load_controlnet_model_with_fallback(
            CONTROLNET_SEG_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_seg)
        controlnet_names.append("seg")

    if ENABLE_CONTROLNET_TILE:
        cn_tile = _load_controlnet_model_with_fallback(
            CONTROLNET_TILE_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_tile)
        controlnet_names.append("tile")

    if ENABLE_CONTROLNET_EDGE:
        cn_edge = _load_controlnet_model_with_fallback(
            CONTROLNET_CANNY_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_edge)
        controlnet_names.append("edge")

    if not controlnet_list:
        raise ValueError(
            "Almeno un ControlNet deve essere abilitato: "
            "ENABLE_CONTROLNET_DEPTH, ENABLE_CONTROLNET_SEG, "
            "ENABLE_CONTROLNET_TILE o ENABLE_CONTROLNET_EDGE."
        )

    controlnet_arg = controlnet_list[0] if len(controlnet_list) == 1 else controlnet_list
    load_kwargs = {
        "controlnet": controlnet_arg,
        "token": token,
        "torch_dtype": dtype,
        "cache_dir": str(cache_dir) if cache_dir else None,
        "use_safetensors": True,
    }
    try:
        pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            SDXL_BASE_ID,
            **load_kwargs,
        )
    except OSError as e:
        print(f"[WARN] Load ControlNet Img2Img fallito, retry force_download. Dettaglio: {e}")
        try:
            pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
                SDXL_BASE_ID,
                force_download=True,
                **load_kwargs,
            )
        except OSError:
            fallback_kwargs = dict(load_kwargs)
            fallback_kwargs["use_safetensors"] = False
            pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
                SDXL_BASE_ID,
                force_download=True,
                **fallback_kwargs,
            )

    _disable_safety(pipe)
    _apply_scheduler_by_name(pipe, scheduler_name=str(scheduler_name))
    if not (device.type == "cuda" and ENABLE_MODEL_CPU_OFFLOAD):
        pipe.to(device)
    pipe.vae.to(torch.float32)
    _configure_memory_optimizations(pipe, device)
    return pipe, controlnet_names


def _seed_for(condition_index: int, image_index: int) -> int:
    if USE_SAME_SEEDS_ACROSS_CONDITIONS:
        return int(SEED_START + image_index)
    return int(SEED_START + condition_index * NUM_IMAGES_PER_CONDITION + image_index)


# =============================================================================
# MASK PREPARATION
# =============================================================================


def _blur_and_pad_mask(mask_l: Image.Image, padding_px: int, blur_px: int) -> Image.Image:
    out = mask_l

    if int(padding_px) > 0:
        kernel = max(3, 2 * int(padding_px) + 1)
        out = out.filter(ImageFilter.MaxFilter(size=kernel))

    if int(blur_px) > 0:
        out = out.filter(ImageFilter.GaussianBlur(radius=float(blur_px)))

    return out


def _maybe_harden_mask_image(mask_l: Image.Image) -> Image.Image:
    """
    Forzatura hard della maschera in spazio immagine.
    """
    if not HARD_MASK_LATENTS:
        return mask_l

    arr = np.array(mask_l, dtype=np.float32) / 255.0
    arr = np.where(arr >= float(HARD_MASK_THRESHOLD), 255, 0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def _resolve_effective_mask(mask_l: Image.Image) -> Image.Image:
    return mask_l


def _mask_to_float_tensor(mask_l: Image.Image, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    arr = np.array(mask_l, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr)[None, None, :, :].to(device=device, dtype=dtype)
    return t


def _maybe_harden_mask_latents(mask_latents: torch.Tensor) -> torch.Tensor:
    if not HARD_MASK_LATENTS:
        return mask_latents
    thr = float(HARD_MASK_THRESHOLD)
    return (mask_latents >= thr).to(mask_latents.dtype)


def _sanitize_rgb(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (
        int(max(0, min(255, int(rgb[0])))),
        int(max(0, min(255, int(rgb[1])))),
        int(max(0, min(255, int(rgb[2])))),
    )


def _extract_prompt_target_rgb(prompt: str) -> Optional[Tuple[int, int, int]]:
    text = str(prompt)
    patt_rgb = [
        r"rgb\s*\(\s*(\d{1,3})\s*[,;]\s*(\d{1,3})\s*[,;]\s*(\d{1,3})\s*\)",
        r"rgb\s+(\d{1,3})\s*[,;]\s*(\d{1,3})\s*[,;]\s*(\d{1,3})",
    ]
    for patt in patt_rgb:
        m = re.search(patt, text, flags=re.IGNORECASE)
        if m:
            rgb = tuple(int(x) for x in m.groups())
            if all(0 <= c <= 255 for c in rgb):
                return _sanitize_rgb(rgb)  # type: ignore[arg-type]

    m_hex = re.search(r"#([0-9a-fA-F]{6})", text)
    if m_hex:
        hx = m_hex.group(1)
        return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))

    text_l = text.lower()
    for name in NAMED_COLOR_KEYS_SORTED:
        if name in text_l:
            return NAMED_COLORS[name]
    return None


def _resolve_prompt_target_rgb(prompt: str) -> Tuple[Optional[Tuple[int, int, int]], str]:
    rgb = _extract_prompt_target_rgb(prompt)
    if rgb is None:
        return None, "not_found"
    return rgb, "prompt"
def _as_batch_timesteps(t: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
    if not torch.is_tensor(t):
        t = torch.tensor(t, device=device)
    t = t.to(device=device)
    if t.ndim == 0:
        return t.repeat(int(batch_size))
    return t


def _randn_like_latents(
    shape: torch.Size,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if FORCE_CPU_GENERATOR:
        return torch.randn(shape, generator=generator, device="cpu", dtype=dtype).to(device)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


def _make_original_croma_image_rgb(
    rgb: Image.Image,
    mask_l_effective: Image.Image,
    target_rgb: Tuple[int, int, int],
) -> Image.Image:
    strength = float(max(0.0, min(1.0, ORIGINAL_CHROMA_HINT_STRENGTH)))

    rgb_arr = np.array(rgb, dtype=np.uint8).astype(np.float32)
    mask_bool = np.array(mask_l_effective, dtype=np.uint8) > 0

    hsv_arr = np.array(rgb.convert("HSV"), dtype=np.uint8).astype(np.float32)
    h_src = hsv_arr[:, :, 0]
    s_src = hsv_arr[:, :, 1]

    tr, tg, tb = _sanitize_rgb(target_rgb)
    target_h, target_s, _ = colorsys.rgb_to_hsv(tr / 255.0, tg / 255.0, tb / 255.0)
    target_h_255 = float(int(round(target_h * 255.0)) % 256)
    target_s_255 = float(max(0.0, min(255.0, target_s * 255.0)))

    # Separazione tra pixel acromatici e pixel sufficientemente saturi.
    # La hue HSV non e' definita per pixel a saturazione quasi nulla;
    # l'interpolazione hue produce risultati erratici su questi pixel.
    achromatic_mask = mask_bool & (s_src < float(ACHROMATIC_SAT_THRESHOLD))
    chromatic_mask  = mask_bool & (s_src >= float(ACHROMATIC_SAT_THRESHOLD))

    out_rgb = rgb_arr.copy()

    # Pixel sufficientemente saturi: interpolazione HSV con percorso
    # circolare sulla hue per garantire sempre il delta angolare minore.
    if chromatic_mask.any():
        delta_h = target_h_255 - h_src
        delta_h = np.where(delta_h > 127.5,  delta_h - 255.0, delta_h)
        delta_h = np.where(delta_h < -127.5, delta_h + 255.0, delta_h)
        h_new = (h_src + strength * delta_h) % 255.0

        s_new = s_src * (1.0 - strength) + target_s_255 * strength
        sat_floor = target_s_255 * 0.65
        s_new = np.maximum(s_new, sat_floor)

        hsv_new = hsv_arr.copy()
        hsv_new[:, :, 0][chromatic_mask] = h_new[chromatic_mask]
        hsv_new[:, :, 1][chromatic_mask] = np.clip(s_new[chromatic_mask], 0.0, 255.0)
        hsv_new = np.clip(hsv_new, 0.0, 255.0).astype(np.uint8)

        chroma_rgb_img = Image.fromarray(hsv_new, mode="HSV").convert("RGB")
        chroma_rgb = np.array(chroma_rgb_img, dtype=np.float32)
        out_rgb[chromatic_mask] = chroma_rgb[chromatic_mask]

    # Pixel acromatici: blend diretto in spazio RGB verso il colore target.
    if achromatic_mask.any():
        target_rgb_arr = np.array(
            [float(tr), float(tg), float(tb)], dtype=np.float32
        )
        achromatic_s = float(max(0.0, min(1.0, ACHROMATIC_BLEND_STRENGTH)))
        blended = (
            rgb_arr[achromatic_mask] * (1.0 - achromatic_s)
            + target_rgb_arr * achromatic_s
        )
        out_rgb[achromatic_mask] = np.clip(blended, 0.0, 255.0)

    out_uint8 = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out_uint8, mode="RGB")


# =============================================================================
# CORE: MASKED INPAINT (SDXL LOOP CUSTOM)
# =============================================================================


def _make_noise_image_rgb(
    rgb: Image.Image,
    mask_l_effective: Image.Image,
    seed: int,
) -> Image.Image:
    """
    Costruzione immagine con rumore solo dentro maschera.
    """
    rgb_arr = np.array(rgb, dtype=np.uint8)
    mask_arr = (np.array(mask_l_effective, dtype=np.uint8) > 0)

    rng = np.random.default_rng(seed=int(seed))
    noise = rng.integers(0, 256, size=rgb_arr.shape, dtype=np.uint8)

    out = rgb_arr.copy()
    out[mask_arr] = noise[mask_arr]
    return Image.fromarray(out, mode="RGB")


@torch.inference_mode()
def _run_masked_inpaint_a1111_like(
    pipe: StableDiffusionXLInpaintPipeline | StableDiffusionXLControlNetInpaintPipeline,
    rgb: Image.Image,
    mask: Image.Image,
    seed: int,
    strength: float,
    num_inference_steps: int,
    guidance_scale: float,
    device: torch.device,
    cond: Condition,
    use_controlnet: bool = False,
    controlnet_names: Optional[List[str]] = None,
    prepared: Optional[PreparedInputs] = None,
    sdxl_size_kwargs: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Tuple[Image.Image, Image.Image]:
    """
    Inpainting SDXL con loop custom e in-process masking.

    Implementa un flusso A1111-like:
    - inizializzazione in latente del contenuto mascherato;
    - reiniezione continua del contenuto originale fuori maschera a ogni step;
    - blend finale con latente originale fuori maschera.
    """

    mask_effective_l = _resolve_effective_mask(mask)
    mask_effective_l = _blur_and_pad_mask(
        mask_effective_l,
        padding_px=int(cond.inpaint_padding_px),
        blur_px=int(cond.mask_blur_px),
    )
    mask_effective_l = _maybe_harden_mask_image(mask_effective_l)

    dtype = pipe.unet.dtype if hasattr(pipe, "unet") else (torch.float16 if device.type == "cuda" else torch.float32)
    mask_t = _mask_to_float_tensor(mask_effective_l, device=device, dtype=dtype)

    rgb_np = np.array(rgb, dtype=np.float32) / 255.0
    rgb_t = torch.from_numpy(rgb_np)[None, :, :, :].permute(0, 3, 1, 2).to(device=device, dtype=dtype)
    rgb_t = rgb_t * 2.0 - 1.0

    prompt_out = pipe.encode_prompt(
        prompt=PROMPT,
        prompt_2=None,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=True,
        negative_prompt=NEGATIVE_PROMPT,
        negative_prompt_2=None,
    )
    prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds = prompt_out[:4]
    text_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
    text_embeds = text_embeds.to(device=device, dtype=dtype)
    add_text_embeds = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)
    add_text_embeds = add_text_embeds.to(device=device, dtype=dtype)
    effective_size_kwargs = dict(sdxl_size_kwargs or _build_sdxl_size_kwargs(rgb, rgb, SDXL_TIME_IDS_MODE))
    added_cond_kwargs = _build_sdxl_added_cond_kwargs(
        pipe=pipe,
        prompt_embeds=prompt_embeds,
        add_text_embeds=add_text_embeds,
        device=device,
        sdxl_size_kwargs=effective_size_kwargs,
    )

    vae = pipe.vae
    vae_scale = float(getattr(vae.config, "scaling_factor", 0.13025))
    orig_latents = vae.encode(rgb_t.float()).latent_dist.sample().to(dtype)
    orig_latents = orig_latents * vae_scale

    mask_latents = F.interpolate(mask_t, size=orig_latents.shape[-2:], mode="nearest")
    mask_latents = _maybe_harden_mask_latents(mask_latents)

    pipe.scheduler.set_timesteps(int(num_inference_steps), device=device)
    timesteps = pipe.scheduler.timesteps
    init_timestep = int(int(num_inference_steps) * float(strength))
    init_timestep = min(init_timestep, int(num_inference_steps))
    t_start = max(int(num_inference_steps) - init_timestep, 0)
    timesteps = timesteps[t_start:]
    if len(timesteps) == 0:
        return rgb.copy(), mask_effective_l

    g = _get_generator(device)
    g.manual_seed(int(seed))
    noise = _randn_like_latents(
        shape=orig_latents.shape,
        generator=g,
        dtype=dtype,
        device=orig_latents.device,
    )
    batch_size = int(orig_latents.shape[0])
    t0_batch = _as_batch_timesteps(timesteps[0], batch_size=batch_size, device=device)
    latents = pipe.scheduler.add_noise(orig_latents, noise, t0_batch)

    masked_content_name = str(cond.inpaint_masked_content).lower().strip()

    if masked_content_name == "original":
        masked_ref_latents = orig_latents
    elif masked_content_name == "original_croma":
        target_rgb, target_src = _resolve_prompt_target_rgb(PROMPT)
        if target_src == "prompt" and target_rgb is not None:
            chroma_img = _make_original_croma_image_rgb(
                rgb=rgb,
                mask_l_effective=mask_effective_l,
                target_rgb=target_rgb,
            )
            chroma_np = np.array(chroma_img, dtype=np.float32) / 255.0
            chroma_t = torch.from_numpy(chroma_np)[None, :, :, :].permute(0, 3, 1, 2).to(device=device, dtype=dtype)
            chroma_t = chroma_t * 2.0 - 1.0
            chroma_latents = vae.encode(chroma_t.float()).latent_dist.sample().to(dtype) * vae_scale
            alpha = float(max(0.0, min(1.0, ORIGINAL_CHROMA_LATENT_BLEND)))
            masked_ref_latents = torch.lerp(orig_latents, chroma_latents, alpha)
        else:
            masked_ref_latents = orig_latents
    elif masked_content_name == "latent_noise":
        g_ref = _get_generator(device)
        g_ref.manual_seed(int(seed) + 100000)
        masked_ref_latents = _randn_like_latents(
            shape=orig_latents.shape,
            generator=g_ref,
            dtype=dtype,
            device=orig_latents.device,
        )
    elif masked_content_name == "latent_nothing":
        masked_ref_latents = torch.zeros_like(orig_latents)
    else:
        raise ValueError(
            "inpaint_masked_content non valido: "
            f"{cond.inpaint_masked_content}. "
            "Valori ammessi: original, original_croma, latent_noise, latent_nothing."
        )

    masked_image_latents = orig_latents * (1.0 - mask_latents) + masked_ref_latents * mask_latents

    control_cond_tensors: List[torch.Tensor] = []
    control_scales: List[float] = []
    if use_controlnet:
        if prepared is None or not controlnet_names or not hasattr(pipe, "controlnet"):
            raise ValueError("Masked inpaint con ControlNet richiede pipeline/control inputs completi.")
        for name in controlnet_names:
            if name == "depth":
                cimg = prepared.depth_work
                cscale = float(CONTROLNET_DEPTH_CONDITIONING_SCALE)
            elif name == "seg":
                cimg = prepared.seg_work
                cscale = float(CONTROLNET_SEG_CONDITIONING_SCALE)
            elif name == "tile":
                cimg = prepared.tile_work
                cscale = float(CONTROLNET_TILE_CONDITIONING_SCALE)
            elif name == "edge":
                cimg = prepared.edge_work
                cscale = float(CONTROLNET_EDGE_CONDITIONING_SCALE)
            else:
                continue

            img_arr = np.array(cimg.convert("RGB"), dtype=np.float32) / 255.0
            img_t = torch.from_numpy(img_arr)[None, :, :, :].permute(0, 3, 1, 2).to(device=device, dtype=dtype)
            img_t = torch.cat([img_t, img_t], dim=0)
            _cn_target_h = orig_latents.shape[2] * 8
            _cn_target_w = orig_latents.shape[3] * 8
            if img_t.shape[2] != _cn_target_h or img_t.shape[3] != _cn_target_w:
                if name in ("seg", "edge"):
                    img_t = F.interpolate(img_t, size=(_cn_target_h, _cn_target_w), mode="nearest")
                else:
                    img_t = F.interpolate(img_t, size=(_cn_target_h, _cn_target_w), mode="bilinear", align_corners=False)
            control_cond_tensors.append(img_t)
            control_scales.append(cscale)
        _assert_cn_h = orig_latents.shape[2] * 8
        _assert_cn_w = orig_latents.shape[3] * 8
        for _ci, _ct in enumerate(control_cond_tensors):
            assert _ct.shape[2] == _assert_cn_h and _ct.shape[3] == _assert_cn_w, (
                f"[ControlNet] conditioning tensor {_ci} spatial mismatch: "
                f"got ({_ct.shape[2]}, {_ct.shape[3]}), "
                f"expected ({_assert_cn_h}, {_assert_cn_w})."
            )

    for t in timesteps:
        t_batch = _as_batch_timesteps(t, batch_size=batch_size, device=device)
        orig_noised_t = pipe.scheduler.add_noise(orig_latents, noise, t_batch)
        latents = latents * mask_latents + orig_noised_t * (1.0 - mask_latents)

        latent_model_input = torch.cat([latents, latents], dim=0)
        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)
        mask_input = torch.cat([mask_latents, mask_latents], dim=0)
        masked_image_input = torch.cat([masked_image_latents, masked_image_latents], dim=0)

        if int(getattr(pipe.unet.config, "in_channels", 4)) >= (latent_model_input.shape[1] + mask_input.shape[1] + masked_image_input.shape[1]):
            unet_input = torch.cat([latent_model_input, mask_input, masked_image_input], dim=1)
        else:
            unet_input = latent_model_input

        down_block_residuals = None
        mid_block_residual = None
        if use_controlnet and len(control_cond_tensors) > 0:
            controlnet_cond = control_cond_tensors if len(control_cond_tensors) > 1 else control_cond_tensors[0]
            conditioning_scale = control_scales if len(control_scales) > 1 else control_scales[0]
            down_block_residuals, mid_block_residual = pipe.controlnet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeds,
                controlnet_cond=controlnet_cond,
                conditioning_scale=conditioning_scale,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )

        noise_pred = pipe.unet(
            unet_input,
            t,
            encoder_hidden_states=text_embeds,
            added_cond_kwargs=added_cond_kwargs,
            down_block_additional_residuals=down_block_residuals,
            mid_block_additional_residual=mid_block_residual,
            return_dict=False,
        )[0]

        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + float(guidance_scale) * (noise_pred_text - noise_pred_uncond)
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    latents = latents * mask_latents + orig_latents * (1.0 - mask_latents)

    img_t = vae.decode((latents / vae_scale).float(), return_dict=False)[0]
    img_t = (img_t / 2.0 + 0.5).clamp(0.0, 1.0)
    img_np = img_t[0].permute(1, 2, 0).detach().float().cpu().numpy()
    img_np = (img_np * 255.0).round().astype(np.uint8)
    return Image.fromarray(img_np, mode="RGB"), mask_effective_l


@torch.inference_mode()
def _run_prompt_only(
    pipe_img2img: StableDiffusionXLImg2ImgPipeline | StableDiffusionXLControlNetImg2ImgPipeline,
    rgb: Image.Image,
    seed: int,
    strength: float,
    num_inference_steps: int,
    guidance_scale: float,
    device: torch.device,
    use_controlnet: bool = False,
    controlnet_names: Optional[List[str]] = None,
    prepared: Optional[PreparedInputs] = None,
    sdxl_size_kwargs: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Image.Image:
    g = _get_generator(device)
    g.manual_seed(int(seed))
    size_kwargs = _filter_supported_pipe_kwargs(pipe_img2img, dict(sdxl_size_kwargs or {}))

    if use_controlnet:
        if prepared is None or not controlnet_names:
            raise ValueError(
                "Prompt-only con ControlNet richiede prepared inputs e controlnet_names non vuoti."
            )
        control_images: List[Image.Image] = []
        controlnet_conditioning_scale: List[float] = []
        for name in controlnet_names:
            if name == "depth":
                cimg = prepared.depth_work
                cscale = float(CONTROLNET_DEPTH_CONDITIONING_SCALE)
            elif name == "seg":
                cimg = prepared.seg_work
                cscale = float(CONTROLNET_SEG_CONDITIONING_SCALE)
            elif name == "tile":
                cimg = prepared.tile_work
                cscale = float(CONTROLNET_TILE_CONDITIONING_SCALE)
            elif name == "edge":
                cimg = prepared.edge_work
                cscale = float(CONTROLNET_EDGE_CONDITIONING_SCALE)
            else:
                continue
            if cimg.size != rgb.size:
                resample = Image.NEAREST if name in ("seg", "edge") else Image.LANCZOS
                cimg = cimg.resize(rgb.size, resample=resample)
            control_images.append(cimg)
            controlnet_conditioning_scale.append(cscale)

        out = pipe_img2img(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=rgb,
            control_image=control_images if len(control_images) > 1 else control_images[0],
            controlnet_conditioning_scale=(
                controlnet_conditioning_scale
                if len(controlnet_conditioning_scale) > 1
                else controlnet_conditioning_scale[0]
            ),
            strength=float(strength),
            guidance_scale=float(guidance_scale),
            num_inference_steps=int(num_inference_steps),
            generator=g,
            **size_kwargs,
        )
    else:
        out = pipe_img2img(
            prompt=PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=rgb,
            strength=float(strength),
            guidance_scale=float(guidance_scale),
            num_inference_steps=int(num_inference_steps),
            generator=g,
            **size_kwargs,
        )
    return out.images[0]


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    print("=" * 70)
    print("SDXL")
    print("=" * 70)

    if PYTORCH_ALLOC_CONF:
        os.environ["PYTORCH_ALLOC_CONF"] = PYTORCH_ALLOC_CONF
    if PYTORCH_CUDA_ALLOC_CONF:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = PYTORCH_CUDA_ALLOC_CONF

    _maybe_mount_drive()

    project_root, hf_cache_dir = _resolve_roots()
    _ensure_cache_dir_exists(hf_cache_dir)

    dataset_sample_dir = project_root / DATASET_SAMPLE_REL
    runs_root_dir = project_root / RUNS_ROOT_REL

    rgb_path, mask_path = _load_dataset_paths(dataset_sample_dir)
    depth_source_path: Optional[Path] = None
    depth_img: Optional[Image.Image] = None
    if ENABLE_CONTROLNET_DEPTH:
        depth_source_path, depth_img = _load_depth_source(project_root)

    seg_source_path: Optional[Path] = None
    seg_img: Optional[Image.Image] = None
    if ENABLE_CONTROLNET_SEG:
        seg_source_path, seg_img = _load_segmentation_source(project_root)

    edge_source_path: Optional[Path] = None
    edge_img: Optional[Image.Image] = None
    if ENABLE_CONTROLNET_EDGE:
        edge_source_path, edge_img = _load_edge_source(project_root)

    run_dir = _make_run_dir(runs_root_dir)

    inputs_dir = run_dir / "inputs"
    prompt_only_dir = run_dir / "prompt_only"
    masked_inpaint_dir = run_dir / "masked_inpaint"
    debug_dir = run_dir / "debug"

    _safe_mkdir(inputs_dir)
    if ENABLE_PROMPT_ONLY:
        _safe_mkdir(prompt_only_dir)
    _safe_mkdir(masked_inpaint_dir)
    _safe_mkdir(debug_dir)

    _copy_file(rgb_path, inputs_dir / RGB_FILENAME)
    _copy_file(mask_path, inputs_dir / EDIT_MASK_FILENAME)
    if depth_source_path is not None and depth_source_path.exists():
        _copy_file(depth_source_path, inputs_dir / depth_source_path.name)
    if seg_source_path is not None and seg_source_path.exists():
        _copy_file(seg_source_path, inputs_dir / seg_source_path.name)
    if seg_img is not None:
        seg_img.save(inputs_dir / "seg_control_map.png")
        seg_img.save(debug_dir / "seg_control_map.png")
    if edge_source_path is not None and edge_source_path.exists():
        _copy_file(edge_source_path, inputs_dir / edge_source_path.name)

    prepared = _prepare_inputs(
        rgb_path, mask_path, depth_img=depth_img, seg_img=seg_img, edge_img=edge_img
    )
    sdxl_size_kwargs = _build_sdxl_size_kwargs(
        raw_image=prepared.rgb_orig,
        work_image=prepared.rgb_work,
        sdxl_time_ids_mode=SDXL_TIME_IDS_MODE,
    )

    prepared.rgb_work.save(debug_dir / "rgb_work.png")
    prepared.mask_work.save(debug_dir / "mask_work.png")
    if ENABLE_CONTROLNET_DEPTH:
        prepared.depth_work.save(debug_dir / "depth_control_work.png")
    if ENABLE_CONTROLNET_SEG:
        prepared.seg_work.save(debug_dir / "seg_control_work.png")
    if ENABLE_CONTROLNET_TILE:
        prepared.tile_work.save(debug_dir / "tile_control_work.png")
    if ENABLE_CONTROLNET_EDGE:
        prepared.edge_work.save(debug_dir / "edge_control_work.png")

    device, dtype = _get_device_and_dtype()
    prompt_target_rgb, prompt_target_source = _resolve_prompt_target_rgb(PROMPT)

    manifest = {
        "created_at": _now_iso(),
        "runtime_mode": str(RUNTIME_MODE),
        "project_root": str(project_root),
        "dataset_sample_dir": str(dataset_sample_dir),
        "rgb_path": str(rgb_path),
        "mask_path": str(mask_path),
        "hf_cache_dir": str(hf_cache_dir) if hf_cache_dir is not None else None,
        "orig_size": {"w": prepared.orig_size[0], "h": prepared.orig_size[1]},
        "work_size": {"w": prepared.work_size[0], "h": prepared.work_size[1]},
        "device": str(device),
        "dtype": str(dtype),
        "models": {
            "sdxl_base": SDXL_BASE_ID,
            "sdxl_inpaint": SDXL_INPAINT_ID,
            "controlnet_depth": CONTROLNET_DEPTH_ID,
            "controlnet_seg": CONTROLNET_SEG_ID,
            "controlnet_tile": CONTROLNET_TILE_ID,
            "controlnet_canny": CONTROLNET_CANNY_ID,
        },
        "controlnet_enabled": {
            "depth": bool(ENABLE_CONTROLNET_DEPTH),
            "seg": bool(ENABLE_CONTROLNET_SEG),
            "tile": bool(ENABLE_CONTROLNET_TILE),
            "edge": bool(ENABLE_CONTROLNET_EDGE),
        },
        "controlnet_scales": {
            "depth": float(CONTROLNET_DEPTH_CONDITIONING_SCALE),
            "seg": float(CONTROLNET_SEG_CONDITIONING_SCALE),
            "tile": float(CONTROLNET_TILE_CONDITIONING_SCALE),
            "edge": float(CONTROLNET_EDGE_CONDITIONING_SCALE),
        },
        "depth_source_path": str(depth_source_path) if depth_source_path is not None else None,
        "seg_source_path": str(seg_source_path) if seg_source_path is not None else None,
        "edge_source_path": str(edge_source_path) if edge_source_path is not None else None,
        "safety_checker_disabled": bool(DISABLE_SAFETY_CHECKER),
        "prompt": PROMPT,
        "negative_prompt": NEGATIVE_PROMPT,
        "mask_diagnostics": {
            "binarize_threshold": int(MASK_BINARIZE_THRESHOLD),
            "coverage_min": float(MASK_COVERAGE_MIN),
            "coverage_max": float(MASK_COVERAGE_MAX),
            "work_mask_coverage": float(_mask_coverage(prepared.mask_work)),
            "hard_mask_latents": bool(HARD_MASK_LATENTS),
            "hard_mask_threshold": float(HARD_MASK_THRESHOLD),
            "output_composite_edge_blur_px": int(OUTPUT_COMPOSITE_EDGE_BLUR_PX),
        },
        "sdxl_runtime": {
            "sdxl_time_ids_mode": str(SDXL_TIME_IDS_MODE),
            "sdxl_size_kwargs_requested": sdxl_size_kwargs,
        },
        "protocol": {
            "num_images_per_condition": int(NUM_IMAGES_PER_CONDITION),
            "seed_start": int(SEED_START),
            "use_same_seeds_across_conditions": bool(USE_SAME_SEEDS_ACROSS_CONDITIONS),
            "condition_selection": {
                "num_active_conditions": int(len(CONDITIONS)),
            },
            "conditions": [
                {
                    "prompt_target_rgb": (
                        list(prompt_target_rgb)
                        if prompt_target_rgb is not None
                        else None
                    ),
                    "prompt_target_source": prompt_target_source,
                    "name": c.name,
                    "condition_group": _condition_group(c),
                    "uses_original_croma": bool(_uses_original_croma(c)),
                    "num_inference_steps": int(c.num_inference_steps),
                    "scheduler_name": str(c.scheduler_name),
                    "prompt_only_strength": float(c.prompt_only_strength),
                    "prompt_only_guidance_scale": float(c.prompt_only_guidance_scale),
                    "masked_inpaint_strength": float(c.masked_inpaint_strength),
                    "masked_inpaint_guidance_scale": float(c.masked_inpaint_guidance_scale),
                    "inpaint_masked_content": str(c.inpaint_masked_content),
                    "mask_blur_px": int(c.mask_blur_px),
                    "inpaint_padding_px": int(c.inpaint_padding_px),
                }
                for c in CONDITIONS
            ],
        },
    }
    _write_json(run_dir / "run_manifest.json", manifest)

    if ENABLE_PROMPT_ONLY:
        print("\n" + "=" * 70)
        print("FASE A: PROMPT ONLY (per condizione)")
        print("=" * 70)

        po_idx = 0
        use_controlnet_prompt_only = bool(
            ENABLE_CONTROLNET_DEPTH or ENABLE_CONTROLNET_SEG or ENABLE_CONTROLNET_TILE or ENABLE_CONTROLNET_EDGE
        )
        for k, cond in enumerate(CONDITIONS):
            print(f"\nCondizione {k:02d}: {cond.name} [{_condition_group(cond)}]")
            controlnet_names_po: List[str] = []
            if use_controlnet_prompt_only:
                pipe_img2img, controlnet_names_po = _load_controlnet_img2img_pipeline(
                    device, dtype, hf_cache_dir, scheduler_name=cond.scheduler_name
                )
            else:
                pipe_img2img = _load_img2img_pipeline(device, dtype, hf_cache_dir, scheduler_name=cond.scheduler_name)

            for i in range(NUM_IMAGES_PER_CONDITION):
                seed = _seed_for(k, i)

                img_po = _run_prompt_only(
                    pipe_img2img=pipe_img2img,
                    rgb=prepared.rgb_work,
                    seed=seed,
                    strength=float(cond.prompt_only_strength),
                    num_inference_steps=int(cond.num_inference_steps),
                    guidance_scale=float(cond.prompt_only_guidance_scale),
                    device=device,
                    use_controlnet=use_controlnet_prompt_only,
                    controlnet_names=controlnet_names_po,
                    prepared=prepared,
                    sdxl_size_kwargs=sdxl_size_kwargs,
                )

                img_po = _restore_original_resolution_if_needed(img_po, prepared.orig_size)

                out_name = (
                    f"po_{po_idx:03d}_cond{cond.name}_seed{seed}_"
                    f"s{cond.prompt_only_strength:.2f}_g{cond.prompt_only_guidance_scale:.2f}_n{cond.num_inference_steps}.png"
                )
                img_po.save(prompt_only_dir / out_name)
                po_idx += 1

            del pipe_img2img
            if SEQUENTIAL_PIPELINE_EXECUTION:
                _cleanup_cuda()

    print("\n" + "=" * 70)
    print("FASE B: MASKED INPAINT (per condizione)")
    print("=" * 70)

    mi_idx = 0
    for k, cond in enumerate(CONDITIONS):
        print(f"\nCondizione {k:02d}: {cond.name} [{_condition_group(cond)}]")
        use_controlnet = bool(
            ENABLE_CONTROLNET_DEPTH or ENABLE_CONTROLNET_SEG or ENABLE_CONTROLNET_TILE or ENABLE_CONTROLNET_EDGE
        )
        controlnet_names: List[str] = []
        if use_controlnet:
            pipe_inpaint, controlnet_names = _load_controlnet_inpaint_pipeline(
                device, dtype, hf_cache_dir, scheduler_name=cond.scheduler_name
            )
        else:
            pipe_inpaint = _load_inpaint_pipeline(device, dtype, hf_cache_dir, scheduler_name=cond.scheduler_name)

        for i in range(NUM_IMAGES_PER_CONDITION):
            seed = _seed_for(k, i)
            mask_work_selected = prepared.mask_work
            mask_orig_selected = prepared.mask_orig

            img_mi, mask_effective_l = _run_masked_inpaint_a1111_like(
                pipe=pipe_inpaint,
                rgb=prepared.rgb_work,
                mask=mask_work_selected,
                seed=seed,
                strength=float(cond.masked_inpaint_strength),
                num_inference_steps=int(cond.num_inference_steps),
                guidance_scale=float(cond.masked_inpaint_guidance_scale),
                device=device,
                cond=cond,
                use_controlnet=use_controlnet,
                controlnet_names=controlnet_names,
                prepared=prepared,
                sdxl_size_kwargs=sdxl_size_kwargs,
            )

            img_mi = _restore_original_resolution_if_needed(img_mi, prepared.orig_size)
            if ENABLE_OUTPUT_DENOISE_BLUR:
                img_mi = img_mi.filter(ImageFilter.GaussianBlur(radius=float(OUTPUT_DENOISE_BLUR_RADIUS)))
            img_mi = _hard_composite_with_mask(
                base_rgb=prepared.rgb_orig,
                edited_rgb=img_mi,
                mask_l=mask_orig_selected,
            )

            out_name = (
                f"mi_{mi_idx:03d}_cond{cond.name}_seed{seed}_"
                f"s{cond.masked_inpaint_strength:.2f}_g{cond.masked_inpaint_guidance_scale:.2f}_n{cond.num_inference_steps}.png"
            )
            img_mi.save(masked_inpaint_dir / out_name)

            if SAVE_MASK_DEBUG_VARIANTS:
                mask_name = f"mask_effective_{mi_idx:03d}_cond{cond.name}_seed{seed}.png"
                mask_effective_l.save(debug_dir / mask_name)
                mask_sel_name = f"mask_selected_{mi_idx:03d}_cond{cond.name}_seed{seed}.png"
                mask_work_selected.save(debug_dir / mask_sel_name)

            mi_idx += 1

        del pipe_inpaint
        if SEQUENTIAL_PIPELINE_EXECUTION:
            _cleanup_cuda()

    print("\n" + "=" * 70)
    print("COMPLETATO")
    print("=" * 70)
    print(f"Output: {run_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n" + "=" * 70)
        print("ERRORE")
        print("=" * 70)
        print(f"Tipo errore: {type(e).__name__}")
        print(f"Messaggio: {str(e)}")
        print("\nTraceback completo:")
        print(traceback.format_exc())
        print("=" * 70)
        raise



