
"""
Script per Benchmark SDXL"
==================================================================

- Modalità `original_croma` con colore desunto dal prompt.

COLAB: L4 GPU
"""

from __future__ import annotations

# Technical note
# - Hugging Face standard sections: diffusers-native LoRA loading path and scheduler/pipeline usage.
# - Project custom sections: prompt-alignment logic, custom benchmark protocol, optional experimental original_croma ablation.
# - Legacy fallback sections: optional .pt PEFT load kept as legacy_pt_unet_only and never treated as equivalent to standard multi-component load.

# =============================================================================
# IMPORTS
# =============================================================================

import inspect
import json
import os
import re
import shutil
import time
import traceback
import colorsys
import unicodedata
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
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
from peft import LoraConfig
from peft.utils.save_and_load import set_peft_model_state_dict
try:
    from safetensors.torch import load_file as safetensors_load_file
except Exception:
    safetensors_load_file = None

# Path assoluto al dizionario colori condiviso.
COLOR_DICTIONARY_PATH = (
    Path(__file__).resolve().parent / "colors_dictionary" / "colors_dictionary_300.json"
)


def _image_from_array_l(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.asarray(arr, dtype=np.uint8))


def _image_from_array_rgb(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.asarray(arr, dtype=np.uint8))


def _image_from_array_hsv(arr: np.ndarray) -> Image.Image:
    hsv = np.asarray(arr, dtype=np.uint8)
    return Image.merge("HSV", tuple(_image_from_array_l(hsv[:, :, idx]) for idx in range(3)))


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
    DATASET_SAMPLE_REL, RUNS_ROOT_REL_07B as RUNS_ROOT_REL,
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

# ENABLE_LORA
# Se True, attiva una LoRA SDXL addestrata per wall repaint localizzato.
ENABLE_LORA = True

# REQUIRE_LORA_META_TRAIN_SIZE
# Se True, il runtime richiede il meta.json del checkpoint per recuperare la
# train resolution reale e gli altri metadati di training.
REQUIRE_LORA_META_TRAIN_SIZE = True

# LORA_WEIGHTS_DIR_REL
# Directory relativa al project root che contiene i checkpoint LoRA SDXL.
LORA_WEIGHTS_DIR_REL = Path("output/lora/lora_inpaint_sdxl_wall_color300")

# LORA_WEIGHT_NAME_OVERRIDE
# Checkpoint selezionato: migliore risultato quantitativo nel benchmark multi-checkpoint.
LORA_WEIGHT_NAME_OVERRIDE = "lora_step001500.safetensors"
LORA_COMPONENTS_STANDARD_SDXL = ["unet", "text_encoder", "text_encoder_2"]
LORA_COMPONENTS_LEGACY_UNET_ONLY = ["unet"]
STRICT_LEGACY_PT_COMPONENT_MATCH = False

# LORA_SCALE
# Intensita inferenziale della LoRA passata via cross_attention_kwargs.
LORA_SCALE = 0.9 #0.90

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
# Il ControlNet segmentation ADE20K non era presente durante il training LoRA.
# La sua attivazione durante l'inferenza introduce un segnale di condizionamento
# conflittuale con la distribuzione appresa dall'adattatore; per questo
# viene mantenuto disabilitato in tutte le fasi del benchmark.
ENABLE_CONTROLNET_SEG = False

# ENABLE_CONTROLNET_TILE
# Se True, abilita ControlNet Tile in prompt-only e masked inpaint.
ENABLE_CONTROLNET_TILE = True

# ENABLE_CONTROLNET_EDGE
# Se True, abilita ControlNet Canny Edge in prompt-only e masked inpaint.
ENABLE_CONTROLNET_EDGE = False

# STAGE-SPECIFIC CONTROLNET SWITCHES
# Il prompt-only usa conditioning globale sull'intera scena.
# Nel masked inpaint di repaint cromatico, la segmentation deve avere valori molti bassi tendenti a 0

ENABLE_CONTROLNET_DEPTH_PROMPT_ONLY = ENABLE_CONTROLNET_DEPTH
ENABLE_CONTROLNET_SEG_PROMPT_ONLY = ENABLE_CONTROLNET_SEG
ENABLE_CONTROLNET_TILE_PROMPT_ONLY = ENABLE_CONTROLNET_TILE
ENABLE_CONTROLNET_EDGE_PROMPT_ONLY = ENABLE_CONTROLNET_EDGE

ENABLE_CONTROLNET_DEPTH_MASKED_INPAINT = ENABLE_CONTROLNET_DEPTH
ENABLE_CONTROLNET_SEG_MASKED_INPAINT = ENABLE_CONTROLNET_SEG
ENABLE_CONTROLNET_TILE_MASKED_INPAINT = ENABLE_CONTROLNET_TILE
ENABLE_CONTROLNET_EDGE_MASKED_INPAINT = ENABLE_CONTROLNET_EDGE

# CONTROLNET_DEPTH_CONDITIONING_SCALE
CONTROLNET_DEPTH_CONDITIONING_SCALE = 0.50 #0.10

# CONTROLNET_SEG_CONDITIONING_SCALE
CONTROLNET_SEG_CONDITIONING_SCALE = 0.30

# CONTROLNET_TILE_CONDITIONING_SCALE
CONTROLNET_TILE_CONDITIONING_SCALE = 0.15

# CONTROLNET_EDGE_CONDITIONING_SCALE
CONTROLNET_EDGE_CONDITIONING_SCALE = 0.15

# ZDEPTH normalizzazione robusta
ZDEPTH_CLIP_LOW_PCT = 2.0
ZDEPTH_CLIP_HIGH_PCT = 98.0
ZDEPTH_INVERT = False
ZDEPTH_CHANNEL_CANDIDATES = ["Z", "Depth", "R", "G", "B"]

LORA_TRIGGER_TOKEN = "pwarchviz"
LORA_STRUCTURED_PROMPT_PREFIX = "pwarchviz, interior_render, edit_wall, repaint"
LORA_PROMPT_ALIGNMENT_ENABLED = True
LORA_DATASET_METADATA_REL = Path("input/dataset_lora_vray_wall_color300/metadata.jsonl")
LORA_DATASET_TXT_DIR_REL = Path("input/dataset_lora_vray_wall_color300")

# LORA_PROMPT_MODE
# Valori ammessi:
# - "structured_only"
# - "structured_then_natural"
# - "natural_then_structured"
# - "natural_only"
#
# "structured_then_natural" attiva i token appresi dal text encoder LoRA sul
# vocabolario di training (pwarchviz, interior_render, edit_wall, repaint,
# wall_color_<slug>); il prompt naturale fornisce il contesto visivo per
# il text encoder base. La combinazione garantisce l'attivazione dell'adattatore
# preservando la semantica dell'edit.
LORA_PROMPT_MODE = "structured_then_natural" #structured_then_natural

# LORA_PROMPT_2_IS_NATURAL_ONLY
# Controlla come i due text encoder SDXL ricevono il prompt a inferenza.
# Durante il training LoRA (10a) entrambi gli encoder ricevono solo il prompt
# strutturato short-form (pwarchviz, interior_render, edit_wall, repaint,
# wall_color_<slug>) e nient'altro.
#
# Quando True (raccomandato):
#   - encoder 1 (prompt=) riceve solo il prompt strutturato LoRA, allineato
#     esattamente alla distribuzione di training.
#   - encoder 2 (prompt_2=) riceve solo il prompt naturale grezzo, fornendo
#     contesto semantico al pooled conditioning globale senza duplicare i
#     token LoRA nel secondo encoder.
#   - LORA_PROMPT_MODE non ha effetto; le modalita' di concatenazione vengono
#     ignorate. Se l'allineamento fallisce entrambi gli encoder ricevono il
#     prompt naturale come fallback.
# Quando False:
#   - Entrambi gli encoder ricevono lo stesso prompt determinato da
#     LORA_PROMPT_MODE. prompt_2 non viene impostato esplicitamente;
#     Diffusers copia automaticamente prompt in prompt_2.
# Default True perche' corrisponde piu' fedelmente alla distribuzione di training.
LORA_PROMPT_2_IS_NATURAL_ONLY = False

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
# Se True, applica il resize solo se la long side originale e inferiore al target.
SDXL_RESIZE_ONLY_UPSCALE = True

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
# Utile per ridurre seam/bordi segmentati.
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
ORIGINAL_CHROMA_HINT_STRENGTH = 0.50 #0.75

# ORIGINAL_CHROMA_LATENT_BLEND
# Blend in pixel-space tra originale e chroma-hint usato per costruire l'input inpaint.
# 0.0 = solo originale, 1.0 = solo chroma-hint.
ORIGINAL_CHROMA_LATENT_BLEND = 0.50 #0.65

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
    letterbox_tf: Optional[Dict[str, int]]



@dataclass(frozen=True)
class LoraRuntimeInfo:
    enabled: bool
    weights_dir: Optional[Path]
    weight_name: Optional[str]
    weight_path: Optional[Path]
    meta_path: Optional[Path]
    metadata: Dict[str, object]
    train_size: Optional[Tuple[int, int]]
    train_size_source: str
    sdxl_time_ids_mode: str


_ACTIVE_LORA_RUNTIME = LoraRuntimeInfo(
    enabled=False,
    weights_dir=None,
    weight_name=None,
    weight_path=None,
    meta_path=None,
    metadata={},
    train_size=None,
    train_size_source="lora_disabled",
    sdxl_time_ids_mode="train",
)
_ACTIVE_SDXL_SIZE_KWARGS: Dict[str, Tuple[int, int]] = {}
_DEFAULT_LORA_TARGET_MODULES_UNET = ["to_q", "to_k", "to_v", "to_out.0"]
_DEFAULT_LORA_TARGET_MODULES_TEXT_ENCODER = ["q_proj", "k_proj", "v_proj", "out_proj"]
_DEFAULT_LORA_TARGET_MODULES_TEXT_ENCODER_2 = ["q_proj", "k_proj", "v_proj", "out_proj"]
_DEFAULT_LORA_TARGET_MODULES = list(_DEFAULT_LORA_TARGET_MODULES_UNET)
_LORA_LOAD_REPORTS: List[Dict[str, object]] = []


def _normalize_prompt_text_for_merge(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text).strip())
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    return cleaned.strip(" ,")


def _normalize_color_phrase(text: str) -> str:
    s = re.sub(r"[_\-]+", " ", str(text).lower())
    return re.sub(r"\s+", " ", s).strip()


def _compact_color_phrase(text: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(text).lower())


def _safe_slug_dataset_consistent(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower().strip()
    text = text.replace("-", "_")
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^a-z0-9_]", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _extract_wall_color_token(text: str) -> Optional[str]:
    m = re.search(r"\b(wall_color_[a-z0-9_]+)\b", str(text).lower())
    if not m:
        return None
    return str(m.group(1))


def _build_wall_color_token_from_color_name(color_name: str) -> Optional[str]:
    slug = _safe_slug_dataset_consistent(color_name)
    if not slug:
        return None
    return f"wall_color_{slug}"


def _extract_named_color_from_prompt_for_lora(prompt_text: str) -> Optional[str]:
    text_l = str(prompt_text).lower()
    text_norm = _normalize_color_phrase(text_l)
    text_compact = _compact_color_phrase(text_l)
    for name in NAMED_COLOR_KEYS_SORTED:
        if name in text_l:
            return name
        name_norm = _normalize_color_phrase(name)
        if name_norm and name_norm in text_norm:
            return name
        name_compact = _compact_color_phrase(name)
        if name_compact and name_compact in text_compact:
            return name
    return None


def _build_lora_color_map_from_dataset(project_root: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    metadata_path = project_root / LORA_DATASET_METADATA_REL
    txt_dir = project_root / LORA_DATASET_TXT_DIR_REL

    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                token = _extract_wall_color_token(str(row.get("text", "")))
                if not token:
                    continue
                phrase = token.replace("wall_color_", "")
                phrase_norm = _normalize_color_phrase(phrase)
                if phrase_norm:
                    out[phrase_norm] = token

    if not out and txt_dir.exists():
        for p in sorted(txt_dir.glob("*.txt")):
            try:
                txt = p.read_text(encoding="utf-8")
            except Exception:
                continue
            token = _extract_wall_color_token(txt)
            if not token:
                continue
            phrase = token.replace("wall_color_", "")
            phrase_norm = _normalize_color_phrase(phrase)
            if phrase_norm:
                out[phrase_norm] = token

    return out


def _align_prompt_to_lora_vocabulary(prompt_text: str) -> str:
    """
    Allinea un prompt libero ai token strutturati usati nel training LoRA.
    Se non trova una keyword colore, ritorna il prompt originale.
    """
    raw = str(prompt_text).strip()
    if not raw:
        return raw
    lower = raw.lower()
    if "wall_color_" in lower:
        return raw

    # Primary alignment source: full colors dictionary with dataset-consistent slugging.
    detected_color_name = _extract_named_color_from_prompt_for_lora(raw)
    if detected_color_name:
        token_from_dict = _build_wall_color_token_from_color_name(detected_color_name)
        if token_from_dict:
            return f"{LORA_STRUCTURED_PROMPT_PREFIX}, {token_from_dict}"

    norm = _normalize_color_phrase(lower)

    # Fallback: dataset-derived token scan.
    project_root_runtime, _ = _resolve_roots()
    merged_map = _build_lora_color_map_from_dataset(project_root_runtime)
    norm_compact = _compact_color_phrase(lower)

    for key_norm in sorted(merged_map.keys(), key=len, reverse=True):
        if key_norm and (key_norm in norm or _compact_color_phrase(key_norm) in norm_compact):
            token = str(merged_map[key_norm]).strip()
            if token:
                return f"{LORA_STRUCTURED_PROMPT_PREFIX}, {token}"

    print(
        f"[Prompt] WARNING [_align_prompt_to_lora_vocabulary]: "
        f"no LoRA color token found for prompt={raw!r}. "
        "Neither the color dictionary nor the dataset fallback matched any token. "
        "Returning raw prompt."
    )
    return raw


def _build_effective_prompt_components(prompt_text: str) -> Dict[str, object]:
    _VALID_MODES = {"structured_only", "structured_then_natural", "natural_then_structured", "natural_only"}
    if LORA_PROMPT_MODE not in _VALID_MODES:
        raise ValueError(
            f"LORA_PROMPT_MODE non valido: {LORA_PROMPT_MODE!r}. "
            f"Valori ammessi: {sorted(_VALID_MODES)}"
        )

    prompt_raw = _normalize_prompt_text_for_merge(prompt_text)
    prompt_structured_lora = ""
    prompt_alignment_found = False

    # Attempt alignment when LORA_PROMPT_2_IS_NATURAL_ONLY requires a structured
    # prompt_effective_final regardless of LORA_PROMPT_MODE, or when the configured
    # mode itself uses structured tokens.
    _needs_alignment = (
        LORA_PROMPT_2_IS_NATURAL_ONLY or LORA_PROMPT_MODE != "natural_only"
    )
    if ENABLE_LORA and LORA_PROMPT_ALIGNMENT_ENABLED and _needs_alignment:
        aligned = _normalize_prompt_text_for_merge(_align_prompt_to_lora_vocabulary(prompt_raw))
        if aligned and _extract_wall_color_token(aligned.lower()):
            prompt_structured_lora = aligned
            prompt_alignment_found = True

    prompt_mode_effective = str(LORA_PROMPT_MODE)
    prompt_effective_final: str
    prompt_2_effective: str

    if LORA_PROMPT_2_IS_NATURAL_ONLY:
        # LORA_PROMPT_MODE is bypassed entirely.
        # encoder 1 (prompt=)   <- structured LoRA prompt only  (training distribution)
        # encoder 2 (prompt_2=) <- natural prompt only          (semantic context)
        if prompt_alignment_found:
            prompt_effective_final = prompt_structured_lora
            prompt_2_effective = prompt_raw
            prompt_mode_effective = "structured_only_with_natural_prompt_2"
        else:
            print(
                f"[Prompt] WARNING: structured prompt could not be built for "
                f"prompt_raw={prompt_raw!r}. "
                "LORA_PROMPT_2_IS_NATURAL_ONLY=True but alignment failed; "
                "both encoders will receive the natural prompt."
            )
            prompt_effective_final = prompt_raw
            prompt_2_effective = ""
            prompt_mode_effective = "natural_only"
    else:
        # LORA_PROMPT_MODE governs the concatenation; prompt_2 is not set
        # explicitly and Diffusers copies prompt to prompt_2 by default.
        prompt_2_effective = ""
        if LORA_PROMPT_MODE == "structured_only":
            if prompt_alignment_found:
                prompt_effective_final = prompt_structured_lora
            else:
                print(
                    f"[Prompt] WARNING: structured prompt could not be built for "
                    f"prompt_raw={prompt_raw!r}. "
                    "Effective mode degraded to natural fallback."
                )
                prompt_effective_final = prompt_raw
                prompt_mode_effective = "natural_only"
        elif LORA_PROMPT_MODE == "structured_then_natural":
            if not prompt_alignment_found:
                print(
                    f"[Prompt] WARNING: structured prompt could not be built for "
                    f"prompt_raw={prompt_raw!r}. "
                    "Effective mode degraded to natural fallback."
                )
            prompt_effective_final = ", ".join([x for x in [prompt_structured_lora, prompt_raw] if x])
        elif LORA_PROMPT_MODE == "natural_then_structured":
            if not prompt_alignment_found:
                print(
                    f"[Prompt] WARNING: structured prompt could not be built for "
                    f"prompt_raw={prompt_raw!r}. "
                    "Effective mode degraded to natural fallback."
                )
            prompt_effective_final = ", ".join([x for x in [prompt_raw, prompt_structured_lora] if x])
        else:  # natural_only
            prompt_effective_final = prompt_raw

    return {
        "prompt_raw": prompt_raw,
        "prompt_structured_lora": _normalize_prompt_text_for_merge(prompt_structured_lora),
        "prompt_effective_final": _normalize_prompt_text_for_merge(prompt_effective_final),
        "prompt_mode_effective": prompt_mode_effective,
        "prompt_alignment_found": prompt_alignment_found,
        "prompt_2_effective": prompt_2_effective,
    }


def _normalize_sdxl_time_ids_mode(meta: Dict[str, object]) -> str:
    mode = str(meta.get("sdxl_time_ids_mode", "train")).strip().lower()
    if mode not in {"train", "raw"}:
        return "train"
    return mode


def _int_from_meta(meta: Dict[str, object], *keys: str) -> int:
    for key in keys:
        value = meta.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except Exception:
            continue
    return 0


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


def _resolve_lora_location(project_root: Path) -> Tuple[Path, str]:
    lora_dir = project_root / LORA_WEIGHTS_DIR_REL
    if not lora_dir.exists():
        raise FileNotFoundError(f"Cartella LoRA non trovata: {lora_dir}")
    weight_path = lora_dir / LORA_WEIGHT_NAME_OVERRIDE
    if not weight_path.is_file():
        raise FileNotFoundError(f"Checkpoint LoRA non trovato: {weight_path}")
    return weight_path.parent, weight_path.name


def _load_lora_runtime_info(project_root: Path) -> LoraRuntimeInfo:
    if not ENABLE_LORA:
        return _ACTIVE_LORA_RUNTIME
    weights_dir, weight_name = _resolve_lora_location(project_root)
    weight_path = weights_dir / weight_name
    meta_path = weight_path.with_suffix(".meta.json")
    if not meta_path.exists() and REQUIRE_LORA_META_TRAIN_SIZE:
        raise FileNotFoundError(f"Meta LoRA obbligatorio non trovato: {meta_path}")
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    train_w = _int_from_meta(metadata, "train_width", "TRAIN_WIDTH")
    train_h = _int_from_meta(metadata, "train_height", "TRAIN_HEIGHT")
    train_size = None
    train_size_source = "orig_snapped"
    if train_w > 0 and train_h > 0:
        train_size = (_round_up_to_multiple_of_8(train_w), _round_up_to_multiple_of_8(train_h))
        train_size_source = "lora_meta"
    return LoraRuntimeInfo(
        enabled=True,
        weights_dir=weights_dir,
        weight_name=weight_name,
        weight_path=weight_path,
        meta_path=meta_path if meta_path.exists() else None,
        metadata=metadata,
        train_size=train_size,
        train_size_source=train_size_source,
        sdxl_time_ids_mode=_normalize_sdxl_time_ids_mode(metadata),
    )


def _infer_rank_from_pt_state(state: Dict[str, torch.Tensor], default_rank: int = 16) -> int:
    for key, value in state.items():
        key_l = str(key).lower()
        if not isinstance(value, torch.Tensor) or value.ndim < 2:
            continue
        if "lora_a" in key_l or ".down." in key_l:
            return int(value.shape[0])
    return int(default_rank)


def _has_active_lora(module) -> bool:
    if module is None:
        return False
    try:
        if getattr(module, "peft_config", None):
            return True
    except Exception:
        pass
    try:
        for name, _param in module.named_parameters():
            if "lora_" in str(name).lower():
                return True
    except Exception:
        pass
    return False


def _collect_loaded_lora_components_sdxl(pipe) -> List[str]:
    loaded: List[str] = []
    if _has_active_lora(getattr(pipe, "unet", None)):
        loaded.append("unet")
    if _has_active_lora(getattr(pipe, "text_encoder", None)):
        loaded.append("text_encoder")
    if _has_active_lora(getattr(pipe, "text_encoder_2", None)):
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
    print(f"[LoRA] warning: {msg}")


def _target_modules_from_meta(meta: Dict[str, object], key: str, default_modules: List[str]) -> List[str]:
    modules = _list_from_meta(meta, key)
    if not modules and key == "lora_target_modules_unet":
        modules = _list_from_meta(meta, "lora_target_modules")
    return modules or list(default_modules)


def _load_lora_state_dict(path: Path) -> Dict[str, torch.Tensor]:
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        if safetensors_load_file is None:
            raise RuntimeError(
                "safetensors loader unavailable while trying legacy PEFT fallback. "
                "Install safetensors or use a standard diffusers-compatible checkpoint."
            )
        raw_state = safetensors_load_file(str(path), device="cpu")
    else:
        raw_state = torch.load(path, map_location="cpu")
    if not isinstance(raw_state, dict):
        raise RuntimeError(f"Checkpoint LoRA non valido: {path}")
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
    # This helper maps legacy LoRA suffix variants to canonical PEFT key naming.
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
            unet_state[normalized_key] = value
    if normalized_count > 0:
        print(f"[LoRA] info: normalized legacy LoRA keys for fallback: converted={normalized_count} total={len(state)}")
    return unet_state, text_encoder_state, text_encoder_2_state


def _normalize_state_adapter_suffix_style(
    state: Dict[str, torch.Tensor], include_adapter_name: bool
) -> Dict[str, torch.Tensor]:
    # This helper keeps fallback compatible across PEFT variants that differ on ".default" key suffixes.
    normalized_state: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        normalized_key = str(key)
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
    # This helper retries with alternate adapter suffix styles when PEFT key expectations differ by version.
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
                print(f"[LoRA] info: legacy fallback PEFT key mode selected for {component_name}: {mode_name}")
            return
        missing = [k for k in getattr(incompatible, "missing_keys", []) if "lora" in str(k).lower()]
        unexpected = [k for k in getattr(incompatible, "unexpected_keys", []) if "lora" in str(k).lower()]
        if not missing and not unexpected:
            if idx > 0:
                print(f"[LoRA] info: legacy fallback PEFT key mode selected for {component_name}: {mode_name}")
            return
        last_missing = missing
        last_unexpected = unexpected

    raise RuntimeError(
        f"Mismatch LoRA legacy PEFT fallback ({component_name}): "
        f"mode={last_mode} missing={len(last_missing)} unexpected={len(last_unexpected)} "
        f"first_missing={last_missing[:3]} first_unexpected={last_unexpected[:3]}"
    )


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
    cfg = LoraConfig(
        r=int(rank),
        lora_alpha=int(alpha),
        target_modules=list(target_modules),
        init_lora_weights=False,
    )
    module.add_adapter(cfg)
    _load_peft_state_with_compat(module, state, component_name)


def _apply_lora_legacy_state_dict_to_pipe(pipe, weight_path: Path, meta: Dict[str, object]) -> Dict[str, object]:
    state = _load_lora_state_dict(weight_path)
    if not state:
        raise RuntimeError(f"Checkpoint LoRA vuoto: {weight_path}")
    rank = _int_from_meta(meta, "lora_rank") or _infer_rank_from_pt_state(state, default_rank=16)
    alpha = _int_from_meta(meta, "lora_alpha") or rank

    unet_state, text_encoder_state, text_encoder_2_state = _split_legacy_state_by_component(state)
    unet_target_modules = _target_modules_from_meta(meta, "lora_target_modules_unet", _DEFAULT_LORA_TARGET_MODULES_UNET)
    text_encoder_target_modules = _target_modules_from_meta(
        meta, "lora_target_modules_text_encoder", _DEFAULT_LORA_TARGET_MODULES_TEXT_ENCODER
    )
    text_encoder_2_target_modules = _target_modules_from_meta(
        meta, "lora_target_modules_text_encoder_2", _DEFAULT_LORA_TARGET_MODULES_TEXT_ENCODER_2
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

    expected_default = (
        list(LORA_COMPONENTS_STANDARD_SDXL)
        if (text_encoder_state or text_encoder_2_state)
        else list(LORA_COMPONENTS_LEGACY_UNET_ONLY)
    )
    declared_components = _components_from_meta(meta, expected_default)
    format_mode = (
        "legacy_peft_state_dict_fallback_multi_component"
        if (text_encoder_state or text_encoder_2_state)
        else "legacy_pt_unet_only"
    )
    print(
        "[LoRA] warning: fallback PEFT state-dict loader attivato per checkpoint non pienamente "
        f"compatibile con load_lora_weights ({weight_path.name})."
    )
    return {
        "format_mode": format_mode,
        "load_mode": "legacy_peft_state_dict_fallback",
        "expected_components": declared_components,
        "declared_components": declared_components,
    }


def _apply_lora_pt_to_unet(unet, pt_path: Path, meta: Dict[str, object]) -> None:
    state = torch.load(pt_path, map_location="cpu")
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint LoRA .pt non valido: {pt_path}")
    rank = _int_from_meta(meta, "lora_rank") or _infer_rank_from_pt_state(state, default_rank=16)
    alpha = _int_from_meta(meta, "lora_alpha") or rank
    target_modules = _list_from_meta(meta, "lora_target_modules") or list(_DEFAULT_LORA_TARGET_MODULES)
    lora_cfg = LoraConfig(r=int(rank), lora_alpha=int(alpha), target_modules=list(target_modules), init_lora_weights=False)
    unet.add_adapter(lora_cfg)
    try:
        incompatible = set_peft_model_state_dict(unet, state, adapter_name="default")
    except TypeError:
        incompatible = set_peft_model_state_dict(unet, state)
    if incompatible is not None:
        missing = [k for k in getattr(incompatible, "missing_keys", []) if "lora" in str(k).lower()]
        unexpected = [k for k in getattr(incompatible, "unexpected_keys", []) if "lora" in str(k).lower()]
        if missing or unexpected:
            raise RuntimeError(f"Mismatch LoRA PT: missing={len(missing)} unexpected={len(unexpected)}")


def _apply_lora_to_pipe(pipe) -> None:
    info = {
        "requested": bool(ENABLE_LORA and _ACTIVE_LORA_RUNTIME.enabled),
        "applied": False,
        "weight_path": str(_ACTIVE_LORA_RUNTIME.weight_path) if _ACTIVE_LORA_RUNTIME.weight_path else None,
        "lora_format_mode": "",
        "lora_load_mode_used": "",
        "lora_load_path_used": str(_ACTIVE_LORA_RUNTIME.weight_path) if _ACTIVE_LORA_RUNTIME.weight_path else "",
        "lora_components_expected": [],
        "lora_components_loaded": [],
        "lora_components_declared_in_meta": [],
    }
    if not info["requested"]:
        setattr(pipe, "_pw_lora_runtime_info", info)
        return
    if _ACTIVE_LORA_RUNTIME.weight_path is None:
        raise RuntimeError("weight_path LoRA mancante")
    expected_components: List[str] = []
    declared_components: List[str] = []
    if _ACTIVE_LORA_RUNTIME.weight_path.suffix.lower() == ".pt":
        print("[LoRA] Legacy fallback active: loading PEFT .pt via set_peft_model_state_dict.")
        _apply_lora_pt_to_unet(pipe.unet, _ACTIVE_LORA_RUNTIME.weight_path, _ACTIVE_LORA_RUNTIME.metadata)
        expected_components = list(LORA_COMPONENTS_LEGACY_UNET_ONLY)
        declared_components = _components_from_meta(_ACTIVE_LORA_RUNTIME.metadata, LORA_COMPONENTS_LEGACY_UNET_ONLY)
        info["lora_format_mode"] = "legacy_pt_unet_only"
        info["lora_load_mode_used"] = "legacy_pt_unet_only"
    else:
        print("[LoRA] Standard path active: loading diffusers-compatible adapter via pipe.load_lora_weights.")
        try:
            pipe.load_lora_weights(
                str(_ACTIVE_LORA_RUNTIME.weights_dir),
                weight_name=_ACTIVE_LORA_RUNTIME.weight_name,
            )
            expected_components = list(LORA_COMPONENTS_STANDARD_SDXL)
            declared_components = _components_from_meta(_ACTIVE_LORA_RUNTIME.metadata, LORA_COMPONENTS_STANDARD_SDXL)
            info["lora_format_mode"] = "standard_diffusers_multi_component"
            info["lora_load_mode_used"] = "diffusers_load_lora_weights"
            if declared_components != LORA_COMPONENTS_STANDARD_SDXL:
                print(
                    "[LoRA] warning: metadata trained_components differs from SDXL standard expectation "
                    f"{LORA_COMPONENTS_STANDARD_SDXL}; meta={declared_components}"
                )
        except ValueError as exc:
            msg = str(exc)
            if "Target modules" not in msg or "not found in the base model" not in msg:
                raise
            fallback = _apply_lora_legacy_state_dict_to_pipe(
                pipe,
                _ACTIVE_LORA_RUNTIME.weight_path,
                _ACTIVE_LORA_RUNTIME.metadata,
            )
            expected_components = list(fallback["expected_components"])
            declared_components = list(fallback["declared_components"])
            info["lora_format_mode"] = str(fallback["format_mode"])
            info["lora_load_mode_used"] = str(fallback["load_mode"])
    # set_adapters e' il meccanismo unico di scaling del LoRA; cross_attention_kwargs=scale
    # non viene passato alle pipe() per evitare la doppia applicazione del peso adattatore.
    if hasattr(pipe, "set_adapters"):
        try:
            pipe.set_adapters(["default"], adapter_weights=[float(LORA_SCALE)])
        except Exception:
            try:
                pipe.set_adapters("default", adapter_weights=float(LORA_SCALE))
            except Exception:
                pass
    loaded_components = _collect_loaded_lora_components_sdxl(pipe)
    _validate_loaded_components(
        expected=expected_components,
        loaded=loaded_components,
        fail_on_missing=True,
        context=str(info["lora_format_mode"]) or "lora_load",
    )
    if str(info["lora_format_mode"]) == "legacy_pt_unet_only":
        declared_missing = [c for c in declared_components if c not in loaded_components]
        if declared_missing:
            mismatch_msg = (
                f"legacy .pt checkpoint declares components {declared_components} but fallback loaded only {loaded_components}. "
                "Legacy fallback remains partial and not equivalent to standard multi-component checkpoints."
            )
            if STRICT_LEGACY_PT_COMPONENT_MATCH:
                raise RuntimeError(mismatch_msg)
            print(f"[LoRA] warning: {mismatch_msg}")
    info["applied"] = True
    info["lora_components_expected"] = expected_components
    info["lora_components_loaded"] = loaded_components
    info["lora_components_declared_in_meta"] = declared_components
    setattr(pipe, "_pw_lora_runtime_info", info)
    _LORA_LOAD_REPORTS.append(dict(info))
    print(
        "[LoRA] load_report "
        f"mode={info['lora_format_mode']} expected={expected_components} loaded={loaded_components}"
    )
    print(f"[LoRA] active=True path={_ACTIVE_LORA_RUNTIME.weight_path}")


def _build_sdxl_size_kwargs(raw_image: Image.Image, work_image: Image.Image) -> Dict[str, Tuple[int, int]]:
    target_size = (int(work_image.height), int(work_image.width))
    if _ACTIVE_LORA_RUNTIME.sdxl_time_ids_mode == "raw":
        original_size = (_round_up_to_multiple_of_8(int(raw_image.height)), _round_up_to_multiple_of_8(int(raw_image.width)))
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


def _filter_supported_pipe_kwargs(pipe, kwargs: Dict[str, object]) -> Dict[str, object]:
    try:
        params = inspect.signature(pipe.__call__).parameters
    except Exception:
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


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
    if _ACTIVE_LORA_RUNTIME.enabled and _ACTIVE_LORA_RUNTIME.train_size is not None:
        return _ACTIVE_LORA_RUNTIME.train_size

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


def _compute_letterbox_transform(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Dict[str, int]:
    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    pad_left = (dst_w - new_w) // 2
    pad_top = (dst_h - new_h) // 2
    return {
        "src_w": int(src_w),
        "src_h": int(src_h),
        "dst_w": int(dst_w),
        "dst_h": int(dst_h),
        "new_w": int(new_w),
        "new_h": int(new_h),
        "pad_left": int(pad_left),
        "pad_top": int(pad_top),
    }


def _apply_letterbox(img: Image.Image, tf: Dict[str, int], resample: int, fill) -> Image.Image:
    resized = img.resize((tf["new_w"], tf["new_h"]), resample=resample)
    canvas = Image.new(img.mode, (tf["dst_w"], tf["dst_h"]), color=fill)
    canvas.paste(resized, (tf["pad_left"], tf["pad_top"]))
    return canvas


def _restore_from_letterbox(img: Image.Image, tf: Optional[Dict[str, int]], restore_original_size: bool) -> Image.Image:
    if tf is None:
        return img
    left = int(tf["pad_left"])
    top = int(tf["pad_top"])
    right = left + int(tf["new_w"])
    bottom = top + int(tf["new_h"])
    cropped = img.crop((left, top, right, bottom))
    if not restore_original_size:
        return cropped
    target_size = (int(tf["src_w"]), int(tf["src_h"]))
    if cropped.size == target_size:
        return cropped
    return cropped.resize(target_size, resample=Image.BICUBIC)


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
    return _image_from_array_rgb(np.clip(out, 0.0, 255.0).round().astype(np.uint8))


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
    return _image_from_array_l(arr)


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
    return depth_path, _image_from_array_l(depth_u8)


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
    letterbox_tf = _compute_letterbox_transform(orig_size[0], orig_size[1], work_size[0], work_size[1])
    rgb_work = _apply_letterbox(rgb_orig, letterbox_tf, resample=Image.LANCZOS, fill=(0, 0, 0))
    mask_work = _apply_letterbox(mask_orig, letterbox_tf, resample=Image.NEAREST, fill=0)
    seg_work_rgb = _apply_letterbox(seg_img.convert("RGB"), letterbox_tf, resample=Image.NEAREST, fill=(0, 0, 0))
    if depth_img is not None:
        depth_work_l = _apply_letterbox(depth_img.convert("L"), letterbox_tf, resample=Image.BICUBIC, fill=128)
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
        edge_work = _apply_letterbox(
            edge_img.convert("RGB"), letterbox_tf, resample=Image.NEAREST, fill=(0, 0, 0)
        )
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
        letterbox_tf=letterbox_tf,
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

    _configure_memory_optimizations(pipe, device)
    _apply_lora_to_pipe(pipe)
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

    _configure_memory_optimizations(pipe, device)
    _apply_lora_to_pipe(pipe)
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


def _get_enabled_controlnet_names(stage: str) -> List[str]:
    stage_key = str(stage).lower().strip()
    if stage_key == "prompt_only":
        pairs = [
            ("depth", ENABLE_CONTROLNET_DEPTH_PROMPT_ONLY),
            ("seg", ENABLE_CONTROLNET_SEG_PROMPT_ONLY),
            ("tile", ENABLE_CONTROLNET_TILE_PROMPT_ONLY),
            ("edge", ENABLE_CONTROLNET_EDGE_PROMPT_ONLY),
        ]
    elif stage_key == "masked_inpaint":
        pairs = [
            ("depth", ENABLE_CONTROLNET_DEPTH_MASKED_INPAINT),
            ("seg", ENABLE_CONTROLNET_SEG_MASKED_INPAINT),
            ("tile", ENABLE_CONTROLNET_TILE_MASKED_INPAINT),
            ("edge", ENABLE_CONTROLNET_EDGE_MASKED_INPAINT),
        ]
    else:
        raise ValueError(f"Stage ControlNet non valido: {stage}")

    return [name for name, enabled in pairs if enabled]


def _load_controlnet_inpaint_pipeline(
    device: torch.device,
    dtype: torch.dtype,
    cache_dir: Optional[Path],
    enabled_controlnets: List[str],
    scheduler_name: str,
) -> Tuple[StableDiffusionXLControlNetInpaintPipeline, List[str]]:
    token = _get_hf_token()
    controlnet_list: List[ControlNetModel] = []
    controlnet_names: List[str] = []

    if "depth" in enabled_controlnets:
        cn_depth = _load_controlnet_model_with_fallback(
            CONTROLNET_DEPTH_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_depth)
        controlnet_names.append("depth")

    if "seg" in enabled_controlnets:
        cn_seg = _load_controlnet_model_with_fallback(
            CONTROLNET_SEG_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_seg)
        controlnet_names.append("seg")

    if "tile" in enabled_controlnets:
        cn_tile = _load_controlnet_model_with_fallback(
            CONTROLNET_TILE_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_tile)
        controlnet_names.append("tile")

    if "edge" in enabled_controlnets:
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
    _configure_memory_optimizations(pipe, device)
    _apply_lora_to_pipe(pipe)
    return pipe, controlnet_names


def _load_controlnet_img2img_pipeline(
    device: torch.device,
    dtype: torch.dtype,
    cache_dir: Optional[Path],
    enabled_controlnets: List[str],
    scheduler_name: str,
) -> Tuple[StableDiffusionXLControlNetImg2ImgPipeline, List[str]]:
    token = _get_hf_token()
    controlnet_list: List[ControlNetModel] = []
    controlnet_names: List[str] = []

    if "depth" in enabled_controlnets:
        cn_depth = _load_controlnet_model_with_fallback(
            CONTROLNET_DEPTH_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_depth)
        controlnet_names.append("depth")

    if "seg" in enabled_controlnets:
        cn_seg = _load_controlnet_model_with_fallback(
            CONTROLNET_SEG_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_seg)
        controlnet_names.append("seg")

    if "tile" in enabled_controlnets:
        cn_tile = _load_controlnet_model_with_fallback(
            CONTROLNET_TILE_ID,
            token,
            dtype,
            cache_dir,
        )
        controlnet_list.append(cn_tile)
        controlnet_names.append("tile")

    if "edge" in enabled_controlnets:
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
    _configure_memory_optimizations(pipe, device)
    _apply_lora_to_pipe(pipe)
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

    In SDXL pipeline-based l'hardening viene applicato sul canale maschera
    prima del passaggio alla pipeline.
    """
    if not HARD_MASK_LATENTS:
        return mask_l

    arr = np.array(mask_l, dtype=np.float32) / 255.0
    arr = np.where(arr >= float(HARD_MASK_THRESHOLD), 255, 0).astype(np.uint8)
    return _image_from_array_l(arr)


def _resolve_effective_mask(mask_l: Image.Image) -> Image.Image:
    return mask_l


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


def _make_fill_image_rgb(rgb: Image.Image, mask_l_effective: Image.Image, fill_rgb: Tuple[int, int, int]) -> Image.Image:
    """
    Costruzione immagine fill in pixel.

    La costruzione viene usata per la modalità "fill" e come baseline visiva.
    """
    rgb_arr = np.array(rgb, dtype=np.uint8)
    mask_arr = (np.array(mask_l_effective, dtype=np.uint8) > 0).astype(np.uint8)

    fill = np.zeros_like(rgb_arr)
    fill[:, :, 0] = int(fill_rgb[0])
    fill[:, :, 1] = int(fill_rgb[1])
    fill[:, :, 2] = int(fill_rgb[2])

    out = rgb_arr.copy()
    out[mask_arr == 1] = fill[mask_arr == 1]
    return _image_from_array_rgb(out)


def _make_original_croma_image_rgb(
    rgb: Image.Image,
    mask_l_effective: Image.Image,
    target_rgb: Tuple[int, int, int],
) -> Image.Image:
    strength = float(max(0.0, min(1.0, ORIGINAL_CHROMA_HINT_STRENGTH)))

    # Conversione in array numpy float32 per le operazioni numeriche.
    rgb_arr = np.array(rgb, dtype=np.uint8).astype(np.float32)
    # Array booleano: True per i pixel nella zona editabile.
    mask_bool = np.array(mask_l_effective, dtype=np.uint8) > 0

    # Conversione in spazio HSV per accedere a Hue e Saturation.
    # PIL restituisce H in [0, 255], S in [0, 255], V in [0, 255].
    hsv_arr = np.array(rgb.convert("HSV"), dtype=np.uint8).astype(np.float32)
    h_src = hsv_arr[:, :, 0]
    s_src = hsv_arr[:, :, 1]

    # Calcolo dei valori HSV del colore target.
    tr, tg, tb = _sanitize_rgb(target_rgb)
    target_h, target_s, _ = colorsys.rgb_to_hsv(tr / 255.0, tg / 255.0, tb / 255.0)
    target_h_255 = float(int(round(target_h * 255.0)) % 256)
    target_s_255 = float(max(0.0, min(255.0, target_s * 255.0)))

    # Separazione tra pixel acromatici e pixel sufficientemente saturi.
    # La hue HSV non e' definita in modo univoco per pixel a saturazione nulla
    # o quasi nulla; l'interpolazione hue su questi pixel produce risultati
    # erratici. La soglia ACHROMATIC_SAT_THRESHOLD isola questi pixel.
    achromatic_mask = mask_bool & (s_src < float(ACHROMATIC_SAT_THRESHOLD))
    chromatic_mask  = mask_bool & (s_src >= float(ACHROMATIC_SAT_THRESHOLD))

    # Inizializzazione dell'array di output con i valori originali.
    out_rgb = rgb_arr.copy()

    # Trattamento dei pixel con saturazione sufficiente: interpolazione HSV
    # con percorso circolare sulla hue. La hue e' un angolo in [0, 255] che
    # rappresenta 360 gradi; l'interpolazione lineare puo' percorrere il verso
    # sbagliato (il percorso piu' lungo) producendo tinte opposte al target.
    # Il delta con segno garantisce sempre il percorso angolare piu' corto.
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

        chroma_rgb_img = _image_from_array_hsv(hsv_new).convert("RGB")
        chroma_rgb = np.array(chroma_rgb_img, dtype=np.float32)
        out_rgb[chromatic_mask] = chroma_rgb[chromatic_mask]

    # Trattamento dei pixel acromatici: blend diretto in spazio RGB verso
    # il colore target. Il blend lineare imprime il segnale cromatico senza
    # passare per la rappresentazione HSV instabile.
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

    # Ricostruzione dell'immagine uint8 e blend finale con l'originale.
    # ORIGINAL_CHROMA_LATENT_BLEND determina quanto dell'immagine cromatizzata
    # entra nell'input del VAE rispetto all'originale.
    out_uint8 = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)
    chroma_image = _image_from_array_rgb(out_uint8)
    alpha = float(max(0.0, min(1.0, ORIGINAL_CHROMA_LATENT_BLEND)))
    return Image.blend(rgb, chroma_image, alpha=alpha)


# =============================================================================
# CORE: MASKED INPAINT (SDXL PIPELINE-BASED)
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
    return _image_from_array_rgb(out)


@torch.inference_mode()
def _run_masked_inpaint_pipeline_based(
    pipe: StableDiffusionXLInpaintPipeline | StableDiffusionXLControlNetInpaintPipeline,
    rgb: Image.Image,
    mask: Image.Image,
    prompt_text: str,
    seed: int,
    strength: float,
    num_inference_steps: int,
    guidance_scale: float,
    device: torch.device,
    cond: Condition,
    use_controlnet: bool = False,
    controlnet_names: Optional[List[str]] = None,
    prepared: Optional[PreparedInputs] = None,
    prompt_2_text: Optional[str] = None,
) -> Tuple[Image.Image, Image.Image]:
    """
    Inpainting SDXL usando pipeline ufficiale.

    Le modalità di `inpaint_masked_content` sono implementate in spazio immagine:
    - original: input originale.
    - original_croma: hint cromatico morbido nella sola area mascherata.
    - latent_noise: rumore nella sola area mascherata.
    - latent_nothing: riempimento nero nella sola area mascherata.
    """

    mask_effective_l = _resolve_effective_mask(mask)
    mask_effective_l = _blur_and_pad_mask(
        mask_effective_l,
        padding_px=int(cond.inpaint_padding_px),
        blur_px=int(cond.mask_blur_px),
    )
    mask_effective_l = _maybe_harden_mask_image(mask_effective_l)

    masked_content_name = str(cond.inpaint_masked_content).lower().strip()

    if masked_content_name == "original":
        rgb_for_inpaint = rgb
    elif masked_content_name == "original_croma":
        target_rgb, _target_src = _resolve_prompt_target_rgb(prompt_text)
        if target_rgb is None:
            rgb_for_inpaint = rgb
        else:
            rgb_for_inpaint = _make_original_croma_image_rgb(
                rgb=rgb,
                mask_l_effective=mask_effective_l,
                target_rgb=target_rgb,
            )
    elif masked_content_name == "latent_noise":
        rgb_for_inpaint = _make_noise_image_rgb(
            rgb=rgb,
            mask_l_effective=mask_effective_l,
            seed=int(seed) + 100000,
        )
    elif masked_content_name == "latent_nothing":
        rgb_for_inpaint = _make_fill_image_rgb(
            rgb=rgb,
            mask_l_effective=mask_effective_l,
            fill_rgb=(0, 0, 0),
        )
    else:
        raise ValueError(
            "inpaint_masked_content non valido: "
            f"{cond.inpaint_masked_content}. "
            "Valori ammessi: original, original_croma, latent_noise, latent_nothing."
        )

    g = _get_generator(device)
    g.manual_seed(int(seed))

    if use_controlnet:
        if prepared is None or not controlnet_names:
            raise ValueError(
                "Masked inpaint con ControlNet richiede prepared inputs e controlnet_names non vuoti."
            )
        control_images: List[Image.Image] = []
        controlnet_conditioning_scale: List[float] = []
        for name in controlnet_names:
            if name == "depth":
                control_images.append(prepared.depth_work)
                controlnet_conditioning_scale.append(float(CONTROLNET_DEPTH_CONDITIONING_SCALE))
            elif name == "seg":
                control_images.append(prepared.seg_work)
                controlnet_conditioning_scale.append(float(CONTROLNET_SEG_CONDITIONING_SCALE))
            elif name == "tile":
                control_images.append(prepared.tile_work)
                controlnet_conditioning_scale.append(float(CONTROLNET_TILE_CONDITIONING_SCALE))
            elif name == "edge":
                control_images.append(prepared.edge_work)
                controlnet_conditioning_scale.append(float(CONTROLNET_EDGE_CONDITIONING_SCALE))

        out = pipe(
            prompt=prompt_text,
            prompt_2=prompt_2_text or None,
            negative_prompt=NEGATIVE_PROMPT,
            image=rgb_for_inpaint,
            mask_image=mask_effective_l,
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
            **_filter_supported_pipe_kwargs(pipe, _ACTIVE_SDXL_SIZE_KWARGS),
        )
    else:
        out = pipe(
            prompt=prompt_text,
            prompt_2=prompt_2_text or None,
            negative_prompt=NEGATIVE_PROMPT,
            image=rgb_for_inpaint,
            mask_image=mask_effective_l,
            strength=float(strength),
            guidance_scale=float(guidance_scale),
            num_inference_steps=int(num_inference_steps),
            generator=g,
            **_filter_supported_pipe_kwargs(pipe, _ACTIVE_SDXL_SIZE_KWARGS),
        )
    return out.images[0], mask_effective_l


@torch.inference_mode()
def _run_prompt_only(
    pipe_img2img: StableDiffusionXLImg2ImgPipeline | StableDiffusionXLControlNetImg2ImgPipeline,
    rgb: Image.Image,
    prompt_text: str,
    seed: int,
    strength: float,
    num_inference_steps: int,
    guidance_scale: float,
    device: torch.device,
    use_controlnet: bool = False,
    controlnet_names: Optional[List[str]] = None,
    prepared: Optional[PreparedInputs] = None,
    prompt_2_text: Optional[str] = None,
) -> Image.Image:
    g = _get_generator(device)
    g.manual_seed(int(seed))

    if use_controlnet:
        if prepared is None or not controlnet_names:
            raise ValueError(
                "Prompt-only con ControlNet richiede prepared inputs e controlnet_names non vuoti."
            )
        control_images: List[Image.Image] = []
        controlnet_conditioning_scale: List[float] = []
        for name in controlnet_names:
            if name == "depth":
                control_images.append(prepared.depth_work)
                controlnet_conditioning_scale.append(float(CONTROLNET_DEPTH_CONDITIONING_SCALE))
            elif name == "seg":
                control_images.append(prepared.seg_work)
                controlnet_conditioning_scale.append(float(CONTROLNET_SEG_CONDITIONING_SCALE))
            elif name == "tile":
                control_images.append(prepared.tile_work)
                controlnet_conditioning_scale.append(float(CONTROLNET_TILE_CONDITIONING_SCALE))
            elif name == "edge":
                control_images.append(prepared.edge_work)
                controlnet_conditioning_scale.append(float(CONTROLNET_EDGE_CONDITIONING_SCALE))

        out = pipe_img2img(
            prompt=prompt_text,
            prompt_2=prompt_2_text or None,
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
            **_filter_supported_pipe_kwargs(pipe_img2img, _ACTIVE_SDXL_SIZE_KWARGS),
        )
    else:
        out = pipe_img2img(
            prompt=prompt_text,
            prompt_2=prompt_2_text or None,
            negative_prompt=NEGATIVE_PROMPT,
            image=rgb,
            strength=float(strength),
            guidance_scale=float(guidance_scale),
            num_inference_steps=int(num_inference_steps),
            generator=g,
            **_filter_supported_pipe_kwargs(pipe_img2img, _ACTIVE_SDXL_SIZE_KWARGS),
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

    global _ACTIVE_LORA_RUNTIME, _ACTIVE_SDXL_SIZE_KWARGS
    _ACTIVE_LORA_RUNTIME = _load_lora_runtime_info(project_root)
    _ACTIVE_PROMPT_COMPONENTS = _build_effective_prompt_components(PROMPT)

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
    _ACTIVE_SDXL_SIZE_KWARGS = _build_sdxl_size_kwargs(prepared.rgb_orig, prepared.rgb_work)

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
    prompt_effective = str(_ACTIVE_PROMPT_COMPONENTS["prompt_effective_final"])
    prompt_target_rgb, prompt_target_source = _resolve_prompt_target_rgb(prompt_effective)

    print(f"[LoRA] checkpoint={_ACTIVE_LORA_RUNTIME.weight_name}")
    print(f"[LoRA] path={_ACTIVE_LORA_RUNTIME.weight_path}")
    print(f"[LoRA] meta={_ACTIVE_LORA_RUNTIME.meta_path}")
    print(f"[LoRA] train_size={_ACTIVE_LORA_RUNTIME.train_size} source={_ACTIVE_LORA_RUNTIME.train_size_source}")
    print(f"[LoRA] sdxl_time_ids_mode={_ACTIVE_LORA_RUNTIME.sdxl_time_ids_mode}")
    print(f"[Prompt] raw={_ACTIVE_PROMPT_COMPONENTS['prompt_raw']}")
    print(f"[Prompt] structured={_ACTIVE_PROMPT_COMPONENTS['prompt_structured_lora']}")
    print(f"[Prompt] final={prompt_effective}")
    print(f"[Prompt] mode={_ACTIVE_PROMPT_COMPONENTS['prompt_mode_effective']}")
    print(f"[Prompt] alignment_found={_ACTIVE_PROMPT_COMPONENTS['prompt_alignment_found']}")
    print(f"[Prompt] prompt_2_effective={_ACTIVE_PROMPT_COMPONENTS['prompt_2_effective']!r}")
    print(f"[SDXL] orig_size={prepared.orig_size} work_size={prepared.work_size}")
    print(f"[SDXL] size_kwargs_requested={_ACTIVE_SDXL_SIZE_KWARGS}")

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
        "prompt": prompt_effective,
        "prompt_raw": _ACTIVE_PROMPT_COMPONENTS["prompt_raw"],
        "prompt_structured_lora": _ACTIVE_PROMPT_COMPONENTS["prompt_structured_lora"],
        "prompt_effective_final": prompt_effective,
        "prompt_mode_effective": _ACTIVE_PROMPT_COMPONENTS["prompt_mode_effective"],
        "prompt_alignment_found": bool(_ACTIVE_PROMPT_COMPONENTS["prompt_alignment_found"]),
        "prompt_2_effective": _ACTIVE_PROMPT_COMPONENTS["prompt_2_effective"],
        "lora_prompt_2_is_natural_only": bool(LORA_PROMPT_2_IS_NATURAL_ONLY),
        "negative_prompt": NEGATIVE_PROMPT,
        "lora": {
            "enabled": bool(ENABLE_LORA),
            "weights_dir_rel": str(LORA_WEIGHTS_DIR_REL),
            "weight_name_override": LORA_WEIGHT_NAME_OVERRIDE,
            "weight_path": str(_ACTIVE_LORA_RUNTIME.weight_path) if _ACTIVE_LORA_RUNTIME.weight_path is not None else None,
            "meta_path": str(_ACTIVE_LORA_RUNTIME.meta_path) if _ACTIVE_LORA_RUNTIME.meta_path is not None else None,
            "metadata": _ACTIVE_LORA_RUNTIME.metadata,
            "train_width_used": int(prepared.work_size[0]),
            "train_height_used": int(prepared.work_size[1]),
            "train_size_source": _ACTIVE_LORA_RUNTIME.train_size_source,
            "sdxl_time_ids_mode": _ACTIVE_LORA_RUNTIME.sdxl_time_ids_mode,
            "scale": float(LORA_SCALE),
            "trigger_token": LORA_TRIGGER_TOKEN,
            "structured_prompt_prefix": LORA_STRUCTURED_PROMPT_PREFIX,
            "format_policy": {
                "standard": "standard_diffusers_multi_component",
                "legacy_fallback": "legacy_pt_unet_only",
            },
            "components_standard_expected": list(LORA_COMPONENTS_STANDARD_SDXL),
            "components_legacy_expected": list(LORA_COMPONENTS_LEGACY_UNET_ONLY),
            "runtime_load_reports": _LORA_LOAD_REPORTS,
        },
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
            "orig_size": {"w": int(prepared.orig_size[0]), "h": int(prepared.orig_size[1])},
            "work_size": {"w": int(prepared.work_size[0]), "h": int(prepared.work_size[1])},
            "sdxl_size_kwargs_requested": _ACTIVE_SDXL_SIZE_KWARGS,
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
                    "prompt_raw": _ACTIVE_PROMPT_COMPONENTS["prompt_raw"],
                    "prompt_structured_lora": _ACTIVE_PROMPT_COMPONENTS["prompt_structured_lora"],
                    "prompt_effective_final": prompt_effective,
                    "prompt_mode_effective": _ACTIVE_PROMPT_COMPONENTS["prompt_mode_effective"],
                    "prompt_alignment_found": bool(_ACTIVE_PROMPT_COMPONENTS["prompt_alignment_found"]),
                    "prompt_target_rgb": (
                        list(prompt_target_rgb)
                        if prompt_target_rgb is not None
                        else None
                    ),
                    "prompt_target_source": prompt_target_source,
                    "name": c.name,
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
        "runtime_diagnostics": [],
    }
    _write_json(run_dir / "run_manifest.json", manifest)

    if ENABLE_PROMPT_ONLY:
        print("\n" + "=" * 70)
        print("FASE A: PROMPT ONLY (per condizione)")
        print("=" * 70)

        po_idx = 0
        prompt_only_controlnets = _get_enabled_controlnet_names("prompt_only")
        use_controlnet_prompt_only = bool(prompt_only_controlnets)
        for k, cond in enumerate(CONDITIONS):
            print(f"\nCondizione {k:02d}: {cond.name} ")
            controlnet_names_po: List[str] = []
            if use_controlnet_prompt_only:
                pipe_img2img, controlnet_names_po = _load_controlnet_img2img_pipeline(
                    device, dtype, hf_cache_dir, enabled_controlnets=prompt_only_controlnets, scheduler_name=cond.scheduler_name
                )
            else:
                pipe_img2img = _load_img2img_pipeline(device, dtype, hf_cache_dir, scheduler_name=cond.scheduler_name)

            for i in range(NUM_IMAGES_PER_CONDITION):
                seed = _seed_for(k, i)

                img_po = _run_prompt_only(
                    pipe_img2img=pipe_img2img,
                    rgb=prepared.rgb_work,
                    prompt_text=prompt_effective,
                    seed=seed,
                    strength=float(cond.prompt_only_strength),
                    num_inference_steps=int(cond.num_inference_steps),
                    guidance_scale=float(cond.prompt_only_guidance_scale),
                    device=device,
                    use_controlnet=use_controlnet_prompt_only,
                    controlnet_names=controlnet_names_po,
                    prepared=prepared,
                    prompt_2_text=_ACTIVE_PROMPT_COMPONENTS["prompt_2_effective"] or None,
                )

                img_po = _restore_from_letterbox(
                    img_po,
                    prepared.letterbox_tf,
                    restore_original_size=ALWAYS_RESTORE_ORIGINAL_RESOLUTION,
                )

                out_name = (
                    f"po_{po_idx:03d}_cond{cond.name}_seed{seed}_"
                    f"s{cond.prompt_only_strength:.2f}_g{cond.prompt_only_guidance_scale:.2f}_n{cond.num_inference_steps}.png"
                )
                output_path_po = prompt_only_dir / out_name
                img_po.save(output_path_po)
                prompt_diag: Dict[str, object] = {
                    "phase": "prompt_only",
                    "condition": cond.name,
                    "seed": int(seed),
                    "output_path": str(output_path_po),
                    "prompt_raw": _ACTIVE_PROMPT_COMPONENTS["prompt_raw"],
                    "prompt_structured_lora": _ACTIVE_PROMPT_COMPONENTS["prompt_structured_lora"],
                    "prompt_effective_final": prompt_effective,
                    "prompt_mode_effective": str(_ACTIVE_PROMPT_COMPONENTS["prompt_mode_effective"]),
                    "prompt_alignment_found": bool(_ACTIVE_PROMPT_COMPONENTS["prompt_alignment_found"]),
                }
                manifest["runtime_diagnostics"].append(prompt_diag)
                po_idx += 1

            del pipe_img2img
            if SEQUENTIAL_PIPELINE_EXECUTION:
                _cleanup_cuda()
    else:
        print("\n" + "=" * 70)
        print("FASE A: PROMPT ONLY SKIPPED")
        print("=" * 70)

    print("\n" + "=" * 70)
    print("FASE B: MASKED INPAINT (per condizione)")
    print("=" * 70)

    mi_idx = 0
    for k, cond in enumerate(CONDITIONS):
        print(f"\nCondizione {k:02d}: {cond.name} ")
        masked_inpaint_controlnets = _get_enabled_controlnet_names("masked_inpaint")
        use_controlnet = bool(masked_inpaint_controlnets)
        controlnet_names: List[str] = []
        if use_controlnet:
            pipe_inpaint, controlnet_names = _load_controlnet_inpaint_pipeline(
                device, dtype, hf_cache_dir, enabled_controlnets=masked_inpaint_controlnets, scheduler_name=cond.scheduler_name
            )
        else:
            pipe_inpaint = _load_inpaint_pipeline(device, dtype, hf_cache_dir, scheduler_name=cond.scheduler_name)

        for i in range(NUM_IMAGES_PER_CONDITION):
            seed = _seed_for(k, i)
            mask_work_selected = prepared.mask_work
            mask_orig_selected = prepared.mask_orig

            img_mi, mask_effective_l = _run_masked_inpaint_pipeline_based(
                pipe=pipe_inpaint,
                rgb=prepared.rgb_work,
                mask=mask_work_selected,
                prompt_text=prompt_effective,
                seed=seed,
                strength=float(cond.masked_inpaint_strength),
                num_inference_steps=int(cond.num_inference_steps),
                guidance_scale=float(cond.masked_inpaint_guidance_scale),
                device=device,
                cond=cond,
                use_controlnet=use_controlnet,
                controlnet_names=controlnet_names,
                prepared=prepared,
                prompt_2_text=_ACTIVE_PROMPT_COMPONENTS["prompt_2_effective"] or None,
            )

            img_mi = _restore_from_letterbox(
                img_mi,
                prepared.letterbox_tf,
                restore_original_size=ALWAYS_RESTORE_ORIGINAL_RESOLUTION,
            )
            img_mi = _hard_composite_with_mask(
                base_rgb=prepared.rgb_orig,
                edited_rgb=img_mi,
                mask_l=mask_orig_selected,
            )

            out_name = (
                f"mi_{mi_idx:03d}_cond{cond.name}_seed{seed}_"
                f"s{cond.masked_inpaint_strength:.2f}_g{cond.masked_inpaint_guidance_scale:.2f}_n{cond.num_inference_steps}.png"
            )
            output_path_mi = masked_inpaint_dir / out_name
            img_mi.save(output_path_mi)
            inpaint_diag: Dict[str, object] = {
                "phase": "masked_inpaint",
                "condition": cond.name,
                "seed": int(seed),
                "output_path": str(output_path_mi),
                "prompt_raw": _ACTIVE_PROMPT_COMPONENTS["prompt_raw"],
                "prompt_structured_lora": _ACTIVE_PROMPT_COMPONENTS["prompt_structured_lora"],
                "prompt_effective_final": prompt_effective,
                "prompt_mode_effective": str(_ACTIVE_PROMPT_COMPONENTS["prompt_mode_effective"]),
                "prompt_alignment_found": bool(_ACTIVE_PROMPT_COMPONENTS["prompt_alignment_found"]),
            }
            manifest["runtime_diagnostics"].append(inpaint_diag)

            if SAVE_MASK_DEBUG_VARIANTS:
                mask_name = f"mask_effective_{mi_idx:03d}_cond{cond.name}_seed{seed}.png"
                mask_effective_l.save(debug_dir / mask_name)
                mask_sel_name = f"mask_selected_{mi_idx:03d}_cond{cond.name}_seed{seed}.png"
                mask_work_selected.save(debug_dir / mask_sel_name)

            mi_idx += 1

        del pipe_inpaint
        if SEQUENTIAL_PIPELINE_EXECUTION:
            _cleanup_cuda()

    _write_json(run_dir / "run_manifest.json", manifest)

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



