# =============================================================================
# sdxl_config.py
# Orchestratore configurazione per tutti gli script SDXL (07_*, 07b_*)
# Modifica questo file per cambiare prompt, conditions e percorsi su tutti
# e tre gli script in un colpo solo.
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# =============================================================================
# SECTION 1: RUNTIME CONFIGURATION
# =============================================================================

# RUNTIME_MODE
# Seleziona l'ambiente di esecuzione per risolvere i path di progetto e cache.
# Valori ammessi: "local", "colab".
RUNTIME_MODE = "colab"

# ENABLE_COLAB_DRIVE_MOUNT
# Se True, prova a montare Google Drive in Colab.
# Se False, assume che Drive sia già montato o che non sia necessario.
ENABLE_COLAB_DRIVE_MOUNT = False

# =============================================================================
# SECTION 2: PATH CONFIGURATION
# =============================================================================

# LOCAL_PROJECT_ROOT_DIR
# Root del progetto in esecuzione locale.
LOCAL_PROJECT_ROOT_DIR = Path(".")

# COLAB_DRIVE_ROOT_DIR
# Root di Google Drive montato in Colab.
COLAB_DRIVE_ROOT_DIR = Path("/content/drive/MyDrive")

# COLAB_PROJECT_ROOT_DIR
# Root del progetto in Colab (cartella principale del repository o workspace).
COLAB_PROJECT_ROOT_DIR = COLAB_DRIVE_ROOT_DIR / "constraint-driven-generative-rendering"

# DATASET_SAMPLE_REL
# Path relativo (rispetto al project root) della cartella campione dataset.
# Deve contenere un file RGB e un file maschera con i nomi definiti in SECTION 3.
DATASET_SAMPLE_REL = Path(
    "output/render_01_out/dataset_v1"
)

# RUNS_ROOT_REL — uno per script
RUNS_ROOT_REL_07    = Path("output/render_01_out/runs/07_sdxl_CN")
RUNS_ROOT_REL_07_UI = Path("output/render_01_out/runs/07_sdxl_ui_loop_CN")
RUNS_ROOT_REL_07B   = Path("output/render_01_out/runs/07b_sdxl_CN_lora")

# LOCAL_HF_CACHE_DIR
# Directory cache Hugging Face per esecuzione locale.
# Se None, si usa la cache default di Hugging Face.
LOCAL_HF_CACHE_DIR: Optional[Path] = None

# COLAB_HF_CACHE_DIR
# Directory cache Hugging Face per Colab.
# Se None, si usa la cache default di Hugging Face.
COLAB_HF_CACHE_DIR: Optional[Path] = Path("/content/hf_cache")

# HF_TOKEN_FILE
HF_TOKEN_FILE = Path(
    "/content/drive/MyDrive/constraint-driven-generative-rendering/src/secrets/hf_master_pw.txt"
)

# =============================================================================
# SECTION 3: INPUT/OUTPUT PATHS (scene-specific)
# =============================================================================

# RGB e maschera di editing
RGB_FILENAME = "rgb.png"
EDIT_MASK_FILENAME = "mask_edit.png"

# ZDEPTH_EXR_DIR_REL / ZDEPTH_EXR_FILENAME
# Percorso depth EXR relativo al project root.
ZDEPTH_EXR_DIR_REL = Path("input/render_01_in/render_01_exr")
ZDEPTH_EXR_FILENAME = "render_01.VRayZDepth.0000.exr"

# EDGE_MAP_REL_PATH
# Path relativo (al project root) della edge map precomputata (VRayCryptomatte border, layer_name).
EDGE_MAP_REL_PATH = Path(
    "output/render_01_out/dataset_v1/VRayCryptomatte_layer_name_edge.png"
)

# MASK_SEGMENTATION_REL_PATH
# Path relativo (al project root) della mappa segmentation preconvertita.
MASK_SEGMENTATION_REL_PATH = Path(
    "output/render_01_out/dataset_v1/mask_segmentation_bn.png"
)

# =============================================================================
# SECTION 4: PROMPTS
# =============================================================================

PROMPT = (
    "Repaint only wall surfaces to solid matte crimson red "
    "Use a deep saturated crimson tone. "
    "Keep lighting, and camera unchanged. "
    "Photorealistic interior photo, Archiviz."
)

NEGATIVE_PROMPT = (
    "object insertion, low quality, blurry, "
    "distorted geometry, warped perspective, extra furniture, missing furniture, "
    "unrealistic lighting, color bleeding outside masked walls, "
    "overexposed, underexposed, artifacts, text, watermark"
)

# =============================================================================
# SECTION 5: CONDITIONS
# =============================================================================

# NUM_IMAGES_PER_CONDITION
# Numero di immagini generate per ogni condizione.
NUM_IMAGES_PER_CONDITION = 1

# SEED_START
# Seed iniziale per la generazione; i seed successivi sono incrementali.
SEED_START = 42

# USE_SAME_SEEDS_ACROSS_CONDITIONS
# Se True, ogni condizione usa la stessa sequenza di seed.
USE_SAME_SEEDS_ACROSS_CONDITIONS = True

# ENABLE_PROMPT_ONLY
# Il banco principale e masked inpaint; prompt-only resta opzionale.
ENABLE_PROMPT_ONLY = True


@dataclass(frozen=True)
class Condition:
    """
    Struttura dati per una condizione sperimentale.

    Le condizioni esplicitano le leve principali:
    - Scheduler e numero di step.
    - Strength e CFG per prompt-only e per inpainting.
    - Parametri di maschera (blur, padding).
    - Modalità di inizializzazione della regione mascherata (masked content).
    """

    name: str
    num_inference_steps: int
    scheduler_name: str

    prompt_only_strength: float
    prompt_only_guidance_scale: float

    masked_inpaint_strength: float
    masked_inpaint_guidance_scale: float

    inpaint_masked_content: str

    mask_blur_px: int
    inpaint_padding_px: int


CONDITIONS: List[Condition] = [
    Condition(
        name="c00",
        num_inference_steps=45,
        scheduler_name="ddim",
        prompt_only_strength=0.15,
        prompt_only_guidance_scale=6.0,
        masked_inpaint_strength=0.90,
        masked_inpaint_guidance_scale=6.0,
        inpaint_masked_content="original",
        mask_blur_px=0,
        inpaint_padding_px=6,
    ),

    Condition(
        name="c01",
        num_inference_steps=45,
        scheduler_name="ddim",
        prompt_only_strength=0.15,
        prompt_only_guidance_scale=6.0,
        masked_inpaint_strength=0.90,
        masked_inpaint_guidance_scale=6.5,
        inpaint_masked_content="original",
        mask_blur_px=0,
        inpaint_padding_px=6,
    ),
    Condition(
        name="c02",
        num_inference_steps=45,
        scheduler_name="ddim",
        prompt_only_strength=0.20,
        prompt_only_guidance_scale=6.5,
        masked_inpaint_strength=0.90,
        masked_inpaint_guidance_scale=7.0,
        inpaint_masked_content="original",
        mask_blur_px=0,
        inpaint_padding_px=6,
    ),
    Condition(
        name="c03",
        num_inference_steps=45,
        scheduler_name="ddim",
        prompt_only_strength=0.25,
        prompt_only_guidance_scale=7.0,
        masked_inpaint_strength=0.90,
        masked_inpaint_guidance_scale=8.0,
        inpaint_masked_content="original",
        mask_blur_px=0,
        inpaint_padding_px=6,
    ),
    Condition(
        name="c00_croma",
        num_inference_steps=45,
        scheduler_name="ddim",
        prompt_only_strength=0.15,
        prompt_only_guidance_scale=6.0,
        masked_inpaint_strength=0.90,
        masked_inpaint_guidance_scale=6.0,
        inpaint_masked_content="original_croma",
        mask_blur_px=0,
        inpaint_padding_px=6,
    ),

    Condition(
        name="c01_croma",
        num_inference_steps=45,
        scheduler_name="ddim",
        prompt_only_strength=0.15,
        prompt_only_guidance_scale=6.0,
        masked_inpaint_strength=0.90,
        masked_inpaint_guidance_scale=6.5,
        inpaint_masked_content="original_croma",
        mask_blur_px=0,
        inpaint_padding_px=6,
    ),
    Condition(
        name="c02_croma",
        num_inference_steps=45,
        scheduler_name="ddim",
        prompt_only_strength=0.20,
        prompt_only_guidance_scale=6.5,
        masked_inpaint_strength=0.90,
        masked_inpaint_guidance_scale=7.0,
        inpaint_masked_content="original_croma",
        mask_blur_px=0,
        inpaint_padding_px=6,
    ),
    Condition(
        name="c03_croma",
        num_inference_steps=45,
        scheduler_name="ddim",
        prompt_only_strength=0.25,
        prompt_only_guidance_scale=7.0,
        masked_inpaint_strength=0.90,
        masked_inpaint_guidance_scale=8.0,
        inpaint_masked_content="original_croma",
        mask_blur_px=0,
        inpaint_padding_px=6,
    ),


]
