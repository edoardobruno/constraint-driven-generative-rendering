"""
Script 12b_gemini_models_multirun_compare.py
====================================================================

Purpose
-------
This script performs a multi-turn conversational image editing experiment
with Gemini native image generation models, following the official Google
Gemini chat-based image editing workflow.

The script compares two official Gemini image models using the same base
input image and a sequence of refinement prompts:

1. gemini-2.5-flash-image
2. gemini-3-pro-image-preview

Methodological note
-------------------
The official Gemini workflow for image editing is conversational and
semantic. This script therefore does not attempt to transmit a binary edit
mask to the API. The local project mask may still be recorded for
traceability, but it is not used as a native inpainting control.

Main features
-------------
- Reads one input RGB image from the project dataset.
- Starts one chat session per model.
- Sends the input image and an initial edit instruction in the first turn.
- Sends one or more refinement instructions in subsequent turns.
- Saves generated image outputs for each turn.
- Saves text responses for each turn when present.
- Saves structured metadata for reproducibility and later analysis.

Requirements
------------
pip install -U google-genai pillow
"""

from __future__ import annotations

# =============================================================================
# IMPORTS
# =============================================================================

import json
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

try:
    from google import genai
    from google.genai import types
except Exception as exc:
    raise ImportError(
        "The google-genai package is required. Install it with: "
        "pip install -U google-genai"
    ) from exc


# =============================================================================
# CONFIGURATION
# =============================================================================

# Direct API key override.
# When this value is empty, the script attempts to load the key from the
# configured text file path and then from environment variables.
API_KEY_OVERRIDE = ""

# API key text file path.
# The file is expected to contain the Gemini API key as plain text.
API_KEY_FILE_PATH = (
    "src/secrets/api_gemini.txt"
)

INPUT_RGB_PATH = (
    "output/render_01_out/dataset_v1/rgb.png"
)

INPUT_MASK_PATH = (
    "output/render_01_out/dataset_v1/mask_edit.png"
)

OUTPUT_DIR = (
    "output/render_01_out/runs_gemini/multi_turn"
)

EXPERIMENT_NAME = "wall_repaint_semantic_edit_multiturn"

MODEL_NAMES = [
    "gemini-2.5-flash-image",
    "gemini-3-pro-image-preview",
]

INITIAL_EDIT_PROMPT = """
Edit only the wall surfaces.
Repaint the walls in solid matte crimson red.
Do not modify furniture, floor, ceiling, windows, lighting, shadows,
reflections, camera framing, or geometry.
Preserve the exact composition of the original interior render.
Photorealistic architectural visualization.
""".strip()

REFINEMENT_PROMPTS = [
    (
        "Keep the wall repaint limited to the wall surfaces only. "
        "Do not modify any other object or material in the room."
    ),
    (
        "Maintain the same camera framing, lighting, furniture arrangement, "
        "and overall composition exactly as in the original render."
    ),
]

RESPONSE_MODALITIES = ["TEXT", "IMAGE"]

USE_IMAGE_CONFIG = False
ASPECT_RATIO = "16:9"
IMAGE_SIZE = "2K"

SAVE_TEXT_RESPONSE = True
STOP_ON_FIRST_ERROR = False


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class MultiTurnRunConfig:
    """Stores the experimental configuration for metadata export."""

    experiment_name: str
    api_key_file_path: str
    input_rgb_path: str
    input_mask_path: Optional[str]
    output_dir: str
    model_names: List[str]
    initial_edit_prompt: str
    refinement_prompts: List[str]
    response_modalities: List[str]
    use_image_config: bool
    aspect_ratio: Optional[str]
    image_size: Optional[str]


@dataclass
class MultiTurnModelResult:
    """Stores the outcome of one model chat session."""

    model_name: str
    success: bool
    elapsed_seconds: float
    turn_image_paths: List[str]
    turn_text_paths: List[str]
    metadata_path: Optional[str]
    error_message: Optional[str]


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def read_api_key_from_file(file_path: Path) -> str:
    """
    Reads an API key from a plain text file.

    The function expects the first non-empty line to contain the key.
    """
    if not file_path.exists():
        return ""

    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return ""

    first_line = text.splitlines()[0].strip()
    return first_line


def resolve_api_key() -> str:
    """Resolves the Gemini API key from configuration or environment."""
    if API_KEY_OVERRIDE.strip():
        return API_KEY_OVERRIDE.strip()

    file_value = read_api_key_from_file(Path(API_KEY_FILE_PATH))
    if file_value:
        return file_value

    for env_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        value = os.environ.get(env_name, "").strip()
        if value:
            return value

    raise RuntimeError(
        "No Gemini API key was found. Add the key to API_KEY_OVERRIDE, "
        "save it in API_KEY_FILE_PATH, or set GOOGLE_API_KEY or GEMINI_API_KEY."
    )


def ensure_directory(path: Path) -> None:
    """Creates a directory tree if needed."""
    path.mkdir(parents=True, exist_ok=True)


def sanitize_model_name(model_name: str) -> str:
    """Creates a filesystem-safe name."""
    return model_name.replace("/", "_").replace(":", "_")


def load_input_image(image_path: Path) -> Image.Image:
    """Loads the RGB image used as the base reference image."""
    if not image_path.exists():
        raise FileNotFoundError(f"Input RGB image not found: {image_path}")
    return Image.open(image_path).convert("RGB")


def build_generate_config() -> types.GenerateContentConfig:
    """
    Builds the Gemini config object used for each turn.

    The implementation keeps the configuration close to the documented
    official workflow for conversational image editing.
    """
    if USE_IMAGE_CONFIG:
        return types.GenerateContentConfig(
            response_modalities=RESPONSE_MODALITIES,
            image_config=types.ImageConfig(
                aspect_ratio=ASPECT_RATIO,
                image_size=IMAGE_SIZE,
            ),
        )

    return types.GenerateContentConfig(
        response_modalities=RESPONSE_MODALITIES,
    )


def save_json(data: Dict, output_path: Path) -> None:
    """Writes a formatted JSON file to disk."""
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_text(text_parts: List[str], output_path: Path) -> None:
    """Writes textual model parts to a plain text file."""
    output_path.write_text(
        "\n\n".join(text_parts).strip(),
        encoding="utf-8",
    )


def extract_and_save_response_parts(
    response,
    turn_output_dir: Path,
) -> Tuple[List[str], List[str]]:
    """
    Saves text and image response parts for a given turn.

    Returns
    -------
    A tuple composed of:
    - list of text strings
    - list of saved image file paths
    """
    text_parts: List[str] = []
    image_paths: List[str] = []

    image_counter = 0

    for part in response.parts:
        if getattr(part, "text", None):
            text_parts.append(part.text)

        image_object = None
        try:
            image_object = part.as_image()
        except Exception:
            image_object = None

        if image_object is not None:
            image_counter += 1
            image_path = turn_output_dir / f"turn_image_{image_counter:02d}.png"
            image_object.save(image_path)
            image_paths.append(str(image_path))

    return text_parts, image_paths


# =============================================================================
# CORE EXECUTION
# =============================================================================

def run_model_chat(
    client: genai.Client,
    model_name: str,
    input_image: Image.Image,
    input_rgb_path: Path,
    input_mask_path: Optional[Path],
    output_root: Path,
    run_config: MultiTurnRunConfig,
) -> MultiTurnModelResult:
    """
    Executes one conversational multi-turn editing session.

    The first turn includes the input image and the main edit instruction.
    Subsequent turns send text-only refinements to preserve the original
    conversational context, which is the intended official workflow.
    """
    start_time = time.time()
    safe_model_name = sanitize_model_name(model_name)
    model_output_dir = output_root / safe_model_name
    ensure_directory(model_output_dir)

    turn_image_paths: List[str] = []
    turn_text_paths: List[str] = []
    metadata_path: Optional[Path] = None

    try:
        chat = client.chats.create(
            model=model_name,
            config=build_generate_config(),
        )

        turn_index = 1
        turn_dir = model_output_dir / f"turn_{turn_index:02d}"
        ensure_directory(turn_dir)

        first_response = chat.send_message(
            [INITIAL_EDIT_PROMPT, input_image],
        )

        text_parts, image_paths = extract_and_save_response_parts(
            response=first_response,
            turn_output_dir=turn_dir,
        )

        if text_parts and SAVE_TEXT_RESPONSE:
            text_path = turn_dir / "response_text.txt"
            save_text(text_parts, text_path)
            turn_text_paths.append(str(text_path))

        turn_image_paths.extend(image_paths)

        for refinement_index, refinement_prompt in enumerate(REFINEMENT_PROMPTS, start=2):
            turn_dir = model_output_dir / f"turn_{refinement_index:02d}"
            ensure_directory(turn_dir)

            response = chat.send_message(
                refinement_prompt,
            )

            text_parts, image_paths = extract_and_save_response_parts(
                response=response,
                turn_output_dir=turn_dir,
            )

            if text_parts and SAVE_TEXT_RESPONSE:
                text_path = turn_dir / "response_text.txt"
                save_text(text_parts, text_path)
                turn_text_paths.append(str(text_path))

            turn_image_paths.extend(image_paths)

        elapsed_seconds = time.time() - start_time

        metadata = {
            "script_name": "12b_gemini_image_edit_multiturn_compare.py",
            "experiment_name": run_config.experiment_name,
            "model_name": model_name,
            "success": True,
            "timestamp_unix": time.time(),
            "elapsed_seconds": elapsed_seconds,
            "api_key_file_path": run_config.api_key_file_path,
            "input_rgb_path": str(input_rgb_path),
            "input_mask_path": str(input_mask_path) if input_mask_path else None,
            "initial_edit_prompt": run_config.initial_edit_prompt,
            "refinement_prompts": run_config.refinement_prompts,
            "response_modalities": run_config.response_modalities,
            "use_image_config": run_config.use_image_config,
            "aspect_ratio": run_config.aspect_ratio,
            "image_size": run_config.image_size,
            "turn_image_paths": turn_image_paths,
            "turn_text_paths": turn_text_paths,
            "notes": [
                "The workflow uses official Gemini conversational image editing.",
                "The local project mask is archived only for traceability.",
                "Binary-mask inpainting is not attempted in this implementation.",
            ],
        }

        metadata_path = model_output_dir / "run_metadata.json"
        save_json(metadata, metadata_path)

        return MultiTurnModelResult(
            model_name=model_name,
            success=True,
            elapsed_seconds=elapsed_seconds,
            turn_image_paths=turn_image_paths,
            turn_text_paths=turn_text_paths,
            metadata_path=str(metadata_path),
            error_message=None,
        )

    except Exception as exc:
        elapsed_seconds = time.time() - start_time
        error_text = "".join(traceback.format_exception_only(type(exc), exc)).strip()

        error_metadata = {
            "script_name": "12b_gemini_image_edit_multiturn_compare.py",
            "experiment_name": run_config.experiment_name,
            "model_name": model_name,
            "success": False,
            "timestamp_unix": time.time(),
            "elapsed_seconds": elapsed_seconds,
            "api_key_file_path": run_config.api_key_file_path,
            "input_rgb_path": str(input_rgb_path),
            "input_mask_path": str(input_mask_path) if input_mask_path else None,
            "initial_edit_prompt": run_config.initial_edit_prompt,
            "refinement_prompts": run_config.refinement_prompts,
            "error_message": error_text,
        }

        metadata_path = model_output_dir / "run_metadata_error.json"
        save_json(error_metadata, metadata_path)

        return MultiTurnModelResult(
            model_name=model_name,
            success=False,
            elapsed_seconds=elapsed_seconds,
            turn_image_paths=[],
            turn_text_paths=[],
            metadata_path=str(metadata_path),
            error_message=error_text,
        )


def main() -> None:
    """Main entry point for the multi-turn comparison script."""
    api_key = resolve_api_key()

    input_rgb_path = Path(INPUT_RGB_PATH)
    input_mask_path = Path(INPUT_MASK_PATH) if INPUT_MASK_PATH else None
    output_root = Path(OUTPUT_DIR)

    ensure_directory(output_root)

    if not input_rgb_path.exists():
        raise FileNotFoundError(f"Input RGB image not found: {input_rgb_path}")

    input_image = load_input_image(input_rgb_path)

    run_config = MultiTurnRunConfig(
        experiment_name=EXPERIMENT_NAME,
        api_key_file_path=API_KEY_FILE_PATH,
        input_rgb_path=str(input_rgb_path),
        input_mask_path=str(input_mask_path) if input_mask_path else None,
        output_dir=str(output_root),
        model_names=MODEL_NAMES,
        initial_edit_prompt=INITIAL_EDIT_PROMPT,
        refinement_prompts=REFINEMENT_PROMPTS,
        response_modalities=RESPONSE_MODALITIES,
        use_image_config=USE_IMAGE_CONFIG,
        aspect_ratio=ASPECT_RATIO if USE_IMAGE_CONFIG else None,
        image_size=IMAGE_SIZE if USE_IMAGE_CONFIG else None,
    )

    save_json(asdict(run_config), output_root / "run_config.json")

    client = genai.Client(api_key=api_key)

    all_results: List[Dict] = []

    for model_name in MODEL_NAMES:
        result = run_model_chat(
            client=client,
            model_name=model_name,
            input_image=input_image,
            input_rgb_path=input_rgb_path,
            input_mask_path=input_mask_path,
            output_root=output_root,
            run_config=run_config,
        )

        all_results.append(asdict(result))

        print("=" * 80)
        print(f"MODEL: {result.model_name}")
        print(f"SUCCESS: {result.success}")
        print(f"ELAPSED_SECONDS: {result.elapsed_seconds:.2f}")
        print(f"TURN_IMAGES: {len(result.turn_image_paths)}")
        if result.error_message:
            print(f"ERROR: {result.error_message}")

        if STOP_ON_FIRST_ERROR and not result.success:
            break

    save_json({"results": all_results}, output_root / "summary_results.json")
    print("=" * 80)
    print("Completed Gemini multi-turn comparison run.")


if __name__ == "__main__":
    try:
        main()
    except Exception as main_exc:
        print("Fatal error during execution.")
        print(str(main_exc))
        sys.exit(1)

