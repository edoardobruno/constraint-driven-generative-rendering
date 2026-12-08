"""
Script 12a_gemini_models.py
====================================================================

Purpose
-------
This script performs a single-turn image editing experiment with Gemini
native image generation models, following the official Google Gemini
workflow for text-and-image-to-image editing.

The script is designed for the PROJECT WORK benchmark and compares two
official Gemini image models on the same input render and the same prompt:

1. gemini-2.5-flash-image
2. gemini-3-pro-image-preview

Methodological note
-------------------
This implementation intentionally does not send the project mask as an
editing mask to the API, because the official Gemini image editing
workflow is documented as conversational semantic editing rather than
binary-mask inpainting. The local project mask may still be loaded and
archived only as experimental metadata, without being transmitted as an
editing control to the model.

Main features
-------------
- Reads one input RGB image from the project dataset.
- Optionally records the local mask path in metadata.
- Sends the same edit prompt to both Gemini models.
- Saves one output image per model.
- Saves text responses when present.
- Saves structured JSON metadata for reproducibility.
- Keeps all output paths configurable.

Requirements
------------
pip install -U google-genai pillow

Authentication
--------------
The script resolves the Gemini API key with the following priority:

1. A direct string assigned in API_KEY_OVERRIDE.
2. A plain text file located at API_KEY_FILE_PATH.
3. The GOOGLE_API_KEY environment variable.
4. The GEMINI_API_KEY environment variable.

The API key text file is expected to contain only the key value.
"""

from __future__ import annotations

# =============================================================================
# IMPORTS
# =============================================================================

import json
import mimetypes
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

# Input RGB image path.
# This should point to the project render that must be edited.
INPUT_RGB_PATH = (
    "output/render_01_out/dataset_v1/rgb.png"
)

# Optional project mask path.
# This path is NOT sent to Gemini as an edit mask.
# It is stored only for metadata traceability.
INPUT_MASK_PATH = (
    "output/render_01_out/dataset_v1/mask_edit.png"
)

# Output root directory.
# All generated images, responses, and metadata are written below this folder.
OUTPUT_DIR = (
    "output/render_01_out/runs_gemini"
)
RUN_NAME_PREFIX = "single_turn"


def _next_run_dir(runs_dir: Path, prefix: str) -> Path:
    import re
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    existing = [
        int(m.group(1))
        for d in runs_dir.iterdir()
        if d.is_dir() and (m := pattern.match(d.name))
    ] if runs_dir.exists() else []
    next_idx = max(existing, default=0) + 1
    return runs_dir / f"{prefix}_{next_idx:03d}"

# Experiment identifier.
# This string is used in folder names and metadata.
EXPERIMENT_NAME = "wall_repaint_semantic_edit"

# Two official Gemini image models to compare.
MODEL_NAMES = [
    "gemini-2.5-flash-image",
    "gemini-3-pro-image-preview",
]

# Prompt used for semantic image editing.
# The text follows the project logic:
# modify wall surfaces while preserving the rest of the scene.
EDIT_PROMPT = """
Edit only the wall surfaces.
Repaint the walls in solid matte crimson red.
Do not modify furniture, floor, ceiling, windows, lighting, shadows,
reflections, camera framing, or geometry.
Preserve the exact composition of the original interior render.
Photorealistic architectural visualization.
""".strip()

# Output modality configuration.
# The official workflow may return both text and image parts.
RESPONSE_MODALITIES = ["TEXT", "IMAGE"]

# Optional image configuration for Gemini 3 image models.
# If USE_IMAGE_CONFIG is False, Gemini is allowed to infer output size
# directly from the input image according to the documented default behavior.
USE_IMAGE_CONFIG = False

# Only used when USE_IMAGE_CONFIG is True.
ASPECT_RATIO = "16:9"
IMAGE_SIZE = "2K"

# Whether a human-readable transcript of textual response parts should be saved.
SAVE_TEXT_RESPONSE = True

# Whether the script should stop immediately on the first model failure.
STOP_ON_FIRST_ERROR = False


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class RunConfig:
    """Stores the experimental configuration for metadata export."""

    experiment_name: str
    api_key_file_path: str
    input_rgb_path: str
    input_mask_path: Optional[str]
    output_dir: str
    model_names: List[str]
    edit_prompt: str
    response_modalities: List[str]
    use_image_config: bool
    aspect_ratio: Optional[str]
    image_size: Optional[str]


@dataclass
class ModelRunResult:
    """Stores the result of one model execution."""

    model_name: str
    success: bool
    elapsed_seconds: float
    output_image_paths: List[str]
    output_text_path: Optional[str]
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
    """
    Resolves the Gemini API key.

    The function checks, in order:
    1. The explicit override string.
    2. The configured API key text file.
    3. Common environment variable names.
    """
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
    """Creates a directory tree if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)


def sanitize_model_name(model_name: str) -> str:
    """Creates a filesystem-safe identifier from a model name."""
    return model_name.replace("/", "_").replace(":", "_")


def guess_mime_type(path: Path) -> str:
    """
    Guesses the MIME type of an image file.

    Gemini accepts PIL images directly, but metadata is recorded here for
    reproducibility and auditability.
    """
    mime_type, _ = mimetypes.guess_type(str(path))
    return mime_type or "application/octet-stream"


def load_input_image(image_path: Path) -> Image.Image:
    """
    Loads the input image with Pillow.

    The image is converted to RGB to avoid mode-specific ambiguity during
    upload to the client library.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Input RGB image not found: {image_path}")
    return Image.open(image_path).convert("RGB")


def build_generate_config() -> types.GenerateContentConfig:
    """
    Builds the Gemini GenerateContentConfig object.

    When USE_IMAGE_CONFIG is disabled, only response modalities are set.
    This follows the documented default behavior in which the output tends
    to match the input image dimensions during editing workflows.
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


def save_text_parts(parts: List[str], output_path: Path) -> None:
    """Saves textual response parts to a UTF-8 text file."""
    text_content = "\n\n".join(parts).strip()
    output_path.write_text(text_content, encoding="utf-8")


def save_json(data: Dict, output_path: Path) -> None:
    """Saves a Python dictionary as formatted JSON."""
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def extract_response_parts(
    response,
    model_output_dir: Path,
) -> Tuple[List[str], List[str]]:
    """
    Extracts text and image parts from a Gemini response.

    Returns
    -------
    A tuple composed of:
    - a list of textual parts
    - a list of saved image file paths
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
            image_path = model_output_dir / f"edited_image_{image_counter:02d}.png"
            image_object.save(image_path)
            image_paths.append(str(image_path))

    return text_parts, image_paths


# =============================================================================
# CORE EXECUTION
# =============================================================================

def run_single_model(
    client: genai.Client,
    model_name: str,
    input_image: Image.Image,
    input_rgb_path: Path,
    input_mask_path: Optional[Path],
    output_root: Path,
    run_config: RunConfig,
) -> ModelRunResult:
    """
    Executes one single-turn Gemini image editing request.

    The request follows the official semantic text-and-image-to-image editing
    pattern: the input image and the textual edit instruction are sent together
    in one generate_content call.
    """
    start_time = time.time()
    safe_model_name = sanitize_model_name(model_name)
    model_output_dir = output_root / safe_model_name
    ensure_directory(model_output_dir)

    output_text_path: Optional[Path] = None
    metadata_path: Optional[Path] = None

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=[EDIT_PROMPT, input_image],
            config=build_generate_config(),
        )

        text_parts, image_paths = extract_response_parts(
            response=response,
            model_output_dir=model_output_dir,
        )

        if SAVE_TEXT_RESPONSE and text_parts:
            output_text_path = model_output_dir / "response_text.txt"
            save_text_parts(text_parts, output_text_path)

        elapsed_seconds = time.time() - start_time

        metadata = {
            "script_name": "12a_gemini_image_edit_compare.py",
            "experiment_name": run_config.experiment_name,
            "model_name": model_name,
            "success": True,
            "timestamp_unix": time.time(),
            "elapsed_seconds": elapsed_seconds,
            "api_key_file_path": run_config.api_key_file_path,
            "input_rgb_path": str(input_rgb_path),
            "input_mask_path": str(input_mask_path) if input_mask_path else None,
            "input_rgb_exists": input_rgb_path.exists(),
            "input_mask_exists": input_mask_path.exists() if input_mask_path else False,
            "input_rgb_mime_type": guess_mime_type(input_rgb_path),
            "edit_prompt": run_config.edit_prompt,
            "response_modalities": run_config.response_modalities,
            "use_image_config": run_config.use_image_config,
            "aspect_ratio": run_config.aspect_ratio,
            "image_size": run_config.image_size,
            "output_image_paths": image_paths,
            "output_text_path": str(output_text_path) if output_text_path else None,
            "notes": [
                "The local project mask is recorded only as metadata.",
                "No binary mask is sent to Gemini in this official workflow.",
                "The request uses semantic image editing with one input image and one instruction prompt.",
            ],
        }

        metadata_path = model_output_dir / "run_metadata.json"
        save_json(metadata, metadata_path)

        return ModelRunResult(
            model_name=model_name,
            success=True,
            elapsed_seconds=elapsed_seconds,
            output_image_paths=image_paths,
            output_text_path=str(output_text_path) if output_text_path else None,
            metadata_path=str(metadata_path),
            error_message=None,
        )

    except Exception as exc:
        elapsed_seconds = time.time() - start_time
        error_text = "".join(traceback.format_exception_only(type(exc), exc)).strip()

        error_metadata = {
            "script_name": "12a_gemini_image_edit_compare.py",
            "experiment_name": run_config.experiment_name,
            "model_name": model_name,
            "success": False,
            "timestamp_unix": time.time(),
            "elapsed_seconds": elapsed_seconds,
            "api_key_file_path": run_config.api_key_file_path,
            "input_rgb_path": str(input_rgb_path),
            "input_mask_path": str(input_mask_path) if input_mask_path else None,
            "edit_prompt": run_config.edit_prompt,
            "error_message": error_text,
        }

        metadata_path = model_output_dir / "run_metadata_error.json"
        save_json(error_metadata, metadata_path)

        return ModelRunResult(
            model_name=model_name,
            success=False,
            elapsed_seconds=elapsed_seconds,
            output_image_paths=[],
            output_text_path=None,
            metadata_path=str(metadata_path),
            error_message=error_text,
        )


def main() -> None:
    """Main entry point for the single-turn Gemini comparison run."""
    api_key = resolve_api_key()

    input_rgb_path = Path(INPUT_RGB_PATH)
    input_mask_path = Path(INPUT_MASK_PATH) if INPUT_MASK_PATH else None
    output_root = _next_run_dir(Path(OUTPUT_DIR), RUN_NAME_PREFIX)

    ensure_directory(output_root)

    if not input_rgb_path.exists():
        raise FileNotFoundError(f"Input RGB image not found: {input_rgb_path}")

    input_image = load_input_image(input_rgb_path)

    run_config = RunConfig(
        experiment_name=EXPERIMENT_NAME,
        api_key_file_path=API_KEY_FILE_PATH,
        input_rgb_path=str(input_rgb_path),
        input_mask_path=str(input_mask_path) if input_mask_path else None,
        output_dir=str(output_root),
        model_names=MODEL_NAMES,
        edit_prompt=EDIT_PROMPT,
        response_modalities=RESPONSE_MODALITIES,
        use_image_config=USE_IMAGE_CONFIG,
        aspect_ratio=ASPECT_RATIO if USE_IMAGE_CONFIG else None,
        image_size=IMAGE_SIZE if USE_IMAGE_CONFIG else None,
    )

    save_json(asdict(run_config), output_root / "run_config.json")

    client = genai.Client(api_key=api_key)

    all_results: List[Dict] = []

    for model_name in MODEL_NAMES:
        result = run_single_model(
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
        print(f"OUTPUT_IMAGES: {len(result.output_image_paths)}")
        if result.error_message:
            print(f"ERROR: {result.error_message}")

        if STOP_ON_FIRST_ERROR and not result.success:
            break

    save_json({"results": all_results}, output_root / "summary_results.json")
    print("=" * 80)
    print("Completed Gemini single-turn comparison run.")


if __name__ == "__main__":
    try:
        main()
    except Exception as main_exc:
        print("Fatal error during execution.")
        print(str(main_exc))
        sys.exit(1)
