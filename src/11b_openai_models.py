"""
OpenAI image edit benchmark
=====================================================================

This script applies the same editing prompt to a project input image
using one or more OpenAI image edit models.

The script supports optional mask usage through a boolean switch.

All paths are configurable and built from the project root.
"""

# =============================================================================
# IMPORTS
# =============================================================================

import os
import json
import time
import base64
from io import BytesIO
from pathlib import Path

from openai import OpenAI
from PIL import Image


# =============================================================================
# PATH CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(
    "."
)

INPUT_SCENE_DIR = (
    PROJECT_ROOT
    / "output"
    / "render_01_out"
    / "dataset_v1"
)

INPUT_IMAGE_PATH = INPUT_SCENE_DIR / "rgb.png"

"""
The RGBA mask must already be prepared by the separate conversion script.
"""

INPUT_MASK_RGBA_PATH = INPUT_SCENE_DIR / "mask_edit_rgba.png"
OPENAI_API_KEY_PATH = PROJECT_ROOT / "src" / "secrets" / "api_openai.txt"

OPENAI_RUNS_DIR = PROJECT_ROOT / "output" / "render_01_out" / "runs_openai"
RUN_NAME_PREFIX = "run_openai"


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


RUN_DIR = _next_run_dir(OPENAI_RUNS_DIR, RUN_NAME_PREFIX)
RUN_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# EXPERIMENT CONFIGURATION
# =============================================================================

USE_MASK = True

"""
Only models supported by the official image edit endpoint should be used here.

DALL-E 3 is not supported for image editing with input images in this endpoint.
If a DALL-E 3 test is needed, it should be implemented as a separate
text-only generation script.
"""

MODELS = [
    "gpt-image-1.5",
    "gpt-image-1",
    "gpt-image-1-mini",
]


PROMPT = """
Edit only the wall surfaces.
Repaint the walls in solid matte crimson red.
Do not modify furniture, floor, ceiling, windows, lighting, shadows,
reflections, camera framing, or geometry.
Preserve the exact composition of the original interior render.
Photorealistic architectural visualization.
""".strip()

OUTPUT_FORMAT = "png"
N_IMAGES = 1

"""
Requested output size for GPT image models.
Supported values: "auto", "1024x1024", "1536x1024", "1024x1536".
"""

IMAGE_SIZE = "auto"

"""
Requested output quality for GPT image models.
Supported values: "auto", "high", "medium", "low".
"""

IMAGE_QUALITY = "auto"

"""
Controls preservation strength of input image details.
Officially supported on images.edit for gpt-image-1 with values: "low", "high".
"""

USE_INPUT_FIDELITY = False       # only for gpt-image-1
INPUT_FIDELITY_LEVEL = "high"

"""
If True, each model output is aligned to the input image resolution.
If aspect ratios differ, center-crop is applied before resize to avoid stretching.
Saving behavior:
- False: save only native model output.
- True: save both native model output and resized output.
"""

RESIZE_OUTPUT_TO_INPUT = True


# =============================================================================
# LOAD FILES
# =============================================================================


def load_openai_api_key() -> str:
    """
    Priority:
    1) OPENAI_API_KEY environment variable
    2) plain text file at OPENAI_API_KEY_PATH
    """
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key

    if not OPENAI_API_KEY_PATH.exists():
        raise FileNotFoundError(
            f"OpenAI API key file not found: {OPENAI_API_KEY_PATH}"
        )

    file_key = OPENAI_API_KEY_PATH.read_text(encoding="utf-8").strip()
    if not file_key:
        raise ValueError(f"OpenAI API key file is empty: {OPENAI_API_KEY_PATH}")

    return file_key


def get_image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        return image.size


def align_image_to_target_size(
    input_image: Image.Image,
    target_size: tuple[int, int],
) -> tuple[Image.Image, dict]:
    src_w, src_h = input_image.size
    tgt_w, tgt_h = target_size

    details = {
        "resize_applied": False,
        "resize_method": "none",
        "crop_box": None,
    }

    if (src_w, src_h) == (tgt_w, tgt_h):
        return input_image.copy(), details

    src_ratio = src_w / src_h
    tgt_ratio = tgt_w / tgt_h

    working_image = input_image

    if abs(src_ratio - tgt_ratio) > 1e-9:
        if src_ratio > tgt_ratio:
            crop_w = int(round(src_h * tgt_ratio))
            left = max(0, (src_w - crop_w) // 2)
            right = left + crop_w
            crop_box = (left, 0, right, src_h)
        else:
            crop_h = int(round(src_w / tgt_ratio))
            top = max(0, (src_h - crop_h) // 2)
            bottom = top + crop_h
            crop_box = (0, top, src_w, bottom)

        working_image = working_image.crop(crop_box)
        details["crop_box"] = list(crop_box)
        details["resize_method"] = "center_crop_then_resize"
    else:
        details["resize_method"] = "direct_resize"

    output_image = working_image.resize((tgt_w, tgt_h), Image.Resampling.LANCZOS)
    details["resize_applied"] = True
    return output_image, details


if not INPUT_IMAGE_PATH.exists():
    raise FileNotFoundError(f"Input image not found: {INPUT_IMAGE_PATH}")

if USE_MASK and not INPUT_MASK_RGBA_PATH.exists():
    raise FileNotFoundError(f"Converted RGBA mask not found: {INPUT_MASK_RGBA_PATH}")

input_size = get_image_size(INPUT_IMAGE_PATH)
api_key = load_openai_api_key()
client = OpenAI(api_key=api_key)


# =============================================================================
# RUN BENCHMARK
# =============================================================================

for model_name in MODELS:

    print(f"Running model: {model_name}")
    model_start_time = time.time()

    with open(INPUT_IMAGE_PATH, "rb") as image_file:

        request_kwargs = {
            "model": model_name,
            "image": image_file,
            "prompt": PROMPT,
            "n": N_IMAGES,
        }

        """
        GPT Image models support explicit output format selection.
        """

        if model_name.startswith("gpt-image-"):
            request_kwargs["output_format"] = OUTPUT_FORMAT
            request_kwargs["size"] = IMAGE_SIZE
            request_kwargs["quality"] = IMAGE_QUALITY
            if model_name == "gpt-image-1" and USE_INPUT_FIDELITY:
                request_kwargs["input_fidelity"] = INPUT_FIDELITY_LEVEL

        """
        The mask is attached only when enabled.
        """

        if USE_MASK:
            with open(INPUT_MASK_RGBA_PATH, "rb") as mask_file:
                request_kwargs["mask"] = mask_file
                response = client.images.edit(**request_kwargs)
        else:
            response = client.images.edit(**request_kwargs)

    if not response.data or not getattr(response.data[0], "b64_json", None):
        print(f"No base64 image returned by model: {model_name}")
        metadata_path = RUN_DIR / f"{model_name}_metadata.json"
        metadata = {
            "model": model_name,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.time() - model_start_time, 3),
            "status": "no_b64_image_returned",
            "input_image_path": str(INPUT_IMAGE_PATH),
            "input_size": [input_size[0], input_size[1]],
            "output_image_path": None,
            "output_native_path": None,
            "output_resized_path": None,
            "use_mask": USE_MASK,
            "resize_output_to_input": RESIZE_OUTPUT_TO_INPUT,
            "prompt": PROMPT,
            "n_images": N_IMAGES,
            "output_format": OUTPUT_FORMAT,
            "image_size": IMAGE_SIZE,
            "image_quality": IMAGE_QUALITY,
            "use_input_fidelity": USE_INPUT_FIDELITY,
            "input_fidelity": (
                INPUT_FIDELITY_LEVEL
                if model_name == "gpt-image-1" and USE_INPUT_FIDELITY
                else None
            ),
        }
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"Saved metadata: {metadata_path}")
        continue

    image_bytes = base64.b64decode(response.data[0].b64_json)
    native_output_path = RUN_DIR / f"{model_name}_native.{OUTPUT_FORMAT.lower()}"

    with open(native_output_path, "wb") as native_file:
        native_file.write(image_bytes)

    with Image.open(BytesIO(image_bytes)) as raw_image:
        raw_rgb = raw_image.convert("RGB")
        raw_size = raw_rgb.size

        resize_details = {
            "resize_applied": False,
            "resize_method": "none",
            "crop_box": None,
        }

        if RESIZE_OUTPUT_TO_INPUT:
            final_image, resize_details = align_image_to_target_size(raw_rgb, input_size)
            output_resized_path = RUN_DIR / f"{model_name}_output.png"
            final_image.save(output_resized_path, format="PNG")
            output_image_path = output_resized_path
            final_size = final_image.size
        else:
            output_resized_path = None
            output_image_path = native_output_path
            final_size = raw_size

    metadata_path = RUN_DIR / f"{model_name}_metadata.json"
    metadata = {
        "model": model_name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - model_start_time, 3),
        "status": "success",
        "input_image_path": str(INPUT_IMAGE_PATH),
        "input_size": [input_size[0], input_size[1]],
        "output_image_path": str(output_image_path),
        "output_native_path": str(native_output_path),
        "output_resized_path": (
            str(output_resized_path) if output_resized_path is not None else None
        ),
        "output_size_raw": [raw_size[0], raw_size[1]],
        "output_size_final": [final_size[0], final_size[1]],
        "use_mask": USE_MASK,
        "resize_output_to_input": RESIZE_OUTPUT_TO_INPUT,
        "resize_applied": resize_details["resize_applied"],
        "resize_method": resize_details["resize_method"],
        "crop_box": resize_details["crop_box"],
        "prompt": PROMPT,
        "n_images": N_IMAGES,
        "output_format": OUTPUT_FORMAT,
        "image_size": IMAGE_SIZE,
        "image_quality": IMAGE_QUALITY,
        "use_input_fidelity": USE_INPUT_FIDELITY,
        "input_fidelity": (
            INPUT_FIDELITY_LEVEL
            if model_name == "gpt-image-1" and USE_INPUT_FIDELITY
            else None
        ),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Saved native: {native_output_path}")
    if output_resized_path is not None:
        print(f"Saved resized: {output_resized_path}")
    print(f"Saved metadata: {metadata_path}")

print("OpenAI image edit run completed")
