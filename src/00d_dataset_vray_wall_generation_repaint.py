from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Input dataset directory containing the 5 white baseline scenes and the 5 wall masks.
INPUT_DATASET_DIR = Path(
    "input/dataset_lora_vray_wall"
)

# Colors dictionary JSON path.
COLORS_DICTIONARY_JSON = Path(
    "src/colors_dictionary/colors_dictionary_300.json"
)

# Output dataset directory.
OUTPUT_DATASET_DIR = Path(
    "input/dataset_lora_vray_wall_color300"
)


# =============================================================================
# DATASET CONFIGURATION
# =============================================================================

# The script uses the five white baseline scenes as input sources.
BASE_SCENE_IDS = ["001", "002", "003", "004", "005"]

# Input filename templates.
BASE_IMAGE_TEMPLATE = "wall_white_vray{scene_id}.jpg"
MASK_IMAGE_TEMPLATE = "wall_mask_vray{scene_id}.png"

# Output filename templates.
OUTPUT_IMAGE_TEMPLATE = "wall_{color_slug}_vray{scene_id}.jpg"
OUTPUT_TXT_TEMPLATE = "wall_{color_slug}_vray{scene_id}.txt"

# TXT caption template kept coherent with the current LoRA wall dataset.
TXT_TEMPLATE = "pwarchviz, interior_render, edit_wall, repaint, wall_color_{color_slug}"


# =============================================================================
# IMAGE GENERATION PARAMETERS
# =============================================================================

# Multiply blend opacity.
# 0.65 means that 65 percent of the multiply result is blended over the original
# image inside the masked area.
MULTIPLY_OPACITY = 0.65

# When True, the script uses the mask grayscale values directly as alpha.
# This preserves the original anti-aliased contour from the source mask.
MASK_USE_SOURCE_ALPHA = True

# Mask threshold used only when MASK_USE_SOURCE_ALPHA is False.
# Pixels >= threshold are treated as editable wall region.
MASK_THRESHOLD = 180

# Positive values apply a light erosion before compositing.
# With precise masks this should remain 0.
MASK_ERODE_PX = 0

# Compatibility parameter kept from previous revisions.
# No Gaussian blur is applied in the current workflow.
MASK_FEATHER_RADIUS_PX = 0

# Optional ROI desaturation strength before color blend.
# 0.00 disables desaturation, 1.00 fully removes saturation in ROI.
ROI_DESATURATION_STRENGTH = 0.15

# JPEG saving quality.
JPEG_QUALITY = 95

# When True, existing files are overwritten.
OVERWRITE_EXISTING = True


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def safe_slug(text: str) -> str:
    """
    Converts a color name into a dataset-safe slug.

    The function normalizes unicode characters, removes unsupported symbols,
    converts whitespace and hyphens to underscores, and lowercases the result.
    """
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower().strip()
    text = text.replace("-", "_")
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^a-z0-9_]", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def load_colors_dictionary(json_path: Path) -> dict[str, list[int]]:
    """
    Loads the colors dictionary.

    Expected format:
    {
        "beige": [210, 198, 176],
        "violet": [132, 86, 192],
        ...
    }

    The function validates that each entry contains exactly three numeric RGB values.
    """
    if not json_path.exists():
        raise FileNotFoundError(f"Colors dictionary not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("The colors dictionary JSON must contain an object at top level.")

    validated: dict[str, list[int]] = {}

    for color_name, rgb in data.items():
        if not isinstance(color_name, str):
            continue
        if not isinstance(rgb, (list, tuple)) or len(rgb) != 3:
            continue

        try:
            rgb_u8 = [int(round(float(v))) for v in rgb]
        except Exception:
            continue

        rgb_u8 = [max(0, min(255, v)) for v in rgb_u8]
        validated[color_name] = rgb_u8

    if not validated:
        raise ValueError("No valid RGB entries were found in the colors dictionary.")

    return validated


def load_rgb_image(path: Path) -> np.ndarray:
    """
    Loads an image as uint8 RGB numpy array with shape (H, W, 3).
    """
    if not path.exists():
        raise FileNotFoundError(f"RGB image not found: {path}")

    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    return arr


def load_mask_grayscale(path: Path, expected_size: tuple[int, int]) -> np.ndarray:
    """
    Loads a mask image as uint8 grayscale and validates image size.
    """
    if not path.exists():
        raise FileNotFoundError(f"Mask image not found: {path}")

    mask_img = Image.open(path).convert("L")
    if mask_img.size != expected_size:
        raise ValueError(
            f"Mask size mismatch for {path.name}. "
            f"Expected {expected_size}, found {mask_img.size}."
        )

    return np.array(mask_img, dtype=np.uint8)


def build_effective_mask_alpha(mask_gray: np.ndarray) -> np.ndarray:
    """
    Builds the effective alpha mask in [0, 1].

    When MASK_USE_SOURCE_ALPHA is True, the original grayscale mask is used as alpha.
    When MASK_USE_SOURCE_ALPHA is False, thresholded binary mask is used instead.
    Optional erosion can be applied in both modes.
    """
    if mask_gray.dtype != np.uint8:
        raise ValueError("The grayscale mask must be uint8.")

    if MASK_USE_SOURCE_ALPHA:
        work_img = Image.fromarray(mask_gray, mode="L")
        if MASK_ERODE_PX > 0:
            kernel_size = (2 * int(MASK_ERODE_PX)) + 1
            work_img = work_img.filter(ImageFilter.MinFilter(size=kernel_size))
        alpha = np.array(work_img, dtype=np.float32) / 255.0
        return np.clip(alpha, 0.0, 1.0)

    mask_bin = np.where(mask_gray >= int(MASK_THRESHOLD), 255, 0).astype(np.uint8)
    work_img = Image.fromarray(mask_bin, mode="L")
    if MASK_ERODE_PX > 0:
        kernel_size = (2 * int(MASK_ERODE_PX)) + 1
        work_img = work_img.filter(ImageFilter.MinFilter(size=kernel_size))
    hard = np.array(work_img, dtype=np.uint8)
    hard = np.where(hard > 0, 255, 0).astype(np.uint8)
    return hard.astype(np.float32) / 255.0


def desaturate_roi(base_rgb: np.ndarray, mask_alpha: np.ndarray, strength: float) -> np.ndarray:
    """
    Applies optional ROI desaturation while preserving luminance structure.
    """
    if strength <= 0.0:
        return base_rgb

    strength = float(np.clip(strength, 0.0, 1.0))

    base_f = base_rgb.astype(np.float32)
    luma = (
        (0.2126 * base_f[:, :, 0])
        + (0.7152 * base_f[:, :, 1])
        + (0.0722 * base_f[:, :, 2])
    )
    gray_f = np.stack([luma, luma, luma], axis=2)

    desat_full = ((1.0 - strength) * base_f) + (strength * gray_f)

    mask_f = mask_alpha.astype(np.float32).reshape(mask_alpha.shape[0], mask_alpha.shape[1], 1)
    out_f = (mask_f * desat_full) + ((1.0 - mask_f) * base_f)
    return np.clip(np.round(out_f), 0, 255).astype(np.uint8)


def multiply_blend_with_opacity(
    base_rgb: np.ndarray,
    color_rgb: list[int],
    mask_alpha: np.ndarray,
    opacity: float,
) -> np.ndarray:
    """
    Applies a Photoshop-like multiply blend in the mask ROI.

    Formula:
        multiply = base * color / 255
        blended = (1 - opacity) * base + opacity * multiply

    The final compositing uses the effective alpha mask.
    """
    base_f = base_rgb.astype(np.float32)

    color_arr = np.array(color_rgb, dtype=np.float32).reshape(1, 1, 3)
    multiply_f = (base_f * color_arr) / 255.0
    blended_f = ((1.0 - opacity) * base_f) + (opacity * multiply_f)

    mask_f = mask_alpha.astype(np.float32).reshape(mask_alpha.shape[0], mask_alpha.shape[1], 1)
    out_f = (mask_f * blended_f) + ((1.0 - mask_f) * base_f)
    out_u8 = np.clip(np.round(out_f), 0, 255).astype(np.uint8)
    return out_u8


def save_jpg(arr_rgb: np.ndarray, out_path: Path, quality: int) -> None:
    """
    Saves an RGB numpy array as JPEG.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr_rgb, mode="RGB")
    img.save(out_path, format="JPEG", quality=quality, subsampling=0)


def save_txt(text: str, out_path: Path) -> None:
    """
    Saves the TXT caption file.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text.strip() + "\n", encoding="utf-8")


# =============================================================================
# MAIN GENERATION LOGIC
# =============================================================================

def main() -> None:
    """
    Generates the synthetic wall repaint dataset from the white baseline scenes.

    For each scene id and for each color in the dictionary:
    - the corresponding white baseline image is loaded
    - the corresponding wall mask is loaded
    - the effective alpha mask is built from the source mask
    - optional ROI desaturation is applied
    - the color is applied in multiply mode with configurable opacity
    - the output JPG is saved with coherent naming
    - the matching TXT file is saved
    """
    OUTPUT_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    colors_dict = load_colors_dictionary(COLORS_DICTIONARY_JSON)

    total_colors = len(colors_dict)
    total_expected_images = total_colors * len(BASE_SCENE_IDS)

    print("Synthetic wall dataset generation started.")
    print(f"Input dataset directory: {INPUT_DATASET_DIR}")
    print(f"Colors dictionary path: {COLORS_DICTIONARY_JSON}")
    print(f"Output dataset directory: {OUTPUT_DATASET_DIR}")
    print(f"Colors loaded: {total_colors}")
    print(f"Base scenes used: {len(BASE_SCENE_IDS)}")
    print(f"Expected JPG outputs: {total_expected_images}")
    print(f"Expected TXT outputs: {total_expected_images}")
    print(f"Multiply opacity: {MULTIPLY_OPACITY:.2f}")
    print(f"Mask uses source alpha: {MASK_USE_SOURCE_ALPHA}")
    print(f"Mask threshold (fallback): {MASK_THRESHOLD}")
    print(f"Mask erosion px: {MASK_ERODE_PX}")
    print(f"Mask feather radius px (compat): {MASK_FEATHER_RADIUS_PX}")
    print(f"ROI desaturation strength: {ROI_DESATURATION_STRENGTH:.2f}")
    print()

    written_images = 0
    written_txt = 0
    skipped_existing = 0

    for scene_id in BASE_SCENE_IDS:
        base_image_path = INPUT_DATASET_DIR / BASE_IMAGE_TEMPLATE.format(scene_id=scene_id)
        mask_image_path = INPUT_DATASET_DIR / MASK_IMAGE_TEMPLATE.format(scene_id=scene_id)

        base_rgb = load_rgb_image(base_image_path)
        height, width = base_rgb.shape[:2]
        mask_gray = load_mask_grayscale(mask_image_path, expected_size=(width, height))
        mask_alpha = build_effective_mask_alpha(mask_gray=mask_gray)
        base_for_blend = desaturate_roi(
            base_rgb=base_rgb,
            mask_alpha=mask_alpha,
            strength=ROI_DESATURATION_STRENGTH,
        )

        for color_name, color_rgb in colors_dict.items():
            color_slug = safe_slug(color_name)

            if not color_slug:
                continue

            out_img_path = OUTPUT_DATASET_DIR / OUTPUT_IMAGE_TEMPLATE.format(
                color_slug=color_slug,
                scene_id=scene_id,
            )
            out_txt_path = OUTPUT_DATASET_DIR / OUTPUT_TXT_TEMPLATE.format(
                color_slug=color_slug,
                scene_id=scene_id,
            )

            if not OVERWRITE_EXISTING and (out_img_path.exists() or out_txt_path.exists()):
                skipped_existing += 1
                continue

            out_rgb = multiply_blend_with_opacity(
                base_rgb=base_for_blend,
                color_rgb=color_rgb,
                mask_alpha=mask_alpha,
                opacity=MULTIPLY_OPACITY,
            )

            txt_caption = TXT_TEMPLATE.format(color_slug=color_slug)

            save_jpg(out_rgb, out_img_path, quality=JPEG_QUALITY)
            save_txt(txt_caption, out_txt_path)

            written_images += 1
            written_txt += 1

    print()
    print("Synthetic wall dataset generation completed.")
    print(f"JPG files written: {written_images}")
    print(f"TXT files written: {written_txt}")
    print(f"Skipped existing pairs: {skipped_existing}")
    print(f"Output directory: {OUTPUT_DATASET_DIR}")


if __name__ == "__main__":
    main()
