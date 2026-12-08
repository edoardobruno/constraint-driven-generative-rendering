"""
Convert a project black/white edit mask to an OpenAI RGBA mask.

OpenAI mask semantics:
- transparent pixels = editable region
- opaque pixels = preserved region

To preserve edge quality, this script maps grayscale continuously to alpha
instead of hard-thresholding. This keeps anti-aliased boundaries intact.
"""

# =============================================================================
# IMPORTS
# =============================================================================

from pathlib import Path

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

INPUT_RGB_PATH = INPUT_SCENE_DIR / "rgb.png"
INPUT_MASK_BW_PATH = INPUT_SCENE_DIR / "mask_edit.png"

OUTPUT_MASK_RGBA_PATH = INPUT_SCENE_DIR / "mask_edit_rgba.png"


# =============================================================================
# MASK CONVERSION PARAMETERS
# =============================================================================

"""
If white pixels represent the editable region, keep True.
If black pixels represent the editable region, set False.
"""

WHITE_MEANS_EDITABLE = True


# =============================================================================
# LOAD IMAGES
# =============================================================================

with Image.open(INPUT_RGB_PATH) as rgb_image:
    rgb_size = rgb_image.size

with Image.open(INPUT_MASK_BW_PATH) as mask_image:
    bw_mask = mask_image.convert("L")

if bw_mask.size != rgb_size:
    raise ValueError(
        f"Mask size {bw_mask.size} does not match RGB size {rgb_size}"
    )


# =============================================================================
# CREATE RGBA MASK
# =============================================================================

if WHITE_MEANS_EDITABLE:
    # White (255) -> alpha 0 (transparent), black (0) -> alpha 255 (opaque).
    alpha_mask = bw_mask.point(lambda px: 255 - px)
else:
    # Black (0) -> alpha 0 (transparent), white (255) -> alpha 255 (opaque).
    alpha_mask = bw_mask.copy()

rgba_mask = Image.new("RGBA", bw_mask.size, (0, 0, 0, 255))
rgba_mask.putalpha(alpha_mask)


# =============================================================================
# SAVE OUTPUT
# =============================================================================

rgba_mask.save(OUTPUT_MASK_RGBA_PATH, format="PNG")

print(f"Saved converted mask: {OUTPUT_MASK_RGBA_PATH}")
