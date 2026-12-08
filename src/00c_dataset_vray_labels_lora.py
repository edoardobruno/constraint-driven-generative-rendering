"""
Build a LoRA-ready dataset from V-Ray variant renders.

The script reads images from ``input/dataset_varianti_vray`` whose filenames encode:
- scene id: ``S01``
- edited object: ``Ewall`` / ``Efloor`` / ``Esofa`` / ``Enone``
- action: ``Arp`` / ``Amat`` / ``Anone``
- target payload: ``Tsand_beige`` / ``Tm_concrete_light`` / ``Tnone``
- variant id: ``V002``

For each source image, the script copies the file into
``input/dataset_varianti_vray_lora`` using a LoRA-friendly name such as:
- ``wall_sand_beige_vray001.jpg``
- ``floor_concrete_light_vray001.jpg``
- ``sofa_fabric_beige_vray001.jpg``
- ``wall_tnone_vray001.jpg``

It also creates a paired ``.txt`` caption with the same stem and writes a
``manifest.csv`` file for traceability.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SOURCE_DIR = PROJECT_ROOT / "input" / "dataset_varianti_vray"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "input" / "dataset_varianti_vray_lora"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
TRIGGER_TOKEN = "pwarchviz"
CONTEXT_TOKEN = "interior_render"

SOURCE_STEM_RE = re.compile(
    r"^S(?P<scene>\d{2})_E(?P<edit>[a-z]+)_A(?P<action>[a-z]+)_T(?P<target>.+?)_V(?P<variant>\d{3})$",
    flags=re.IGNORECASE,
)

ACTION_LABEL_BY_CODE = {
    "rp": "repaint",
    "mat": "material",
    "none": "baseline",
}

VALUE_PREFIX_BY_EDIT = {
    "wall": "wall_color",
    "floor": "floor_material",
    "sofa": "sofa_material",
}


@dataclass(frozen=True)
class ParsedVariant:
    source_path: Path
    source_stem: str
    source_name: str
    scene_id: str
    edit: str
    action_code: str
    action_label: str
    raw_target: str
    normalized_value: str
    variant_id: str

    @property
    def is_tnone(self) -> bool:
        return self.edit == "none" or self.action_code == "none" or self.normalized_value == "none"

    @property
    def output_stem(self) -> str:
        if self.is_tnone:
            return f"wall_tnone_vray{int(self.scene_id):03d}"
        return f"{self.edit}_{self.normalized_value}_vray{int(self.scene_id):03d}"

    @property
    def caption(self) -> str:
        if self.is_tnone:
            return f"{TRIGGER_TOKEN}, {CONTEXT_TOKEN}, baseline"

        edit_token = f"edit_{self.edit}"
        value_prefix = VALUE_PREFIX_BY_EDIT[self.edit]
        value_token = f"{value_prefix}_{self.normalized_value}"
        return f"{TRIGGER_TOKEN}, {CONTEXT_TOKEN}, {edit_token}, {self.action_label}, {value_token}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rename dataset_varianti_vray files into a LoRA-ready dataset with paired captions."
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output image/txt files when names collide.",
    )
    parser.add_argument(
        "--manifest-name",
        default="manifest.csv",
        help="CSV manifest written in the output directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned outputs without writing files.",
    )
    return parser.parse_args()


def normalize_token(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value


def normalize_target_value(edit: str, raw_target: str) -> str:
    value = normalize_token(raw_target)

    if value == "none":
        return value

    if value.startswith("m_"):
        value = value[2:]

    if edit == "none":
        return "none"

    if not value:
        raise ValueError("Empty target value after normalization.")

    return value


def parse_source_image(path: Path) -> ParsedVariant:
    match = SOURCE_STEM_RE.match(path.stem)
    if not match:
        raise ValueError(
            f"Unsupported filename format: '{path.name}'. "
            "Expected pattern like 'S01_Efloor_Amat_Tm_concrete_light_V009.jpg'."
        )

    scene_id = match.group("scene")
    edit = normalize_token(match.group("edit"))
    action_code = normalize_token(match.group("action"))
    raw_target = match.group("target")
    variant_id = match.group("variant")

    if action_code not in ACTION_LABEL_BY_CODE:
        raise ValueError(f"Unsupported action code '{action_code}' in '{path.name}'.")

    normalized_value = normalize_target_value(edit=edit, raw_target=raw_target)

    if edit not in VALUE_PREFIX_BY_EDIT and edit != "none":
        raise ValueError(f"Unsupported edit target '{edit}' in '{path.name}'.")

    return ParsedVariant(
        source_path=path,
        source_stem=path.stem,
        source_name=path.name,
        scene_id=scene_id,
        edit=edit,
        action_code=action_code,
        action_label=ACTION_LABEL_BY_CODE[action_code],
        raw_target=raw_target,
        normalized_value=normalized_value,
        variant_id=variant_id,
    )


def iter_source_images(source_dir: Path) -> list[Path]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    return sorted(
        [p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )


def ensure_output_available(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {path}. Use --overwrite to replace it."
        )


def write_text_file(path: Path, content: str) -> None:
    path.write_text(content.strip() + "\n", encoding="utf-8")


def build_manifest_rows(parsed_items: list[ParsedVariant]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for item in parsed_items:
        rows.append(
            {
                "source_name": item.source_name,
                "source_stem": item.source_stem,
                "scene_id": item.scene_id,
                "variant_id": item.variant_id,
                "edit": item.edit,
                "action_code": item.action_code,
                "action_label": item.action_label,
                "raw_target": item.raw_target,
                "normalized_value": item.normalized_value,
                "output_stem": item.output_stem,
                "output_image": f"{item.output_stem}{item.source_path.suffix.lower()}",
                "output_txt": f"{item.output_stem}.txt",
                "caption": item.caption,
            }
        )
    return rows


def write_manifest(manifest_path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "source_name",
        "source_stem",
        "scene_id",
        "variant_id",
        "edit",
        "action_code",
        "action_label",
        "raw_target",
        "normalized_value",
        "output_stem",
        "output_image",
        "output_txt",
        "caption",
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_dataset(
    source_dir: Path,
    output_dir: Path,
    manifest_name: str,
    overwrite: bool,
    dry_run: bool,
) -> dict[str, int]:
    source_images = iter_source_images(source_dir)
    if not source_images:
        raise FileNotFoundError(f"No images found in source directory: {source_dir}")

    parsed_items = [parse_source_image(path) for path in source_images]

    seen_output_stems: dict[str, str] = {}
    for item in parsed_items:
        existing = seen_output_stems.get(item.output_stem)
        if existing is not None:
            raise ValueError(
                f"Output stem collision: '{item.output_stem}' from '{item.source_name}' "
                f"and '{existing}'."
            )
        seen_output_stems[item.output_stem] = item.source_name

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    created_images = 0
    created_txt = 0
    tnone_count = 0
    edit_count = 0

    for item in parsed_items:
        image_dst = output_dir / f"{item.output_stem}{item.source_path.suffix.lower()}"
        txt_dst = output_dir / f"{item.output_stem}.txt"

        if not dry_run:
            ensure_output_available(image_dst, overwrite=overwrite)
            ensure_output_available(txt_dst, overwrite=overwrite)
            shutil.copy2(item.source_path, image_dst)
            write_text_file(txt_dst, item.caption)

        created_images += 1
        created_txt += 1
        if item.is_tnone:
            tnone_count += 1
        else:
            edit_count += 1

    manifest_rows = build_manifest_rows(parsed_items)
    manifest_path = output_dir / manifest_name
    if not dry_run:
        write_manifest(manifest_path, manifest_rows)

    return {
        "images_found": len(source_images),
        "images_created": created_images,
        "txt_created": created_txt,
        "tnone_count": tnone_count,
        "edit_count": edit_count,
    }


def main() -> None:
    args = parse_args()
    summary = build_dataset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        manifest_name=args.manifest_name,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )

    print("LoRA dataset build completed.")
    print(f"source_dir: {args.source_dir}")
    print(f"output_dir: {args.output_dir}")
    print(f"dry_run: {args.dry_run}")
    print(f"images_found: {summary['images_found']}")
    print(f"images_created: {summary['images_created']}")
    print(f"txt_created: {summary['txt_created']}")
    print(f"tnone_count: {summary['tnone_count']}")
    print(f"edit_count: {summary['edit_count']}")
    if not args.dry_run:
        print(f"manifest: {args.output_dir / args.manifest_name}")


if __name__ == "__main__":
    main()




