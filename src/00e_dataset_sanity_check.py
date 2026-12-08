"""
Script: 00e_sanity_check.py

Goal:
- Run a sanity check on dataset_lora_update folder.
- Verify JPG/TXT pairing consistency.
- Generate metadata.jsonl in the same folder using only valid image+caption pairs.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATASET_DIR = PROJECT_ROOT / "input" / "dataset_lora_vray_wall_color300"
DEFAULT_METADATA_NAME = "metadata.jsonl"
DEFAULT_DEBUG_DIR_NAME = "debug_check"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sanity check dataset pairs (jpg/txt) and regenerate metadata.jsonl."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--metadata-name", default=DEFAULT_METADATA_NAME)
    parser.add_argument("--debug-dir-name", default=DEFAULT_DEBUG_DIR_NAME)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if missing pairs / empty captions are found.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def list_files(dataset_dir: Path) -> Tuple[List[Path], List[Path]]:
    images = sorted(
        [p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )
    txts = sorted(
        [p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"],
        key=lambda p: p.name.lower(),
    )
    return images, txts


def build_stem_map(paths: List[Path]) -> Dict[str, List[Path]]:
    out: Dict[str, List[Path]] = {}
    for p in paths:
        out.setdefault(p.stem.lower(), []).append(p)
    return out


def load_caption(txt_path: Path) -> str:
    return txt_path.read_text(encoding="utf-8", errors="ignore").strip()


def run_sanity_and_prepare_rows(dataset_dir: Path) -> Tuple[List[dict], dict, Dict[str, List[Path]], Dict[str, List[Path]]]:
    images, txts = list_files(dataset_dir)
    image_map = build_stem_map(images)
    txt_map = build_stem_map(txts)

    duplicate_image_stems = sorted([k for k, v in image_map.items() if len(v) > 1])
    duplicate_txt_stems = sorted([k for k, v in txt_map.items() if len(v) > 1])

    image_stems = set(image_map.keys())
    txt_stems = set(txt_map.keys())

    missing_txt_stems = sorted(image_stems - txt_stems)
    orphan_txt_stems = sorted(txt_stems - image_stems)
    paired_stems = sorted(image_stems & txt_stems)

    rows: List[dict] = []
    empty_caption_files: List[str] = []
    empty_caption_stems: List[str] = []

    for stem in paired_stems:
        img = image_map[stem][0]
        txt = txt_map[stem][0]
        caption = load_caption(txt)
        if not caption:
            empty_caption_files.append(txt.name)
            empty_caption_stems.append(stem)
            continue
        rows.append({"file_name": img.name, "text": caption})

    report = {
        "images_total": len(images),
        "txt_total": len(txts),
        "paired_total": len(paired_stems),
        "rows_ready": len(rows),
        "missing_txt_total": len(missing_txt_stems),
        "orphan_txt_total": len(orphan_txt_stems),
        "empty_caption_total": len(empty_caption_files),
        "duplicate_image_stems_total": len(duplicate_image_stems),
        "duplicate_txt_stems_total": len(duplicate_txt_stems),
        "missing_txt_stems": missing_txt_stems,
        "orphan_txt_stems": orphan_txt_stems,
        "empty_caption_files": empty_caption_files,
        "empty_caption_stems": empty_caption_stems,
        "duplicate_image_stems": duplicate_image_stems,
        "duplicate_txt_stems": duplicate_txt_stems,
    }
    return rows, report, image_map, txt_map


def collect_files_to_move(
    report: dict,
    image_map: Dict[str, List[Path]],
    txt_map: Dict[str, List[Path]],
) -> Set[Path]:
    to_move: Set[Path] = set()

    # Images without TXT
    for stem in report["missing_txt_stems"]:
        for p in image_map.get(stem, []):
            to_move.add(p)

    # TXT without image
    for stem in report["orphan_txt_stems"]:
        for p in txt_map.get(stem, []):
            to_move.add(p)

    # Empty caption pairs -> move both image and txt
    for stem in report["empty_caption_stems"]:
        for p in image_map.get(stem, []):
            to_move.add(p)
        for p in txt_map.get(stem, []):
            to_move.add(p)

    # Duplicates: keep first file, move the others
    for stem in report["duplicate_image_stems"]:
        files = sorted(image_map.get(stem, []), key=lambda x: x.name.lower())
        for p in files[1:]:
            to_move.add(p)
    for stem in report["duplicate_txt_stems"]:
        files = sorted(txt_map.get(stem, []), key=lambda x: x.name.lower())
        for p in files[1:]:
            to_move.add(p)

    return to_move


def move_files_to_debug(files: Set[Path], debug_dir: Path) -> int:
    if not files:
        return 0
    debug_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for src in sorted(files, key=lambda p: p.name.lower()):
        dst = debug_dir / src.name
        if dst.exists():
            stem = dst.stem
            suffix = dst.suffix
            k = 1
            while True:
                candidate = debug_dir / f"{stem}__dup{k}{suffix}"
                if not candidate.exists():
                    dst = candidate
                    break
                k += 1
        shutil.move(str(src), str(dst))
        moved += 1
    return moved


def write_metadata(metadata_path: Path, rows: List[dict]) -> None:
    with metadata_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_preview(title: str, items: List[str], limit: int = 10) -> None:
    if not items:
        return
    print(f"{title}: {len(items)}")
    for item in items[:limit]:
        print(f"  - {item}")
    if len(items) > limit:
        print(f"  ... (+{len(items) - limit} more)")


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    rows, report, image_map, txt_map = run_sanity_and_prepare_rows(dataset_dir)
    metadata_path = dataset_dir / args.metadata_name
    debug_dir = dataset_dir / args.debug_dir_name

    print("Sanity check report:")
    print(f"  dataset_dir: {dataset_dir}")
    print(f"  images_total: {report['images_total']}")
    print(f"  txt_total: {report['txt_total']}")
    print(f"  paired_total: {report['paired_total']}")
    print(f"  rows_ready: {report['rows_ready']}")
    print(f"  missing_txt_total: {report['missing_txt_total']}")
    print(f"  orphan_txt_total: {report['orphan_txt_total']}")
    print(f"  empty_caption_total: {report['empty_caption_total']}")
    print(f"  duplicate_image_stems_total: {report['duplicate_image_stems_total']}")
    print(f"  duplicate_txt_stems_total: {report['duplicate_txt_stems_total']}")

    print_preview("Missing TXT stems", report["missing_txt_stems"])
    print_preview("Orphan TXT stems", report["orphan_txt_stems"])
    print_preview("Empty caption TXT files", report["empty_caption_files"])
    print_preview("Duplicate image stems", report["duplicate_image_stems"])
    print_preview("Duplicate TXT stems", report["duplicate_txt_stems"])
    files_to_move = collect_files_to_move(report, image_map=image_map, txt_map=txt_map)
    print(f"  files_to_move_debug_check: {len(files_to_move)}")
    if files_to_move:
        print("Files planned for debug_check (first 10):")
        for p in sorted(files_to_move, key=lambda x: x.name.lower())[:10]:
            print(f"  - {p.name}")

    has_issues = any(
        [
            report["missing_txt_total"] > 0,
            report["orphan_txt_total"] > 0,
            report["empty_caption_total"] > 0,
            report["duplicate_image_stems_total"] > 0,
            report["duplicate_txt_stems_total"] > 0,
        ]
    )
    if args.dry_run:
        if has_issues:
            print(f"Dry run: files would be moved to {debug_dir}")
        print("Dry run enabled. metadata.jsonl not written.")
        return

    moved = 0
    if has_issues:
        moved = move_files_to_debug(files_to_move, debug_dir=debug_dir)
        print(f"Moved files to debug_check: {moved}")

    # Re-run sanity after actual moves, then write metadata only for valid pairs.
    rows, report_after, _, _ = run_sanity_and_prepare_rows(dataset_dir)
    print("Post-move report:")
    print(f"  images_total: {report_after['images_total']}")
    print(f"  txt_total: {report_after['txt_total']}")
    print(f"  paired_total: {report_after['paired_total']}")
    print(f"  rows_ready: {report_after['rows_ready']}")
    print(f"  missing_txt_total: {report_after['missing_txt_total']}")
    print(f"  orphan_txt_total: {report_after['orphan_txt_total']}")
    print(f"  empty_caption_total: {report_after['empty_caption_total']}")

    if args.strict:
        has_issues_after = any(
            [
                report_after["missing_txt_total"] > 0,
                report_after["orphan_txt_total"] > 0,
                report_after["empty_caption_total"] > 0,
                report_after["duplicate_image_stems_total"] > 0,
                report_after["duplicate_txt_stems_total"] > 0,
            ]
        )
        if has_issues_after:
            raise ValueError("Strict mode enabled: dataset still has issues after debug_check move.")

    write_metadata(metadata_path, rows)
    print(f"metadata.jsonl written: {metadata_path}")
    print("Done.")


if __name__ == "__main__":
    main()
