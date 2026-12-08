import csv
import json
from pathlib import Path


def main() -> None:
    csv_path = Path(r"src\ADE20K\output\ade20k_150_colors_hex.csv")
    out_path = Path(r"src\ADE20K\output\ade20k_archviz_subset.json")

    subset: dict[str, dict] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row.get("layer_name") or row.get("class_name") or "").strip().lower()
            hx = (row.get("color_hex") or "").strip().lstrip("#")
            if not key or len(hx) != 6:
                continue

            rgb = [int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)]
            subset[key] = {
                "ade_id": int(row["ADE_ID"]),
                "class_name": row.get("class_name", ""),
                "layer_name": row.get("layer_name", ""),
                "rgb": rgb,
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(subset, f, ensure_ascii=False, indent=2)

    print(f"Creato: {out_path} (voci: {len(subset)})")


if __name__ == "__main__":
    main()
