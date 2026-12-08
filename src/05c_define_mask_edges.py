"""
Script per la fusione delle maschere bordo Cryptomatte in edge map aggregate.

Obiettivo:
- Per ogni sottocartella di primo livello dentro VRayCryptomatte_border,
  unire tutte le maschere PNG in una sola edge map complessiva.
- Salvare un PNG finale per categoria con suffisso "_edge".
- Salvare un manifest JSON con riepilogo del processamento.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pipeline_config import OUTPUT_BORDER_DIR, OUTPUT_DATASET_V1_DIR

# =============================================================================
# CONFIGURAZIONE PRINCIPALE
# =============================================================================

# Cartella input con le sottocartelle categoria da processare.
INPUT_BORDER_ROOT = (
    OUTPUT_BORDER_DIR
)

# Cartella output per i PNG finali "_edge" e per il manifest JSON.
# Il layout e' allineato ai file dataset canonici in dataset_v1.
OUTPUT_EDGE_ROOT = OUTPUT_DATASET_V1_DIR

# Estensioni considerate valide come immagini maschera.
VALID_EXTENSIONS = {".png"}

# Ordinamento alfabetico dei file input per riproducibilita' del processo.
SORT_FILES = True

# Se True, il risultato finale viene binarizzato (nero/bianco pulito).
# Se False, viene mantenuto il massimo valore originale per pixel.
BINARIZE_OUTPUT = True

# Se True, forza a nero la cornice del frame finale.
# Questa opzione e' utile quando la union di molte maschere attiva pixel
# su tutto il perimetro dell'immagine.
REMOVE_IMAGE_FRAME_BORDER = True

# Spessore (in pixel) della cornice da azzerare se REMOVE_IMAGE_FRAME_BORDER=True.
FRAME_BORDER_WIDTH = 1

# Valore pixel per bordo attivo (bianco) in uscita.
OUTPUT_WHITE_VALUE = 255

# Valore pixel per sfondo (nero) in uscita.
OUTPUT_BLACK_VALUE = 0

# Se True, viene salvato il manifest JSON di riepilogo.
SAVE_DEBUG_SUMMARY_JSON = True

# Nome file del manifest JSON finale.
SUMMARY_JSON_NAME = "05c_define_mask_edges_manifest.json"

# Suffisso usato per il nome dei PNG finali.
OUTPUT_SUFFIX = "_edge"


# =============================================================================
# FUNZIONI DI SUPPORTO
# =============================================================================

def log(message: str) -> None:
    """Stampa un messaggio di log leggibile e uniforme."""
    print(f"[05c_define_mask_edges] {message}")


def iso_now() -> str:
    """Restituisce timestamp ISO 8601 con timezone."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def validate_configuration() -> None:
    """
    Esegue controlli base sulla configurazione.
    Il controllo esplicito evita comportamenti non voluti durante l'esecuzione.
    """
    if OUTPUT_WHITE_VALUE < 0 or OUTPUT_WHITE_VALUE > 255:
        raise ValueError("OUTPUT_WHITE_VALUE deve essere tra 0 e 255.")
    if OUTPUT_BLACK_VALUE < 0 or OUTPUT_BLACK_VALUE > 255:
        raise ValueError("OUTPUT_BLACK_VALUE deve essere tra 0 e 255.")
    if not VALID_EXTENSIONS:
        raise ValueError("VALID_EXTENSIONS non puo' essere vuoto.")
    if FRAME_BORDER_WIDTH < 0:
        raise ValueError("FRAME_BORDER_WIDTH non puo' essere negativo.")


def list_first_level_categories(root_dir: Path) -> list[Path]:
    """
    Elenca solo le sottocartelle di primo livello da processare.

    Importante:
    - Non viene usata alcuna scansione ricorsiva.
    - Solo root_dir.iterdir() viene considerato.
    """
    categories = []
    for entry in root_dir.iterdir():
        if entry.is_dir():
            categories.append(entry)
    categories.sort(key=lambda p: p.name.lower())
    return categories


def load_grayscale_image(image_path: Path) -> np.ndarray:
    """
    Carica un'immagine come grayscale 8-bit.

    Returns:
        Array numpy uint8 2D.
    """
    with Image.open(image_path) as img:
        gray = img.convert("L")
        return np.asarray(gray, dtype=np.uint8)


def collect_first_level_files(category_dir: Path) -> tuple[list[Path], list[dict[str, str]]]:
    """
    Raccoglie i file candidati (solo primo livello) e registra elementi saltati.

    Returns:
        valid_files: file con estensione valida da processare.
        skipped_items: elenco di elementi saltati con motivazione.
    """
    valid_files: list[Path] = []
    skipped_items: list[dict[str, str]] = []

    for entry in category_dir.iterdir():
        if entry.is_dir():
            skipped_items.append(
                {
                    "item": entry.name,
                    "reason": "nested_directory_not_processed",
                }
            )
            continue

        if not entry.is_file():
            skipped_items.append(
                {
                    "item": entry.name,
                    "reason": "not_a_regular_file",
                }
            )
            continue

        if entry.suffix.lower() in VALID_EXTENSIONS:
            valid_files.append(entry)
        else:
            skipped_items.append(
                {
                    "item": entry.name,
                    "reason": "invalid_extension",
                }
            )

    if SORT_FILES:
        valid_files.sort(key=lambda p: p.name.lower())

    return valid_files, skipped_items


def remove_frame_border(image_array: np.ndarray, border_width: int, fill_value: int) -> np.ndarray:
    """
    Azzera la cornice del frame su tutti i lati con spessore configurabile.

    La funzione non modifica l'array originale: crea una copia.
    """
    if border_width <= 0:
        return image_array

    height, width = image_array.shape
    if height == 0 or width == 0:
        return image_array

    # Limita il bordo massimo per evitare slicing non valido su immagini piccole.
    effective_width = min(border_width, height // 2, width // 2)
    if effective_width <= 0:
        return image_array

    output = image_array.copy()
    output[:effective_width, :] = fill_value
    output[-effective_width:, :] = fill_value
    output[:, :effective_width] = fill_value
    output[:, -effective_width:] = fill_value
    return output


def merge_category_masks(category_dir: Path) -> dict[str, Any]:
    """
    Unisce le maschere di una categoria con logica pixelwise massimo/OR.

    Regole implementate:
    - Solo PNG nella cartella di primo livello.
    - Nessuna ricorsione in sottocartelle annidate.
    - Verifica dimensione coerente tra immagini.
    - Gestione file corrotti con try/except, senza interrompere lo script.
    """
    category_name = category_dir.name
    valid_files, skipped_items = collect_first_level_files(category_dir)

    files_found = len(valid_files)
    files_used = 0
    image_size: list[int] | None = None
    merged_array: np.ndarray | None = None
    output_file: str | None = None

    if files_found == 0:
        log(f"Categoria '{category_name}': nessun PNG valido trovato, categoria saltata.")
    else:
        log(f"Categoria '{category_name}': trovati {files_found} PNG validi.")

    for image_path in valid_files:
        try:
            image_array = load_grayscale_image(image_path)
        except Exception as exc:
            skipped_items.append(
                {
                    "item": image_path.name,
                    "reason": f"read_error: {exc}",
                }
            )
            log(f"  - File saltato per errore lettura: {image_path.name}")
            continue

        current_size = (int(image_array.shape[1]), int(image_array.shape[0]))

        if image_size is None:
            image_size = [current_size[0], current_size[1]]
            merged_array = image_array.copy()
            files_used += 1
            continue

        expected_size = (image_size[0], image_size[1])
        if current_size != expected_size:
            skipped_items.append(
                {
                    "item": image_path.name,
                    "reason": (
                        "size_mismatch: "
                        f"expected={expected_size[0]}x{expected_size[1]}, "
                        f"found={current_size[0]}x{current_size[1]}"
                    ),
                }
            )
            log(
                "  - File saltato per dimensione diversa: "
                f"{image_path.name} ({current_size[0]}x{current_size[1]})"
            )
            continue

        # Unione logica delle maschere:
        # il massimo per pixel equivale a OR quando le maschere sono binarie.
        merged_array = np.maximum(merged_array, image_array)
        files_used += 1

    if merged_array is not None and files_used > 0:
        if BINARIZE_OUTPUT:
            merged_array = np.where(
                merged_array > 0,
                OUTPUT_WHITE_VALUE,
                OUTPUT_BLACK_VALUE,
            ).astype(np.uint8)

        if REMOVE_IMAGE_FRAME_BORDER and FRAME_BORDER_WIDTH > 0:
            merged_array = remove_frame_border(
                image_array=merged_array,
                border_width=FRAME_BORDER_WIDTH,
                fill_value=OUTPUT_BLACK_VALUE,
            )
            log(
                f"Categoria '{category_name}': cornice frame rimossa "
                f"(spessore={FRAME_BORDER_WIDTH}px)."
            )

        output_path = OUTPUT_EDGE_ROOT / f"{category_name}{OUTPUT_SUFFIX}.png"
        Image.fromarray(merged_array, mode="L").save(output_path)
        output_file = str(output_path)
        log(
            f"Categoria '{category_name}': edge salvata in '{output_path.name}' "
            f"(immagini unite: {files_used})."
        )
    else:
        log(
            f"Categoria '{category_name}': nessuna immagine utilizzabile, "
            "nessun output prodotto."
        )

    return {
        "category_name": category_name,
        "source_dir": str(category_dir),
        "files_found": files_found,
        "files_used": files_used,
        "skipped_files": skipped_items,
        "image_size": image_size,
        "output_file": output_file,
    }


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    """Esegue il flusso completo di generazione edge map e salvataggio manifest."""
    log("Avvio script 05c_define_mask_edges.")
    validate_configuration()

    OUTPUT_EDGE_ROOT.mkdir(parents=True, exist_ok=True)

    if not INPUT_BORDER_ROOT.exists():
        log(f"Cartella input non trovata: {INPUT_BORDER_ROOT}")
        summary = {
            "created_at": iso_now(),
            "input_border_root": str(INPUT_BORDER_ROOT),
            "output_edge_root": str(OUTPUT_EDGE_ROOT),
            "processed_categories": [],
            "note": "input_border_root_not_found",
        }
        if SAVE_DEBUG_SUMMARY_JSON:
            summary_path = OUTPUT_EDGE_ROOT / SUMMARY_JSON_NAME
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            log(f"Manifest salvato: {summary_path}")
        return

    if not INPUT_BORDER_ROOT.is_dir():
        raise NotADirectoryError(f"INPUT_BORDER_ROOT non e' una directory: {INPUT_BORDER_ROOT}")

    categories = list_first_level_categories(INPUT_BORDER_ROOT)
    if not categories:
        log("Nessuna sottocartella di primo livello trovata da processare.")

    results: list[dict[str, Any]] = []
    for category_dir in categories:
        result = merge_category_masks(category_dir)
        results.append(result)

    summary = {
        "created_at": iso_now(),
        "input_border_root": str(INPUT_BORDER_ROOT),
        "output_edge_root": str(OUTPUT_EDGE_ROOT),
        "binarize_output": BINARIZE_OUTPUT,
        "remove_image_frame_border": REMOVE_IMAGE_FRAME_BORDER,
        "frame_border_width": FRAME_BORDER_WIDTH,
        "processed_categories": results,
    }

    if SAVE_DEBUG_SUMMARY_JSON:
        summary_path = OUTPUT_EDGE_ROOT / SUMMARY_JSON_NAME
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        log(f"Manifest salvato: {summary_path}")

    total_categories = len(results)
    produced_outputs = sum(1 for item in results if item["output_file"] is not None)
    log(
        "Completato. "
        f"Categorie processate: {total_categories}. "
        f"Output creati: {produced_outputs}."
    )


if __name__ == "__main__":
    main()
