"""
Conversione di una mappa di segmentazione RGB in mappa di grigi semantica.

Scopo dello script
- Lo script legge una mappa di segmentazione RGB gia prodotta nella pipeline.
- Lo script genera un PNG grayscale deterministico, senza alterare i bordi.

Input atteso
- Un file PNG di segmentazione RGB, per esempio:
  mask_segmentation_ade20k.png
- Per default il file viene letto da OUTPUT_DATASET_V1_DIR in pipeline_config.py.

Output prodotto
- Un file PNG grayscale, per esempio:
  mask_segmentation_bn.png
- Per default il file viene scritto in OUTPUT_DATASET_V1_DIR.

Modalita di conversione supportate
- "luminance":
  usa direttamente la luminanza percettiva standard per ogni colore unico.
- "spread_unique_levels":
  calcola prima la luminanza per ordinare le classi e poi rialloca i livelli
  su un intervallo tonale configurabile, aumentando la separazione tra classi.

Principio metodologico
- La trasformazione resta pixel-perfect:
  nessun blur, nessuna interpolazione, nessuna modifica di risoluzione.
- Ogni colore RGB unico mantiene un singolo valore grayscale costante.
- La modalita "spread_unique_levels" e preferibile a un semplice contrasto
  globale sul raster finale, perche agisce sul mapping semantico dei colori
  unici invece che sul contenuto locale dell'immagine.

Utilita nella pipeline
- La mappa grayscale risultante resta stabile, tracciabile e riutilizzabile
  nei flussi ControlNet segmentation o analoghi.
- Lo script non dipende da sottocartelle ridondanti e resta coerente con i
  percorsi centralizzati del progetto.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

from pipeline_config import OUTPUT_DATASET_V1_DIR


# =============================================================================
# SEZIONE 1: CONFIGURAZIONE INIZIALE
# =============================================================================

# Directory input della mappa di segmentazione RGB.
INPUT_DIR: Path = OUTPUT_DATASET_V1_DIR

# Directory output della mappa di segmentazione grayscale.
OUTPUT_DIR: Path = OUTPUT_DATASET_V1_DIR

# Nome file input (segmentazione RGB già prodotta).
INPUT_FILENAME: str = "mask_segmentation_ade20k.png"

# Nome file output (versione grayscale).
OUTPUT_FILENAME: str = "mask_segmentation_bn.png"

# Se False, impedisce la sovrascrittura di un file output già presente.
OVERWRITE_OUTPUT: bool = True

# Se True, stampa informazioni diagnostiche aggiuntive.
PRINT_DEBUG_INFO: bool = True

# Numero massimo di mapping RGB->gray da mostrare nel debug.
DEBUG_MAPPING_PREVIEW_LIMIT: int = 20

# Modalita di conversione grayscale.
# Valori supportati:
# - "luminance"
# - "spread_unique_levels"
GRAY_CONVERSION_MODE: str = "spread_unique_levels" #luminance

# Intervallo tonale usato dalla modalita "spread_unique_levels".
SPREAD_GRAY_MIN: int = 40
SPREAD_GRAY_MAX: int = 235


RGBColor = Tuple[int, int, int]


# =============================================================================
# SEZIONE 2: COSTRUZIONE PERCORSI
# =============================================================================


def build_paths() -> Tuple[Path, Path]:
    """
    Costruisce i path completi di input e output partendo dalla configurazione.

    Returns:
        Tuple con (input_path, output_path).
    """
    input_path = INPUT_DIR / INPUT_FILENAME
    output_path = OUTPUT_DIR / OUTPUT_FILENAME
    return input_path, output_path


def validate_configuration() -> None:
    """
    Valida i parametri di configurazione per prevenire stati ambigui.
    """
    allowed_modes = {"luminance", "spread_unique_levels"}
    if GRAY_CONVERSION_MODE not in allowed_modes:
        raise ValueError(
            "GRAY_CONVERSION_MODE non supportata: "
            f"{GRAY_CONVERSION_MODE}. Valori ammessi: {sorted(allowed_modes)}"
        )

    if not (0 <= SPREAD_GRAY_MIN <= 255):
        raise ValueError(
            f"SPREAD_GRAY_MIN fuori range [0,255]: {SPREAD_GRAY_MIN}"
        )
    if not (0 <= SPREAD_GRAY_MAX <= 255):
        raise ValueError(
            f"SPREAD_GRAY_MAX fuori range [0,255]: {SPREAD_GRAY_MAX}"
        )

    if GRAY_CONVERSION_MODE == "spread_unique_levels" and SPREAD_GRAY_MIN >= SPREAD_GRAY_MAX:
        raise ValueError(
            "Configurazione spread non valida: "
            f"SPREAD_GRAY_MIN ({SPREAD_GRAY_MIN}) deve essere minore di "
            f"SPREAD_GRAY_MAX ({SPREAD_GRAY_MAX})."
        )


# =============================================================================
# SEZIONE 3: LETTURA IMMAGINE
# =============================================================================


def load_segmentation_image(input_path: Path) -> Image.Image:
    """
    Carica l'immagine di segmentazione e la converte in RGB se necessario.

    Raises:
        FileNotFoundError: Se il file input non esiste.
        ValueError: Se l'immagine ha dimensioni nulle.
    """
    if not input_path.is_file():
        raise FileNotFoundError(
            "File di segmentazione input non trovato: "
            f"{input_path}"
        )

    with Image.open(input_path) as img:
        rgb_image = img.convert("RGB")

    width, height = rgb_image.size
    if width <= 0 or height <= 0:
        raise ValueError(
            "L'immagine di segmentazione risulta vuota o non valida: "
            f"{input_path}"
        )

    return rgb_image


# =============================================================================
# SEZIONE 4: MAPPING COLORI UNICI -> GRIGIO
# =============================================================================


def compute_luminance_gray(rgb: RGBColor) -> int:
    """
    Calcola il grigio percettivo da una tripletta RGB.

    Formula usata:
        gray = 0.299 * R + 0.587 * G + 0.114 * B
    """
    r, g, b = rgb
    gray = int(round(0.299 * r + 0.587 * g + 0.114 * b))
    return max(0, min(255, gray))


def extract_unique_colors(rgb_image: Image.Image) -> List[RGBColor]:
    """
    Estrae e ordina lessicograficamente i colori unici presenti nell'immagine.
    """
    pixels: List[RGBColor] = list(rgb_image.getdata())
    return sorted(set(pixels))


def extract_unique_color_mapping_luminance(
    unique_colors: List[RGBColor],
) -> Dict[RGBColor, int]:
    """
    Costruisce il mapping RGB -> gray usando la sola luminanza.

    Il mapping e deterministico perche dipende solo dal colore RGB e dalla
    formula di luminanza.
    """
    mapping: Dict[RGBColor, int] = {}
    for color in unique_colors:
        mapping[color] = compute_luminance_gray(color)
    return mapping


def extract_unique_color_mapping_spread_unique_levels(
    unique_colors: List[RGBColor],
    luminance_mapping: Dict[RGBColor, int],
    spread_gray_min: int,
    spread_gray_max: int,
) -> Dict[RGBColor, int]:
    """
    Costruisce un mapping RGB -> gray con riallocazione ordinata dei livelli.

    Logica:
    - Ordina i colori per gray iniziale da luminanza.
    - In caso di parita usa ordinamento lessicografico RGB stabile.
    - Rialloca i livelli su [spread_gray_min, spread_gray_max] in modo
      deterministico ed equidistante.
    """
    if not unique_colors:
        return {}

    ordered_colors = sorted(
        unique_colors,
        key=lambda rgb: (luminance_mapping[rgb], rgb),
    )

    count_colors = len(ordered_colors)
    spread_mapping: Dict[RGBColor, int] = {}

    if count_colors == 1:
        spread_mapping[ordered_colors[0]] = int(
            round((spread_gray_min + spread_gray_max) / 2.0)
        )
        return spread_mapping

    interval = float(spread_gray_max - spread_gray_min)
    for idx, color in enumerate(ordered_colors):
        gray_float = spread_gray_min + interval * (idx / (count_colors - 1))
        gray_value = int(round(gray_float))
        gray_value = max(0, min(255, gray_value))
        spread_mapping[color] = gray_value

    return spread_mapping


def build_color_mapping(
    rgb_image: Image.Image,
) -> Tuple[Dict[RGBColor, int], Dict[RGBColor, int]]:
    """
    Seleziona il mapping finale in base alla modalita configurata.

    Returns:
        Tuple con:
        - mapping_finale RGB -> gray usato per la conversione
        - mapping_luminanza RGB -> gray usato come baseline diagnostica
    """
    unique_colors = extract_unique_colors(rgb_image)
    luminance_mapping = extract_unique_color_mapping_luminance(unique_colors)

    if GRAY_CONVERSION_MODE == "luminance":
        return luminance_mapping, luminance_mapping

    spread_mapping = extract_unique_color_mapping_spread_unique_levels(
        unique_colors=unique_colors,
        luminance_mapping=luminance_mapping,
        spread_gray_min=SPREAD_GRAY_MIN,
        spread_gray_max=SPREAD_GRAY_MAX,
    )
    return spread_mapping, luminance_mapping


# =============================================================================
# SEZIONE 5: CONVERSIONE PIXEL-PERFECT
# =============================================================================


def convert_segmentation_to_grayscale(
    rgb_image: Image.Image,
    mapping: Dict[RGBColor, int],
) -> Image.Image:
    """
    Converte la segmentazione RGB in immagine grayscale usando mapping esplicito.

    La conversione è pixel-perfect:
    - Nessun blur.
    - Nessuna interpolazione.
    - Nessuna modifica della risoluzione.
    """
    in_pixels: List[RGBColor] = list(rgb_image.getdata())
    out_pixels: List[int] = [mapping[p] for p in in_pixels]

    gray_image = Image.new("L", rgb_image.size)
    gray_image.putdata(out_pixels)
    return gray_image


# =============================================================================
# SEZIONE 6: SALVATAGGIO OUTPUT
# =============================================================================


def save_output_image(gray_image: Image.Image, output_path: Path) -> None:
    """
    Salva l'immagine grayscale in PNG, rispettando la policy di overwrite.

    Raises:
        FileExistsError: Se OVERWRITE_OUTPUT è False e il file esiste già.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not OVERWRITE_OUTPUT:
        raise FileExistsError(
            "Il file di output esiste già e OVERWRITE_OUTPUT è False: "
            f"{output_path}"
        )

    gray_image.save(output_path, format="PNG")


# =============================================================================
# SEZIONE 7: DEBUG E SUPPORTO LOG
# =============================================================================


def print_mapping_preview(
    title: str,
    mapping: Dict[RGBColor, int],
    preview_limit: int,
) -> None:
    """
    Stampa una preview ordinata dei mapping RGB -> gray.
    """
    print(title)
    ordered_items = sorted(mapping.items(), key=lambda item: item[0])
    for idx, (rgb, gray) in enumerate(ordered_items):
        if idx >= preview_limit:
            break
        print(f"  {rgb} -> {gray}")


def print_debug_summary(
    input_path: Path,
    output_path: Path,
    image_size: Tuple[int, int],
    mapping_output: Dict[RGBColor, int],
    mapping_luminance: Dict[RGBColor, int],
) -> None:
    """
    Stampa informazioni diagnostiche di esecuzione.
    """
    if not PRINT_DEBUG_INFO:
        return

    print("[DEBUG] Input path:", input_path)
    print("[DEBUG] Output path:", output_path)
    print("[DEBUG] Image size (W,H):", image_size)
    print("[DEBUG] Conversion mode:", GRAY_CONVERSION_MODE)
    if GRAY_CONVERSION_MODE == "spread_unique_levels":
        print("[DEBUG] Spread tonal range:", f"[{SPREAD_GRAY_MIN}, {SPREAD_GRAY_MAX}]")
    print("[DEBUG] Unique colors found:", len(mapping_output))

    print_mapping_preview(
        title="[DEBUG] Preview mapping RGB -> gray_luminance:",
        mapping=mapping_luminance,
        preview_limit=DEBUG_MAPPING_PREVIEW_LIMIT,
    )
    print_mapping_preview(
        title="[DEBUG] Preview mapping RGB -> gray_output:",
        mapping=mapping_output,
        preview_limit=DEBUG_MAPPING_PREVIEW_LIMIT,
    )


# =============================================================================
# SEZIONE 8: MAIN
# =============================================================================


def main() -> None:
    """
    Esegue il flusso completo:
    1) costruzione path,
    2) lettura immagine,
    3) costruzione mapping semantico RGB->gray,
    4) conversione pixel-perfect,
    5) salvataggio PNG output,
    6) riepilogo finale.
    """
    validate_configuration()
    input_path, output_path = build_paths()

    rgb_image = load_segmentation_image(input_path)
    mapping_output, mapping_luminance = build_color_mapping(rgb_image)
    gray_image = convert_segmentation_to_grayscale(rgb_image, mapping_output)
    save_output_image(gray_image, output_path)

    print_debug_summary(
        input_path=input_path,
        output_path=output_path,
        image_size=rgb_image.size,
        mapping_output=mapping_output,
        mapping_luminance=mapping_luminance,
    )

    print("File letto correttamente.")
    print("Conversione completata.")
    print("File salvato correttamente.")


if __name__ == "__main__":
    main()
