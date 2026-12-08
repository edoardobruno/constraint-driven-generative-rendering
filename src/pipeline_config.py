"""
Configurazione Centralizzata Percorsi Pipeline
===============================================

Questo file è il PUNTO UNICO di configurazione per tutta la pipeline.

COME USARLO:
- Modifica RENDER_ID e FRAME qui sotto
- Tutti gli altri script (01, 02, 03, 04, 05a) leggeranno automaticamente
  i percorsi corretti senza bisogno di modifiche aggiuntive

ESEMPIO - passare da render_04 a render_05:
  Prima:  RENDER_ID = "render_04"
  Dopo:   RENDER_ID = "render_05"
  → tutti i percorsi si aggiornano automaticamente

"""

from pathlib import Path    # Gestione percorsi file moderna


# ═════════════════════════════════════════════════════════════════════════════
# ► MODIFICA QUI — Parametri principali della scena corrente
# ═════════════════════════════════════════════════════════════════════════════

# ID della scena/render corrente
# Esempi: "render_01", "render_02", "render_03", "render_04", "render_05" ...
RENDER_ID = "render_01"

# Numero del frame (per animazioni)
# Esempi: "0000" (primo frame), "0001", "0010" ...
FRAME = "0000"

# Identificatori logici del dataset utilizzati negli output metadata.
# Questi valori non influenzano la struttura delle cartelle nel layout semplificato.
CAMERA_ID = "cam_01"
TASK_ID = "material_walls_v1"

# Configurazione operativa per la fase 05 (dataset mask definition).
# Questi parametri sono letti da 05a_define_mask_dataset.py e 05b_define_mask_segmentation.py
# per mantenere un'unica sorgente di verita' del setup.
#
# Modalita' supportate:
# - "material": usa maschere da OUTPUT_MATERIAL_DIR
# - "node": usa maschere da OUTPUT_NODE_MERGE_DIR
# - "layer": usa maschere da OUTPUT_LAYER_DIR
DATASET_MASK_MODE = "layer"

# Strategia protect:
# - False: protect = complemento di edit
# - True: protect = lista esplicita *_MASK_NAMES_PROTECT
DATASET_USE_EXPLICIT_PROTECT_LIST = False

# Liste maschere per modalita' "material".
DATASET_MATERIAL_MASK_NAMES_EDIT = [
    # "Wall.png",
]
DATASET_MATERIAL_MASK_NAMES_PROTECT = [
    # "Floor.png",
]

# Liste maschere per modalita' "node".
DATASET_NODE_MASK_NAMES_EDIT = [
    # "walls.png",
]
DATASET_NODE_MASK_NAMES_PROTECT = [
    # "furniture.png",
]

# Liste maschere per modalita' "layer".
DATASET_LAYER_MASK_NAMES_EDIT = [
    "wall.png",
]
DATASET_LAYER_MASK_NAMES_PROTECT = [
]


# ═════════════════════════════════════════════════════════════════════════════
# PERCORSI DERIVATI — calcolati automaticamente, non modificare
# ═════════════════════════════════════════════════════════════════════════════

# --- Radici input / output ---
# Tutto ciò che viene dalla scena 3D sta sotto _IN_ROOT
# Tutto ciò che la pipeline produce sta sotto _OUT_ROOT
_IN_ROOT  = Path(f"input/{RENDER_ID}_in")
_OUT_ROOT = Path(f"output/{RENDER_ID}_out")

# --- Radice maschere cryptomatte ---
# Sottocartella dove 02 scrive tutte le maschere estratte dall'EXR
_CRYPTO = _OUT_ROOT / "masks_raw_cryptomatte" / "cryptomatte"


# ─────────────────────────────────────────────────────────────────────────────
# INPUT — file e cartelle prodotti dal renderer (V-Ray) e da 3ds Max
# ─────────────────────────────────────────────────────────────────────────────

# Cartella con i file EXR multi-canale (usata da 01_exr_to_png)
INPUT_EXR_DIR             = _IN_ROOT / f"{RENDER_ID}_exr"

# Cartella con il file EXR raw cryptomatte (usata da 02_generate_masks)
INPUT_EXR_RAW_DIR         = _IN_ROOT / f"{RENDER_ID}_exr_raw"

# File EXR cryptomatte specifico (il file principale che 02 deve leggere)
INPUT_CRYPTO_EXR_PATH     = INPUT_EXR_RAW_DIR / f"{RENDER_ID}_raw.cryptomatte.{FRAME}.exr"

# Cartella con i PNG già convertiti (output di 01, input di 05a)
INPUT_PNG_DIR             = _IN_ROOT / f"{RENDER_ID}_png"

# PNG RGB principale della scena (usata da 05a come immagine base)
INPUT_RGB_PNG_PATH        = INPUT_PNG_DIR / f"{RENDER_ID}.RGB_color.{FRAME}.png"

# Metadati scena esportati da 3ds Max (opzionale, usata da 02)
INPUT_SCENE_MANIFEST_JSON = _IN_ROOT / "metadati" / "scene_full_manifest.json"


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT MASCHERE — prodotti da 02, 03, 04
# ─────────────────────────────────────────────────────────────────────────────

# Cartella radice di tutte le maschere (output di 02)
OUTPUT_MASKS_DIR = _OUT_ROOT / "masks_raw_cryptomatte"

# Maschere per oggetto (nomi base, es: sofa014.png)
OUTPUT_NODE_NAME_DIR  = _CRYPTO / "VRayCryptomatte_node_name"

# Maschere per oggetto con gerarchia (es: furniture_sofa014.png)
OUTPUT_NODE_HIER_DIR  = _CRYPTO / "VRayCryptomatte_node_name_with_hierarchy"

# Maschere per oggetto dopo merge (es: sofa.png) — output di 03, input di 04/05a
OUTPUT_NODE_MERGE_DIR = _CRYPTO / "VRayCryptomatte_node_name_merge"

# Maschere per materiale (es: Wood.png, Metal.png)
OUTPUT_MATERIAL_DIR   = _CRYPTO / "VRayCryptomatte_node_material_name"

# Maschere per layer di rendering (es: Furniture.png, Walls.png)
OUTPUT_LAYER_DIR      = _CRYPTO / "VRayCryptomatte_layer_name"

# Cartella radice maschere di bordo — output di 04
OUTPUT_BORDER_DIR     = _CRYPTO / "VRayCryptomatte_border"


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT DATASET — prodotti da 05a
# ─────────────────────────────────────────────────────────────────────────────

# Cartella dataset finale con maschere di controllo per AI
OUTPUT_DATASET_V1_DIR = _OUT_ROOT / "dataset_v1"
