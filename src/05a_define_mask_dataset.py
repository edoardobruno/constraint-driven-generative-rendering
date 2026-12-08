"""
Script per la Definizione di Maschere Dataset
==============================================

Questo script prepara le maschere di controllo per esperimenti di inpainting/editing.

A partire da un'immagine RGB e da maschere Cryptomatte (generate da 3D rendering),
crea tre tipi di maschere di controllo:

1. mask_edit: area che il modello AI pu modificare liberamente
2. mask_protect: area che deve rimanere invariata
3. mask_border: banda intorno al confine (utile per analisi qualit)

OUTPUT:
Crea una cartella dataset con:
- Immagine RGB originale
- Tre maschere di controllo (edit, protect, border)
- Overlay visivi per controllo qualit
- File JSON con tutti i parametri usati

"""

from __future__ import annotations

import json                         # Per salvare/leggere configurazioni JSON
import shutil                       # Per copiare file
from dataclasses import dataclass   # Per creare classi dati semplici
from pathlib import Path            # Per gestire percorsi file
from typing import Dict, List       # Per definire tipi di dati

# Librerie per elaborazione immagini
import cv2                          # OpenCV - libreria computer vision
import numpy as np                  # NumPy - calcolo numerico su array


# -----------------------------------------------------------------------------
# SEZIONE 1: CONFIGURAZIONE PERCORSI INPUT/OUTPUT
# -----------------------------------------------------------------------------
#
# I percorsi sono definiti centralmente in pipeline_config.py
# Per cambiare render basta modificare RENDER_ID in quel file.

from pipeline_config import (
    INPUT_RGB_PNG_PATH,     # PNG RGB della scena (immagine base per i modelli AI)
    OUTPUT_MATERIAL_DIR,    # Maschere per materiale (output di 02)
    OUTPUT_NODE_MERGE_DIR,  # Maschere per oggetto unite (output di 03)
    OUTPUT_LAYER_DIR,       # Maschere per layer (output di 02)
    OUTPUT_DATASET_V1_DIR,  # Directory output dataset finale
    DATASET_MASK_MODE,
    DATASET_USE_EXPLICIT_PROTECT_LIST,
    DATASET_MATERIAL_MASK_NAMES_EDIT,
    DATASET_MATERIAL_MASK_NAMES_PROTECT,
    DATASET_NODE_MASK_NAMES_EDIT,
    DATASET_NODE_MASK_NAMES_PROTECT,
    DATASET_LAYER_MASK_NAMES_EDIT,
    DATASET_LAYER_MASK_NAMES_PROTECT,
)

# --- IMMAGINE RGB DI INPUT ---
# Questa è l'immagine base che verrà modificata dai modelli AI
RGB_INPUT_PATH = INPUT_RGB_PNG_PATH

# --- DIRECTORY MASCHERE CRYPTOMATTE ---
# Cryptomatte è un sistema di maschere usato nel 3D rendering
# che permette di selezionare automaticamente oggetti, materiali o layer

# Maschere per MATERIALI (es: seleziona tutte le superfici con materiale "Wall")
CRYPTO_MATERIAL_DIR = OUTPUT_MATERIAL_DIR

# Maschere per OGGETTI/NODI (es: seleziona l'oggetto "walls")
CRYPTO_NODE_DIR = OUTPUT_NODE_MERGE_DIR

# Maschere per LAYER (es: seleziona il layer "walls")
CRYPTO_LAYER_DIR = OUTPUT_LAYER_DIR

# --- DIRECTORY OUTPUT DATASET ---
DATASET_V1_DIR = OUTPUT_DATASET_V1_DIR


# -----------------------------------------------------------------------------
# SEZIONE 2: IDENTIFICATORI METADATI
# -----------------------------------------------------------------------------
# Questi identificatori servono per tracciare l'origine dei dati
# Utili per riproducibilit e per confrontare diversi esperimenti

from pipeline_config import (
    RENDER_ID as SCENE_ID,  # Quale scena 3D è stata renderizzata
    CAMERA_ID,              # Identificatore camera centralizzato
    TASK_ID,                # Identificatore task centralizzato
)


# -----------------------------------------------------------------------------
# SEZIONE 3: SELEZIONE MODALIT
# -----------------------------------------------------------------------------

# La modalita' operativa e' centralizzata in pipeline_config.py.
MODE = str(DATASET_MASK_MODE).strip().lower()


# -----------------------------------------------------------------------------
# SEZIONE 4: PARAMETRI ELABORAZIONE MASCHERE
# -----------------------------------------------------------------------------

# --- BINARIZZAZIONE ---
# Le maschere Cryptomatte hanno valori 0-255 (scala di grigi)
# Le convertiamo in bianco/nero puro (0 o 255) usando una soglia

MASK_BIN_THRESH = 56  # Compromesso: bordi puliti con minima erosione dei dettagli
                      # Regola semplice in stile codice 04: pixel > soglia -> 255

# Soglie dedicate alla banda bordo partendo dalla mask soft.
# LOW cattura il bordo esterno, HIGH stabilizza il bordo interno.
BORDER_SOFT_LOW_THRESH = 48
BORDER_SOFT_HIGH_THRESH = 56
BORDER_MIN_COMPONENT_PIXELS = 3
BORDER_MIN_CONTOUR_LENGTH = 0.0
BORDER_APPROX_EPSILON = 0.0
BORDER_SOFT_BLUR_KERNEL = 1

# --- BANDA DI BORDO ---
# Crea una striscia intorno al confine dell'area editabile
# Utile per misurare la qualit del blending al bordo

BORDER_INNER_PX = 0   # Quanti pixel erodere verso l'interno (crea bordo interno)
BORDER_OUTER_PX = 0   # Quanti pixel espandere verso l'esterno (crea bordo esterno)
                      # La banda finale  la differenza tra i due

# --- COSTRUZIONE MASCHERA PROTECT ---
# Due strategie possibili:
# - False: protect = complemento di edit (tutto ci che non  edit  protetto)
# - True: protect = lista esplicita di maschere da proteggere

USE_EXPLICIT_PROTECT_LIST = bool(DATASET_USE_EXPLICIT_PROTECT_LIST)

# --- PARAMETRI OVERLAY CHECK ---
# Per creare immagini di anteprima con le maschere sovrapposte all'RGB
# I colori sono in formato BGR (Blue, Green, Red) come richiesto da OpenCV

OVERLAY_EDIT_BGR = (0, 255, 0)      # Verde per area editabile
OVERLAY_EDIT_ALPHA = 0.35           # Trasparenza overlay edit (0=trasparente, 1=opaco)

OVERLAY_BORDER_BGR = (0, 0, 255)    # Rosso per banda di bordo
OVERLAY_BORDER_ALPHA = 0.55         # Trasparenza overlay border


# -----------------------------------------------------------------------------
# SEZIONE 5: LISTE MANUALI MASCHERE
# -----------------------------------------------------------------------------
# Le liste maschere sono centralizzate in pipeline_config.py.
# Le copie locali evitano effetti collaterali in caso di modifiche runtime.

# --- MASCHERE PER MODALIT "MATERIAL" ---
MATERIAL_MASK_NAMES_EDIT: List[str] = list(DATASET_MATERIAL_MASK_NAMES_EDIT)
MATERIAL_MASK_NAMES_PROTECT: List[str] = list(DATASET_MATERIAL_MASK_NAMES_PROTECT)

# --- MASCHERE PER MODALIT "NODE" ---
NODE_MASK_NAMES_EDIT: List[str] = list(DATASET_NODE_MASK_NAMES_EDIT)
NODE_MASK_NAMES_PROTECT: List[str] = list(DATASET_NODE_MASK_NAMES_PROTECT)

# --- MASCHERE PER MODALIT "LAYER" ---
LAYER_MASK_NAMES_EDIT: List[str] = list(DATASET_LAYER_MASK_NAMES_EDIT)
LAYER_MASK_NAMES_PROTECT: List[str] = list(DATASET_LAYER_MASK_NAMES_PROTECT)


# -----------------------------------------------------------------------------
# SEZIONE 6: NOMI FILE OUTPUT
# -----------------------------------------------------------------------------

OUT_RGB_NAME = "rgb.png"                    # Immagine RGB originale
OUT_EDIT_MASK_NAME = "mask_edit.png"        # Maschera area editabile
OUT_PROTECT_MASK_NAME = "mask_protect.png"  # Maschera area protetta
OUT_BORDER_MASK_NAME = "mask_border.png"    # Maschera banda bordo
OUT_META_NAME = "sample.json"               # Metadati in formato JSON
OUT_OVERLAY_EDIT_NAME = "overlay_edit.png"  # Preview visivo area edit
OUT_OVERLAY_BORDER_NAME = "overlay_border.png"  # Preview visivo bordo


# -----------------------------------------------------------------------------
# SEZIONE 7: STRUTTURE DATI INTERNE
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class ModeConfig:
    """
    Configurazione risolta in base alla modalit scelta.
    
    Questa classe contiene tutti i parametri necessari per processare
    le maschere in base al MODE selezionato.
    
    Attributes:
        mode: Nome della modalit ("material", "node", o "layer")
        source_dir: Directory dove trovare i file maschera
        edit_names: Lista nomi file per area editabile
        protect_names: Lista nomi file per area protetta
    """
    mode: str                # "material", "node", o "layer"
    source_dir: Path         # Directory sorgente maschere
    edit_names: List[str]    # File per maschera edit
    protect_names: List[str] # File per maschera protect


# -----------------------------------------------------------------------------
# SEZIONE 8: FUNZIONI CARICAMENTO IMMAGINI
# -----------------------------------------------------------------------------

def load_gray_image(path: Path) -> np.ndarray:
    """
    Carica un'immagine in scala di grigi (grayscale).
    
    Le maschere vengono processate in grayscale perch:
    - Semplifica le operazioni logiche (AND, OR, NOT)
    - Le maschere sono gi monocromatiche (bianco/nero)
    - Riduce l'uso di memoria
    
    Args:
        path: Percorso del file immagine da caricare
        
    Returns:
        Array numpy 2D con valori 0-255
        
    Raises:
        FileNotFoundError: Se il file non esiste o non pu essere letto
    """
    # cv2.imread con flag IMREAD_GRAYSCALE carica in scala di grigi
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    
    # cv2.imread restituisce None se il caricamento fallisce
    if img is None:
        raise FileNotFoundError(f"Immagine non trovata o illeggibile: {path}")
    
    return img


def load_color_image(path: Path) -> np.ndarray:
    """
    Carica un'immagine a colori in formato BGR (Blue-Green-Red).
    
    ATTENZIONE: OpenCV usa BGR invece del pi comune RGB!
    Questo  importante per:
    - Overlay colorati corretti
    - Salvataggio immagini con colori giusti
    
    Args:
        path: Percorso del file immagine da caricare
        
    Returns:
        Array numpy 3D (altezza, larghezza, 3 canali BGR)
        
    Raises:
        FileNotFoundError: Se il file non esiste o non pu essere letto
    """
    # cv2.imread con flag IMREAD_COLOR carica tutti e 3 i canali
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    
    if img is None:
        raise FileNotFoundError(f"Immagine non trovata o illeggibile: {path}")
    
    return img


# -----------------------------------------------------------------------------
# SEZIONE 9: FUNZIONI ELABORAZIONE MASCHERE
# -----------------------------------------------------------------------------

def binarize_mask(mask: np.ndarray, thresh: int) -> np.ndarray:
    """
    Converte una maschera in scala di grigi in bianco/nero puro.
    
    Processo (allineato al codice 04):
    - Pixel con valore > thresh diventano 255 (bianco = selezionato)
    - Pixel con valore <= thresh diventano 0 (nero = non selezionato)
    
    Questo  importante perch:
    - I modelli AI richiedono maschere binarie
    - Elimina ambiguit nei pixel di bordo
    - Semplifica operazioni logiche tra maschere
    
    Args:
        mask: Maschera in scala di grigi (valori 0-255)
        thresh: Soglia di binarizzazione (tipicamente 1-10)
        
    Returns:
        Maschera binaria (solo valori 0 o 255)
    """
    return ((mask > int(thresh)).astype(np.uint8)) * 255


def union_masks(paths: List[Path], thresh: int) -> np.ndarray:
    """
    Combina pi maschere in una singola maschera unificata.
    
    Processo:
    1. Carica tutte le maschere
    2. Binarizza ciascuna maschera
    3. Combina usando OR logico (unione)
    
    Esempio pratico:
    Se hai "wall_north.png" e "wall_south.png", questa funzione
    crea una maschera che include ENTRAMBE le pareti.
    
    Args:
        paths: Lista di percorsi file maschera da combinare
        thresh: Soglia di binarizzazione
        
    Returns:
        Maschera unificata (unione di tutte le maschere)
        
    Raises:
        ValueError: Se la lista  vuota
        ValueError: Se le maschere hanno dimensioni diverse
    """
    if not paths:
        raise ValueError("Lista maschere vuota: fornire almeno un percorso")
    
    # Carica e binarizza la prima maschera (diventa base)
    first = load_gray_image(paths[0])
    result = binarize_mask(first, thresh)
    h, w = result.shape
    
    # Combina tutte le altre maschere con OR logico
    for p in paths[1:]:
        mask = load_gray_image(p)
        
        # Verifica che tutte le maschere abbiano la stessa dimensione
        if mask.shape != (h, w):
            raise ValueError(
                f"Dimensioni non corrispondenti: "
                f"{p}  {mask.shape}, atteso {(h, w)}"
            )
        
        # Binarizza la maschera corrente
        mask_bin = binarize_mask(mask, thresh)
        
        # OR logico: unisce le due maschere
        # Un pixel  bianco se  bianco in result O in mask_bin
        result = cv2.bitwise_or(result, mask_bin)
    
    return result


def union_masks_soft(paths: List[Path]) -> np.ndarray:
    """
    Combina piu' maschere in scala di grigi preservando i livelli di confidenza.
    """
    if not paths:
        raise ValueError("Lista maschere vuota: fornire almeno un percorso")

    first = load_gray_image(paths[0])
    result = first.copy()
    h, w = result.shape

    for p in paths[1:]:
        mask = load_gray_image(p)
        if mask.shape != (h, w):
            raise ValueError(
                f"Dimensioni non corrispondenti: "
                f"{p}  {mask.shape}, atteso {(h, w)}"
            )
        # OR 'soft': mantiene il valore massimo per pixel.
        result = np.maximum(result, mask)

    return result.astype(np.uint8)


def build_border_band(
    mask_edit: np.ndarray,
    inner_px: int,
    outer_px: int
) -> np.ndarray:
    """
    Crea una banda di bordo intorno all'area editabile.
    
    La banda  la differenza tra:
    - Maschera dilatata (espansa verso esterno)
    - Maschera erosa (contratta verso interno)
    
    PERCH  UTILE:
    La banda di bordo permette di misurare la qualit del blending
    tra area modificata e area preservata, senza considerare il centro
    dell'area modificata o zone lontane.
    
    Processo:
    1. Dilata (espandi) la maschera di outer_px pixel
    2. Erodi (contrai) la maschera di inner_px pixel
    3. Banda = dilatata - erosa
    
    Esempio con inner_px=1, outer_px=2:
    - La banda sar larga circa 3 pixel (2+1)
    - Copre il confine dell'area editabile
    
    Args:
        mask_edit: Maschera area editabile (binaria)
        inner_px: Pixel di erosione (verso interno)
        outer_px: Pixel di dilatazione (verso esterno)
        
    Returns:
        Maschera banda di bordo (binaria)
        
    Raises:
        ValueError: Se i parametri sono negativi o incoerenti
    """
    # Validazione parametri
    if inner_px < 0 or outer_px < 0:
        raise ValueError("I parametri del bordo devono essere non negativi")
    if outer_px < inner_px:
        raise ValueError("outer_px deve essere >= inner_px")
    
    # --- DILATAZIONE (espansione) ---
    if outer_px == 0:
        # Nessuna dilatazione: usa maschera originale
        dil = mask_edit.copy()
    else:
        # Crea elemento strutturante ellittico (cerchio)
        # Dimensione: (2*outer_px + 1) x (2*outer_px + 1)
        k_out = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * outer_px + 1, 2 * outer_px + 1)
        )
        # Applica dilatazione (espande aree bianche)
        dil = cv2.dilate(mask_edit, k_out, iterations=1)
    
    # --- EROSIONE (contrazione) ---
    if inner_px == 0:
        # Nessuna erosione: usa maschera originale
        ero = mask_edit.copy()
    else:
        # Crea elemento strutturante ellittico
        k_in = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * inner_px + 1, 2 * inner_px + 1)
        )
        # Applica erosione (contrae aree bianche)
        ero = cv2.erode(mask_edit, k_in, iterations=1)
    
    # --- CALCOLO BANDA ---
    # Sottrai l'erosa dalla dilatata: rimane solo la "corona" al bordo
    band = cv2.subtract(dil, ero)
    
    # Binarizza il risultato (per sicurezza)
    _, band = cv2.threshold(band, 1, 255, cv2.THRESH_BINARY)
    
    return band


def build_border_band_from_soft(
    mask_soft: np.ndarray,
    inner_px: int,
    outer_px: int,
    low_thresh: int,
    high_thresh: int,
) -> np.ndarray:
    """
    Crea una banda bordo robusta partendo da una maschera soft (grayscale).

    Logica:
    - area esterna candidata: mask_soft > low_thresh
    - area interna stabile: mask_soft > high_thresh
    - bordo = dilate(outer_candidate) - erode(inner_stable)
    """
    if high_thresh < low_thresh:
        raise ValueError("high_thresh deve essere >= low_thresh")

    # Pre-smoothing leggero sul soft per ridurre seghettature locali.
    blur_k = int(BORDER_SOFT_BLUR_KERNEL)
    if blur_k > 1:
        if blur_k % 2 == 0:
            blur_k += 1
        soft_work = cv2.GaussianBlur(mask_soft, (blur_k, blur_k), sigmaX=0.0)
    else:
        soft_work = mask_soft

    outer_seed = binarize_mask(soft_work, int(low_thresh))
    inner_seed = binarize_mask(soft_work, int(high_thresh))

    # Bordo fine e netto: estrazione contorni con lineType=LINE_8 (no anti-alias).
    contours, _ = cv2.findContours(
        inner_seed,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )
    band = np.zeros_like(inner_seed, dtype=np.uint8)
    if contours:
        draw_list: List[np.ndarray] = []
        for cnt in contours:
            peri = float(cv2.arcLength(cnt, closed=True))
            if peri < float(BORDER_MIN_CONTOUR_LENGTH):
                continue
            eps = float(BORDER_APPROX_EPSILON)
            if eps > 0.0:
                cnt = cv2.approxPolyDP(cnt, epsilon=eps, closed=True)
            draw_list.append(cnt)
        if draw_list:
            cv2.drawContours(
                band,
                draw_list,
                contourIdx=-1,
                color=255,
                thickness=1,
                lineType=cv2.LINE_8,
            )

    # Restringi il bordo alla fascia valida low/high per evitare bleed.
    support = cv2.bitwise_or(outer_seed, inner_seed)
    band = cv2.bitwise_and(band, support)

    # Controllo opzionale dello spessore con i parametri esistenti.
    if outer_px > 0:
        k_out = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * outer_px + 1, 2 * outer_px + 1),
        )
        band = cv2.dilate(band, k_out, iterations=1)
    if inner_px > 0:
        k_in = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * inner_px + 1, 2 * inner_px + 1),
        )
        band = cv2.erode(band, k_in, iterations=1)

    # Rimuove micro-frammenti isolati del bordo (sparkle) mantenendo lo spessore.
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats((band > 0).astype(np.uint8), connectivity=8)
    if n_lbl > 1:
        clean = np.zeros_like(band, dtype=np.uint8)
        for i in range(1, n_lbl):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= int(BORDER_MIN_COMPONENT_PIXELS):
                clean[lbl == i] = 255
        band = clean

    _, band = cv2.threshold(band, 1, 255, cv2.THRESH_BINARY)
    return band


# -----------------------------------------------------------------------------
# SEZIONE 10: FUNZIONI VISUALIZZAZIONE
# -----------------------------------------------------------------------------

def overlay_mask_on_image(
    bgr: np.ndarray,
    mask_bin: np.ndarray,
    overlay_bgr: tuple[int, int, int],
    alpha: float,
) -> np.ndarray:
    """
    Sovrappone una maschera colorata su un'immagine RGB.
    
    Questa funzione crea un'anteprima visiva dove le aree mascherate
    sono evidenziate con un colore semi-trasparente.
    
    UTILIT:
    - Controllo qualit: verifica visivamente che le maschere siano corrette
    - Debugging: individua errori di allineamento o leakage
    - Presentazione: mostra chiaramente cosa sar modificato
    
    Formula del blending alpha:
    output = (1 - alpha)  immagine + alpha  colore
    
    Esempio: alpha=0.3 significa 70% immagine + 30% colore
    
    Args:
        bgr: Immagine di sfondo in formato BGR
        mask_bin: Maschera binaria (0 o 255) che indica dove applicare overlay
        overlay_bgr: Colore dell'overlay in formato BGR (es: (0,255,0) = verde)
        alpha: Trasparenza overlay (0.0 = invisibile, 1.0 = opaco)
        
    Returns:
        Immagine con overlay applicato
        
    Raises:
        ValueError: Se dimensioni non corrispondono o parametri non validi
    """
    # --- VALIDAZIONE INPUT ---
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("L'immagine deve essere BGR con 3 canali")
    
    if mask_bin.ndim != 2:
        raise ValueError("La maschera deve essere single-channel (2D)")
    
    if bgr.shape[0] != mask_bin.shape[0] or bgr.shape[1] != mask_bin.shape[1]:
        raise ValueError(
            f"Dimensioni non corrispondenti: "
            f"immagine {bgr.shape[:2]}, maschera {mask_bin.shape}"
        )
    
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"Alpha deve essere tra 0.0 e 1.0, ricevuto {alpha}")
    
    # --- APPLICAZIONE OVERLAY ---
    # Copia l'immagine per non modificare l'originale
    out = bgr.copy()
    
    # Crea selezione booleana: True dove maschera > 0
    sel = mask_bin > 0
    
    # Converti colore overlay in float per calcoli precisi
    color = np.array(overlay_bgr, dtype=np.float32)
    
    # Applica formula blending alpha solo ai pixel selezionati
    # Per ogni canale BGR:
    # nuovo_valore = (1-alpha)  valore_originale + alpha  colore_overlay
    for c in range(3):  # 3 canali: B, G, R
        out[sel, c] = (
            (1.0 - alpha) * out[sel, c] +
            alpha * color[c]
        ).astype(np.uint8)
    
    return out


# -----------------------------------------------------------------------------
# SEZIONE 11: FUNZIONI I/O FILE
# -----------------------------------------------------------------------------

def write_png(path: Path, img: np.ndarray) -> None:
    """
    Salva un'immagine in formato PNG.
    
    Assicura che:
    - La directory di destinazione esista
    - Il salvataggio sia andato a buon fine
    
    Args:
        path: Percorso dove salvare l'immagine
        img: Array numpy con l'immagine da salvare
        
    Raises:
        IOError: Se il salvataggio fallisce
    """
    # Crea la directory se non esiste
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Salva l'immagine
    ok = cv2.imwrite(str(path), img)
    
    # cv2.imwrite restituisce False se fallisce
    if not ok:
        raise IOError(f"Scrittura PNG fallita: {path}")


def copy_file(src: Path, dst: Path) -> None:
    """
    Copia un file preservando i metadati (timestamp, permessi, ecc.).
    
    Args:
        src: Percorso file sorgente
        dst: Percorso file destinazione
        
    Raises:
        FileNotFoundError: Se il file sorgente non esiste
    """
    if not src.exists():
        raise FileNotFoundError(f"File sorgente non trovato: {src}")
    
    # Crea la directory destinazione se non esiste
    dst.parent.mkdir(parents=True, exist_ok=True)
    
    # copy2 preserva metadati (utile per tracciabilit)
    shutil.copy2(src, dst)


# -----------------------------------------------------------------------------
# SEZIONE 12: RISOLUZIONE CONFIGURAZIONE
# -----------------------------------------------------------------------------

def resolve_mode_config() -> ModeConfig:
    """
    Converte il MODE selezionato nella configurazione completa.
    
    In base a MODE ("material", "node", o "layer"), questa funzione
    determina:
    - Quale directory Cryptomatte usare
    - Quali liste di nomi file usare
    
    Returns:
        ModeConfig con tutti i parametri necessari
        
    Raises:
        ValueError: Se MODE non  un valore valido
    """
    if MODE == "material":
        return ModeConfig(
            mode="material",
            source_dir=CRYPTO_MATERIAL_DIR,
            edit_names=MATERIAL_MASK_NAMES_EDIT,
            protect_names=MATERIAL_MASK_NAMES_PROTECT,
        )
    
    if MODE == "node":
        return ModeConfig(
            mode="node",
            source_dir=CRYPTO_NODE_DIR,
            edit_names=NODE_MASK_NAMES_EDIT,
            protect_names=NODE_MASK_NAMES_PROTECT,
        )
    
    if MODE == "layer":
        return ModeConfig(
            mode="layer",
            source_dir=CRYPTO_LAYER_DIR,
            edit_names=LAYER_MASK_NAMES_EDIT,
            protect_names=LAYER_MASK_NAMES_PROTECT,
        )
    
    # MODE non riconosciuto
    raise ValueError(
        f"MODE non supportato: '{MODE}'. "
        f"Valori ammessi: 'material', 'node', 'layer'"
    )


# -----------------------------------------------------------------------------
# SEZIONE 13: COSTRUZIONE DATASET
# -----------------------------------------------------------------------------

def build_dataset_sample() -> Path:
    """
    Funzione principale che crea un campione dataset completo.
    
    FLUSSO DI ESECUZIONE:
    1. Risolve la configurazione in base a MODE
    2. Crea ID univoco per il campione
    3. Costruisce maschera edit (unione file selezionati)
    4. Costruisce maschera protect (complemento o lista esplicita)
    5. Costruisce banda di bordo (morfologia)
    6. Crea overlay visivi per controllo qualit
    7. Salva tutti i file (maschere + RGB + JSON)
    8. Restituisce percorso cartella output
    
    Returns:
        Path alla cartella dataset creata
        
    Raises:
        FileNotFoundError: Se directory Cryptomatte non esiste
        ValueError: Se configurazione non valida
    """
    print("="*70)
    print("COSTRUZIONE CAMPIONE DATASET")
    print("="*70)
    
    # -------------------------------------------------------------------------
    # STEP 1: Risoluzione configurazione
    # -------------------------------------------------------------------------
    print(f"\nModalit selezionata: {MODE}")
    cfg = resolve_mode_config()
    
    # Verifica che la directory sorgente esista
    if not cfg.source_dir.exists():
        raise FileNotFoundError(
            f"Directory Cryptomatte non trovata: {cfg.source_dir}"
        )
    
    print(f"Directory maschere: {cfg.source_dir}")
    print(f"File edit: {cfg.edit_names}")
    print(f"File protect: {cfg.protect_names}")
    
    # -------------------------------------------------------------------------
    # STEP 2: Definizione percorsi output
    # -------------------------------------------------------------------------
    # Crea ID logico combinando scena, camera, task e mode.
    # Nel layout semplificato l'ID rimane nei metadati, mentre i file
    # vengono salvati direttamente nella root dataset_v1.
    sample_id = f"{SCENE_ID}__{CAMERA_ID}__{TASK_ID}__{cfg.mode}"
    out_dir = DATASET_V1_DIR
    
    print(f"\nID campione (metadato): {sample_id}")
    print(f"Directory output (layout semplificato): {out_dir}")
    
    # Definisci tutti i percorsi file di output
    rgb_out = out_dir / OUT_RGB_NAME
    edit_out = out_dir / OUT_EDIT_MASK_NAME
    protect_out = out_dir / OUT_PROTECT_MASK_NAME
    border_out = out_dir / OUT_BORDER_MASK_NAME
    meta_out = out_dir / OUT_META_NAME
    overlay_edit_out = out_dir / OUT_OVERLAY_EDIT_NAME
    overlay_border_out = out_dir / OUT_OVERLAY_BORDER_NAME
    
    # -------------------------------------------------------------------------
    # STEP 3: Copia immagine RGB
    # -------------------------------------------------------------------------
    print("\nCopia immagine RGB...")
    copy_file(RGB_INPUT_PATH, rgb_out)
    print(f"[OK] RGB copiato: {rgb_out.name}")
    
    # -------------------------------------------------------------------------
    # STEP 4: Costruzione maschera EDIT
    # -------------------------------------------------------------------------
    print("\nCostruzione maschera EDIT...")
    
    # Crea lista percorsi completi
    edit_paths = [cfg.source_dir / name for name in cfg.edit_names]
    
    # Nuova policy:
    # - mask_edit.png = versione soft (grayscale) ad alta qualita'
    # - versione binaria usata internamente per protect/overlay
    mask_edit_soft = union_masks_soft(edit_paths)
    mask_edit = mask_edit_soft
    mask_edit_bin = binarize_mask(mask_edit_soft, MASK_BIN_THRESH)
    print(f"[OK] Maschera edit creata da {len(edit_paths)} file")
    
    # -------------------------------------------------------------------------
    # STEP 5: Costruzione maschera PROTECT
    # -------------------------------------------------------------------------
    print("\nCostruzione maschera PROTECT...")
    
    if USE_EXPLICIT_PROTECT_LIST:
        # Strategia esplicita: usa lista di file protect
        print("  Strategia: lista esplicita")
        
        protect_paths = [cfg.source_dir / name for name in cfg.protect_names]
        
        if not protect_paths:
            raise ValueError(
                "USE_EXPLICIT_PROTECT_LIST  True ma lista protect  vuota!"
            )
        
        # Combina tutte le maschere protect in versione soft.
        mask_protect_soft = union_masks_soft(protect_paths)
        
        # Rimuovi overlap con edit (protect AND NOT edit)
        mask_protect = np.minimum(
            mask_protect_soft,
            cv2.bitwise_not(mask_edit_soft),
        ).astype(np.uint8)
        print(f"  [OK] Protect da {len(protect_paths)} file, ripulito da edit")
    else:
        # Strategia complemento: protect = tutto tranne edit
        print("  Strategia: complemento di edit")
        mask_protect = cv2.bitwise_not(mask_edit_soft)
        print("  [OK] Protect = NOT edit")
    
    # -------------------------------------------------------------------------
    # STEP 6: Costruzione banda BORDER
    # -------------------------------------------------------------------------
    print("\nCostruzione banda BORDER...")
    print(f"  Inner: {BORDER_INNER_PX}px, Outer: {BORDER_OUTER_PX}px")
    
    mask_border = build_border_band_from_soft(
        mask_soft=mask_edit_soft,
        inner_px=BORDER_INNER_PX,
        outer_px=BORDER_OUTER_PX,
        low_thresh=BORDER_SOFT_LOW_THRESH,
        high_thresh=BORDER_SOFT_HIGH_THRESH,
    )
    print("  [OK] Banda border creata")
    
    # -------------------------------------------------------------------------
    # STEP 7: Salvataggio maschere
    # -------------------------------------------------------------------------
    print("\nSalvataggio maschere...")
    write_png(edit_out, mask_edit)
    print(f"  [OK] {edit_out.name}")

    write_png(protect_out, mask_protect)
    print(f"  [OK] {protect_out.name}")
    
    write_png(border_out, mask_border)
    print(f"  [OK] {border_out.name}")
    
    # -------------------------------------------------------------------------
    # STEP 8: Creazione overlay visivi
    # -------------------------------------------------------------------------
    print("\nCreazione overlay visivi...")
    
    # Carica RGB per overlay
    rgb_bgr = load_color_image(RGB_INPUT_PATH)
    
    # Overlay area EDIT (verde)
    overlay_edit = overlay_mask_on_image(
        bgr=rgb_bgr,
        mask_bin=mask_edit_bin,
        overlay_bgr=OVERLAY_EDIT_BGR,
        alpha=OVERLAY_EDIT_ALPHA,
    )
    write_png(overlay_edit_out, overlay_edit)
    print(f"  [OK] {overlay_edit_out.name} (verde = area editabile)")
    
    # Overlay banda BORDER (rosso)
    overlay_border = overlay_mask_on_image(
        bgr=rgb_bgr,
        mask_bin=mask_border,
        overlay_bgr=OVERLAY_BORDER_BGR,
        alpha=OVERLAY_BORDER_ALPHA,
    )
    write_png(overlay_border_out, overlay_border)
    print(f"  [OK] {overlay_border_out.name} (rosso = banda bordo)")
    
    # -------------------------------------------------------------------------
    # STEP 9: Creazione file metadati JSON
    # -------------------------------------------------------------------------
    print("\nCreazione metadati...")
    
    # Dizionario con tutti i metadati del campione
    meta: Dict[str, object] = {
        # Identificatori
        "sample_id": sample_id,
        "scene_id": SCENE_ID,
        "camera_id": CAMERA_ID,
        "task_id": TASK_ID,
        "mode": cfg.mode,
        
        # Percorsi (normalizzati con / invece di \)
        "paths": {
            "rgb_input_path": str(RGB_INPUT_PATH).replace("\\", "/"),
            "cryptomatte_source_dir": str(cfg.source_dir).replace("\\", "/"),
            "dataset_out_dir": str(out_dir).replace("\\", "/"),
        },
        
        # Parametri di elaborazione
        "params": {
            "mask_bin_thresh": MASK_BIN_THRESH,
            "border_soft_low_thresh": BORDER_SOFT_LOW_THRESH,
            "border_soft_high_thresh": BORDER_SOFT_HIGH_THRESH,
            "border_soft_blur_kernel": BORDER_SOFT_BLUR_KERNEL,
            "border_min_contour_length": BORDER_MIN_CONTOUR_LENGTH,
            "border_approx_epsilon": BORDER_APPROX_EPSILON,
            "border_min_component_pixels": BORDER_MIN_COMPONENT_PIXELS,
            "border_inner_px": BORDER_INNER_PX,
            "border_outer_px": BORDER_OUTER_PX,
            "use_explicit_protect_list": USE_EXPLICIT_PROTECT_LIST,
            "overlay_edit_alpha": OVERLAY_EDIT_ALPHA,
            "overlay_border_alpha": OVERLAY_BORDER_ALPHA,
        },
        
        # File input utilizzati
        "inputs": {
            "edit_mask_files": list(cfg.edit_names),
            "protect_mask_files": (
                list(cfg.protect_names) if USE_EXPLICIT_PROTECT_LIST else []
            ),
        },
        
        # File output generati
        "outputs": {
            "rgb": OUT_RGB_NAME,
            "mask_edit": OUT_EDIT_MASK_NAME,
            "mask_protect": OUT_PROTECT_MASK_NAME,
            "mask_border": OUT_BORDER_MASK_NAME,
            "overlay_edit": OUT_OVERLAY_EDIT_NAME,
            "overlay_border": OUT_OVERLAY_BORDER_NAME,
        },
    }
    
    # Crea directory output se non esiste
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Salva JSON con formattazione leggibile
    meta_out.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    print(f"  [OK] {meta_out.name}")
    
    # -------------------------------------------------------------------------
    # STEP 10: Riepilogo finale
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("CAMPIONE DATASET CREATO CON SUCCESSO!")
    print("="*70)
    print(f"\nCartella output: {out_dir}")
    print(f"\nFile generati:")
    print(f"  - {OUT_RGB_NAME}")
    print(f"  - {OUT_EDIT_MASK_NAME}")
    print(f"  - {OUT_PROTECT_MASK_NAME}")
    print(f"  - {OUT_BORDER_MASK_NAME}")
    print(f"  - {OUT_OVERLAY_EDIT_NAME} (controllo qualit)")
    print(f"  - {OUT_OVERLAY_BORDER_NAME} (controllo qualit)")
    print(f"  - {OUT_META_NAME} (metadati)")
    
    return out_dir


# -----------------------------------------------------------------------------
# SEZIONE 14: FUNZIONE PRINCIPALE
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Punto di ingresso principale dello script.
    
    Esegue la costruzione del campione dataset e stampa il percorso finale.
    """
    try:
        # Esegui costruzione dataset
        out_dir = build_dataset_sample()
        
        # Messaggio finale con percorso
        print(f"\n{'='*70}")
        print(f"Dataset pronto per l'uso!")
        print(f"Percorso: {out_dir}")
        print(f"{'='*70}\n")
        
    except Exception as e:
        # In caso di errore, stampa informazioni dettagliate
        print("\n" + "="*70)
        print("ERRORE DURANTE LA CREAZIONE DEL DATASET")
        print("="*70)
        print(f"\nTipo errore: {type(e).__name__}")
        print(f"Messaggio: {str(e)}")
        print("="*70)
        raise


# -----------------------------------------------------------------------------
# PUNTO DI INGRESSO
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Questo blocco viene eseguito solo quando lo script  lanciato direttamente.
    Non viene eseguito se lo script viene importato come modulo.
    """
    main()


