"""
Script per la Generazione di Maschere di Bordo Cryptomatte
==========================================================

Questo script crea maschere di "bordo" (contorno) a partire da maschere Cryptomatte.

- Analisi qualità: misurare quanto bene i modelli AI gestiscono i bordi
- Blending detection: verificare se i colori "sanguinano" oltre i bordi
- Metriche locali: valutare solo la zona critica del confine
- Debug visivo: vedere dove inizia e finisce un oggetto

1. "outside": Striscia esterna all'oggetto (utile per bleeding detection)
2. "inside": Striscia interna all'oggetto (utile per erosione detection)
3. "both": Striscia sia dentro che fuori (banda completa intorno al bordo)

PROCESSO:
1. Carica maschere PNG (scala di grigi)
2. Binarizza (bianco o nero puro, no grigi)
3. Applica operazioni morfologiche (dilatazione/erosione)
4. Calcola differenza per ottenere solo il bordo
5. Salva maschere bordo + manifest JSON

OUTPUT:
- Maschere bordo organizzate per categoria (layer, material, node)
- File JSON con tutti i parametri e statistiche

"""

from __future__ import annotations

import json                         # Per salvare/leggere configurazioni JSON
from datetime import datetime       # Per timestamp
from pathlib import Path            # Per gestire percorsi file
from typing import Dict, List, Tuple  # Per definire tipi di dati

# Librerie per elaborazione immagini
import numpy as np                  # NumPy - calcolo numerico su array
from PIL import Image               # Pillow - caricamento/salvataggio immagini
try:
    import cv2                      # OpenCV - morfologia robusta su bordi soft
except Exception:
    cv2 = None


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 1: CONFIGURAZIONE PERCORSI INPUT
# ═════════════════════════════════════════════════════════════════════════════
#
# I percorsi sono definiti centralmente in pipeline_config.py
# Per cambiare render basta modificare RENDER_ID in quel file.

from pipeline_config import (
    OUTPUT_LAYER_DIR,       # Maschere per layer (output di 02)
    OUTPUT_MATERIAL_DIR,    # Maschere per materiale (output di 02)
    OUTPUT_NODE_MERGE_DIR,  # Maschere per oggetto già unite (output di 03)
    OUTPUT_BORDER_DIR,      # Cartella root output bordi
)

# --- MASCHERE PER LAYER ---
# Oggetti organizzati per layer di rendering
IN_LAYER_DIR = OUTPUT_LAYER_DIR

# --- MASCHERE PER MATERIAL ---
# Oggetti raggruppati per materiale 3D applicato
IN_NODE_MATERIAL_DIR = OUTPUT_MATERIAL_DIR

# --- MASCHERE PER NODE (UNITE) ---
# Maschere oggetti già processate dallo script di merge (03)
IN_NODE_NAME_MERGE_DIR = OUTPUT_NODE_MERGE_DIR


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 2: CONFIGURAZIONE PERCORSI OUTPUT
# ═════════════════════════════════════════════════════════════════════════════

# --- DIRECTORY ROOT OUTPUT ---
# Tutte le maschere bordo verranno salvate sotto questa cartella principale
OUT_BORDER_ROOT_DIR = OUTPUT_BORDER_DIR

# --- SOTTOCARTELLE PER CATEGORIA ---
# Ogni categoria avrà la sua sottocartella per mantenere l'organizzazione
OUT_BORDER_LAYER_DIR = OUT_BORDER_ROOT_DIR / "VRayCryptomatte_layer_name"
OUT_BORDER_NODE_MATERIAL_DIR = OUT_BORDER_ROOT_DIR / "VRayCryptomatte_node_material_name"
OUT_BORDER_NODE_NAME_MERGE_DIR = OUT_BORDER_ROOT_DIR / "VRayCryptomatte_node_name_merge"


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 3: PARAMETRI ELABORAZIONE BORDI
# ═════════════════════════════════════════════════════════════════════════════

# --- SOGLIA BINARIZZAZIONE ---
# I pixel con valore > THRESHOLD diventano 1 (bianco), altri diventano 0 (nero)
# Soglia robusta in stile 05a: evita rumore hash/speckle del Cryptomatte.
THRESHOLD = 56

# --- MODALITÀ BORDO ---
# Determina che tipo di bordo generare
# Valori possibili: "outside", "inside", "both"
MODE = "both"

# --- SPESSORE BORDO (in pixel) ---
# OUTER_PX: quanti pixel espandere verso l'esterno (dilatazione)
# INNER_PX: quanti pixel contrarre verso l'interno (erosione)
OUTER_PX = 0  # 0 = bordo aderente ai contorni (stile 05a)
INNER_PX = 0  # 0 = nessuna erosione aggiuntiva

# NOTA: Il bordo finale sarà largo circa (OUTER_PX + INNER_PX) pixel
# Esempio: OUTER_PX=2, INNER_PX=1 → bordo largo ~3 pixel

# --- BORDO "SOFT" (consigliato) ---
# Se True usa i livelli di grigio Cryptomatte per un bordo piu' stabile e meno seghettato.
USE_SOFT_EDGE_BORDER = True

# Blur leggero prima dell'estrazione bordo soft (0/1 = disattivo).
SOFT_EDGE_BLUR_KERNEL = 1

# Soglie soft esplicite (stile 05a). Se None usa fallback da THRESHOLD.
SOFT_EDGE_LOW_THRESH = 48
SOFT_EDGE_HIGH_THRESH = 56

# Rimozione micro-frammenti del bordo.
MIN_BORDER_COMPONENT_PIXELS = 1

# Rimozione micro-frammenti nella seed interna/esterna prima dei contorni.
MIN_SEED_COMPONENT_PIXELS = 2

# --- OPZIONI DI SKIP ---
# Salta maschere completamente vuote (tutti pixel neri) nell'input
# Questo evita di processare maschere per oggetti non presenti nell'immagine
SKIP_EMPTY_INPUT_MASKS = True

# Salta maschere bordo vuote nell'output
# Può succedere se l'oggetto è troppo piccolo o isolato
SKIP_EMPTY_OUTPUT_BORDERS = True


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 4: FUNZIONI UTILITY GENERICHE
# ═════════════════════════════════════════════════════════════════════════════

def now_iso() -> str:
    """
    Restituisce la data e ora corrente in formato ISO.
    
    Formato: YYYY-MM-DDTHH:MM:SS
    Esempio: "2024-02-13T15:30:45"
    
    Returns:
        Stringa con timestamp in formato ISO
    """
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def ensure_dir(p: Path) -> None:
    """
    Crea una directory se non esiste già.
    
    Args:
        p: Percorso della directory da creare
    """
    p.mkdir(parents=True, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 5: FUNZIONI CARICAMENTO/SALVATAGGIO IMMAGINI
# ═════════════════════════════════════════════════════════════════════════════

def load_mask_u8(p: Path) -> np.ndarray:
    """
    Carica una maschera PNG in scala di grigi.
    
    Args:
        p: Percorso del file PNG da caricare
        
    Returns:
        Array numpy 2D con valori uint8 (0-255)
    """
    # Carica immagine con PIL
    im = Image.open(p)
    
    # Converti in grayscale (L) se non lo è già
    if im.mode != "L":
        im = im.convert("L")
    
    # Converti in array numpy
    return np.array(im, dtype=np.uint8)


def save_mask_u8(arr_u8: np.ndarray, p: Path) -> None:
    """
    Salva una maschera come file PNG in scala di grigi.
    
    Args:
        arr_u8: Array numpy 2D con valori uint8 (0-255)
        p: Percorso dove salvare il file PNG
    """
    # Converti array in immagine PIL
    img = Image.fromarray(arr_u8, mode="L")
    
    # Salva come PNG
    img.save(p)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 6: BINARIZZAZIONE
# ═════════════════════════════════════════════════════════════════════════════

def binarize(arr_u8: np.ndarray, thr: int) -> np.ndarray:
    """
    Converte una maschera in scala di grigi in maschera binaria 0/1.
    
    PROCESSO:
    - Pixel con valore > thr → diventa 1 (bianco)
    - Pixel con valore ≤ thr → diventa 0 (nero)
    
    PERCHÉ BINARIZZARE:
    Le maschere Cryptomatte hanno bordi anti-aliased (sfumati) con valori
    intermedi (es: 50, 100, 200). Per applicare operazioni morfologiche
    precise (dilatazione/erosione), serve una maschera "pulita" con solo
    0 o 1, senza sfumature.
    
    SCELTA DELLA SOGLIA:
    - Soglia bassa (1-10): cattura anche i pixel semi-trasparenti dei bordi
    - Soglia alta (127): solo pixel chiaramente bianchi
    - Soglia media (50): compromesso
    
    Args:
        arr_u8: Maschera in scala di grigi (valori 0-255)
        thr: Soglia di binarizzazione (tipicamente 1-10)
        
    Returns:
        Maschera binaria con valori 0 o 1 (uint8)
    """
    # Confronto: True dove arr_u8 > thr, False altrove
    # astype(uint8) converte True→1, False→0
    return (arr_u8 > thr).astype(np.uint8)


def is_empty_bin(bin_img: np.ndarray) -> bool:
    """
    Verifica se una maschera binaria è completamente vuota (tutti zeri).
    
    Una maschera vuota significa che l'oggetto non è presente nell'immagine
    o non è stato rilevato dal Cryptomatte.
    
    Args:
        bin_img: Maschera binaria (valori 0 o 1)
        
    Returns:
        True se tutti i pixel sono 0, False altrimenti
    """
    # Se il massimo è 0, allora tutti i pixel sono 0
    return int(bin_img.max()) == 0


def _kernel_ellipse(px: int) -> np.ndarray:
    """
    Crea kernel ellittico OpenCV (preferibile al quadrato per bordi piu' naturali).
    """
    k = int(max(0, px))
    size = 2 * k + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _derive_soft_thresholds(arr_u8: np.ndarray, base_thr: int) -> tuple[int, int]:
    """
    Stima soglie low/high dalla distribuzione della maschera per separare
    bordo esterno (incerto) e interno (stabile).
    """
    low = int(max(0, min(254, base_thr)))
    vals = arr_u8[arr_u8 > low]
    if vals.size == 0:
        return low, min(255, low + 1)

    # Percentile robusto: evita che pochi picchi dominino la soglia interna.
    high = int(np.percentile(vals, 70))
    # Evita high=255 (inner_seed vuota con confronto "> high").
    high = max(low + 1, min(254, high))
    return low, high


def _remove_small_components(bin_img: np.ndarray, min_pixels: int) -> np.ndarray:
    """
    Rimuove componenti con area inferiore a min_pixels.
    """
    if min_pixels <= 0 or cv2 is None:
        return bin_img

    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(
        (bin_img > 0).astype(np.uint8),
        connectivity=8,
    )
    if n_lbl <= 1:
        return bin_img

    clean = np.zeros_like(bin_img, dtype=np.uint8)
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= int(min_pixels):
            clean[lbl == i] = 1
    return clean


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 7: OPERAZIONI MORFOLOGICHE (DILATAZIONE/EROSIONE)
# ═════════════════════════════════════════════════════════════════════════════

def _max_filter_binary(bin_img: np.ndarray, r: int) -> np.ndarray:
    """
    DILATAZIONE: espande le aree bianche verso l'esterno.
    
    COSA FA:
    Prende ogni pixel e lo imposta a 1 (bianco) se ALMENO UN pixel nella
    finestra intorno a lui è 1. Questo "allarga" gli oggetti bianchi.
    
    ESEMPIO VISIVO:
    Input:         Dilatazione (r=1):
    . . . . .      . . . . .
    . . X . .  →   . X X X .
    . . . . .      . X X X .
                   . X X X .
    
    IMPLEMENTAZIONE:
    Usa un filtro di massimo su finestra (2r+1)×(2r+1).
    Per r=1 → finestra 3×3
    Per r=2 → finestra 5×5
    
    PERCHÉ SENZA OPENCV:
    Questo script è implementato senza dipendenze da OpenCV per massima
    portabilità. La dilatazione è implementata con operazioni NumPy pure.
    
    Args:
        bin_img: Maschera binaria (valori 0 o 1)
        r: Raggio dilatazione in pixel
        
    Returns:
        Maschera dilatata (valori 0 o 1)
    """
    # Se raggio è 0 o negativo, nessuna dilatazione
    if r <= 0:
        return bin_img
    
    # Dimensione finestra: (2r+1) × (2r+1)
    k = 2 * r + 1
    pad = r
    h, w = bin_img.shape
    
    # Padding: aggiungi bordo di zeri intorno all'immagine
    # Necessario per processare anche i pixel ai bordi
    padded = np.pad(
        bin_img,
        ((pad, pad), (pad, pad)),
        mode="constant",
        constant_values=0
    )
    
    # Inizializza output con zeri
    out = np.zeros((h, w), dtype=np.uint8)
    
    # Scorre tutti gli offset della finestra
    for dy in range(k):
        for dx in range(k):
            # Estrae la regione shiftata
            region = padded[dy:dy + h, dx:dx + w]
            
            # Prende il massimo tra output corrente e regione
            # Questo implementa il filtro di massimo
            out = np.maximum(out, region)
    
    return out


def _min_filter_binary(bin_img: np.ndarray, r: int) -> np.ndarray:
    """
    EROSIONE: contrae le aree bianche verso l'interno.
    
    COSA FA:
    Prende ogni pixel e lo imposta a 1 (bianco) solo se TUTTI i pixel nella
    finestra intorno a lui sono 1. Questo "restringe" gli oggetti bianchi.
    
    ESEMPIO VISIVO:
    Input:         Erosione (r=1):
    X X X X X      . . . . .
    X X X X X  →   . X X X .
    X X X X X      . X X X .
    X X X X X      . . . . .
    
    TRUCCO DELL'IMPLEMENTAZIONE:
    Erosione(img) = NOT(Dilatazione(NOT(img)))
    
    In pratica:
    1. Inverti l'immagine (bianco→nero, nero→bianco)
    2. Applica dilatazione (espande il nero)
    3. Ri-inverti (torna ai colori originali, ma contratto)
    
    Args:
        bin_img: Maschera binaria (valori 0 o 1)
        r: Raggio erosione in pixel
        
    Returns:
        Maschera erosa (valori 0 o 1)
    """
    # Se raggio è 0 o negativo, nessuna erosione
    if r <= 0:
        return bin_img
    
    # STEP 1: Inverti (1→0, 0→1)
    inv = (1 - bin_img).astype(np.uint8)
    
    # STEP 2: Dilata l'inverso
    dil = _max_filter_binary(inv, r)
    
    # STEP 3: Ri-inverti
    return (1 - dil).astype(np.uint8)


def dilate(bin_img: np.ndarray, r: int) -> np.ndarray:
    """
    Wrapper user-friendly per dilatazione.
    
    Args:
        bin_img: Maschera binaria da dilatare
        r: Raggio in pixel
        
    Returns:
        Maschera dilatata
    """
    return _max_filter_binary(bin_img, r)


def erode(bin_img: np.ndarray, r: int) -> np.ndarray:
    """
    Wrapper user-friendly per erosione.
    
    Args:
        bin_img: Maschera binaria da erodere
        r: Raggio in pixel
        
    Returns:
        Maschera erosa
    """
    return _min_filter_binary(bin_img, r)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 8: CALCOLO MASCHERE BORDO
# ═════════════════════════════════════════════════════════════════════════════

def make_border(
    bin_mask: np.ndarray,
    mode: str,
    outer_px: int,
    inner_px: int
) -> np.ndarray:
    """
    Calcola la maschera di bordo secondo la modalità specificata.
    
    TRE MODALITÀ:
    
    1. OUTSIDE (bordo esterno):
       - Dilata la maschera di outer_px pixel
       - Sottrai la maschera originale
       - Risultato: solo la "corona" esterna all'oggetto
       Formula: border = dilate(mask, outer_px) - mask
       
       Esempio: oggetto con bordo outside di 1px
       Input:     Dilatato:   Border:
       . . . .    . X X X .   . X X X .
       . X X .    X X X X X   X . . X X
       . X X .    X X X X X   X . . X X
       . . . .    X X X X X   X X X X X
                  . X X X .   . X X X .
    
    2. INSIDE (bordo interno):
       - Erodi la maschera di inner_px pixel
       - Sottrai l'eroso dalla maschera originale
       - Risultato: solo la "corona" interna all'oggetto
       Formula: border = mask - erode(mask, inner_px)
       
       Utile per verificare se l'AI ha "mangiato" i bordi dell'oggetto.
    
    3. BOTH (bordo completo):
       - Dilata di outer_px, erodi di inner_px
       - Sottrai eroso dal dilatato
       - Risultato: banda che include sia interno che esterno
       Formula: border = dilate(mask, outer_px) - erode(mask, inner_px)
       
       Utile per avere una banda completa intorno al confine.
    
    Args:
        bin_mask: Maschera binaria (valori 0 o 1)
        mode: Modalità ("outside", "inside", o "both")
        outer_px: Pixel dilatazione (per outside/both)
        inner_px: Pixel erosione (per inside/both)
        
    Returns:
        Maschera bordo binaria (valori 0 o 1)
        
    Raises:
        ValueError: Se mode non è valido
    """
    # Normalizza il mode (lowercase, trim spazi)
    mode_norm = mode.lower().strip()
    
    # Valida mode
    if mode_norm not in {"outside", "inside", "both"}:
        raise ValueError(
            f"MODE non valido: '{mode}'. "
            f"Valori ammessi: 'outside', 'inside', 'both'"
        )
    
    # --- MODALITÀ OUTSIDE ---
    if mode_norm == "outside":
        # Dilata la maschera
        d = dilate(bin_mask, outer_px)
        
        # Sottrai originale: rimane solo la parte aggiunta dalla dilatazione
        border = (d - bin_mask).clip(0, 1)
        
        return border.astype(np.uint8)
    
    # --- MODALITÀ INSIDE ---
    if mode_norm == "inside":
        # Erodi la maschera
        e = erode(bin_mask, inner_px)
        
        # Sottrai eroso da originale: rimane solo la parte rimossa dall'erosione
        border = (bin_mask - e).clip(0, 1)
        
        return border.astype(np.uint8)
    
    # --- MODALITÀ BOTH ---
    # Dilata verso esterno, erodi verso interno
    d = dilate(bin_mask, outer_px)
    e = erode(bin_mask, inner_px)
    
    # Sottrai eroso da dilatato: rimane la banda completa
    border = (d - e).clip(0, 1)
    
    return border.astype(np.uint8)


def make_border_from_soft(
    arr_u8: np.ndarray,
    mode: str,
    outer_px: int,
    inner_px: int,
    base_thr: int,
) -> np.ndarray:
    """
    Estrae bordo da maschera grayscale Cryptomatte (soft edges), stile 05a.
    Richiede OpenCV; se non disponibile, usa fallback su make_border hard.
    """
    if cv2 is None:
        return make_border(
            bin_mask=binarize(arr_u8, base_thr),
            mode=mode,
            outer_px=outer_px,
            inner_px=inner_px,
        )

    mode_norm = mode.lower().strip()
    if mode_norm not in {"outside", "inside", "both"}:
        raise ValueError(
            f"MODE non valido: '{mode}'. "
            f"Valori ammessi: 'outside', 'inside', 'both'"
        )

    blur_k = int(max(0, SOFT_EDGE_BLUR_KERNEL))
    if blur_k > 1:
        if blur_k % 2 == 0:
            blur_k += 1
        work = cv2.GaussianBlur(arr_u8, (blur_k, blur_k), sigmaX=0.0)
    else:
        work = arr_u8

    # Allineamento pratico a 05a: soglie soft esplicite low/high.
    if SOFT_EDGE_LOW_THRESH is None or SOFT_EDGE_HIGH_THRESH is None:
        high_thr = int(max(1, min(254, base_thr)))
        low_thr = int(max(1, high_thr - 8))
    else:
        low_thr = int(max(1, min(253, SOFT_EDGE_LOW_THRESH)))
        high_thr = int(max(low_thr + 1, min(254, SOFT_EDGE_HIGH_THRESH)))

    outer_seed_bin = (work > low_thr).astype(np.uint8)
    inner_seed_bin = (work > high_thr).astype(np.uint8)

    # Pulisce micro-componenti che altrimenti producono "neve" nei contorni.
    outer_seed_bin = _remove_small_components(outer_seed_bin, int(MIN_SEED_COMPONENT_PIXELS))
    inner_seed_bin = _remove_small_components(inner_seed_bin, int(MIN_SEED_COMPONENT_PIXELS))

    outer_seed = (outer_seed_bin * 255).astype(np.uint8)
    inner_seed = (inner_seed_bin * 255).astype(np.uint8)

    # Sorgente contorni per modalita':
    # - outside: contorni outer_seed (recupera dettagli deboli)
    # - inside: contorni inner_seed (stabili)
    # - both: unione, per non perdere micro-dettagli.
    if mode_norm == "outside":
        contour_src = outer_seed
    elif mode_norm == "inside":
        contour_src = inner_seed
    else:
        contour_src = cv2.bitwise_or(outer_seed, inner_seed)

    contours, _ = cv2.findContours(contour_src, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    contour = np.zeros_like(contour_src, dtype=np.uint8)
    if contours:
        cv2.drawContours(
            contour,
            contours,
            contourIdx=-1,
            color=255,
            thickness=1,
            lineType=cv2.LINE_8,
        )

    if mode_norm == "outside":
        if outer_px > 0:
            k = _kernel_ellipse(int(outer_px))
            border = cv2.dilate(contour, k, iterations=1)
        else:
            border = contour.copy()
        border = cv2.bitwise_and(border, cv2.bitwise_not(inner_seed))
    elif mode_norm == "inside":
        if inner_px > 0:
            k = _kernel_ellipse(int(inner_px))
            border = cv2.dilate(contour, k, iterations=1)
        else:
            border = contour.copy()
        border = cv2.bitwise_and(border, inner_seed)
    else:
        if outer_px > 0:
            k_out = _kernel_ellipse(int(outer_px))
            border = cv2.dilate(contour, k_out, iterations=1)
        else:
            border = contour.copy()
        if inner_px > 0:
            k_in = _kernel_ellipse(int(inner_px))
            border = cv2.erode(border, k_in, iterations=1)
        support = cv2.bitwise_or(outer_seed, inner_seed)
        border = cv2.bitwise_and(border, support)

    border = (border > 0).astype(np.uint8)
    border = _remove_small_components(border, int(MIN_BORDER_COMPONENT_PIXELS))
    return border.astype(np.uint8)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 9: PROCESSAMENTO CATEGORIA
# ═════════════════════════════════════════════════════════════════════════════

def _process_category(
    category_name: str,
    in_dir: Path,
    out_dir: Path,
    manifest: Dict,
) -> Dict:
    """
    Processa un'intera categoria di maschere.
    
    PROCESSO:
    1. Crea cartella output
    2. Scansiona tutti i PNG nella cartella input
    3. Per ogni PNG:
       - Carica e binarizza
       - Calcola bordo
       - Salta se vuoto (opzionale)
       - Salva risultato
    4. Aggiorna statistiche
    
    Args:
        category_name: Nome categoria (es: "VRayCryptomatte_layer_name")
        in_dir: Directory input con maschere originali
        out_dir: Directory output per maschere bordo
        manifest: Dizionario manifest da aggiornare con statistiche
        
    Returns:
        Dizionario con report dettagliato della categoria
    """
    # Crea cartella output
    ensure_dir(out_dir)
    
    # Inizializza report categoria
    cat_rep: Dict = {
        "category": category_name,
        "in_dir": str(in_dir).replace("\\", "/"),
        "out_dir": str(out_dir).replace("\\", "/"),
        "files_in": 0,           # File processati
        "files_out": 0,          # File salvati
        "skipped_in_empty": 0,   # Saltati perché input vuoto
        "skipped_out_empty": 0,  # Saltati perché output vuoto
        "items": [],             # Lista dettagliata file
    }
    
    print(f"\n  Categoria: {category_name}")
    print(f"  Input: {in_dir}")
    
    # Processa ogni PNG nella categoria
    for png_path in sorted(in_dir.glob("*.png")):
        cat_rep["files_in"] += 1
        manifest["_stats_total_in"] += 1
        
        # --- CARICAMENTO E BINARIZZAZIONE ---
        arr = load_mask_u8(png_path)
        bin_mask = binarize(arr, THRESHOLD)
        
        # --- SKIP INPUT VUOTO ---
        if SKIP_EMPTY_INPUT_MASKS and is_empty_bin(bin_mask):
            cat_rep["skipped_in_empty"] += 1
            manifest["_stats_skipped_in_empty"] += 1
            continue  # Salta questo file
        
        # --- CALCOLO BORDO ---
        if USE_SOFT_EDGE_BORDER:
            border_bin = make_border_from_soft(
                arr_u8=arr,
                mode=MODE,
                outer_px=OUTER_PX,
                inner_px=INNER_PX,
                base_thr=THRESHOLD,
            )
        else:
            border_bin = make_border(bin_mask, MODE, OUTER_PX, INNER_PX)
        
        # --- SKIP OUTPUT VUOTO ---
        if SKIP_EMPTY_OUTPUT_BORDERS and is_empty_bin(border_bin):
            cat_rep["skipped_out_empty"] += 1
            manifest["_stats_skipped_out_empty"] += 1
            continue  # Salta questo file
        
        # --- CONVERSIONE E SALVATAGGIO ---
        # Converti da 0/1 a 0/255 per salvataggio PNG standard
        border_u8 = (border_bin * 255).astype(np.uint8)
        
        out_path = out_dir / png_path.name
        save_mask_u8(border_u8, out_path)
        
        # Aggiorna statistiche
        cat_rep["files_out"] += 1
        manifest["_stats_total_out"] += 1
        
        # Registra dettagli file
        cat_rep["items"].append(
            {
                "name": png_path.name,
                "in": str(png_path).replace("\\", "/"),
                "out": str(out_path).replace("\\", "/"),
            }
        )
    
    print(f"    ✓ Processati: {cat_rep['files_in']} file")
    print(f"    ✓ Salvati: {cat_rep['files_out']} file")
    if cat_rep["skipped_in_empty"] > 0:
        print(f"    ⊗ Saltati (input vuoto): {cat_rep['skipped_in_empty']}")
    if cat_rep["skipped_out_empty"] > 0:
        print(f"    ⊗ Saltati (output vuoto): {cat_rep['skipped_out_empty']}")
    
    return cat_rep


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 10: FUNZIONE PRINCIPALE
# ═════════════════════════════════════════════════════════════════════════════

def main() -> int:
    """
    Funzione principale che orchestra la generazione bordi.
    
    FLUSSO:
    1. Crea cartella output root
    2. Inizializza manifest
    3. Processa ogni categoria (layer, material, node)
    4. Salva manifest JSON
    5. Stampa riepilogo
    
    Returns:
        0 se successo, altro se errore
    """
    print("="*70)
    print("GENERAZIONE MASCHERE BORDO CRYPTOMATTE")
    print("="*70)
    
    # -------------------------------------------------------------------------
    # STEP 1: Setup iniziale
    # -------------------------------------------------------------------------
    print(f"\nCreazione directory output...")
    ensure_dir(OUT_BORDER_ROOT_DIR)
    print(f"✓ Output root: {OUT_BORDER_ROOT_DIR}")
    
    print(f"\nParametri elaborazione:")
    print(f"  • Soglia binarizzazione: {THRESHOLD}")
    print(f"  • Modalità bordo: {MODE}")
    print(f"  • Dilatazione (outer): {OUTER_PX} pixel")
    print(f"  • Erosione (inner): {INNER_PX} pixel")
    print(f"  • Bordo soft: {USE_SOFT_EDGE_BORDER}")
    print(f"  • Soft blur kernel: {SOFT_EDGE_BLUR_KERNEL}")
    print(f"  • Soft low/high thresh: {SOFT_EDGE_LOW_THRESH}/{SOFT_EDGE_HIGH_THRESH}")
    print(f"  • Min area componente bordo: {MIN_BORDER_COMPONENT_PIXELS}")
    print(f"  • Min area componente seed: {MIN_SEED_COMPONENT_PIXELS}")
    print(f"  • OpenCV disponibile: {cv2 is not None}")
    print(f"  • Skip input vuoti: {SKIP_EMPTY_INPUT_MASKS}")
    print(f"  • Skip output vuoti: {SKIP_EMPTY_OUTPUT_BORDERS}")
    
    # -------------------------------------------------------------------------
    # STEP 2: Inizializza manifest
    # -------------------------------------------------------------------------
    manifest: Dict = {
        "schema_version": "cryptomatte_border_v1",
        "created_at": now_iso(),
        "out_border_root": str(OUT_BORDER_ROOT_DIR).replace("\\", "/"),
        "params": {
            "threshold": THRESHOLD,
            "mode": MODE,
            "outer_px": OUTER_PX,
            "inner_px": INNER_PX,
            "use_soft_edge_border": USE_SOFT_EDGE_BORDER,
            "soft_edge_blur_kernel": SOFT_EDGE_BLUR_KERNEL,
            "soft_edge_low_thresh": SOFT_EDGE_LOW_THRESH,
            "soft_edge_high_thresh": SOFT_EDGE_HIGH_THRESH,
            "min_border_component_pixels": MIN_BORDER_COMPONENT_PIXELS,
            "min_seed_component_pixels": MIN_SEED_COMPONENT_PIXELS,
            "opencv_available": cv2 is not None,
            "skip_empty_input_masks": SKIP_EMPTY_INPUT_MASKS,
            "skip_empty_output_borders": SKIP_EMPTY_OUTPUT_BORDERS,
        },
        "categories": [],
        # Statistiche temporanee (verranno spostate in "stats" alla fine)
        "_stats_total_in": 0,
        "_stats_total_out": 0,
        "_stats_skipped_in_empty": 0,
        "_stats_skipped_out_empty": 0,
    }
    
    # -------------------------------------------------------------------------
    # STEP 3: Definisci categorie da processare
    # -------------------------------------------------------------------------
    categories_plan: List[Tuple[str, Path, Path]] = [
        ("VRayCryptomatte_layer_name", IN_LAYER_DIR, OUT_BORDER_LAYER_DIR),
        ("VRayCryptomatte_node_material_name", IN_NODE_MATERIAL_DIR, OUT_BORDER_NODE_MATERIAL_DIR),
        ("VRayCryptomatte_node_name_merge", IN_NODE_NAME_MERGE_DIR, OUT_BORDER_NODE_NAME_MERGE_DIR),
    ]
    
    # -------------------------------------------------------------------------
    # STEP 4: Processa ogni categoria
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("PROCESSAMENTO CATEGORIE")
    print("="*70)
    
    for cat_name, in_dir, out_dir in categories_plan:
        # Salta categoria se directory input non esiste
        if not in_dir.exists():
            print(f"\n  ⚠ Categoria saltata (directory mancante): {cat_name}")
            print(f"    {in_dir}")
            continue
        
        # Processa categoria
        cat_rep = _process_category(cat_name, in_dir, out_dir, manifest)
        manifest["categories"].append(cat_rep)
    
    # -------------------------------------------------------------------------
    # STEP 5: Finalizza statistiche
    # -------------------------------------------------------------------------
    # Sposta statistiche temporanee in sezione "stats" permanente
    manifest["stats"] = {
        "total_files_in": manifest["_stats_total_in"],
        "total_files_out": manifest["_stats_total_out"],
        "total_skipped_in_empty": manifest["_stats_skipped_in_empty"],
        "total_skipped_out_empty": manifest["_stats_skipped_out_empty"],
    }
    
    # Rimuovi statistiche temporanee
    del manifest["_stats_total_in"]
    del manifest["_stats_total_out"]
    del manifest["_stats_skipped_in_empty"]
    del manifest["_stats_skipped_out_empty"]
    
    # -------------------------------------------------------------------------
    # STEP 6: Salva manifest JSON
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("SALVATAGGIO MANIFEST")
    print("="*70)
    
    manifest_path = OUT_BORDER_ROOT_DIR / "VRayCryptomatte_border_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Manifest salvato: {manifest_path}")
    
    # -------------------------------------------------------------------------
    # STEP 7: Riepilogo finale
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("GENERAZIONE BORDI COMPLETATA!")
    print("="*70)
    
    print(f"\nStatistiche globali:")
    print(f"  • File input processati: {manifest['stats']['total_files_in']}")
    print(f"  • File output salvati: {manifest['stats']['total_files_out']}")
    print(f"  • Saltati (input vuoto): {manifest['stats']['total_skipped_in_empty']}")
    print(f"  • Saltati (output vuoto): {manifest['stats']['total_skipped_out_empty']}")
    
    print(f"\nCartelle:")
    print(f"  • Output root: {OUT_BORDER_ROOT_DIR}")
    print(f"  • Manifest: {manifest_path}")
    
    print(f"\nCategorie processate: {len(manifest['categories'])}")
    for cat in manifest["categories"]:
        print(f"  • {cat['category']}: {cat['files_out']} file")
    
    print("\n" + "="*70)
    
    return 0  # Successo


# ═════════════════════════════════════════════════════════════════════════════
# PUNTO DI INGRESSO
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Questo blocco viene eseguito solo quando lo script è lanciato direttamente.
    """
    try:
        exit_code = main()
        raise SystemExit(exit_code)
        
    except Exception as e:
        # In caso di errore imprevisto
        print("\n" + "="*70)
        print("ERRORE FATALE!")
        print("="*70)
        print(f"\nTipo errore: {type(e).__name__}")
        print(f"Messaggio: {str(e)}")
        print("="*70)
        raise SystemExit(1)
