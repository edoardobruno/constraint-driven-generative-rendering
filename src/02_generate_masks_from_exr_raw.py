"""
Script per Generazione Maschere da Cryptomatte EXR Raw
======================================================

decodifica file EXR Cryptomatte prodotti da V-Ray e genera
maschere PNG separate per ogni oggetto/materiale/layer.

CRYPTOMATTE:
Cryptomatte è un sistema di maschere automatiche usato nel 3D rendering.
Invece di creare manualmente una maschera per ogni oggetto, Cryptomatte
le genera tutte automaticamente durante il render, salvandole in un unico
file EXR compresso.

1. Il renderer (V-Ray) assegna un ID univoco a ogni oggetto/materiale/layer
2. Durante il render, per ogni pixel registra quali ID contribuiscono
3. Salva tutto in un EXR usando una codifica speciale (float32 bit-pattern)
4. Questo script legge l'EXR e "spacchetta" tutte le maschere in PNG separati

Gli ID Cryptomatte sono memorizzati come float32, ma in realtà rappresentano
interi uint32 (hash). Il confronto numerico float può fallire per problemi
di precisione, causando maschere incomplete. Questo script usa confronto
BITWISE (reinterpretazione) per massima robustezza.

TIPI DI CRYPTOMATTE (set):
- node_name: maschere per oggetti (es: "sofa", "table", "chair")
- node_material_name: maschere per materiali (es: "Wood", "Metal", "Glass")
- layer_name: maschere per layer di rendering (es: "Furniture", "Walls")

OUTPUT:
- Maschere PNG 8-bit grayscale (0-255) con anti-aliasing
- Una maschera per ogni elemento trovato nel manifest
- Organizzate in cartelle per tipo (node_name, material, layer)
- File JSON con statistiche della decodifica

"""

from __future__ import annotations


import argparse                 # Per parsing argomenti linea di comando
import json                     # Per leggere/scrivere JSON
import re                       # Espressioni regolari
from pathlib import Path        # Gestione percorsi file
from typing import Dict, List, Optional, Tuple  # Type hints

# Librerie per elaborazione immagini
import numpy as np              # Calcolo numerico su array
from PIL import Image           # Caricamento/salvataggio immagini

# Libreria per leggere file EXR (formato 3D standard)
try:
    import OpenEXR              # Binding Python per OpenEXR
    import Imath                # Tipi di dati OpenEXR
except Exception as e:
    raise RuntimeError(
        "OpenEXR non disponibile!\n\n"
        "INSTALLAZIONE:\n"
        "  pip install openexr\n\n"
        "NOTA: Su alcuni sistemi potrebbe servire compilare OpenEXR.\n"
        "Consulta: https://github.com/AcademySoftwareFoundation/openexr"
    ) from e


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 1: CONFIGURAZIONE PERCORSI INPUT/OUTPUT
# ═════════════════════════════════════════════════════════════════════════════
#
# I percorsi sono definiti centralmente in pipeline_config.py
# Per cambiare render basta modificare RENDER_ID in quel file.

from pipeline_config import (
    INPUT_CRYPTO_EXR_PATH,           # EXR raw cryptomatte di input
    INPUT_SCENE_MANIFEST_JSON,       # Metadati scena (opzionale)
    OUTPUT_MASKS_DIR,                # Directory output maschere
)

# Alias per mantenere il nome usato nel resto dello script
INPUT_SCENE_FULL_MANIFEST_JSON = INPUT_SCENE_MANIFEST_JSON


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 2: PARAMETRI ELABORAZIONE
# ═════════════════════════════════════════════════════════════════════════════

# --- SCRITTURA MASCHERE VUOTE ---
# Se True: scrive anche maschere completamente nere (oggetto non in scena)
# Se False: salta maschere vuote per risparmiare spazio (consigliato)
WRITE_EMPTY_MASKS = False

# --- MERGE MASCHERE NUMERATE ---
# Se True: unisce maschere con nomi numerati (es: sofa001, sofa002 → sofa)
# Se False: mantiene maschere separate
# 
# QUANDO USARE:
# - True: se vuoi una maschera per "tipo di oggetto" (tutti i divani insieme)
# - False: se vuoi maschere per "istanze" (ogni divano separato)
MERGE_NODE_NAME_MASKS = False

# --- PREFISSI METADATI CRYPTOMATTE ---
# Cryptomatte può usare diversi prefissi nell'header EXR
# Questi sono i prefissi standard usati da V-Ray e altri renderer
CRYPTO_METADATA_PREFIXES = ("exr/cryptomatte/", "cryptomatte/")


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 3: FUNZIONI UTILITY GENERICHE
# ═════════════════════════════════════════════════════════════════════════════

def _ensure_dir(path: Path) -> None:
    """
    Crea una directory se non esiste.
    
    Args:
        path: Percorso directory da creare
    """
    path.mkdir(parents=True, exist_ok=True)


def _sanitize_set_folder_name(name: str) -> str:
    """
    Normalizza il nome di un set Cryptomatte per usarlo come nome cartella.
    
    TRASFORMAZIONI:
    - Spazi → underscore
    - Caratteri speciali → underscore
    - Underscore multipli → singolo underscore
    - Rimuove underscore iniziali/finali
    
    Esempi:
    - "VRay Cryptomatte / Node Name" → "VRay_Cryptomatte_Node_Name"
    - "Material  (Special)" → "Material_Special"
    
    Args:
        name: Nome originale del set
        
    Returns:
        Nome sanitizzato sicuro per filesystem
    """
    # Rimpiazza spazi con underscore
    name = name.strip().replace(" ", "_")
    
    # Rimuovi caratteri non alfanumerici (tranne _ e -)
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", name)
    
    # Riduci underscore multipli a singolo
    name = re.sub(r"_+", "_", name).strip("_")
    
    # Fallback se nome vuoto
    return name if name else "cryptomatte_set"


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 4: FUNZIONI LETTURA EXR
# ═════════════════════════════════════════════════════════════════════════════

def _read_data_window_shape(header) -> Tuple[int, int]:
    """
    Determina le dimensioni dell'immagine dall'header EXR.
    
    I file EXR hanno un "dataWindow" che definisce l'area contenente dati.
    Questo è diverso dal "displayWindow" che è l'area di visualizzazione.
    
    Args:
        header: Header del file EXR
        
    Returns:
        Tupla (altezza, larghezza) in pixel
    """
    dw = header["dataWindow"]
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1
    return height, width


def _numpy_dtype_from_pixel_type(px_type) -> np.dtype:
    """
    Converte il tipo pixel EXR in dtype numpy equivalente.
    
    TIPI SUPPORTATI:
    - FLOAT: float32 (standard, alta precisione)
    - HALF: float16 (half precision, risparmia spazio)
    - UINT: uint32 (intero unsigned)
    
    Args:
        px_type: Tipo pixel Imath
        
    Returns:
        Dtype numpy corrispondente
    """
    if px_type == Imath.PixelType(Imath.PixelType.FLOAT):
        return np.float32
    if px_type == Imath.PixelType(Imath.PixelType.HALF):
        return np.float16
    if px_type == Imath.PixelType(Imath.PixelType.UINT):
        return np.uint32
    
    # Default: float32 (più sicuro)
    return np.float32


def _read_channel_as_float32(
    exr: OpenEXR.InputFile,
    header,
    channel_name: str,
    shape_hw: Tuple[int, int],
) -> np.ndarray:
    """
    Legge un canale dal file EXR e lo converte in float32.
    
    PROCESSO:
    1. Determina tipo pixel del canale dall'header
    2. Legge i byte raw del canale
    3. Converte in array numpy con dtype appropriato
    4. Converte a float32 (se necessario)
    5. Reshape alle dimensioni corrette (altezza × larghezza)
    
    PERCHÉ float32:
    - HALF (float16) può avere problemi di precisione
    - Convertiamo tutto a float32 per stabilità nelle operazioni successive
    
    Args:
        exr: File EXR aperto
        header: Header EXR
        channel_name: Nome del canale da leggere (es: "R", "G", "B", "A")
        shape_hw: Dimensioni (altezza, larghezza)
        
    Returns:
        Array numpy 2D float32 con i dati del canale
    """
    # Ottieni tipo pixel dal canale
    px_type = header["channels"][channel_name].type
    np_dt = _numpy_dtype_from_pixel_type(px_type)
    
    # Leggi byte raw
    raw_bytes = exr.channel(channel_name, px_type)
    
    # Converti in array e reshape
    arr = np.frombuffer(raw_bytes, dtype=np_dt).reshape(shape_hw)
    
    # Converti HALF a float32 (evita instabilità numerica)
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    
    # Assicura sempre float32
    return arr.astype(np.float32, copy=True)


def _list_channels(header) -> List[str]:
    """
    Estrae la lista di tutti i canali presenti nell'EXR.
    
    Args:
        header: Header EXR
        
    Returns:
        Lista nomi canali (es: ["R", "G", "B", "A", "crypto00.R", ...])
    """
    return list(header["channels"].keys())


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 5: ESTRAZIONE METADATI CRYPTOMATTE
# ═════════════════════════════════════════════════════════════════════════════

def _get_cryptomatte_definitions(header) -> Dict[str, Dict[str, bytes]]:
    """
    Estrae tutti i blocchi metadati Cryptomatte dall'header EXR.
    
    STRUTTURA METADATI:
    I metadati Cryptomatte sono salvati nell'header EXR con chiavi tipo:
    - "cryptomatte/<id>/name" → nome del set (es: "node_name")
    - "cryptomatte/<id>/manifest" → dizionario nome→ID
    - "cryptomatte/<id>/conversion" → info conversione
    
    PERCHÉ SERVE:
    Ogni set Cryptomatte (node_name, material, layer) ha i suoi metadati
    che ci dicono quali ID corrispondono a quali nomi di oggetti/materiali.
    
    Args:
        header: Header del file EXR
        
    Returns:
        Dizionario: metadata_id → {subkey → bytes_value}
        
        Esempio:
        {
            "abc123": {
                "name": b"node_name",
                "manifest": b"{'sofa': '0x12345678', ...}",
                "conversion": b"uint32"
            }
        }
    """
    cryptomattes: Dict[str, Dict[str, bytes]] = {}
    
    # Scansiona tutte le chiavi nell'header
    for key, value in header.items():
        key_str = str(key)
        
        # Cerca chiavi con prefisso Cryptomatte
        for prefix in CRYPTO_METADATA_PREFIXES:
            if not key_str.startswith(prefix):
                continue
            
            # Estrai parte dopo il prefisso: "<id>/<subkey>"
            rest = key_str[len(prefix):]
            if "/" not in rest:
                continue
            
            # Splitta in metadata_id e subkey
            metadata_id, subkey = rest.split("/", 1)
            
            # Crea dizionario per questo metadata_id se non esiste
            if metadata_id not in cryptomattes:
                cryptomattes[metadata_id] = {}
            
            # Salva il valore (converti in bytes se necessario)
            if isinstance(value, bytes):
                cryptomattes[metadata_id][subkey] = value
            else:
                cryptomattes[metadata_id][subkey] = str(value).encode("utf-8", errors="replace")
            
            break  # Trovato match, passa alla prossima chiave
    
    return cryptomattes


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 6: IDENTIFICAZIONE CANALI CRYPTOMATTE
# ═════════════════════════════════════════════════════════════════════════════

def _identify_channel_prefixes(header, crypto_name_bytes: bytes) -> Tuple[List[str], str]:
    """
    Identifica i prefissi dei canali per un set Cryptomatte.
    
    COME FUNZIONA:
    I canali Cryptomatte hanno nomi tipo:
    - "crypto00.R", "crypto00.G", "crypto00.B", "crypto00.A"
    - "crypto01.R", "crypto01.G", "crypto01.B", "crypto01.A"
    - ecc.
    
    Ogni gruppo di 4 canali (RGBA) rappresenta un "layer" che contiene
    2 coppie (ID, coverage).
    
    VARIANTI NAMING:
    - Uppercase: ".R", ".G", ".B", ".A"
    - Lowercase: ".r", ".g", ".b", ".a"
    - Long form: ".red", ".green", ".blue", ".alpha"
    
    Args:
        header: Header EXR
        crypto_name_bytes: Nome del set Cryptomatte (es: b"crypto")
        
    Returns:
        Tupla (lista_prefissi, schema_suffissi)
        
        Esempio:
        (["crypto00", "crypto01", "crypto02"], "R")
    """
    # Decodifica nome Cryptomatte
    crypto_name = crypto_name_bytes.decode("utf-8", errors="replace")
    name_esc = re.escape(crypto_name)  # Escape per regex
    
    channels = _list_channels(header)
    
    scheme: Optional[str] = None  # Quale schema: "R", "r", o "red"
    prefixes = set()
    
    # --- PROVA 1: Uppercase o lowercase (R/r) ---
    rx = re.compile(rf"^({name_esc}\d+)\.(R|r|red)$")
    for ch in channels:
        m = rx.match(ch)
        if m:
            prefixes.add(m.group(1))  # Estrai prefisso (es: "crypto00")
            if scheme is None:
                scheme = m.group(2)   # Memorizza schema trovato
    
    # --- PROVA 2: Long form (red) se non trovato ---
    if not prefixes:
        rx2 = re.compile(rf"^({name_esc}\d+)\.(red)$")
        for ch in channels:
            m = rx2.match(ch)
            if m:
                prefixes.add(m.group(1))
                if scheme is None:
                    scheme = m.group(2)
    
    # Nessun prefisso trovato
    if not prefixes:
        return [], "R"
    
    # Normalizza scheme a valore valido
    if scheme not in ("R", "r", "red"):
        scheme = "R"
    
    # Ordina prefissi (crypto00, crypto01, crypto02, ...)
    return sorted(prefixes), scheme


def _rgba_channels_for_prefix(prefix: str, scheme: str) -> Tuple[str, str, str, str]:
    """
    Costruisce i 4 nomi canale RGBA per un prefisso dato.
    
    Args:
        prefix: Prefisso (es: "crypto00")
        scheme: Schema suffissi ("R", "r", o "red")
        
    Returns:
        Tupla (R_name, G_name, B_name, A_name)
        
        Esempi:
        - prefix="crypto00", scheme="R" → ("crypto00.R", "crypto00.G", "crypto00.B", "crypto00.A")
        - prefix="crypto00", scheme="r" → ("crypto00.r", "crypto00.g", "crypto00.b", "crypto00.a")
        - prefix="crypto00", scheme="red" → ("crypto00.red", "crypto00.green", "crypto00.blue", "crypto00.alpha")
    """
    if scheme == "r":
        return (f"{prefix}.r", f"{prefix}.g", f"{prefix}.b", f"{prefix}.a")
    if scheme == "red":
        return (f"{prefix}.red", f"{prefix}.green", f"{prefix}.blue", f"{prefix}.alpha")
    
    # Default: uppercase
    return (f"{prefix}.R", f"{prefix}.G", f"{prefix}.B", f"{prefix}.A")


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 7: PARSING MANIFEST CRYPTOMATTE
# ═════════════════════════════════════════════════════════════════════════════

def _parse_manifest_dict(manifest_bytes: bytes) -> Dict[str, int]:
    """
    Parsea il manifest Cryptomatte (dizionario nome → ID hex).
    
    FORMATO MANIFEST:
    Il manifest è una stringa JSON che mappa nomi a ID in formato hex:
    {"sofa": "0x12345678", "table": "0xabcdef12", ...}
    
    CONVERSIONE ID:
    Gli ID hex (es: "0x12345678") vengono convertiti in uint32.
    
    Args:
        manifest_bytes: Manifest in formato bytes (UTF-8)
        
    Returns:
        Dizionario nome → uint32_id
        
    Raises:
        ValueError: Se manifest non valido
    """
    # Decodifica bytes → string
    manifest_str = manifest_bytes.decode("utf-8", errors="replace")
    
    # Parsea JSON
    try:
        manifest_dict = json.loads(manifest_str)
    except json.JSONDecodeError as e:
        raise ValueError(f"Manifest JSON non valido: {e}")
    
    # Converti hex string → uint32
    name_to_u32: Dict[str, int] = {}
    for name, hex_str in manifest_dict.items():
        try:
            # Converte "0x12345678" → int → uint32
            uid = int(hex_str, 16)
            
            # Assicura che sia nel range uint32 (0 - 4294967295)
            uid = uid & 0xFFFFFFFF
            
            name_to_u32[name] = uid
        except (ValueError, TypeError):
            # Salta ID non validi
            continue
    
    return name_to_u32


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 8: CALCOLO MASCHERE
# ═════════════════════════════════════════════════════════════════════════════

def _compute_mask_for_uint_id(
    target_id: int,
    id_layers_u32: np.ndarray,
    cov_layers: np.ndarray
) -> np.ndarray:
    """
    Calcola la maschera per un ID specifico.
    
    ALGORITMO:
    Per ogni pixel:
    1. Confronta l'ID target con tutti gli ID nei vari layer
    2. Somma le coverage (copertura) di tutti i layer che matchano
    3. Clippa a [0, 1] e scala a [0, 255]
    
    CONFRONTO BITWISE:
    Usiamo confronto bitwise (==) sugli uint32 invece di confronto
    numerico float. Questo evita problemi di precisione.
    
    Args:
        target_id: ID uint32 da cercare
        id_layers_u32: Array (H, W, L) con ID per ogni layer
        cov_layers: Array (H, W, L) con coverage per ogni layer
        
    Returns:
        Maschera uint8 (H, W) con valori 0-255
    """
    # Crea maschera booleana: True dove l'ID matcha
    match = (id_layers_u32 == target_id)  # Shape: (H, W, L)
    
    # Somma coverage solo dove c'è match
    # match.astype(float) converte True→1.0, False→0.0
    cov_sum = np.sum(cov_layers * match.astype(np.float32), axis=2)  # Shape: (H, W)
    
    # Clippa a [0, 1] (normalmente già in range, ma per sicurezza)
    cov_sum = np.clip(cov_sum, 0.0, 1.0)
    
    # Scala a [0, 255] e converti a uint8
    mask_u8 = (cov_sum * 255.0).astype(np.uint8)
    
    return mask_u8


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 9: ESTRAZIONE MASCHERE PER SET
# ═════════════════════════════════════════════════════════════════════════════

def _extract_masks_for_set(
    exr: OpenEXR.InputFile,
    header,
    exr_path: Path,
    crypto_name: str,
    metadata_id: str,
    out_dir: Path,
    write_empty: bool,
) -> Dict:
    """
    Estrae tutte le maschere per un singolo set Cryptomatte.
    
    PROCESSO COMPLETO:
    1. Leggi metadati set (manifest con nomi→ID)
    2. Identifica prefissi canali (crypto00, crypto01, ...)
    3. Carica tutti i canali RGBA
    4. Reinterpreta float32 come uint32 (bitwise)
    5. Per ogni nome nel manifest:
       - Calcola maschera usando l'ID
       - Salva PNG (se non vuota o se write_empty=True)
    6. Restituisci statistiche
    
    Args:
        exr: File EXR aperto
        header: Header EXR
        exr_path: Percorso file EXR (per logging)
        crypto_name: Nome del set (es: "node_name")
        metadata_id: ID metadati del set
        out_dir: Directory output per le maschere
        write_empty: Se True, scrive anche maschere vuote
        
    Returns:
        Dizionario con statistiche del processo
    """
    print(f"  Estrazione set '{crypto_name}'...")
    
    # --- CARICA METADATI ---
    cryptomattes = _get_cryptomatte_definitions(header)
    
    if metadata_id not in cryptomattes:
        return {
            "crypto_name": crypto_name,
            "metadata_id": metadata_id,
            "status": "metadata_not_found",
        }
    
    meta = cryptomattes[metadata_id]
    
    # Parsea manifest (nome → uint32 ID)
    if "manifest" not in meta:
        return {
            "crypto_name": crypto_name,
            "metadata_id": metadata_id,
            "status": "no_manifest",
        }
    
    name_to_u32 = _parse_manifest_dict(meta["manifest"])
    
    if not name_to_u32:
        return {
            "crypto_name": crypto_name,
            "metadata_id": metadata_id,
            "status": "empty_manifest",
        }
    
    print(f"    Elementi nel manifest: {len(name_to_u32)}")
    
    # --- IDENTIFICA CANALI ---
    crypto_name_bytes = crypto_name.encode("utf-8")
    prefixes, scheme = _identify_channel_prefixes(header, crypto_name_bytes)
    
    if not prefixes:
        return {
            "crypto_name": crypto_name,
            "metadata_id": metadata_id,
            "status": "no_channels",
        }
    
    print(f"    Layer trovati: {len(prefixes)}")
    
    # --- CARICA DATI IMMAGINE ---
    shape_hw = _read_data_window_shape(header)
    print(f"    Dimensioni: {shape_hw[1]}×{shape_hw[0]} pixel")
    
    # Struttura dati Cryptomatte:
    # Ogni prefisso (crypto00, crypto01, ...) contiene 4 canali RGBA:
    # - R: ID del primo elemento (float32 bit-pattern → uint32)
    # - G: coverage del primo elemento (float 0-1)
    # - B: ID del secondo elemento (float32 bit-pattern → uint32)
    # - A: coverage del secondo elemento (float 0-1)
    
    id_levels: List[np.ndarray] = []   # Lista di array (H, W) con ID
    cov_levels: List[np.ndarray] = []  # Lista di array (H, W) con coverage
    
    print(f"    Caricamento canali...")
    for pref in prefixes:
        # Ottieni nomi canali RGBA
        ch_r, ch_g, ch_b, ch_a = _rgba_channels_for_prefix(pref, scheme)
        
        # Leggi i 4 canali come float32
        R = _read_channel_as_float32(exr, header, ch_r, shape_hw)
        G = _read_channel_as_float32(exr, header, ch_g, shape_hw)
        B = _read_channel_as_float32(exr, header, ch_b, shape_hw)
        A = _read_channel_as_float32(exr, header, ch_a, shape_hw)
        
        # --- CHIAVE: REINTERPRETAZIONE BITWISE ---
        # Gli ID sono memorizzati come float32, ma rappresentano uint32
        # .view(np.uint32) reinterpreta i byte senza conversione numerica
        # Questo evita problemi di precisione float
        id0_u32 = R.view(np.uint32)  # ID primo elemento
        cov0 = G                     # Coverage primo elemento
        id1_u32 = B.view(np.uint32)  # ID secondo elemento
        cov1 = A                     # Coverage secondo elemento
        
        # Aggiungi alla lista di layer
        id_levels.append(id0_u32)
        cov_levels.append(cov0)
        id_levels.append(id1_u32)
        cov_levels.append(cov1)
    
    # Stack in array 3D (H, W, L) dove L = numero layer
    id_layers_u32 = np.stack(id_levels, axis=2)   # (H, W, L)
    cov_layers = np.stack(cov_levels, axis=2)     # (H, W, L)
    
    print(f"    Layer totali caricati: {id_layers_u32.shape[2]}")
    
    # --- CREA DIRECTORY OUTPUT ---
    _ensure_dir(out_dir)
    
    # --- GENERA MASCHERE ---
    print(f"    Generazione maschere...")
    written = 0
    skipped_empty = 0
    
    for name, uid in name_to_u32.items():
        # Calcola maschera per questo ID
        mask = _compute_mask_for_uint_id(uid, id_layers_u32, cov_layers)
        
        # Salta se vuota (tutti pixel uguali) e write_empty=False
        if not write_empty and mask.min() == mask.max():
            skipped_empty += 1
            continue
        
        # Sanitizza nome file (rimuovi caratteri problematici)
        safe_name = re.sub(r"[\\/:*?\"<>|]+", "_", name)
        out_path = out_dir / f"{safe_name}.png"
        
        # Salva PNG grayscale
        Image.fromarray(mask, mode="L").save(out_path)
        written += 1
    
    print(f"    ✓ Scritte: {written} maschere")
    if skipped_empty > 0:
        print(f"    ⊗ Saltate (vuote): {skipped_empty}")
    
    # Restituisci statistiche
    return {
        "crypto_name": crypto_name,
        "metadata_id": metadata_id,
        "status": "ok",
        "scheme": scheme,
        "prefixes": prefixes,
        "levels": int(id_layers_u32.shape[2]),
        "items_in_manifest": len(name_to_u32),
        "written": written,
        "skipped_empty": skipped_empty,
        "out_dir": str(out_dir).replace("\\", "/"),
    }


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 10: MERGE MASCHERE NUMERATE
# ═════════════════════════════════════════════════════════════════════════════

def merge_node_name_folder(node_name_dir: Path, out_merge_dir: Path) -> Dict[str, int]:
    """
    Unisce maschere con nomi numerati in una singola maschera per gruppo.
    
    ESEMPIO:
    Input: sofa001.png, sofa002.png, sofa003.png
    Output: sofa.png (unione delle tre)
    
    ALGORITMO:
    1. Raggruppa file per "base name" (nome senza cifre finali)
    2. Per ogni gruppo, unisci le maschere con operatore MASSIMO pixel-wise
    3. Salva risultato
    
    OPERATORE MASSIMO:
    Per ogni pixel, prende il valore più alto tra tutte le maschere.
    Questo preserva anti-aliasing e coverage parziali.
    
    Args:
        node_name_dir: Directory con maschere originali
        out_merge_dir: Directory output per maschere unite
        
    Returns:
        Dizionario {base_name → numero_file_uniti}
    """
    if not node_name_dir.exists():
        return {}
    
    print(f"\n  Merge maschere numerate...")
    print(f"    Input: {node_name_dir}")
    
    _ensure_dir(out_merge_dir)
    
    # --- RAGGRUPPA FILE ---
    groups: Dict[str, List[Path]] = {}
    
    for p in sorted(node_name_dir.glob("*.png")):
        stem = p.stem  # Nome senza estensione
        
        # Rimuovi cifre finali per ottenere base name
        # Esempio: "sofa014" → "sofa"
        base = re.sub(r"\d+$", "", stem)
        base = base if base else stem  # Se tutto cifre, usa originale
        
        # Aggiungi al gruppo
        groups.setdefault(base, []).append(p)
    
    print(f"    Gruppi trovati: {len(groups)}")
    
    # --- MERGE GRUPPI ---
    out_counts: Dict[str, int] = {}
    
    for base, files in groups.items():
        if len(files) == 1:
            # Un solo file: copia senza merge
            img = Image.open(files[0]).convert("L")
            acc = np.array(img, dtype=np.uint8)
        else:
            # Merge con operatore massimo
            acc = np.array(Image.open(files[0]).convert("L"), dtype=np.uint8)
            
            for f in files[1:]:
                arr = np.array(Image.open(f).convert("L"), dtype=np.uint8)
                acc = np.maximum(acc, arr)  # Massimo pixel-wise
        
        # Salva risultato
        out_path = out_merge_dir / f"{base}.png"
        Image.fromarray(acc, mode="L").save(out_path)
        
        out_counts[base] = len(files)
    
    print(f"    ✓ Merge completato: {len(out_counts)} maschere")
    
    return out_counts


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 11: FUNZIONE PRINCIPALE
# ═════════════════════════════════════════════════════════════════════════════

def main() -> int:
    """
    Funzione principale con supporto argomenti linea di comando.
    
    ARGOMENTI CLI (opzionali):
    - --crypto_exr: Override percorso EXR input
    - --out_dir: Override directory output
    - --write_empty: Scrive anche maschere vuote
    - --merge_node_name: Attiva merge maschere numerate
    
    Se non specificati, usa i valori configurati in testa al file.
    
    Returns:
        0 se successo, altro se errore
    """
    # --- PARSING ARGOMENTI ---
    parser = argparse.ArgumentParser(
        description="Estrae maschere PNG da file EXR Cryptomatte"
    )
    parser.add_argument(
        "--crypto_exr",
        default="",
        help="Percorso file EXR Cryptomatte (override configurazione)"
    )
    parser.add_argument(
        "--out_dir",
        default="",
        help="Directory output maschere (override configurazione)"
    )
    parser.add_argument(
        "--write_empty",
        action="store_true",
        help="Scrive anche maschere vuote"
    )
    parser.add_argument(
        "--merge_node_name",
        action="store_true",
        help="Attiva merge maschere node_name numerate"
    )
    args = parser.parse_args()
    
    # Determina percorsi (CLI override o configurazione)
    crypto_exr_path = (
        Path(args.crypto_exr) if args.crypto_exr.strip() 
        else INPUT_CRYPTO_EXR_PATH
    )
    out_root = (
        Path(args.out_dir) if args.out_dir.strip() 
        else OUTPUT_MASKS_DIR
    )
    
    # Determina parametri (CLI override o configurazione)
    write_empty = True if args.write_empty else WRITE_EMPTY_MASKS
    do_merge_node_name = True if args.merge_node_name else MERGE_NODE_NAME_MASKS
    
    # --- VALIDAZIONE INPUT ---
    print("="*70)
    print("ESTRAZIONE MASCHERE DA CRYPTOMATTE EXR")
    print("="*70)
    
    if not crypto_exr_path.exists():
        print(f"\n[ERRORE] File EXR non trovato: {crypto_exr_path}")
        return 2
    
    print(f"\nInput EXR: {crypto_exr_path}")
    print(f"Output dir: {out_root}")
    print(f"Scrivi maschere vuote: {write_empty}")
    print(f"Merge node_name: {do_merge_node_name}")
    
    # Verifica metadati scena (non bloccante)
    if not INPUT_SCENE_FULL_MANIFEST_JSON.exists():
        print(f"\n⚠ File metadati scena non trovato (non bloccante):")
        print(f"  {INPUT_SCENE_FULL_MANIFEST_JSON}")
    
    # --- SETUP OUTPUT ---
    out_crypto_root = out_root / "cryptomatte"
    _ensure_dir(out_crypto_root)
    
    # --- APRI FILE EXR ---
    print("\n" + "="*70)
    print("APERTURA FILE EXR")
    print("="*70)
    
    exr = OpenEXR.InputFile(str(crypto_exr_path))
    header = exr.header()
    
    print("✓ File EXR aperto con successo")
    
    # --- ESTRAI METADATI CRYPTOMATTE ---
    print("\n" + "="*70)
    print("ESTRAZIONE METADATI CRYPTOMATTE")
    print("="*70)
    
    cryptomattes = _get_cryptomatte_definitions(header)
    
    if not cryptomattes:
        print("\n[ERRORE] Nessun Cryptomatte trovato nell'header EXR!")
        print("Verifica che il file sia effettivamente un EXR Cryptomatte di V-Ray.")
        return 3
    
    print(f"✓ Trovati {len(cryptomattes)} set Cryptomatte")
    
    # Assicura che ogni set abbia un nome
    for _, meta in cryptomattes.items():
        if "name" not in meta:
            meta["name"] = b""
    
    # --- PREPARA REPORT ---
    report: Dict[str, object] = {
        "crypto_exr": str(crypto_exr_path).replace("\\", "/"),
        "output_masks_dir": str(out_root).replace("\\", "/"),
        "sets": [],
    }
    
    # --- PROCESSA OGNI SET ---
    print("\n" + "="*70)
    print("ESTRAZIONE MASCHERE")
    print("="*70)
    
    for metadata_id, meta in cryptomattes.items():
        # Determina nome del set
        raw_name = meta.get("name", b"")
        crypto_name = raw_name.decode("utf-8", errors="replace").strip()
        if not crypto_name:
            crypto_name = f"cryptomatte_{metadata_id}"
        
        # Crea cartella output per questo set
        set_folder = _sanitize_set_folder_name(crypto_name)
        out_dir = out_crypto_root / set_folder
        
        print(f"\n{'─'*70}")
        print(f"Set: '{crypto_name}' (ID: {metadata_id})")
        print(f"{'─'*70}")
        
        # Estrai maschere
        set_rep = _extract_masks_for_set(
            exr=exr,
            header=header,
            exr_path=crypto_exr_path,
            crypto_name=crypto_name,
            metadata_id=metadata_id,
            out_dir=out_dir,
            write_empty=write_empty,
        )
        
        report["sets"].append(set_rep)
    
    # --- MERGE NODE_NAME (opzionale) ---
    if do_merge_node_name:
        print("\n" + "="*70)
        print("MERGE MASCHERE NODE_NAME NUMERATE")
        print("="*70)
        
        # Cerca cartella node_name
        candidates = [
            out_crypto_root / "VRayCryptomatte_node_name",
            out_crypto_root / "VRayCryptomatte_node_name_with_hierarchy",
        ]
        
        node_dir: Optional[Path] = None
        
        # Prova cartelle standard
        for c in candidates:
            if c.exists() and c.is_dir():
                node_dir = c
                break
        
        # Fallback: cerca pattern
        if node_dir is None:
            for c in out_crypto_root.glob("*node_name*"):
                if c.is_dir() and "with_hierarchy" not in c.name:
                    node_dir = c
                    break
        
        if node_dir is None:
            print("\n⚠ Cartella node_name non trovata, skip merge")
        else:
            out_merge = out_crypto_root / "VRayCryptomatte_node_name_merge"
            
            print(f"\nMerge da: {node_dir}")
            print(f"Output in: {out_merge}")
            
            counts = merge_node_name_folder(node_dir, out_merge)
            
            report["node_name_merge"] = {
                "src_dir": str(node_dir).replace("\\", "/"),
                "out_dir": str(out_merge).replace("\\", "/"),
                "groups": counts,
            }
            
            print(f"✓ Merge completato")
    
    # --- SALVA MANIFEST ---
    print("\n" + "="*70)
    print("SALVATAGGIO MANIFEST")
    print("="*70)
    
    manifest_path = out_root / "masks_from_raw_manifest.json"
    _ensure_dir(manifest_path.parent)
    
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Manifest salvato: {manifest_path}")
    
    # --- RIEPILOGO FINALE ---
    print("\n" + "="*70)
    print("ESTRAZIONE COMPLETATA!")
    print("="*70)
    
    print(f"\nStatistiche:")
    for s in report["sets"]:
        if s["status"] == "ok":
            print(f"  • {s['crypto_name']}: {s['written']} maschere")
    
    if "node_name_merge" in report:
        merge_info = report["node_name_merge"]
        print(f"\nMerge node_name:")
        print(f"  • Gruppi: {len(merge_info['groups'])}")
    
    print(f"\nFile generati:")
    print(f"  • Maschere PNG: vedi cartelle in {out_crypto_root}")
    print(f"  • Manifest JSON: {manifest_path}")
    
    print("\n" + "="*70)
    
    return 0


# ═════════════════════════════════════════════════════════════════════════════
# PUNTO DI INGRESSO
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Esegue lo script da linea di comando.
    """
    try:
        exit_code = main()
        raise SystemExit(exit_code)
        
    except Exception as e:
        print("\n" + "="*70)
        print("ERRORE FATALE!")
        print("="*70)
        print(f"\nTipo: {type(e).__name__}")
        print(f"Messaggio: {str(e)}")
        print("\nDettagli:")
        import traceback
        print(traceback.format_exc())
        print("="*70)
        raise SystemExit(1)
