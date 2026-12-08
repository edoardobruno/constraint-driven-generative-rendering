"""
Script per Conversione Batch EXR → PNG
======================================

converte file EXR (formato 3D high-dynamic-range) in PNG standard.

EXR:
- Formato immagine professionale per 3D/VFX
- Float32 per canale (alta precisione, nessuna perdita dati)
- Range dinamico esteso (HDR): può memorizzare valori > 1.0 (luci brillanti)
- Usato da tutti i renderer professionali (V-Ray, Arnold, etc.)

PNG:
- PNG è visualizzabile ovunque (browser, viewer, editor)
- 16-bit PNG mantiene buona qualità (65536 livelli vs 256 dell'8-bit)
- Alcuni software non supportano EXR (Photoshop base, Paint, etc.)


DUE MODALITÀ DI CONVERSIONE:

1. **linear16**
   - Mantiene i valori lineari dall'EXR
   - Clippa a [0,1] e salva come 16-bit PNG
   - Ideale per: ulteriore processing, compositing, texture maps
   - Apparirà scuro su monitor (valori lineari ≠ display-ready)

2. **srgb16** (visualizzazione check)
   - Applica trasformazione sRGB (standard monitor)
   - Pronto per essere visto correttamente
   - Ideale per: preview, presentazioni, sharing


- Controllo esposizione (EV stops) prima della conversione
- Monitor preview automatici per file specifici (es: RGB_color, denoised)
- Preview con gamma 2.2 o sRGB per confronto

"""

from __future__ import annotations

from pathlib import Path        # Gestione percorsi file moderna

# Librerie per elaborazione immagini
import numpy as np              # Calcolo numerico su array
import cv2                      # OpenCV per salvare PNG

# Librerie per leggere EXR (formato HDR professionale)
import OpenEXR                  # Libreria ufficiale OpenEXR
import Imath                    # Tipi di dati OpenEXR


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 1: CONFIGURAZIONE PERCORSI INPUT/OUTPUT
# ═════════════════════════════════════════════════════════════════════════════
#
# I percorsi sono definiti centralmente in pipeline_config.py
# Per cambiare render basta modificare RENDER_ID in quel file.

from pipeline_config import INPUT_EXR_DIR, INPUT_PNG_DIR

# --- DIRECTORY INPUT (file EXR da convertire) ---
INPUT_DIR = INPUT_EXR_DIR

# --- DIRECTORY OUTPUT (PNG convertiti) ---
OUTPUT_DIR = INPUT_PNG_DIR


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 2: CONFIGURAZIONE CONVERSIONE
# ═════════════════════════════════════════════════════════════════════════════

# --- MODALITÀ CONVERSIONE ---
# Valori possibili: "linear16" o "srgb16"
#
# "linear16" - FEDELE AI DATI:
#   - Mantiene valori lineari (nessuna trasformazione colore)
#   - Clippa solo a [0,1] per entrare in 16-bit PNG
#   - Apparirà scuro su monitor (normale per dati lineari)
#   - Usa quando: vuoi preservare i dati originali per compositing/editing
#
# "srgb16" - PRONTO PER MONITOR:
#   - Applica trasformazione sRGB (standard display)
#   - Si vede correttamente su monitor
#   - Usa quando: vuoi preview/presentazioni/sharing
MODE = "srgb16"

# --- CONTROLLO ESPOSIZIONE ---
# Esposizione in EV stops (Exposure Value)
# - 0.0 = nessuna modifica
# - +1.0 = raddoppia luminosità (uno stop più chiaro)
# - -1.0 = dimezza luminosità (uno stop più scuro)
# - +2.0 = 4× più chiaro, ecc.
#
# QUANDO USARE:
# Se il render originale è troppo scuro/chiaro, puoi correggerlo qui.
# L'esposizione viene applicata IN SPAZIO LINEARE (fisicamente corretto).
EXPOSURE_EV = 0.0


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 3: MONITOR PREVIEW (FUNZIONALITÀ AVANZATA)
# ═════════════════════════════════════════════════════════════════════════════

# --- ABILITA MONITOR PREVIEW ---
# Se True: genera PNG aggiuntivi ottimizzati per monitor
# per file specifici (solo quelli con keyword nel nome)
#
# QUANDO USARE:
# - True: vuoi sia versione dati (linear) che versione monitor (srgb/gamma)
# - False: vuoi solo una versione
SAVE_MONITOR_PREVIEWS = False

# --- SOTTOCARTELLA MONITOR PREVIEW ---
# Dove salvare i PNG monitor (sottocartella di OUTPUT_DIR)
OUTPUT_SUBDIR_MONITOR = "monitor"

# --- KEYWORD FILE PER MONITOR PREVIEW ---
# Solo i file EXR che contengono ALMENO UNA di queste keyword nel nome
# riceveranno un PNG monitor aggiuntivo
#
# ESEMPIO:
# - "render_01.RGB_color.0000.exr" → contiene "RGB_color" → genera monitor PNG
# - "render_01.VRayDenoiser.0000.exr" → contiene "VRayDenoiser" → genera monitor PNG
# - "render_01.VRayZDepth.0000.exr" → NO keyword → nessun monitor PNG
MONITOR_FILE_KEYWORDS = [
    "RGB_color",      # File RGB color (output principale)
    "VRayDenoiser",   # File denoised (versione pulita)
]

# --- TRASFORMAZIONE MONITOR ---
# Come convertire per il monitor i file che matchano
# Valori possibili: "gamma22" o "srgb"
#
# "gamma22" - GAMMA 2.2 SEMPLICE:
#   - Formula: out = in^(1/2.2)
#   - Approssimazione comune di sRGB
#   - Più semplice ma meno precisa
#
# "srgb" - SRGB STANDARD:
#   - Formula piecewise (parte lineare + parte power)
#   - Standard display ufficiale (IEC 61966-2-1)
#   - Più precisa e corretta
MONITOR_TRANSFORM = "gamma22"

# Gamma value (usato solo se MONITOR_TRANSFORM = "gamma22")
# 2.2 è lo standard de-facto per monitor
MONITOR_GAMMA = 2.2


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 4: FUNZIONI TRASFORMAZIONI COLORE
# ═════════════════════════════════════════════════════════════════════════════

def apply_exposure_linear(img_lin: np.ndarray, exposure_ev: float) -> np.ndarray:
    """
    Applica controllo esposizione in spazio lineare.
    
    FORMULA:
    img_out = img_in × 2^EV
    
    ESEMPI:
    - EV = 0.0 → ×1 (nessun cambio)
    - EV = +1.0 → ×2 (uno stop più chiaro)
    - EV = -1.0 → ×0.5 (uno stop più scuro)
    - EV = +2.0 → ×4 (due stop più chiaro)
    
    PERCHÉ IN SPAZIO LINEARE:
    L'esposizione è fisicamente un moltiplicatore di luce.
    Applicarla in spazio lineare è fisicamente corretto.
    
    Args:
        img_lin: Immagine in spazio lineare (float, range libero)
        exposure_ev: Esposizione in EV stops
        
    Returns:
        Immagine con esposizione applicata
    """
    # Se EV è zero, nessuna modifica
    if exposure_ev == 0.0:
        return img_lin
    
    # Calcola fattore moltiplicativo: 2^EV
    factor = 2.0 ** exposure_ev
    
    # Applica
    return img_lin * factor


def linear_to_srgb(img_lin: np.ndarray) -> np.ndarray:
    """
    Converte da spazio lineare a sRGB (standard display).
    
    COS'È sRGB:
    sRGB è lo spazio colore standard per display/monitor/web.
    È definito dalla specifica IEC 61966-2-1.
    
    FORMULA (piecewise):
    - Per valori bassi (≤ 0.0031308): out = in × 12.92 (parte lineare)
    - Per valori alti (> 0.0031308): out = 1.055 × in^(1/2.4) - 0.055 (parte power)
    
    PERCHÉ PIECEWISE:
    La parte lineare vicino a zero evita problemi numerici e discontinuità.
    
    APPLICAZIONE:
    Questa è la trasformazione OETF (Opto-Electronic Transfer Function)
    che converte luce lineare in valori display.
    
    Args:
        img_lin: Immagine lineare (float, tipicamente [0,1] ma può superare)
        
    Returns:
        Immagine sRGB (float [0,1])
    """
    # Costanti sRGB standard
    a = 0.055
    threshold = 0.0031308
    
    # Clippa input a [0,1] (valori > 1 sono highlights clippati)
    img = np.clip(img_lin, 0.0, 1.0).astype(np.float32)
    
    # Prepara output
    out = np.empty_like(img)
    
    # Crea maschere booleane per le due regioni
    low = img <= threshold   # Parte lineare
    high = ~low              # Parte power (NOT low)
    
    # Applica formula piecewise
    out[low] = img[low] * 12.92  # Parte lineare
    out[high] = (1.0 + a) * np.power(img[high], 1.0 / 2.4) - a  # Parte power
    
    return out


def linear_to_gamma(img_lin: np.ndarray, gamma: float) -> np.ndarray:
    """
    Converte da spazio lineare a gamma-encoded (approssimazione sRGB).
    
    FORMULA:
    out = in^(1/gamma)
    
    GAMMA 2.2:
    È l'approssimazione più comune di sRGB.
    Più semplice di sRGB piecewise, ma meno precisa.
    
    DIFFERENZA CON sRGB:
    - sRGB: formula piecewise (parte lineare + parte power)
    - Gamma 2.2: solo formula power (più semplice)
    - Risultati visivamente molto simili ma non identici
    
    QUANDO USARE:
    - Gamma 2.2: per preview veloci, compatibilità legacy
    - sRGB: quando serve precisione standard
    
    Args:
        img_lin: Immagine lineare (float)
        gamma: Valore gamma (tipicamente 2.2)
        
    Returns:
        Immagine gamma-encoded (float [0,1])
    """
    # Clippa input a [0,1]
    img = np.clip(img_lin, 0.0, 1.0).astype(np.float32)
    
    # Applica formula gamma: out = in^(1/gamma)
    return np.power(img, 1.0 / gamma)


def to_uint16(img_0_1: np.ndarray) -> np.ndarray:
    """
    Converte immagine float [0,1] in uint16 per PNG 16-bit.
    
    PROCESSO:
    1. Clippa a [0,1] (sicurezza)
    2. Scala a [0, 65535] (range uint16)
    3. Arrotonda a intero
    4. Converte a uint16
    
    QUANTIZZAZIONE:
    La conversione da float continuo a intero implica perdita di precisione.
    16-bit offre 65536 livelli (vs 256 dell'8-bit), quindi perdita minima.
    
    Args:
        img_0_1: Immagine float nel range [0,1]
        
    Returns:
        Immagine uint16 nel range [0, 65535]
    """
    # Clippa per sicurezza
    img = np.clip(img_0_1, 0.0, 1.0)
    
    # Scala a [0, 65535] e arrotonda
    img_scaled = img * 65535.0
    img_rounded = np.round(img_scaled)
    
    # Converti a uint16
    return img_rounded.astype(np.uint16)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 5: FUNZIONI LETTURA EXR
# ═════════════════════════════════════════════════════════════════════════════

def _read_channel_as_float32(
    exr: OpenEXR.InputFile,
    ch_name: str,
    w: int,
    h: int
) -> np.ndarray:
    """
    Legge un singolo canale dal file EXR come array float32.
    
    PROCESSO:
    1. Specifica tipo pixel (FLOAT = float32)
    2. Legge byte raw del canale
    3. Converte in array numpy
    4. Verifica dimensioni
    5. Reshape in matrice (h, w)
    
    Args:
        exr: File EXR aperto
        ch_name: Nome del canale (es: "R", "G", "B")
        w: Larghezza immagine in pixel
        h: Altezza immagine in pixel
        
    Returns:
        Array numpy 2D (h, w) float32
        
    Raises:
        RuntimeError: Se dimensioni non corrispondono
    """
    # Specifica tipo pixel: FLOAT = float32
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    
    # Leggi byte raw del canale
    raw = exr.channel(ch_name, pt)
    
    # Converti byte in array float32
    arr = np.frombuffer(raw, dtype=np.float32)
    
    # Verifica dimensioni (sicurezza)
    if arr.size != w * h:
        raise RuntimeError(
            f"Canale '{ch_name}' ha dimensioni inattese:\n"
            f"  Trovato: {arr.size} elementi\n"
            f"  Atteso: {w}×{h} = {w*h} elementi"
        )
    
    # Reshape da 1D a 2D (h, w)
    return arr.reshape((h, w))


def load_exr_rgb_float(path: Path) -> np.ndarray:
    """
    Carica un file EXR e restituisce array RGB float32 (H, W, 3).
    
    LOGICA CANALI (convenzioni EXR standard):
    1. Cerca canali 'R', 'G', 'B' (standard, caso comune)
    2. Se non trovati, cerca 'RGB.R', 'RGB.G', 'RGB.B' (naming alternativo)
    3. Se nessuno trovato, usa primo canale disponibile e replica in RGB (fallback)
    
    PERCHÉ QUESTA LOGICA:
    Diversi software 3D/compositing usano naming diversi.
    V-Ray tipicamente usa 'R','G','B'.
    Altri potrebbero usare 'RGB.R', 'RGB.G', 'RGB.B'.
    Il fallback permette almeno un preview anche per EXR non-standard.
    
    Args:
        path: Percorso file EXR
        
    Returns:
        Array numpy (H, W, 3) float32 RGB in spazio lineare
        
    Raises:
        RuntimeError: Se file non valido o canali mancanti
    """
    # Apri file EXR
    exr = OpenEXR.InputFile(str(path))
    
    # Leggi header
    header = exr.header()
    
    # Estrai dimensioni dal dataWindow
    dw = header["dataWindow"]
    w = (dw.max.x - dw.min.x) + 1
    h = (dw.max.y - dw.min.y) + 1
    
    # Lista di tutti i canali disponibili
    channels = list(header["channels"].keys())
    
    # Funzione helper: verifica se un set di canali esiste
    def has(names: tuple[str, str, str]) -> bool:
        return all(n in channels for n in names)
    
    # --- PROVA 1: Canali standard R, G, B ---
    if has(("R", "G", "B")):
        r = _read_channel_as_float32(exr, "R", w, h)
        g = _read_channel_as_float32(exr, "G", w, h)
        b = _read_channel_as_float32(exr, "B", w, h)
        rgb = np.stack([r, g, b], axis=2)
    
    # --- PROVA 2: Naming alternativo RGB.R, RGB.G, RGB.B ---
    elif has(("RGB.R", "RGB.G", "RGB.B")):
        r = _read_channel_as_float32(exr, "RGB.R", w, h)
        g = _read_channel_as_float32(exr, "RGB.G", w, h)
        b = _read_channel_as_float32(exr, "RGB.B", w, h)
        rgb = np.stack([r, g, b], axis=2)
    
    # --- FALLBACK: Usa primo canale e replica in grayscale ---
    else:
        # Prendi primo canale disponibile
        ch0 = channels[0]
        c = _read_channel_as_float32(exr, ch0, w, h)
        
        # Replica come RGB (grayscale)
        rgb = np.stack([c, c, c], axis=2)
    
    return rgb.astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 6: LOGICA MONITOR PREVIEW
# ═════════════════════════════════════════════════════════════════════════════

def should_save_monitor_preview(exr_path: Path) -> bool:
    """
    Determina se un file EXR deve ricevere un PNG monitor aggiuntivo.
    
    CRITERIO:
    Il nome del file deve contenere ALMENO UNA delle keyword configurate.
    Match case-insensitive (maiuscole/minuscole ignorate).
    
    ESEMPIO:
    MONITOR_FILE_KEYWORDS = ["RGB_color", "VRayDenoiser"]
    
    - "render_01.RGB_color.0000.exr" → True (contiene "RGB_color")
    - "render_01.VRAYDENOISER.0000.exr" → True (contiene "vraydenoiser", case-insensitive)
    - "render_01.VRayZDepth.0000.exr" → False (nessuna keyword)
    
    Args:
        exr_path: Percorso file EXR
        
    Returns:
        True se deve generare monitor preview, False altrimenti
    """
    # Converti nome file in lowercase per match case-insensitive
    name = exr_path.name.lower()
    
    # Verifica se ALMENO UNA keyword è presente nel nome
    return any(k.lower() in name for k in MONITOR_FILE_KEYWORDS)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 7: SALVATAGGIO PNG
# ═════════════════════════════════════════════════════════════════════════════

def save_png(rgb_0_1: np.ndarray, png_path: Path) -> None:
    """
    Salva immagine RGB float [0,1] come PNG 16-bit.
    
    PROCESSO:
    1. Converte float [0,1] → uint16 [0,65535]
    2. Converte RGB → BGR (OpenCV richiede BGR)
    3. Crea directory se non esiste
    4. Scrive PNG
    5. Verifica successo
    
    PERCHÉ BGR:
    OpenCV usa ordine canali BGR (Blue-Green-Red) invece di RGB.
    Questo è storico e deriva da compatibilità con vecchi formati.
    
    Args:
        rgb_0_1: Immagine RGB float nel range [0,1]
        png_path: Percorso dove salvare il PNG
        
    Raises:
        RuntimeError: Se scrittura PNG fallisce
    """
    # Converti a uint16
    rgb_u16 = to_uint16(rgb_0_1)
    
    # RGB → BGR (OpenCV convention)
    bgr_u16 = rgb_u16[:, :, ::-1]  # Inverti ordine canali
    
    # Crea directory se necessaria
    png_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Scrivi PNG
    ok = cv2.imwrite(str(png_path), bgr_u16)
    
    # Verifica successo
    if not ok:
        raise RuntimeError(f"Scrittura PNG fallita: {png_path}")


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 8: CONVERSIONE CORE
# ═════════════════════════════════════════════════════════════════════════════

def convert_exr_to_png(exr_path: Path, png_path: Path) -> None:
    """
    Converte un singolo file EXR in PNG (con opzionale monitor preview).
    
    PIPELINE COMPLETA:
    1. Carica EXR come RGB float32 lineare
    2. Applica esposizione (se configurata)
    3. Applica trasformazione colore (linear16 o srgb16)
    4. Quantizza a 16-bit e salva PNG principale
    5. (Opzionale) Se monitor preview abilitato e file matcha keyword:
       - Applica trasformazione monitor (srgb o gamma22)
       - Salva PNG monitor aggiuntivo in sottocartella
    
    Args:
        exr_path: Percorso file EXR sorgente
        png_path: Percorso file PNG destinazione (principale)
    """
    # --- STEP 1: Carica EXR ---
    rgb_lin = load_exr_rgb_float(exr_path)
    
    # --- STEP 2: Applica esposizione in spazio lineare ---
    rgb_lin = apply_exposure_linear(rgb_lin, EXPOSURE_EV)
    
    # --- STEP 3: Trasformazione colore principale ---
    if MODE == "linear16":
        # Modalità linear: clippa a [0,1], nessuna trasformazione
        rgb_0_1 = np.clip(rgb_lin, 0.0, 1.0)
        
    elif MODE == "srgb16":
        # Modalità sRGB: applica trasformazione display
        rgb_0_1 = linear_to_srgb(rgb_lin)
        
    else:
        raise ValueError(
            f"MODE non valido: '{MODE}'.\n"
            f"Valori ammessi: 'linear16', 'srgb16'"
        )
    
    # --- STEP 4: Salva PNG principale ---
    save_png(rgb_0_1, png_path)
    
    # --- STEP 5: Monitor preview (opzionale) ---
    if SAVE_MONITOR_PREVIEWS and should_save_monitor_preview(exr_path):
        # Costruisci percorso monitor PNG
        monitor_dir = OUTPUT_DIR / OUTPUT_SUBDIR_MONITOR
        monitor_png_path = monitor_dir / f"{exr_path.stem}__{MONITOR_TRANSFORM}.png"
        
        # Applica trasformazione monitor
        if MONITOR_TRANSFORM == "srgb":
            monitor_0_1 = linear_to_srgb(rgb_lin)
            
        elif MONITOR_TRANSFORM == "gamma22":
            monitor_0_1 = linear_to_gamma(rgb_lin, MONITOR_GAMMA)
            
        else:
            raise ValueError(
                f"MONITOR_TRANSFORM non valido: '{MONITOR_TRANSFORM}'.\n"
                f"Valori ammessi: 'srgb', 'gamma22'"
            )
        
        # Salva monitor PNG
        save_png(monitor_0_1, monitor_png_path)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 9: FUNZIONE PRINCIPALE
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    Funzione principale che orchestra la conversione batch.
    
    PROCESSO:
    1. Valida directory input
    2. Trova tutti i file .exr
    3. Crea directory output
    4. Converte ogni EXR in PNG
    5. Stampa riepilogo
    """
    print("="*70)
    print("CONVERSIONE BATCH EXR → PNG")
    print("="*70)
    
    # --- VALIDAZIONE INPUT ---
    print(f"\nDirectory input: {INPUT_DIR}")
    
    if not INPUT_DIR.exists():
        print(f"\n[ERRORE] Directory input non trovata!")
        print(f"Percorso: {INPUT_DIR.resolve()}")
        raise SystemExit(1)
    
    # --- RICERCA FILE EXR ---
    print(f"\nRicerca file .exr...")
    exr_files = sorted(INPUT_DIR.glob("*.exr"))
    
    if not exr_files:
        print(f"\n[ERRORE] Nessun file .exr trovato!")
        print(f"Directory: {INPUT_DIR.resolve()}")
        raise SystemExit(1)
    
    print(f"✓ Trovati {len(exr_files)} file EXR")
    
    # --- SETUP OUTPUT ---
    print(f"\nDirectory output: {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"\nParametri conversione:")
    print(f"  • Modalità: {MODE}")
    print(f"  • Esposizione: {EXPOSURE_EV:+.1f} EV")
    print(f"  • Monitor preview: {'✓ ABILITATO' if SAVE_MONITOR_PREVIEWS else '✗ Disabilitato'}")
    if SAVE_MONITOR_PREVIEWS:
        print(f"    - Trasformazione: {MONITOR_TRANSFORM}")
        print(f"    - Keyword match: {MONITOR_FILE_KEYWORDS}")
    
    # --- CONVERSIONE BATCH ---
    print("\n" + "="*70)
    print("CONVERSIONE FILE")
    print("="*70)
    
    for i, exr_path in enumerate(exr_files, 1):
        # Costruisci percorso output
        png_path = OUTPUT_DIR / f"{exr_path.stem}.png"
        
        print(f"\n[{i}/{len(exr_files)}] {exr_path.name}")
        print(f"  → {png_path.name}")
        
        # Converti
        try:
            convert_exr_to_png(exr_path, png_path)
            print(f"  ✓ Conversione completata")
            
            # Indica se generato monitor preview
            if SAVE_MONITOR_PREVIEWS and should_save_monitor_preview(exr_path):
                print(f"  ✓ Monitor preview generato")
                
        except Exception as e:
            print(f"  ✗ ERRORE: {e}")
            continue
    
    # --- RIEPILOGO FINALE ---
    print("\n" + "="*70)
    print("CONVERSIONE COMPLETATA!")
    print("="*70)
    
    print(f"\nFile convertiti: {len(exr_files)}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    if SAVE_MONITOR_PREVIEWS:
        monitor_dir = OUTPUT_DIR / OUTPUT_SUBDIR_MONITOR
        if monitor_dir.exists():
            monitor_count = len(list(monitor_dir.glob("*.png")))
            print(f"Monitor preview: {monitor_count} file in {monitor_dir}")
    
    print("\n" + "="*70)


# ═════════════════════════════════════════════════════════════════════════════
# PUNTO DI INGRESSO
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Esegue lo script da linea di comando.
    """
    try:
        main()
        
    except KeyboardInterrupt:
        print("\n\n[INTERROTTO] Conversione annullata dall'utente")
        raise SystemExit(130)
        
    except Exception as e:
        print("\n" + "="*70)
        print("ERRORE FATALE!")
        print("="*70)
        print(f"\nTipo: {type(e).__name__}")
        print(f"Messaggio: {str(e)}")
        print("="*70)
        raise SystemExit(1)
