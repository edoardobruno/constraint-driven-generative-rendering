"""
Script per il Merge di Maschere Cryptomatte Node Name
=====================================================

Questo script unisce (merge) maschere Cryptomatte provenienti da due fonti diverse
per creare maschere più complete e accurate per ogni oggetto 3D.

In scene 3D complesse con gerarchie (parent-child, gruppi), Cryptomatte può
generare maschere frammentate tra due cartelle:
- node_name: nomi base degli oggetti (es: "sofa014")
- node_name_with_hierarchy: nomi con gerarchia (es: "Group1_sofa014")


LOGICA DI GROUPING:
- "sofa014" e "sofa002" diventano gruppo "sofa"
- "furniture_sofa014" diventa gruppo "sofa"

OUTPUT:
- Cartella con maschere unite: un file PNG per oggetto
- File JSON con tutti i dettagli del processo

"""

from __future__ import annotations


import json                         # Per salvare/leggere configurazioni JSON
import re                           # Espressioni regolari (pattern matching)
from dataclasses import dataclass   # Per creare classi dati semplici
from datetime import datetime       # Per timestamp
from pathlib import Path            # Per gestire percorsi file
from typing import Dict, List, Optional, Tuple  # Per definire tipi di dati

# Librerie per elaborazione immagini
import numpy as np                  # NumPy - calcolo numerico su array
from PIL import Image               # Pillow - caricamento/salvataggio immagini


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 1: CONFIGURAZIONE PERCORSI INPUT/OUTPUT
# ═════════════════════════════════════════════════════════════════════════════
#
# I percorsi sono definiti centralmente in pipeline_config.py
# Per cambiare render basta modificare RENDER_ID in quel file.

from pipeline_config import OUTPUT_NODE_NAME_DIR, OUTPUT_NODE_HIER_DIR, OUTPUT_NODE_MERGE_DIR

# --- CARTELLA INPUT: NODE_NAME ---
# Contiene maschere con nomi base degli oggetti (output di 02)
IN_NODE_NAME_DIR = OUTPUT_NODE_NAME_DIR

# --- CARTELLA INPUT: NODE_NAME_WITH_HIERARCHY ---
# Contiene maschere con nomi che includono la gerarchia (output di 02)
IN_NODE_HIER_DIR = OUTPUT_NODE_HIER_DIR

# --- CARTELLA OUTPUT: MERGE FINALE ---
# Qui verranno salvate le maschere unite
OUT_MERGE_DIR = OUTPUT_NODE_MERGE_DIR


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 2: PARAMETRI DI ELABORAZIONE
# ═════════════════════════════════════════════════════════════════════════════

# --- PULIZIA CARATTERI INIZIALI ---
# Se True, rimuove "." e "_" all'inizio dei nomi prima di processarli

STRIP_LEADING_DOTS_UNDERSCORES = True

# --- PATTERN PER RIMOZIONE NUMERI FINALI ---
# Espressione regolare che identifica le cifre alla fine del nome

RE_TRAILING_DIGITS = re.compile(r"^(.*?)(\d+)$")

# --- SALTA MASCHERE COSTANTI ---
# Se True, ignora maschere dove tutti i pixel hanno lo stesso valore
# (maschere completamente nere o completamente bianche)
# Questo elimina maschere "vuote" o inutili
SKIP_CONSTANT_MASKS = False


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 3: STRUTTURE DATI
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class SourceItem:
    """
    Record che descrive un file maschera sorgente.
    
    Questo oggetto contiene tutte le informazioni su una singola maschera
    che verrà processata e unita con altre maschere dello stesso gruppo.
    
    Attributes:
        path: Percorso completo del file PNG
        source: Da quale cartella proviene ("node_name" o "node_name_with_hierarchy")
        stem: Nome file senza estensione (es: "sofa014")
        group_key: Chiave del gruppo dopo normalizzazione (es: "sofa")
        note: Nota opzionale se ci sono ambiguità nel grouping
    """
    path: str                       # Percorso file (es: "path/to/sofa014.png")
    source: str                     # "node_name" o "node_name_with_hierarchy"
    stem: str                       # Nome file senza .png (es: "sofa014")
    group_key: str                  # Gruppo normalizzato (es: "sofa")
    note: Optional[str] = None      # Note su casi ambigui


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 4: FUNZIONI UTILITY GENERICHE
# ═════════════════════════════════════════════════════════════════════════════

def now_iso() -> str:
    """
    Restituisce la data e ora corrente in formato ISO.
    
    Formato: YYYY-MM-DDTHH:MM:SS
    Esempio: "2024-02-13T15:30:45"
    
    Utile per timestamp nei file manifest.
    
    Returns:
        Stringa con timestamp in formato ISO
    """
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def ensure_dir(p: Path) -> None:
    """
    Crea una directory se non esiste già.
    
    - Crea anche tutte le directory parent necessarie (parents=True)
    - Non da errore se la directory esiste già (exist_ok=True)
    
    Args:
        p: Percorso della directory da creare
    """
    p.mkdir(parents=True, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 5: NORMALIZZAZIONE NOMI (GROUPING LOGIC)
# ═════════════════════════════════════════════════════════════════════════════

def normalize_token_base(token: str) -> str:
    """
    Normalizza un singolo token rimuovendo numeri finali.
    
    Questa è la funzione chiave per il grouping. Trasforma nomi con numeri
    (generati automaticamente da software 3D) in nomi base per il grouping.
    
    PROCESSO:
    1. Rimuove spazi iniziali/finali
    2. (Opzionale) Rimuove "." e "_" iniziali
    3. Rimuove solo le cifre FINALI (non quelle in mezzo al nome)
    4. Pulisce separatori residui
    
    ESEMPI:
    - "sofa014" → "sofa"
    - "table_003" → "table"
    - ".chair012" → "chair" (se STRIP_LEADING_DOTS_UNDERSCORES = True)
    - "room2_table05" → "room2_table" (numeri in mezzo rimangono)
    
    PERCHÉ SOLO CIFRE FINALI:
    Software 3D come 3ds Max, Blender aggiungono indici numerici alla fine
    dei nomi per distinguere istanze duplicate (sofa001, sofa002, ecc.).
    Vogliamo raggruppare queste istanze mantenendo però numeri significativi
    nel mezzo del nome (es: "floor2" non diventa "floor").
    
    Args:
        token: Stringa da normalizzare (es: "sofa014")
        
    Returns:
        Stringa normalizzata (es: "sofa")
    """
    # Rimuovi spazi iniziali/finali
    s = token.strip()
    
    # (Opzionale) Rimuovi "." e "_" iniziali
    if STRIP_LEADING_DOTS_UNDERSCORES:
        s = s.lstrip("._")
    
    # Cerca pattern: (qualsiasi cosa)(cifre finali)
    m = RE_TRAILING_DIGITS.match(s)
    
    if m:
        # Trovato pattern con numeri finali
        # Gruppo 1: parte prima dei numeri
        base = m.group(1).rstrip("._- ")  # Rimuovi anche separatori finali
        
        # Se dopo la pulizia rimane qualcosa, usalo; altrimenti usa originale
        return base if base else s
    
    # Nessun numero finale trovato: restituisci così com'è
    return s


def derive_group_key_from_node_name(stem: str) -> str:
    """
    Deriva la chiave di gruppo per maschere da cartella node_name.
    
    STRATEGIA SEMPLICE:
    Per nomi base (senza gerarchia), basta rimuovere i numeri finali.
    
    Esempi:
    - "sofa014" → "sofa"
    - "table003" → "table"
    - "chair" → "chair" (nessun numero, rimane uguale)
    
    Args:
        stem: Nome file senza estensione
        
    Returns:
        Chiave di gruppo normalizzata
    """
    return normalize_token_base(stem)


def derive_group_key_from_hierarchy(stem: str) -> Tuple[str, Optional[str]]:
    """
    Deriva la chiave di gruppo per maschere da cartella node_name_with_hierarchy.
    
    STRATEGIA COMPLESSA (gestisce gerarchie):
    I nomi con gerarchia usano underscore per separare i livelli.
    Esempio: "furniture_group1_sofa014"
    
    PROCESSO:
    1. Splitta il nome per underscore → ["furniture", "group1", "sofa014"]
    2. Normalizza ogni token → ["furniture", "group", "sofa"]
    3. Se tutte le basi sono uguali → usa quella base
       Esempio: "sofa000_sofa014" → ["sofa", "sofa"] → gruppo "sofa"
    4. Se le basi sono diverse → usa l'ULTIMA base (è l'oggetto reale)
       Esempio: "furniture_sofa014" → ["furniture", "sofa"] → gruppo "sofa"
       (con nota di ambiguità)
    
    PERCHÉ L'ULTIMA BASE:
    In gerarchie 3D, il nome più a destra è tipicamente l'oggetto specifico,
    mentre quelli a sinistra sono contenitori/gruppi.
    Esempio: "Living_Room_Furniture_Sofa_Left" → vogliamo raggruppare per "Sofa Left"
    
    CASI AMBIGUI:
    Quando le basi sono diverse, potrebbe esserci ambiguità su quale sia
    il gruppo giusto. Questi casi vengono registrati nel manifest per review.
    
    Args:
        stem: Nome file senza estensione (es: "furniture_sofa014")
        
    Returns:
        Tupla (group_key, note_opzionale)
        - group_key: Chiave di gruppo da usare
        - note: Messaggio se c'è ambiguità, altrimenti None
    """
    # Splitta per underscore e rimuovi token vuoti
    tokens = [t for t in stem.split("_") if t.strip()]
    
    # Normalizza ogni token (rimuovi numeri finali)
    bases = []
    for t in tokens:
        b = normalize_token_base(t)
        if b:  # Solo se non vuoto
            bases.append(b)
    
    # Caso edge: nessun token valido dopo normalizzazione
    if not bases:
        return normalize_token_base(stem), "no_valid_tokens_in_hierarchy_stem"
    
    # Trova basi uniche (rimuovi duplicati)
    uniq = sorted(set(bases))
    
    # CASO 1: Tutte le basi sono uguali (esempio: "sofa000_sofa014")
    if len(uniq) == 1:
        return uniq[0], None  # Nessuna ambiguità
    
    # CASO 2: Basi diverse (esempio: "furniture_sofa014")
    # Scegli l'ultima base (oggetto più specifico)
    chosen = bases[-1]
    
    # Registra nota di ambiguità
    note = f"ambiguous_hierarchy_bases={uniq}; chosen_last={chosen}"
    
    return chosen, note


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 6: FUNZIONI ELABORAZIONE IMMAGINI
# ═════════════════════════════════════════════════════════════════════════════

def load_mask_gray_u8(png_path: Path) -> np.ndarray:
    """
    Carica una maschera PNG in scala di grigi.
    
    Le maschere Cryptomatte sono sempre in grayscale (0-255),
    dove valori più alti = maggiore copertura dell'oggetto in quel pixel.
    
    Args:
        png_path: Percorso del file PNG da caricare
        
    Returns:
        Array numpy 2D con valori uint8 (0-255)
    """
    # Carica immagine con PIL
    im = Image.open(png_path)
    
    # Converti in grayscale (L = Luminance) se non lo è già
    if im.mode != "L":
        im = im.convert("L")
    
    # Converti in array numpy uint8
    return np.array(im, dtype=np.uint8)


def save_mask_gray_u8(arr_u8: np.ndarray, out_path: Path) -> None:
    """
    Salva una maschera come file PNG in grayscale.
    
    Args:
        arr_u8: Array numpy 2D con valori uint8 (0-255)
        out_path: Percorso dove salvare il file PNG
    """
    # Converti array numpy in immagine PIL
    img = Image.fromarray(arr_u8, mode="L")
    
    # Salva come PNG
    img.save(out_path)


def is_constant_mask(arr_u8: np.ndarray) -> bool:
    """
    Verifica se una maschera ha tutti i pixel dello stesso valore.
    
    Maschere costanti sono inutili perché:
    - Tutti pixel = 0 (nero) → oggetto non presente nell'immagine
    - Tutti pixel = 255 (bianco) → oggetto copre tutta l'immagine (raro e sospetto)
    - Tutti pixel = altro valore → errore o maschera corrotta
    
    Args:
        arr_u8: Array numpy 2D con la maschera
        
    Returns:
        True se tutti i pixel hanno lo stesso valore, False altrimenti
    """
    # Se min == max, tutti i valori sono uguali
    return int(arr_u8.min()) == int(arr_u8.max())


def merge_masks_max(paths: List[Path]) -> np.ndarray:
    """
    Unisce multiple maschere usando l'operatore MASSIMO per pixel.
    
    LOGICA DEL MASSIMO:
    Per ogni pixel, prende il valore più alto tra tutte le maschere.
    Questo preserva:
    - Bordi morbidi (anti-aliasing)
    - Coverage parziali (pixel semi-trasparenti)
    - Tutti i contributi (union di tutte le maschere)
    
    ESEMPIO:
    Maschera A: pixel (10,20) ha valore 100
    Maschera B: pixel (10,20) ha valore 150
    Risultato: pixel (10,20) ha valore 150 (il massimo)
    
    PERCHÉ MASSIMO E NON SOMMA:
    - La somma potrebbe saturare a 255 (overflow)
    - Il massimo preserva la "migliore" copertura trovata
    - Equivale a union per maschere binarie (0 o 255)
    
    VALIDAZIONE DIMENSIONI:
    Tutte le maschere devono avere le stesse dimensioni (altezza × larghezza).
    Se c'è un mismatch, significa che le immagini provengono da render diversi
    o c'è un errore nella pipeline → solleva eccezione.
    
    Args:
        paths: Lista di percorsi file PNG da unire
        
    Returns:
        Array numpy 2D con la maschera unita
        
    Raises:
        RuntimeError: Se lista vuota o dimensioni non corrispondono
    """
    merged: Optional[np.ndarray] = None
    
    # Processa ogni maschera
    for p in paths:
        # Carica maschera
        a = load_mask_gray_u8(p)
        
        if merged is None:
            # Prima maschera: diventa la base
            merged = a
            continue
        
        # Verifica che le dimensioni corrispondano
        if a.shape != merged.shape:
            raise RuntimeError(
                f"Errore: dimensioni maschere non corrispondenti!\n"
                f"Dimensione attesa: {merged.shape[1]}×{merged.shape[0]} pixel\n"
                f"Dimensione trovata: {a.shape[1]}×{a.shape[0]} pixel\n"
                f"File problematico: {p}\n"
                f"Assicurati che tutte le maschere provengano dallo stesso render."
            )
        
        # Applica operatore massimo per pixel
        # np.maximum confronta elemento per elemento e prende il maggiore
        merged = np.maximum(merged, a)
    
    # Caso edge: lista vuota
    if merged is None:
        raise RuntimeError(
            "Errore interno: merge_masks_max chiamata con lista vuota."
        )
    
    return merged


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 7: RACCOLTA FILE SORGENTI
# ═════════════════════════════════════════════════════════════════════════════

def collect_sources() -> List[SourceItem]:
    """
    Scansiona le cartelle input e raccoglie tutti i file PNG.
    
    Per ogni file trovato:
    1. Determina da quale cartella proviene (source)
    2. Estrae il nome senza estensione (stem)
    3. Calcola la chiave di gruppo usando la logica appropriata
    4. Crea un SourceItem con tutte le info
    
    Returns:
        Lista di SourceItem, uno per ogni PNG trovato
    """
    items: List[SourceItem] = []
    
    # --- SCANSIONE CARTELLA NODE_NAME ---
    if IN_NODE_NAME_DIR.exists():
        # Trova tutti i file PNG, ordinati alfabeticamente
        for p in sorted(IN_NODE_NAME_DIR.glob("*.png")):
            stem = p.stem  # Nome file senza .png
            
            # Applica logica di grouping per node_name (semplice)
            key = derive_group_key_from_node_name(stem)
            
            # Crea record
            items.append(
                SourceItem(
                    path=str(p),
                    source="node_name",
                    stem=stem,
                    group_key=key,
                    note=None,  # Nessuna ambiguità per node_name semplici
                )
            )
    
    # --- SCANSIONE CARTELLA NODE_NAME_WITH_HIERARCHY ---
    if IN_NODE_HIER_DIR.exists():
        # Trova tutti i file PNG, ordinati alfabeticamente
        for p in sorted(IN_NODE_HIER_DIR.glob("*.png")):
            stem = p.stem  # Nome file senza .png
            
            # Applica logica di grouping per hierarchy (complessa)
            key, note = derive_group_key_from_hierarchy(stem)
            
            # Crea record (con possibile nota di ambiguità)
            items.append(
                SourceItem(
                    path=str(p),
                    source="node_name_with_hierarchy",
                    stem=stem,
                    group_key=key,
                    note=note,  # Può contenere avviso su ambiguità
                )
            )
    
    return items


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 8: FUNZIONE PRINCIPALE
# ═════════════════════════════════════════════════════════════════════════════

def main() -> int:
    """
    Funzione principale che orchestra l'intero processo di merge.
    
    FLUSSO DI ESECUZIONE:
    1. Valida che almeno una cartella input esista
    2. Crea cartella output
    3. Raccoglie tutti i file PNG dalle cartelle input
    4. Raggruppa i file per group_key
    5. Per ogni gruppo:
       - Unisce le maschere con operatore massimo
       - Salta maschere costanti se richiesto
       - Salva il risultato
    6. Genera manifest JSON con statistiche dettagliate
    7. Stampa riepilogo
    
    Returns:
        0 se successo, exit code diverso se errore
    """
    print("="*70)
    print("MERGE MASCHERE CRYPTOMATTE NODE NAME")
    print("="*70)
    
    # -------------------------------------------------------------------------
    # STEP 1: Validazione input
    # -------------------------------------------------------------------------
    print("\nValidazione cartelle input...")
    
    # Verifica che esista almeno una cartella input
    if not IN_NODE_NAME_DIR.exists() and not IN_NODE_HIER_DIR.exists():
        print("[ERRORE] Nessuna cartella input trovata!")
        print(f"Cartelle attese:")
        print(f"  - {IN_NODE_NAME_DIR}")
        print(f"  - {IN_NODE_HIER_DIR}")
        print("\nVerifica i percorsi e riprova.")
        return 1
    
    # Mostra quali cartelle sono disponibili
    if IN_NODE_NAME_DIR.exists():
        print(f"✓ Trovata: {IN_NODE_NAME_DIR}")
    else:
        print(f"✗ Mancante: {IN_NODE_NAME_DIR}")
    
    if IN_NODE_HIER_DIR.exists():
        print(f"✓ Trovata: {IN_NODE_HIER_DIR}")
    else:
        print(f"✗ Mancante: {IN_NODE_HIER_DIR}")
    
    # -------------------------------------------------------------------------
    # STEP 2: Creazione cartella output
    # -------------------------------------------------------------------------
    print(f"\nCreazione cartella output...")
    ensure_dir(OUT_MERGE_DIR)
    print(f"✓ Output: {OUT_MERGE_DIR}")
    
    # -------------------------------------------------------------------------
    # STEP 3: Raccolta file sorgenti
    # -------------------------------------------------------------------------
    print("\nRaccolta file PNG...")
    items = collect_sources()
    
    if not items:
        print("[ERRORE] Nessun file PNG trovato nelle cartelle input!")
        print("Verifica che le cartelle contengano file .png")
        return 1
    
    # Conta file per sorgente
    count_node = sum(1 for it in items if it.source == "node_name")
    count_hier = sum(1 for it in items if it.source == "node_name_with_hierarchy")
    
    print(f"✓ Trovati {len(items)} file PNG totali")
    print(f"  • node_name: {count_node} file")
    print(f"  • node_name_with_hierarchy: {count_hier} file")
    
    # -------------------------------------------------------------------------
    # STEP 4: Raggruppamento per group_key
    # -------------------------------------------------------------------------
    print("\nRaggruppamento file per oggetto...")
    
    # Dizionario: group_key → lista di SourceItem
    groups: Dict[str, List[SourceItem]] = {}
    
    for it in items:
        # Aggiungi questo item al gruppo appropriato
        # setdefault crea lista vuota se la chiave non esiste
        groups.setdefault(it.group_key, []).append(it)
    
    print(f"✓ Creati {len(groups)} gruppi di oggetti")
    
    # -------------------------------------------------------------------------
    # STEP 5: Merge e salvataggio
    # -------------------------------------------------------------------------
    print("\nProcessamento gruppi e merge maschere...")
    
    written = 0              # Contatore maschere salvate
    skipped_constant = 0     # Contatore maschere costanti saltate
    ambiguous_cases: List[Dict] = []  # Lista casi ambigui per manifest
    
    # Processa ogni gruppo in ordine alfabetico
    for key in sorted(groups.keys()):
        src_items = groups[key]
        
        print(f"\n  Gruppo '{key}':")
        print(f"    {len(src_items)} maschera/e da unire")
        
        # Estrai i percorsi file da unire
        src_paths = [Path(it.path) for it in src_items]
        
        # --- MERGE MASCHERE ---
        print(f"    Merge in corso...", end=" ")
        merged = merge_masks_max(src_paths)
        print("✓")
        
        # --- CONTROLLO MASCHERA COSTANTE ---
        if SKIP_CONSTANT_MASKS and is_constant_mask(merged):
            print(f"    ⊗ Saltata (maschera costante)")
            skipped_constant += 1
            continue
        
        # --- SALVATAGGIO ---
        out_path = OUT_MERGE_DIR / f"{key}.png"
        save_mask_gray_u8(merged, out_path)
        written += 1
        print(f"    ✓ Salvata: {out_path.name}")
        
        # --- REGISTRA CASI AMBIGUI ---
        # Raccoglie tutte le note non-None da questo gruppo
        notes = [it.note for it in src_items if it.note]
        
        if notes:
            # Questo gruppo contiene almeno un caso ambiguo
            ambiguous_cases.append(
                {
                    "group_key": key,
                    "notes": sorted(set(notes)),  # Rimuovi duplicati
                    "sources": [
                        {
                            "source": it.source,
                            "stem": it.stem,
                            "path": str(Path(it.path)).replace("\\", "/"),
                        }
                        for it in src_items
                        if it.note  # Solo quelli con note
                    ],
                }
            )
    
    # -------------------------------------------------------------------------
    # STEP 6: Generazione manifest JSON
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("Generazione manifest JSON...")
    
    # Crea struttura dati completa con tutte le informazioni
    manifest = {
        # Versione schema manifest (per compatibilità futura)
        "schema_version": "cryptomatte_node_name_merge_v2",
        
        # Timestamp creazione
        "created_at": now_iso(),
        
        # Percorsi input (None se cartella non esiste)
        "input": {
            "node_name_dir": (
                str(IN_NODE_NAME_DIR).replace("\\", "/") 
                if IN_NODE_NAME_DIR.exists() else None
            ),
            "node_name_with_hierarchy_dir": (
                str(IN_NODE_HIER_DIR).replace("\\", "/") 
                if IN_NODE_HIER_DIR.exists() else None
            ),
        },
        
        # Percorso output
        "output_dir": str(OUT_MERGE_DIR).replace("\\", "/"),
        
        # Statistiche processo
        "stats": {
            "files_in_total": len(items),
            "files_in_node_name": count_node,
            "files_in_node_name_with_hierarchy": count_hier,
            "groups_total": len(groups),
            "files_out_written": written,
            "files_out_skipped_constant": skipped_constant,
            "skip_constant_masks": SKIP_CONSTANT_MASKS,
        },
        
        # Documentazione regole di grouping
        "grouping_rules": {
            "node_name": (
                "Remove trailing digits only. "
                "Example: sofa014 becomes sofa"
            ),
            "node_name_with_hierarchy": (
                "Split by underscore; normalize each token by removing trailing digits; "
                "if all bases match use that base; otherwise choose last base and mark ambiguous"
            ),
            "strip_leading_dots_underscores": STRIP_LEADING_DOTS_UNDERSCORES,
            "regex_trailing_digits": RE_TRAILING_DIGITS.pattern,
            "merge_op": "pixelwise_max",
        },
        
        # Lista casi ambigui (se presenti)
        "ambiguous_hierarchy_cases": ambiguous_cases,
        
        # Dettagli di ogni gruppo
        "groups": [
            {
                "group_key": key,
                "out_file": str((OUT_MERGE_DIR / f"{key}.png")).replace("\\", "/"),
                "sources": [
                    {
                        "source": it.source,
                        "stem": it.stem,
                        "path": str(Path(it.path)).replace("\\", "/"),
                        "note": it.note,
                    }
                    for it in groups[key]
                ],
                "merged_sources_count": len(groups[key]),
            }
            for key in sorted(groups.keys())
        ],
    }
    
    # Salva manifest JSON
    manifest_path = OUT_MERGE_DIR / "VRayCryptomatte_node_name_merge_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Manifest salvato: {manifest_path}")
    
    # -------------------------------------------------------------------------
    # STEP 7: Riepilogo finale
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("MERGE COMPLETATO CON SUCCESSO!")
    print("="*70)
    
    print(f"\nStatistiche:")
    print(f"  • File input totali: {len(items)}")
    print(f"    - da node_name: {count_node}")
    print(f"    - da node_name_with_hierarchy: {count_hier}")
    print(f"  • Gruppi creati: {len(groups)}")
    print(f"  • Maschere salvate: {written}")
    print(f"  • Maschere saltate (costanti): {skipped_constant}")
    
    print(f"\nCartelle:")
    print(f"  • Input node_name: {IN_NODE_NAME_DIR if IN_NODE_NAME_DIR.exists() else '(non presente)'}")
    print(f"  • Input hierarchy: {IN_NODE_HIER_DIR if IN_NODE_HIER_DIR.exists() else '(non presente)'}")
    print(f"  • Output merge: {OUT_MERGE_DIR}")
    
    print(f"\nFile generati:")
    print(f"  • {written} maschere PNG unite")
    print(f"  • 1 file manifest JSON")
    
    # Avviso se ci sono casi ambigui
    if ambiguous_cases:
        print(f"\n⚠ ATTENZIONE:")
        print(f"  Trovati {len(ambiguous_cases)} casi ambigui nel grouping delle gerarchie.")
        print(f"  Consulta la sezione 'ambiguous_hierarchy_cases' nel manifest JSON")
        print(f"  per verificare che il grouping sia corretto.")
    
    print("\n" + "="*70)
    
    return 0  # Successo


# ═════════════════════════════════════════════════════════════════════════════
# PUNTO DI INGRESSO
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Questo blocco viene eseguito solo quando lo script è lanciato direttamente.
    Non viene eseguito se lo script viene importato come modulo.
    
    Il comando 'raise SystemExit(main())' termina il programma con il codice
    di uscita restituito da main() (0 = successo, altro = errore).
    """
    try:
        exit_code = main()
        raise SystemExit(exit_code)
        
    except Exception as e:
        # In caso di errore imprevisto, stampa informazioni dettagliate
        print("\n" + "="*70)
        print("ERRORE FATALE!")
        print("="*70)
        print(f"\nTipo errore: {type(e).__name__}")
        print(f"Messaggio: {str(e)}")
        print("="*70)
        raise SystemExit(1)  # Exit code 1 = errore
