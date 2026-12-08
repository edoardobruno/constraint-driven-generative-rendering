"""
Script per Export Dataset da 3ds Max
====================================

Questo script viene eseguito DENTRO 3ds Max (Scripting Editor) e genera
un file JSON completo con tutti i metadati della scena 3D.

ESECUZIONE:
1. Apri 3ds Max
2. Apri Scripting > New Script
3. Incolla questo script
4. Esegui (Ctrl+E o bottone "Execute")

- scene_full_manifest.json: metadati completi scena (nodi, materiali, IDs)
- scene_full_manifest.log.txt: log dettagliato esecuzione

Quando renderizzi con V-Ray, generi vari "render elements" (beauty, depth, IDs, ecc.).
Questi elementi usano ID numerici per identificare oggetti/materiali.
Questo script crea la "mappa" che collega:
- ID numerici (Object ID, Material ID) → nomi oggetti/materiali
- Nomi Cryptomatte → oggetti nella scena
- Colori wireframe → oggetti
- Gerarchie parent/child

OUTPUT JSON INCLUDE:

1. **SCENE.NODES** - Tutti gli oggetti 3D:
   - Nome, handle, classe, layer
   - Parent/children (gerarchia)
   - Object ID (gbufferchannel) → per VRayObjectID
   - Wirecolor RGB → per VRayWireColor
   - Link al materiale applicato

2. **SCENE.MATERIALS** - Tutti i materiali:
   - Nome, handle, classe
   - Material ID Channel (effectsChannel 1-15) → per VRayMtlID e MultiMatte
   - Lista oggetti che usano il materiale
   - Flag se è materiale V-Ray

3. **RENDER_PACK** - Configurazione render elements:
   - Beauty (RGB_color)
   - ID debug (ObjectID, WireColor, MtlID)
   - Geometry (Normals, ZDepth)
   - Cryptomatte (4 modalità: layer, node, node+hierarchy, material)
   - MultiMatte (5 elementi × 3 canali RGB = 15 Material IDs)

4. **WARNINGS** - Validazione automatica:
   - Collisioni Material ID (più materiali con stesso ID)
   - Object ID condivisi (più oggetti con stesso ID)

POSSIBILE UTILIZZO:
- Decodificare Cryptomatte (collegare ID hex → nomi)
- Validare maschere estratte
- Creare dataset per AI training
- Debug e troubleshooting

**Object ID (gbufferchannel)**:
- Trovato in: Object Properties → G-Buffer → Object ID
- Range: 1-65535
- Usato da: VRayObjectID render element
- Esempio: sofa ha Object ID = 5 → VRayObjectID.exr avrà valore 5 per il divano

**Material ID (effectsChannel)**:
- Trovato in: Material Editor → Material ID Channel
- Range: 0-15 (ma tipicamente usi 1-15)
- Usato da: VRayMtlID e MultiMatte render elements
- Esempio: Wood materiale ha ID = 3 → MultiMatte con R=3 cattura legno

**Wirecolor**:
- Colore del wireframe dell'oggetto nella viewport
- Usato da: VRayWireColor render element
- Utile per: identificazione visuale rapida

**Cryptomatte**:
- Sistema automatico maschere per nome
- Non usa ID numerici, usa hash dei nomi
- 4 modalità: layer_name, node_name, node+hierarchy, node+material

"""

import os                   # Operazioni filesystem
import json                 # Scrittura JSON
import math                 # Conversioni colore scene/display
from datetime import datetime  # Timestamp

# Libreria 3ds Max Python binding
import pymxs                # Bridge Python ↔ MaxScript
rt = pymxs.runtime          # Runtime MaxScript (accesso a tutto 3ds Max)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 1: CONFIGURAZIONE OUTPUT
# ═════════════════════════════════════════════════════════════════════════════

# --- DIRECTORY OUTPUT METADATI ---
OUT_DIR = r"input\render_04_in\metadati"

# --- NOMI FILE OUTPUT ---
OUT_JSON_NAME = "scene_full_manifest.json"  # Metadati completi
OUT_LOG_NAME = "scene_full_manifest.log.txt"  # Log esecuzione

# --- DIRECTORY RENDER ---
RENDERS_DIR = r"input\render_04_in\render_04_exr"

# --- BASENAME RENDER ---
# Prefisso comune di tutti i file render
# Esempio: render_01.RGB_color.0000.exr
#          render_01.VRayZDepth.0000.exr
#          ^^^^^^^^^ basename
RENDER_BASENAME = "render_04"

# Wirecolor esportato nel JSON:
# - "display": coerente con preview/UI e con VRayWireColor PNG/EXR convertiti
# - "scene": valore lineare interno 3ds Max
WIRECOLOR_EXPORT_SPACE = "display"


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 2: CONFIGURAZIONE MULTIMATTE
# ═════════════════════════════════════════════════════════════════════════════

# MultiMatte permette di creare maschere per Material IDs usando canali RGB
# Ogni elemento MultiMatte ha 3 canali (R, G, B) = 3 Material IDs
# 5 elementi × 3 canali = 15 Material IDs totali (1-15)

MULTIMATTE_PLAN = [
    # Elemento 1: cattura Material IDs 1, 2, 3
    {
        "element_name": "MultiMatteElement_01",
        "source": "MaterialID",  # Usa Material ID Channel (effectsChannel)
        "channels": {"R": 1, "G": 2, "B": 3}
    },
    # Elemento 2: cattura Material IDs 4, 5, 6
    {
        "element_name": "MultiMatteElement_02",
        "source": "MaterialID",
        "channels": {"R": 4, "G": 5, "B": 6}
    },
    # Elemento 3: cattura Material IDs 7, 8, 9
    {
        "element_name": "MultiMatteElement_03",
        "source": "MaterialID",
        "channels": {"R": 7, "G": 8, "B": 9}
    },
    # Elemento 4: cattura Material IDs 10, 11, 12
    {
        "element_name": "MultiMatteElement_04",
        "source": "MaterialID",
        "channels": {"R": 10, "G": 11, "B": 12}
    },
    # Elemento 5: cattura Material IDs 13, 14, 15
    {
        "element_name": "MultiMatteElement_05",
        "source": "MaterialID",
        "channels": {"R": 13, "G": 14, "B": 15}
    },
]


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 3: CONFIGURAZIONE CRYPTOMATTE
# ═════════════════════════════════════════════════════════════════════════════

# Cryptomatte ha 4 modalità di naming, ognuna genera maschere diverse:

CRYPTOMATTE_MODES = [
    # 1. Layer name: maschere per layer di rendering
    {
        "mode": "layer_name",
        "file_prefix": f"{RENDER_BASENAME}.VRayCryptomatte_layer_name"
    },
    
    # 2. Node name: maschere per nome oggetto (senza gerarchia)
    {
        "mode": "node_name",
        "file_prefix": f"{RENDER_BASENAME}.VRayCryptomatte_node_name"
    },
    
    # 3. Node name with hierarchy: include path completo (parent_child)
    {
        "mode": "node_name_with_hierarchy",
        "file_prefix": f"{RENDER_BASENAME}.VRayCryptomatte_node_name_with_hierarchy"
    },
    
    # 4. Node material name: combina nome oggetto + materiale
    {
        "mode": "node_material_name",
        "file_prefix": f"{RENDER_BASENAME}.VRayCryptomatte_node_material_name"
    },
]


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 4: CONFIGURAZIONE RENDER ELEMENTS
# ═════════════════════════════════════════════════════════════════════════════

# Definizione completa di tutti i render elements da generare

RENDER_ELEMENTS = {
    # --- BEAUTY (output principale) ---
    "beauty": {
        "name": "RGB_color",
        "file_prefix": f"{RENDER_BASENAME}.RGB_color"
    },
    
    # --- ID DEBUG (per identificare oggetti/materiali) ---
    "id_debug": [
        {
            "name": "VRayObjectID",
            "file_prefix": f"{RENDER_BASENAME}.VRayObjectID"
        },
        {
            "name": "VRayWireColor",
            "file_prefix": f"{RENDER_BASENAME}.VRayWireColor"
        },
        {
            "name": "VRayMtlID",
            "file_prefix": f"{RENDER_BASENAME}.VRayMtlID"
        },
    ],
    
    # --- GEOMETRY (normali, profondità) ---
    "geometry": [
        {
            "name": "VRayNormals",
            "file_prefix": f"{RENDER_BASENAME}.VRayNormals"
        },
        {
            "name": "VRayBumpNormals",
            "file_prefix": f"{RENDER_BASENAME}.VRayBumpNormals"
        },
        {
            "name": "VRayZDepth",
            "file_prefix": f"{RENDER_BASENAME}.VRayZDepth"
        },
    ],
    
    # --- CRYPTOMATTE (maschere automatiche) ---
    "cryptomatte": CRYPTOMATTE_MODES,
    
    # --- MULTIMATTE (maschere per Material ID) ---
    "multimatte": MULTIMATTE_PLAN,
}


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 5: FUNZIONI UTILITY GENERICHE
# ═════════════════════════════════════════════════════════════════════════════

def ensure_dir(path):
    """
    Crea directory se non esiste (inclusi parent).
    
    Args:
        path: Percorso directory
    """
    os.makedirs(path, exist_ok=True)


def safe_str(x, fallback=""):
    """
    Converte in stringa in modo sicuro.
    
    Utile perché MaxScript può restituire tipi strani che non
    si convertono facilmente in Python string.
    
    Args:
        x: Valore da convertire
        fallback: Valore di default se conversione fallisce
        
    Returns:
        Stringa o fallback
    """
    try:
        return str(x)
    except Exception:
        return fallback


def class_name(x, fallback="<unknown_class>"):
    """
    Ottiene il nome della classe MaxScript di un oggetto.
    
    Args:
        x: Oggetto MaxScript
        fallback: Valore di default se fallisce
        
    Returns:
        Nome classe (es: "Editable_Poly", "VRayMtl", ecc.)
    """
    try:
        return str(rt.classOf(x))
    except Exception:
        return fallback


def safe_name(x, fallback="<no_name>"):
    """
    Ottiene il nome di un oggetto/materiale MaxScript.
    
    Args:
        x: Oggetto o materiale
        fallback: Valore di default se fallisce
        
    Returns:
        Nome dell'oggetto/materiale
    """
    try:
        return str(x.name)
    except Exception:
        return fallback


def log_append(lines, s):
    """
    Aggiunge una riga al log.
    
    Args:
        lines: Lista di righe log
        s: Stringa da aggiungere
    """
    lines.append(s)


def write_text(path, text):
    """
    Scrive testo in file (UTF-8).
    
    Args:
        path: Percorso file
        text: Contenuto da scrivere
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def mx_try(expr, fallback=None, **kwargs):
    """
    Esegue espressione MaxScript con try/catch.
    
    Questa funzione è cruciale per robustezza: MaxScript può
    restituire "undefined" o lanciare errori in molti casi.
    
    ESEMPIO:
    val = mx_try("$.wirecolor.r", fallback=0)
    # Invece di crashare se l'oggetto non ha wirecolor, restituisce 0
    
    Args:
        expr: Espressione MaxScript come stringa
        fallback: Valore da restituire se fallisce
        **kwargs: Argomenti da passare all'espressione (via rt.execute)
        
    Returns:
        Risultato espressione o fallback
    """
    try:
        # Wrappa in try/catch MaxScript
        v = rt.execute(f"try({expr})catch(undefined)", **kwargs)
        
        # MaxScript "undefined" viene convertito in stringa "undefined"
        if safe_str(v).lower() == "undefined":
            return fallback
        
        return v
    except Exception:
        return fallback


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 6: FUNZIONI INFORMAZIONI SCENA
# ═════════════════════════════════════════════════════════════════════════════

def get_scene_id():
    """
    Ottiene l'ID della scena dal nome file .max.
    
    Returns:
        Nome file senza estensione, o "unsaved_scene" se non salvato
    """
    try:
        fn = safe_str(rt.maxFileName, "")
        
        # Rimuovi estensione .max
        if fn.lower().endswith(".max"):
            return fn[:-4]
        
        return fn if fn else "unsaved_scene"
    except Exception:
        return "unsaved_scene"


def get_active_camera_name():
    """
    Ottiene il nome della camera attiva nella viewport.
    
    Returns:
        Nome camera attiva, o None se viewport non è camera
    """
    try:
        cam = rt.viewport.getCamera()
        return safe_name(cam, fallback=None) if cam else None
    except Exception:
        return None


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 7: FUNZIONI INFORMAZIONI NODI (OGGETTI)
# ═════════════════════════════════════════════════════════════════════════════

def get_node_handle(node):
    """
    Ottiene l'handle univoco di un nodo.
    
    L'handle è un intero che identifica univocamente l'oggetto
    nella scena corrente. È stabile finché la scena non viene ricaricata.
    
    Args:
        node: Nodo MaxScript
        
    Returns:
        Handle (int) o None se fallisce
    """
    try:
        return int(node.handle)
    except Exception:
        return None


def get_layer_name(node):
    """
    Ottiene il nome del layer a cui appartiene il nodo.
    
    Args:
        node: Nodo MaxScript
        
    Returns:
        Nome layer o None
    """
    try:
        return safe_name(node.layer, fallback=None)
    except Exception:
        return None


def get_parent_handle(node):
    """
    Ottiene l'handle del parent del nodo (gerarchia).
    
    Args:
        node: Nodo MaxScript
        
    Returns:
        Handle parent o None se nodo è root
    """
    try:
        p = node.parent
        return int(p.handle) if p else None
    except Exception:
        return None


def get_children_handles(node):
    """
    Ottiene lista di handle dei figli del nodo.
    
    Args:
        node: Nodo MaxScript
        
    Returns:
        Lista di handle (può essere vuota)
    """
    out = []
    try:
        for c in node.children:
            try:
                out.append(int(c.handle))
            except Exception:
                pass  # Salta figli problematici
    except Exception:
        pass
    
    return out


def get_wirecolor_rgb(node):
    """
    Ottiene il colore wireframe del nodo come RGB display-referred (sRGB 0..255).

    Args:
        node: Nodo MaxScript

    Returns:
        Dict {"r": int, "g": int, "b": int} o None
    """
    try:
        c = node.wirecolor
        r = int(c.r)
        g = int(c.g)
        b = int(c.b)

        if WIRECOLOR_EXPORT_SPACE == "scene":
            return {"r": r, "g": g, "b": b}

        return {
            "r": linear_u8_to_srgb_u8(r),
            "g": linear_u8_to_srgb_u8(g),
            "b": linear_u8_to_srgb_u8(b),
        }
    except Exception:
        return None


def _build_linear_to_srgb_lut():
    """
    Precalcola LUT 8-bit lineare -> sRGB 8-bit per velocizzare export nodi.
    """
    lut = []
    for i in range(256):
        x = float(i) / 255.0
        if x <= 0.0031308:
            y = 12.92 * x
        else:
            y = 1.055 * math.pow(x, 1.0 / 2.4) - 0.055
        lut.append(int(round(max(0.0, min(1.0, y)) * 255.0)))
    return lut


LINEAR_TO_SRGB_LUT = _build_linear_to_srgb_lut()


def linear_u8_to_srgb_u8(v):
    """
    Converte un canale 8-bit lineare (scene-referred) in sRGB 8-bit (display).
    """
    try:
        i = int(v)
    except Exception:
        i = 0
    if i < 0:
        i = 0
    elif i > 255:
        i = 255
    return LINEAR_TO_SRGB_LUT[i]


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 8: FUNZIONI ID (OBJECT ID E MATERIAL ID)
# ═════════════════════════════════════════════════════════════════════════════

def normalize_id(v, positive_only=True):
    """
    Normalizza un ID in formato strutturato.
    
    STRUTTURA OUTPUT:
    {
        "raw": valore originale (int o None),
        "is_set": True se ID è valido e > 0 (se positive_only=True),
        "value": ID normalizzato (None se non valido)
    }
    
    PERCHÉ QUESTA STRUTTURA:
    - "raw": per debug, vedere valore esatto letto
    - "is_set": per sapere se l'ID è stato effettivamente configurato
    - "value": per uso pratico (None se non configurato)
    
    POSITIVE_ONLY:
    - True: considera validi solo ID > 0 (tipico per Object/Material ID)
    - False: considera validi anche ID = 0
    
    Args:
        v: Valore da normalizzare
        positive_only: Se True, solo valori > 0 sono considerati validi
        
    Returns:
        Dict con struttura normalizzata
    """
    # Converti a int (o None se fallisce)
    raw = None
    try:
        if v is None:
            raw = None
        else:
            raw = int(v)
    except Exception:
        raw = None
    
    # Se raw è None, ID non impostato
    if raw is None:
        return {"raw": None, "is_set": False, "value": None}
    
    # Determina se ID è "impostato" basandosi su positive_only
    if positive_only:
        is_set = (raw > 0)
    else:
        is_set = True
    
    return {
        "raw": raw,
        "is_set": bool(is_set),
        "value": raw if is_set else None
    }


def get_object_id_gbuffer(node):
    """
    Ottiene l'Object ID del nodo (gbufferchannel).
    
    DOVE SI TROVA IN 3DS MAX:
    Object Properties → G-Buffer → Object ID
    
    USATO DA:
    - VRayObjectID render element
    
    RANGE:
    1-65535 (0 = non impostato)
    
    Args:
        node: Nodo MaxScript
        
    Returns:
        Dict normalizzato con Object ID
    """
    # Tentativo diretto
    try:
        return normalize_id(node.gbufferchannel, positive_only=True)
    except Exception:
        pass
    
    # Fallback via handle (più robusto in alcuni casi)
    h = get_node_handle(node)
    if h is None:
        return {"raw": None, "is_set": False, "value": None}
    
    # Usa MaxScript per accedere via handle
    v = mx_try("(maxOps.getNodeByHandle arg).gbufferchannel", fallback=None, arg=h)
    return normalize_id(v, positive_only=True)


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 9: FUNZIONI MATERIALI
# ═════════════════════════════════════════════════════════════════════════════

def get_material_handle(mat):
    """
    Ottiene l'handle univoco di un materiale.
    
    NOTA TECNICA:
    I materiali sono "Animatable" in MaxScript.
    getHandleByAnim è il modo corretto per ottenere un ID stabile.
    
    Args:
        mat: Materiale MaxScript
        
    Returns:
        Handle (int) o None
    """
    if not mat:
        return None
    
    # Tentativo diretto Python
    try:
        return int(rt.getHandleByAnim(mat))
    except Exception:
        pass
    
    # Fallback via MaxScript
    v = mx_try("getHandleByAnim arg", fallback=None, arg=mat)
    try:
        return int(v) if v is not None else None
    except Exception:
        return None


def get_material_effects_channel(mat):
    """
    Ottiene il Material ID Channel del materiale (effectsChannel).
    
    DOVE SI TROVA IN 3DS MAX:
    Material Editor → Material ID Channel
    
    USATO DA:
    - VRayMtlID render element
    - MultiMatte render element (con source = MaterialID)
    
    RANGE:
    0-15 (tipicamente usi 1-15)
    
    IMPORTANTE:
    Questo è il valore che deve corrispondere ai canali RGB
    dei MultiMatte elements configurati sopra.
    
    Args:
        mat: Materiale MaxScript
        
    Returns:
        Dict normalizzato con Material ID
    """
    if not mat:
        return {"raw": None, "is_set": False, "value": None}
    
    # Tentativo diretto
    try:
        return normalize_id(mat.effectsChannel, positive_only=True)
    except Exception:
        pass
    
    # Fallback via MaxScript
    mh = get_material_handle(mat)
    if mh is None:
        return {"raw": None, "is_set": False, "value": None}
    
    v = mx_try("(getAnimByHandle arg).effectsChannel", fallback=None, arg=mh)
    return normalize_id(v, positive_only=True)


def is_vray_material(mat):
    """
    Determina se un materiale è un materiale V-Ray.
    
    METODO:
    Controlla se il nome della classe contiene "vray" (case-insensitive).
    
    ESEMPI:
    - VRayMtl → True
    - VRayBlendMtl → True
    - Standard → False
    - Physical Material → False
    
    Args:
        mat: Materiale MaxScript
        
    Returns:
        True se materiale V-Ray, False altrimenti
    """
    if not mat:
        return False
    
    cls = class_name(mat, fallback="").lower()
    return "vray" in cls


def list_scene_materials():
    """
    Ottiene lista di tutti i materiali nella scena.
    
    USA:
    scenematerials (variabile globale MaxScript che contiene
    tutti i materiali usati nella scena)
    
    Returns:
        Lista di materiali MaxScript
    """
    try:
        # scenematerials è una MaxScript array
        return list(rt.scenematerials)
    except Exception:
        return []


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 10: COSTRUZIONE MANIFEST
# ═════════════════════════════════════════════════════════════════════════════

def build_manifest(log_lines):
    """
    Costruisce il manifest JSON completo della scena.
    
    PROCESSO:
    1. Estrae timestamp e info scena base
    2. Raccoglie tutti i materiali
    3. Raccoglie tutti i nodi (oggetti)
    4. Crea link materiale → nodi
    5. Valida e genera warnings
    6. Assembla JSON finale
    
    Args:
        log_lines: Lista per accumulare messaggi log
        
    Returns:
        Dict con manifest completo
    """
    # --- INFO BASE ---
    ts = datetime.now().isoformat(timespec="seconds")
    scene_id = get_scene_id()
    cam_name = get_active_camera_name()
    
    log_append(log_lines, f"[INFO] Timestamp: {ts}")
    log_append(log_lines, f"[INFO] Scene ID: {scene_id}")
    log_append(log_lines, f"[INFO] Camera attiva: {cam_name}")
    log_append(log_lines, "")
    
    # -------------------------------------------------------------------------
    # STEP 1: RACCOLTA MATERIALI
    # -------------------------------------------------------------------------
    log_append(log_lines, "[INFO] Raccolta materiali...")
    
    mats = list_scene_materials()
    log_append(log_lines, f"[INFO] Materiali totali: {len(mats)}")
    
    materials = []
    mat_handle_to_index = {}  # Handle → indice (1-based)
    
    for idx, m in enumerate(mats, start=1):
        mh = get_material_handle(m)
        eff = get_material_effects_channel(m)
        
        rec = {
            "material_index": idx,  # Indice stabile nel JSON
            "material_handle": mh,  # Handle per linking
            "name": safe_name(m, fallback="<no_name>"),
            "class": class_name(m),
            "is_vray": bool(is_vray_material(m)),
            
            # Material ID Channel (0-15) → MultiMatte MaterialID
            "material_id": {
                "effects_channel": eff,
            },
            
            # Verrà popolato dopo ciclo nodi
            "used_by_node_handles": [],
        }
        
        materials.append(rec)
        
        # Mappa handle → indice (per lookup veloce)
        if mh is not None and mh not in mat_handle_to_index:
            mat_handle_to_index[mh] = idx
    
    # -------------------------------------------------------------------------
    # STEP 2: RACCOLTA NODI (OGGETTI)
    # -------------------------------------------------------------------------
    log_append(log_lines, "[INFO] Raccolta nodi...")
    
    nodes = []
    all_nodes = []
    
    try:
        all_nodes = list(rt.objects)
    except Exception as e:
        log_append(log_lines, f"[ERRORE] Impossibile leggere rt.objects: {e}")
        all_nodes = []
    
    log_append(log_lines, f"[INFO] Nodi totali: {len(all_nodes)}")
    
    for n in all_nodes:
        # Ottieni handle (skip se fallisce)
        h = get_node_handle(n)
        if h is None:
            continue
        
        # Ottieni materiale applicato
        mat = None
        try:
            mat = n.material
        except Exception:
            mat = None
        
        # Lookup materiale
        mh = get_material_handle(mat) if mat else None
        mi = mat_handle_to_index.get(mh, None) if mh is not None else None
        
        # IDs
        obj_id = get_object_id_gbuffer(n)
        mat_eff = get_material_effects_channel(mat) if mat else {
            "raw": None, "is_set": False, "value": None
        }
        
        # Costruisci record nodo
        node_rec = {
            "handle": h,
            "name": safe_name(n),
            "class": class_name(n),
            "layer": get_layer_name(n),
            "parent_handle": get_parent_handle(n),
            "children_handles": get_children_handles(n),
            
            # --- RENDER ELEMENTS LINKAGE (node-level) ---
            
            # Object ID (gbufferchannel) → VRayObjectID
            "object_id": {
                "gbufferchannel": obj_id,
            },
            
            # Wirecolor RGB → VRayWireColor
            "wirecolor_rgb": get_wirecolor_rgb(n),
            
            # --- MATERIAL LINK ---
            "material_ref": {
                "material_handle": mh,
                "material_index": mi,
                "material_name": safe_name(mat, fallback=None) if mat else None,
            },
            
            # --- SHORTCUT: Material ID già risolto a livello nodo ---
            # (così gli script downstream non devono fare join ogni volta)
            "material_id": {
                "effects_channel": mat_eff,  # VRayMtlID / MultiMatte MaterialID
            },
        }
        
        nodes.append(node_rec)
        
        # Aggiorna usage sul materiale
        if mi is not None:
            materials[mi - 1]["used_by_node_handles"].append(h)
    
    # -------------------------------------------------------------------------
    # STEP 3: VALIDAZIONE E WARNINGS
    # -------------------------------------------------------------------------
    log_append(log_lines, "[INFO] Validazione...")
    
    warnings = []
    
    # --- WARNING 1: Collisioni Material ID (effectsChannel) ---
    # Più materiali con stesso Material ID Channel → maschere MultiMatte confliggono
    ch_to_mat_handles = {}
    
    for m in materials:
        ch = m["material_id"]["effects_channel"]["value"]
        if ch is None:
            continue
        ch_to_mat_handles.setdefault(ch, []).append(m["material_handle"])
    
    for ch, handles in sorted(ch_to_mat_handles.items(), key=lambda kv: kv[0]):
        uniq = sorted(set(handles))
        
        # Se più materiali hanno stesso ID nel range 1-15 → problema
        if ch in range(1, 16) and len(uniq) > 1:
            mats_names = [
                mm["name"] for mm in materials 
                if mm["material_handle"] in uniq
            ]
            
            warnings.append({
                "type": "material_effectsChannel_collision",
                "effects_channel": ch,
                "material_handles": uniq,
                "materials": sorted(set(mats_names)),
                "note": (
                    "Più materiali condividono lo stesso Material ID Channel (effectsChannel). "
                    "Con MultiMatte source=MaterialID le maschere confliggono."
                )
            })
    
    # --- WARNING 2: Object ID condivisi ---
    # Più nodi con stesso Object ID → normale se voluto (es: istanze)
    oid_to_nodes = {}
    
    for nd in nodes:
        oid = nd["object_id"]["gbufferchannel"]["value"]
        if oid is None:
            continue
        oid_to_nodes.setdefault(oid, []).append(nd["name"])
    
    for oid, nn in sorted(oid_to_nodes.items(), key=lambda kv: kv[0]):
        if len(nn) > 1:
            warnings.append({
                "type": "object_gbufferID_shared",
                "gbuffer_object_id": oid,
                "nodes": sorted(nn),
                "note": (
                    "Più nodi condividono lo stesso Object ID (gbufferchannel). "
                    "È ok se voluto, ma influenzerà maschere da VRayObjectID."
                )
            })
    
    log_append(log_lines, f"[INFO] Warnings generati: {len(warnings)}")
    
    # -------------------------------------------------------------------------
    # STEP 4: DOCUMENTAZIONE ID SEMANTICS
    # -------------------------------------------------------------------------
    # Spiega cosa significa ogni tipo di ID per chi legge il JSON
    
    id_semantics = {
        "vray_object_id": {
            "what": "Object Properties → G-Buffer → Object ID",
            "maxscript_expr": "$.gbufferchannel",
            "json_field": "scene.nodes[].object_id.gbufferchannel",
            "render_element": "VRayObjectID",
            "notes": "ID per-oggetto. Non è il Material ID Channel."
        },
        
        "vray_wirecolor": {
            "what": "Node wirecolor (display RGB / sRGB)",
            "maxscript_expr": "$.wirecolor",
            "json_field": "scene.nodes[].wirecolor_rgb",
            "render_element": "VRayWireColor",
            "notes": (
                "Valore esportato in spazio display (sRGB), coerente con "
                "wirecolor visualizzato e con VRayWireColor nei file immagine."
            )
        },
        
        "vray_mtl_id": {
            "what": "Material Editor → Material ID Channel (0..15)",
            "maxscript_expr": "$.material.effectsChannel",
            "json_field": (
                "scene.materials[].material_id.effects_channel AND "
                "scene.nodes[].material_id.effects_channel"
            ),
            "render_element": "VRayMtlID",
            "multimatte_source": "MaterialID",
            "notes": (
                "ID per-materiale (V-Ray). È quello che vuoi far combaciare "
                "con MultiMatte 1..15."
            )
        },
        
        "cryptomatte": {
            "what": "Cryptomatte keys (layer / node / node+hierarchy / node+material)",
            "json_field": "render_pack.render_elements.cryptomatte",
            "notes": (
                "Cryptomatte produce maschere per-chiave (stringhe). "
                "Non usa gbufferchannel/effectsChannel."
            )
        },
        
        "multimatte": {
            "what": "MultiMatte elements (RGB) per 15 slot",
            "json_field": "render_pack.render_elements.multimatte",
            "notes": (
                "Ogni elemento MultiMatte ha 3 canali RGB. "
                "Qui usiamo source=MaterialID => effectsChannel."
            )
        }
    }
    
    # -------------------------------------------------------------------------
    # STEP 5: JSON
    # -------------------------------------------------------------------------
    log_append(log_lines, "[INFO] Assemblaggio JSON")
    
    manifest = {
        # Versione schema (per compatibilità futura)
        "schema_version": "1.1",
        
        # Info temporali e scena
        "created_at": ts,
        "scene_id": scene_id,
        "camera_name": cam_name,
        
        # Dati scena
        "scene": {
            "node_count": len(nodes),
            "material_count": len(materials),
            "nodes": nodes,
            "materials": materials,
        },
        
        # Configurazione render
        "render_pack": {
            "renders_dir": RENDERS_DIR,
            "render_basename": RENDER_BASENAME,
            "render_elements": RENDER_ELEMENTS,
        },
        
        # Documentazione
        "id_semantics": id_semantics,
        
        # Validazione
        "warnings": warnings,
    }
    
    return manifest


# ═════════════════════════════════════════════════════════════════════════════
# SEZIONE 11: FUNZIONE PRINCIPALE
# ═════════════════════════════════════════════════════════════════════════════

def main():
    """
    Funzione principale dello script.
    
    FLUSSO:
    1. Crea directory output
    2. Costruisce manifest
    3. Salva JSON
    4. Salva log
    5. Mostra messaggio successo/errore
    """
    # Setup percorsi
    ensure_dir(OUT_DIR)
    out_json = os.path.join(OUT_DIR, OUT_JSON_NAME)
    out_log = os.path.join(OUT_DIR, OUT_LOG_NAME)
    
    log_lines = []
    
    try:
        # --- COSTRUZIONE MANIFEST ---
        log_append(log_lines, "="*70)
        log_append(log_lines, "EXPORT DATASET 3DS MAX")
        log_append(log_lines, "="*70)
        log_append(log_lines, "")
        
        manifest = build_manifest(log_lines)
        
        # --- SALVATAGGIO JSON ---
        log_append(log_lines, "")
        log_append(log_lines, "[INFO] Salvataggio JSON...")
        
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        
        log_append(log_lines, f"[OK] JSON scritto: {out_json}")
        
        # --- SALVATAGGIO LOG ---
        write_text(out_log, "\n".join(log_lines))
        log_append(log_lines, f"[OK] Log scritto: {out_log}")
        
        # --- MESSAGGIO SUCCESSO ---
        msg = (
            "Export completato con successo!\n\n"
            f"JSON:\n{out_json}\n\n"
            f"LOG:\n{out_log}\n\n"
            f"Nodi: {manifest['scene']['node_count']}\n"
            f"Materiali: {manifest['scene']['material_count']}\n"
            f"Warnings: {len(manifest['warnings'])}"
        )
        
        rt.messageBox(msg, title="Scene manifest export - SUCCESS")
        
    except Exception as e:
        # --- GESTIONE ERRORI ---
        log_append(log_lines, "")
        log_append(log_lines, "="*70)
        log_append(log_lines, "ERRORE FATALE!")
        log_append(log_lines, "="*70)
        log_append(log_lines, f"[FATAL] {e}")
        
        # Tenta di salvare log anche in caso di errore
        try:
            write_text(out_log, "\n".join(log_lines))
        except Exception:
            pass
        
        # Messaggio errore
        msg = (
            f"ERRORE durante export!\n\n"
            f"{e}\n\n"
            f"Controlla il log (se creato):\n{out_log}"
        )
        
        rt.messageBox(msg, title="Scene manifest export - ERROR")


# ═════════════════════════════════════════════════════════════════════════════
# ESECUZIONE SCRIPT
# ═════════════════════════════════════════════════════════════════════════════

# Esegui main quando lo script viene lanciato
main()
