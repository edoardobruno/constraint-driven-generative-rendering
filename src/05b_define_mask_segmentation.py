"""
Boundary-aware remap di una mappa colori verso una palette target
===============================================================

https://huggingface.co/lllyasviel/sd-controlnet-seg
"""

from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageFilter


# =============================================================================
# CONFIGURAZIONE
# =============================================================================
#
# I percorsi render sono definiti centralmente in pipeline_config.py
# Per cambiare render basta modificare RENDER_ID in quel file.

from pipeline_config import (
    RENDER_ID,               # ID render corrente (es: "render_04")
    FRAME,                   # Numero frame (es: "0000")
    CAMERA_ID,               # Identificatore camera centralizzato
    TASK_ID,                 # Identificatore task centralizzato
    DATASET_MASK_MODE,       # Modalita' Cryptomatte condivisa con 05a
    INPUT_PNG_DIR,           # Cartella PNG input (es: input/render_04_in/render_04_png)
    OUTPUT_DATASET_V1_DIR,   # Cartella dataset output (es: output/render_04_out/dataset_v1)
    INPUT_SCENE_MANIFEST_JSON,  # Metadati scena
)

# --- Identificatore modalita' ---
# Il valore e' condiviso con 05a tramite pipeline_config.
_MODE_TAG = str(DATASET_MASK_MODE).strip().lower()

# --- Cartella output dataset ---
# Layout semplificato: i file dataset vengono scritti direttamente in dataset_v1.
_EXPERIMENT_DIR = OUTPUT_DATASET_V1_DIR

# Immagine WireColor da segmentare (prodotta da V-Ray)
INPUT_IMAGE_PATH = INPUT_PNG_DIR / f"{RENDER_ID}.VRayWireColor.{FRAME}.png"

# Maschere di segmentazione ADE20K output
OUTPUT_IMAGE_PATH      = _EXPERIMENT_DIR / "mask_segmentation_ade20k.png"
OUTPUT_DEBUG_JSON_PATH = _EXPERIMENT_DIR / "mask_segmentation_ade20k.json"

SAVE_DEBUG_JSON = True

# Mapping guidato da metadati scena (consigliato per evitare errori di classe
# dovuti al wirecolor 3ds Max non perfettamente allineato alla palette ADE20K).
ENABLE_METADATA_GUIDED_MAPPING = True
SCENE_MANIFEST_PATH = INPUT_SCENE_MANIFEST_JSON  # importato da pipeline_config
ADE_SUBSET_PATH = Path(r"src\ADE20K\output\ade20k_archviz_subset.json")
MAX_CENTER_TO_MANIFEST_WIRECOLOR_DIST = 40.0
ENABLE_METADATA_FORCE_BY_WIRECOLOR = False


# =============================================================================
# PARAMETRI DI CONTROLLO
# =============================================================================
# Distanza massima (in RGB) per considerare due colori come "equivalenti" e fonderli.
# 3.0 Ã¨ un compromesso: riduce micro-colori di AA senza impastare troppo i bordi.
MERGE_DISTANCE_RGB = 2.0

# Riduzione classi (disattivata): mantiene esattamente tutte le classi rilevate.
ENABLE_CLASS_REDUCTION = False
MACRO_CLASS_MIN = 1
MACRO_CLASS_MAX = 0

# Soglia minima in pixel per considerare un centro come \"macro\" candidate.
MIN_REGION_PIXELS = 20

# Se True, evita di forzare colori ADE20K univoci e consente riuso del colore piu vicino.
UNIQUE_PALETTE_MATCH = False

# Blur opzionale sui bordi (0 = disattivo).
BORDER_BLUR_RADIUS = 0
BORDER_THICKNESS = 1

# Refinement locale hard (ispirato alla logica soft): sui pixel incerti vicino ai bordi
# sceglie tra top-1/top-2 in base al contesto dei vicini "confidenti".
ENABLE_SOFT_GUIDED_REFINEMENT = True
REFINE_CONFIDENT_GAP_RATIO = 0.20
REFINE_UNCERTAIN_GAP_RATIO = 0.12
REFINE_ITERS = 2

# Alias layer (manifest) -> classe ADE (chiave in ade20k_archviz_subset.json)
LAYER_TO_ADE_ALIAS: dict[str, str] = {
    # alias originali
    "windowpane_glass": "windowpane",
    "wall_external": "wall",
    "floor_external": "floor",
    "wall_skirting": "wall",
    "ceiling_beams": "ceiling",
    "ceiling_beams secondary": "ceiling",
    "ceiling_beams tertiary": "ceiling",
    "ceiling_staves": "ceiling",
    "curtain_rod": "curtain",
    "stool_pouff": "stool",
    # sub-layer railing (nessun layer base "railing" nel manifest)
    "railing_cage": "railing",
    "railing_ceiling": "railing",
    "railing_floor": "railing",
    "railing_podium": "railing",
    "railing_shelf": "railing",
    # altri sub-layer mancanti
    "sculptur_apparel": "sculpture",
    "shelf_cremagliera": "shelf",
    "wall_boiserie": "wall",
    "table_railing": "table",
    "floor_skirting": "floor",
    "apparel_bag": "apparel",
    "apparel_shoes": "apparel",
    "cabinet_box": "cabinet",
    "cabinet_floor": "cabinet",
    "cabinet_podium": "cabinet",
    "door_glass": "door",
}

# Token descrittivi (non classi) che spesso compaiono come suffisso layer.
# Se un layer e' del tipo "<classe>_<descrittore>[_...]" e tutti i token
# successivi sono descrittori, viene usata la classe base.
LAYER_DESCRIPTOR_TOKENS: set[str] = {
    "external",
    "internal",
    "secondary",
    "tertiary",
    "primary",
    "frame",
    "glass",
    "rod",
    "skirting",
    "beams",
    "staves",
    "cage",
    "ceiling",
    "floor",
    "podium",
    "shelf",
    "box",
    "boiserie",
    "cremagliera",
    "bag",
    "shoes",
}

# =============================================================================
# PALETTE TARGET (RGB)
# =============================================================================
PALETTE = np.asarray([
    [120, 120, 120],
    [180, 120, 120],
    [6, 230, 230],
    [80, 50, 50],
    [4, 200, 3],
    [120, 120, 80],
    [140, 140, 140],
    [204, 5, 255],
    [230, 230, 230],
    [4, 250, 7],
    [224, 5, 255],
    [235, 255, 7],
    [150, 5, 61],
    [120, 120, 70],
    [8, 255, 51],
    [255, 6, 82],
    [143, 255, 140],
    [204, 255, 4],
    [255, 51, 7],
    [204, 70, 3],
    [0, 102, 200],
    [61, 230, 250],
    [255, 6, 51],
    [11, 102, 255],
    [255, 7, 71],
    [255, 9, 224],
    [9, 7, 230],
    [220, 220, 220],
    [255, 9, 92],
    [112, 9, 255],
    [8, 255, 214],
    [7, 255, 224],
    [255, 184, 6],
    [10, 255, 71],
    [255, 41, 10],
    [7, 255, 255],
    [224, 255, 8],
    [102, 8, 255],
    [255, 61, 6],
    [255, 194, 7],
    [255, 122, 8],
    [0, 255, 20],
    [255, 8, 41],
    [255, 5, 153],
    [6, 51, 255],
    [235, 12, 255],
    [160, 150, 20],
    [0, 163, 255],
    [140, 140, 140],
    [250, 10, 15],
    [20, 255, 0],
    [31, 255, 0],
    [255, 31, 0],
    [255, 224, 0],
    [153, 255, 0],
    [0, 0, 255],
    [255, 71, 0],
    [0, 235, 255],
    [0, 173, 255],
    [31, 0, 255],
    [11, 200, 200],
    [255, 82, 0],
    [0, 255, 245],
    [0, 61, 255],
    [0, 255, 112],
    [0, 255, 133],
    [255, 0, 0],
    [255, 163, 0],
    [255, 102, 0],
    [194, 255, 0],
    [0, 143, 255],
    [51, 255, 0],
    [0, 82, 255],
    [0, 255, 41],
    [0, 255, 173],
    [10, 0, 255],
    [173, 255, 0],
    [0, 255, 153],
    [255, 92, 0],
    [255, 0, 255],
    [255, 0, 245],
    [255, 0, 102],
    [255, 173, 0],
    [255, 0, 20],
    [255, 184, 184],
    [0, 31, 255],
    [0, 255, 61],
    [0, 71, 255],
    [255, 0, 204],
    [0, 255, 194],
    [0, 255, 82],
    [0, 10, 255],
    [0, 112, 255],
    [51, 0, 255],
    [0, 194, 255],
    [0, 122, 255],
    [0, 255, 163],
    [255, 153, 0],
    [0, 255, 10],
    [255, 112, 0],
    [143, 255, 0],
    [82, 0, 255],
    [163, 255, 0],
    [255, 235, 0],
    [8, 184, 170],
    [133, 0, 255],
    [0, 255, 92],
    [184, 0, 255],
    [255, 0, 31],
    [0, 184, 255],
    [0, 214, 255],
    [255, 0, 112],
    [92, 255, 0],
    [0, 224, 255],
    [112, 224, 255],
    [70, 184, 160],
    [163, 0, 255],
    [153, 0, 255],
    [71, 255, 0],
    [255, 0, 163],
    [255, 204, 0],
    [255, 0, 143],
    [0, 255, 235],
    [133, 255, 0],
    [255, 0, 235],
    [245, 0, 255],
    [255, 0, 122],
    [255, 245, 0],
    [10, 190, 212],
    [214, 255, 0],
    [0, 204, 255],
    [20, 0, 255],
    [255, 255, 0],
    [0, 153, 255],
    [0, 41, 255],
    [0, 255, 204],
    [41, 0, 255],
    [41, 255, 0],
    [173, 0, 255],
    [0, 245, 255],
    [71, 0, 255],
    [122, 0, 255],
    [0, 255, 184],
    [0, 92, 255],
    [184, 255, 0],
    [0, 133, 255],
    [255, 214, 0],
    [25, 194, 194],
    [102, 255, 0],
    [92, 0, 255],
], dtype=np.uint8)


# =============================================================================
# UTILITA'
# =============================================================================
def ensure_parent_dir(path: Path) -> None:
    """
    Crea la directory padre se non esiste.
    """
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)


def load_image_and_format(path: Path) -> tuple[Image.Image, str]:
    """
    Carica immagine e formato.
    """
    img = Image.open(path)
    fmt = img.format or path.suffix.replace(".", "").upper()
    return img, fmt


def image_to_rgb_alpha(img: Image.Image) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Converte in RGB uint8 e separa eventuale alpha.
    """
    if img.mode in ["RGBA", "LA"]:
        rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
        return rgba[:, :, :3], rgba[:, :, 3]
    return np.asarray(img.convert("RGB"), dtype=np.uint8), None


def unique_colors_first_occurrence(rgb: np.ndarray) -> np.ndarray:
    """
    Estrae colori unici preservando l'ordine di prima occorrenza (scansione raster).
    """
    h, w, _ = rgb.shape
    flat = rgb.reshape(h * w, 3).astype(np.uint32)
    codes = (flat[:, 0] << 16) + (flat[:, 1] << 8) + flat[:, 2]
    u, idx = np.unique(codes, return_index=True)
    order = np.argsort(idx)
    u = u[order]
    r = ((u >> 16) & 255).astype(np.uint8)
    g = ((u >> 8) & 255).astype(np.uint8)
    b = (u & 255).astype(np.uint8)
    return np.stack([r, g, b], axis=1)


def normalize_label_name(name: str) -> str:
    """
    Normalizza una label testuale (layer/class key) per matching robusto.
    """
    txt = str(name).strip().lower()
    if txt.startswith("."):
        txt = txt[1:]
    txt = txt.replace("_", " ").replace("-", " ")
    txt = " ".join(txt.split())
    return txt


def load_ade_subset(path: Path) -> tuple[dict[str, dict], dict[str, str]]:
    """
    Carica subset ADE e costruisce indice normalizzato -> chiave canonical.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    subset: dict[str, dict] = {}
    norm_to_key: dict[str, str] = {}
    for key, entry in raw.items():
        canonical = normalize_label_name(key)
        subset[canonical] = entry
        norm_to_key[canonical] = canonical

        layer_name = normalize_label_name(str(entry.get("layer_name", "")))
        if layer_name:
            norm_to_key[layer_name] = canonical
    return subset, norm_to_key


def resolve_layer_to_ade_key(layer_name: str, norm_to_key: dict[str, str]) -> str | None:
    """
    Risolve un layer del manifest verso una classe ADE canonical.
    """
    norm = normalize_label_name(layer_name)
    if norm in norm_to_key:
        return norm_to_key[norm]

    alias_norm = {
        normalize_label_name(src): normalize_label_name(dst)
        for src, dst in LAYER_TO_ADE_ALIAS.items()
    }
    alias = alias_norm.get(norm)
    if alias and alias in norm_to_key:
        return norm_to_key[alias]

    # Regola generale richiesta: per layer composti usa la base prima di "_".
    # Esempio: "wall_boiserie" -> "wall".
    tokens = norm.split()
    if len(tokens) >= 2:
        base = tokens[0]
        if base in norm_to_key:
            return norm_to_key[base]

    # Fallback legacy (mantenuto per compatibilita' e debug futuri).
    if len(tokens) >= 2:
        base = tokens[0]
        tail = tokens[1:]
        if base in norm_to_key and all(t in LAYER_DESCRIPTOR_TOKENS for t in tail):
            return norm_to_key[base]

    return None


def build_wirecolor_to_ade_rgb_from_manifest(
    scene_manifest_path: Path,
    ade_subset_path: Path,
) -> tuple[dict[tuple[int, int, int], np.ndarray], dict]:
    """
    Costruisce una mappa robusta: wirecolor RGB (manifest) -> colore ADE RGB.

    Strategia:
    - Layer del manifest -> classe ADE (subset + alias)
    - Per ogni wirecolor, voto di maggioranza sulla classe ADE trovata
    """
    with open(scene_manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    subset, norm_to_key = load_ade_subset(ade_subset_path)
    nodes = manifest.get("scene", {}).get("nodes", [])

    votes: dict[tuple[int, int, int], dict[str, int]] = {}
    unresolved_layers: dict[str, int] = {}

    for node in nodes:
        layer = str(node.get("layer", ""))
        key = resolve_layer_to_ade_key(layer, norm_to_key)
        if key is None:
            unresolved_layers[layer] = unresolved_layers.get(layer, 0) + 1
            continue

        wrgb = node.get("wirecolor_rgb", {}) or {}
        rgb = (
            int(wrgb.get("r", 0)),
            int(wrgb.get("g", 0)),
            int(wrgb.get("b", 0)),
        )
        votes.setdefault(rgb, {})
        votes[rgb][key] = votes[rgb].get(key, 0) + 1

    wire_to_ade_rgb: dict[tuple[int, int, int], np.ndarray] = {}
    ambiguous_wirecolors: dict[str, list[str]] = {}

    for wrgb, class_votes in votes.items():
        sorted_votes = sorted(class_votes.items(), key=lambda x: (-x[1], x[0]))
        winner = sorted_votes[0][0]
        entry = subset.get(winner)
        if entry is None:
            continue
        target_rgb = np.asarray(entry.get("rgb", [0, 0, 0]), dtype=np.uint8)
        wire_to_ade_rgb[wrgb] = target_rgb

        if len(sorted_votes) > 1:
            ambiguous_wirecolors[f"{wrgb[0]},{wrgb[1]},{wrgb[2]}"] = [
                f"{k}:{v}" for k, v in sorted_votes
            ]

    debug_info = {
        "resolved_wirecolors": int(len(wire_to_ade_rgb)),
        "unresolved_layers": unresolved_layers,
        "ambiguous_wirecolors": ambiguous_wirecolors,
    }
    return wire_to_ade_rgb, debug_info


def build_scene_palette_from_manifest(
    scene_manifest_path: Path,
    ade_subset_path: Path,
) -> tuple[np.ndarray, dict]:
    """
    Costruisce una palette ADE "attiva" usando solo le classi presenti in scena.
    """
    with open(scene_manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    subset, norm_to_key = load_ade_subset(ade_subset_path)
    nodes = manifest.get("scene", {}).get("nodes", [])

    classes_used: dict[str, int] = {}
    unresolved_layers: dict[str, int] = {}
    for node in nodes:
        layer = str(node.get("layer", ""))
        key = resolve_layer_to_ade_key(layer, norm_to_key)
        if key is None:
            unresolved_layers[layer] = unresolved_layers.get(layer, 0) + 1
            continue
        classes_used[key] = classes_used.get(key, 0) + 1

    if not classes_used:
        return PALETTE.copy(), {
            "active_classes": [],
            "active_palette_size": int(PALETTE.shape[0]),
            "unresolved_layers": unresolved_layers,
        }

    active = sorted(classes_used.items(), key=lambda x: (-x[1], x[0]))
    active_rgbs = []
    active_names = []
    for key, _ in active:
        entry = subset.get(key)
        if entry is None:
            continue
        active_rgbs.append(np.asarray(entry.get("rgb", [0, 0, 0]), dtype=np.uint8))
        active_names.append(key)

    if not active_rgbs:
        palette = PALETTE.copy()
    else:
        palette = np.asarray(active_rgbs, dtype=np.uint8)

    return palette, {
        "active_classes": active_names,
        "active_palette_size": int(palette.shape[0]),
        "unresolved_layers": unresolved_layers,
    }


def compute_center_forced_targets_from_wire_map(
    centers: np.ndarray,
    wire_to_ade_rgb: dict[tuple[int, int, int], np.ndarray],
    max_dist: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per ogni centro colore stimato, assegna un target ADE forzato se vicino
    a un wirecolor noto nel manifest.
    """
    k = int(centers.shape[0])
    forced_mask = np.zeros((k,), dtype=bool)
    forced_colors = np.zeros((k, 3), dtype=np.uint8)

    if not wire_to_ade_rgb:
        return forced_mask, forced_colors

    wires = np.asarray(list(wire_to_ade_rgb.keys()), dtype=np.int32)
    targets = np.asarray(list(wire_to_ade_rgb.values()), dtype=np.uint8)
    thr2 = float(max_dist) * float(max_dist)

    cent = centers.astype(np.int32)
    d2 = np.sum((cent[:, None, :] - wires[None, :, :]) ** 2, axis=2)
    best_idx = np.argmin(d2, axis=1)
    best_d2 = d2[np.arange(k), best_idx]

    ok = best_d2 <= thr2
    forced_mask[ok] = True
    forced_colors[ok] = targets[best_idx[ok]]
    return forced_mask, forced_colors


def merge_close_colors(colors: np.ndarray, dist_thr: float) -> np.ndarray:
    """
    Riduce il numero di colori fondendo quelli troppo vicini in RGB.

    Motivazione:
    - I pixel di anti-aliasing creano molti colori simili sui bordi.
    - Una fusione per soglia produce un set di colori rappresentativi piÃ¹ stabile.

    Implementazione:
    - Approccio greedy deterministico: i colori vengono scansionati in ordine,
      e ciascun colore viene assegnato al primo centro esistente entro soglia.
    """
    centers: list[np.ndarray] = []
    thr2 = float(dist_thr) * float(dist_thr)

    for c in colors.astype(np.float32):
        if not centers:
            centers.append(c)
            continue

        assigned = False
        for i in range(len(centers)):
            d2 = float(np.sum((c - centers[i]) ** 2))
            if d2 <= thr2:
                assigned = True
                break

        if not assigned:
            centers.append(c)

    return np.asarray(centers, dtype=np.uint8)


def reduce_to_macro_classes(
    labels: np.ndarray,
    centers: np.ndarray,
    min_region_pixels: int,
    min_macro_classes: int,
    max_macro_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Riduce le classi a un set di macro-categorie (tipicamente 17-20).
    """
    flat = labels.reshape(-1)
    k = int(centers.shape[0])
    counts = np.bincount(flat, minlength=k)

    valid = np.where(counts >= int(max(1, min_region_pixels)))[0].astype(np.int32)
    if valid.size == 0:
        valid = np.arange(k, dtype=np.int32)

    order_valid = valid[np.argsort(-counts[valid]).astype(np.int32)]
    max_k = int(max(1, max_macro_classes))
    min_k = int(max(1, min_macro_classes))
    target_k = min(max_k, order_valid.size)
    target_k = max(min_k, target_k)
    target_k = min(target_k, k)

    top_all = np.argsort(-counts).astype(np.int32)
    chosen = order_valid[:target_k]
    if chosen.size < target_k:
        need = target_k - chosen.size
        extra = [int(i) for i in top_all.tolist() if int(i) not in set(chosen.tolist())][:need]
        if extra:
            chosen = np.concatenate([chosen, np.asarray(extra, dtype=np.int32)], axis=0)

    chosen = np.unique(chosen).astype(np.int32)
    if chosen.size == 0:
        chosen = np.array([int(np.argmax(counts))], dtype=np.int32)

    cent_f = centers.astype(np.float32)
    remap = np.arange(k, dtype=np.int32)
    chosen_set = set(int(x) for x in chosen.tolist())
    chosen_centers = cent_f[chosen]
    for idx in range(k):
        if idx in chosen_set:
            continue
        d2 = np.sum((chosen_centers - cent_f[idx]) ** 2, axis=1)
        remap[idx] = int(chosen[int(np.argmin(d2))])

    labels_merged = remap[labels]

    chosen_sorted = np.array(sorted(set(int(x) for x in remap[chosen].tolist())), dtype=np.int32)
    new_index = {int(old): i for i, old in enumerate(chosen_sorted.tolist())}
    labels_compact = labels_merged.copy()
    for old, new in new_index.items():
        labels_compact[labels_merged == old] = new
    centers_compact = centers[chosen_sorted]
    return labels_compact.astype(np.int32), centers_compact.astype(np.uint8)


def build_centers_to_palette_mapping(
    centers: np.ndarray,
    palette: np.ndarray,
    counts: np.ndarray | None = None,
    unique_palette: bool = False,
    forced_mask: np.ndarray | None = None,
    forced_colors: np.ndarray | None = None,
) -> np.ndarray:
    """
    Assegna a ciascun centro il colore palette piÃ¹ vicino in RGB.

    PerchÃ©:
    - Il mapping sequenziale/ciclico puÃ² assegnare colori molto diversi a centri
      cromaticamente vicini (tipico sui bordi anti-aliased), creando fringing.
    - Il nearest-color mapping rende il risultato piÃ¹ stabile sui contorni.
    """
    cent = centers.astype(np.int32)
    pal = palette.astype(np.int32)
    d2 = np.sum((cent[:, None, :] - pal[None, :, :]) ** 2, axis=2)

    k = int(cent.shape[0])
    p = int(pal.shape[0])
    target_idx = np.zeros((k,), dtype=np.int32)
    target_rgb = np.zeros((k, 3), dtype=np.uint8)

    if counts is None:
        order = np.arange(k, dtype=np.int32)
    else:
        order = np.argsort(-counts.astype(np.int64)).astype(np.int32)

    available = set(range(p))
    for cidx in order.tolist():
        if (
            forced_mask is not None
            and forced_colors is not None
            and bool(forced_mask[cidx])
        ):
            target_rgb[cidx] = forced_colors[cidx].astype(np.uint8)
            continue

        exact = np.where(np.all(pal == cent[cidx], axis=1))[0]
        if exact.size > 0:
            exact_idx = int(exact[0])
            target_idx[cidx] = exact_idx
            target_rgb[cidx] = palette[exact_idx].astype(np.uint8)
            if unique_palette and exact_idx in available:
                available.remove(exact_idx)
            continue

        if unique_palette and available:
            cand = np.array(sorted(available), dtype=np.int32)
            best = int(cand[int(np.argmin(d2[cidx, cand]))])
            target_idx[cidx] = best
            target_rgb[cidx] = palette[best].astype(np.uint8)
            available.remove(best)
            continue

        best = int(np.argmin(d2[cidx]))
        target_idx[cidx] = best
        target_rgb[cidx] = palette[best].astype(np.uint8)

    return target_rgb.astype(np.uint8)


def compute_hard_labels(rgb: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """
    Calcola una label map hard assegnando ogni pixel al centro piÃ¹ vicino in RGB.
    """
    h, w, _ = rgb.shape
    flat = rgb.reshape(h * w, 3).astype(np.int32)
    cent = centers.astype(np.int32)

    d2 = np.sum((flat[:, None, :] - cent[None, :, :]) ** 2, axis=2)
    labels = np.argmin(d2, axis=1).astype(np.int32)
    return labels.reshape(h, w)


def compute_top2_labels_and_gap(
    rgb: np.ndarray,
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcola label top-1/top-2 e gap ratio di confidenza per pixel.

    gap_ratio = (d2_second - d2_first) / (d2_second + 1)
    Valori alti = pixel molto affidabile, bassi = pixel ambiguo (tipico bordo AA).
    """
    h, w, _ = rgb.shape
    flat = rgb.reshape(h * w, 3).astype(np.int32)
    cent = centers.astype(np.int32)
    d2 = np.sum((flat[:, None, :] - cent[None, :, :]) ** 2, axis=2)

    order2 = np.argpartition(d2, kth=1, axis=1)[:, :2]
    d2_a = d2[np.arange(d2.shape[0]), order2[:, 0]]
    d2_b = d2[np.arange(d2.shape[0]), order2[:, 1]]

    swap = d2_b < d2_a
    i1 = order2[:, 0].copy()
    i2 = order2[:, 1].copy()
    i1[swap], i2[swap] = i2[swap], i1[swap]
    d1 = np.minimum(d2_a, d2_b).astype(np.float32)
    d2v = np.maximum(d2_a, d2_b).astype(np.float32)

    gap = (d2v - d1) / (d2v + 1.0)
    return i1.reshape(h, w).astype(np.int32), i2.reshape(h, w).astype(np.int32), gap.reshape(h, w).astype(np.float32)


def refine_labels_soft_guided(
    labels_top1: np.ndarray,
    labels_top2: np.ndarray,
    gap_ratio: np.ndarray,
    confident_thr: float,
    uncertain_thr: float,
    iters: int,
) -> np.ndarray:
    """
    Refinement hard dei bordi: su pixel incerti, sceglie top-1 o top-2
    in base ai vicini confidenti, mantenendo output su classi discrete.
    """
    h, w = labels_top1.shape
    labels = labels_top1.copy()
    confident = gap_ratio >= float(confident_thr)
    uncertain = gap_ratio <= float(uncertain_thr)

    for _ in range(max(1, int(iters))):
        new_labels = labels.copy()
        ys, xs = np.where(uncertain)
        for y, x in zip(ys.tolist(), xs.tolist()):
            l1 = int(labels_top1[y, x])
            l2 = int(labels_top2[y, x])
            if l1 == l2:
                continue

            y0 = max(0, y - 1)
            y1 = min(h, y + 2)
            x0 = max(0, x - 1)
            x1 = min(w, x + 2)

            neigh = labels[y0:y1, x0:x1]
            conf_neigh = confident[y0:y1, x0:x1]
            if not np.any(conf_neigh):
                continue

            n1 = int(np.sum((neigh == l1) & conf_neigh))
            n2 = int(np.sum((neigh == l2) & conf_neigh))
            if n2 > n1:
                new_labels[y, x] = l2
            else:
                new_labels[y, x] = l1

        labels = new_labels

    return labels.astype(np.int32)


def labels_to_color(labels: np.ndarray, target_colors: np.ndarray) -> np.ndarray:
    """
    Trasforma label map in RGB usando la palette target associata ai centri.
    """
    return target_colors[labels].astype(np.uint8)


def compute_border_mask(labels: np.ndarray, thickness: int) -> np.ndarray:
    """
    Stima una maschera di bordo dove le label cambiano tra pixel adiacenti.

    Implementazione:
    - Si calcola un gradiente discreto guardando differenze orizzontali e verticali.
    - Si espande lo spessore del bordo tramite dilatazione semplice.

    Risultato:
    - Maschera uint8 con valori 0 o 255.
    """
    h, w = labels.shape
    border = np.zeros((h, w), dtype=np.uint8)

    border[:, 1:] |= (labels[:, 1:] != labels[:, :-1]).astype(np.uint8)
    border[1:, :] |= (labels[1:, :] != labels[:-1, :]).astype(np.uint8)

    border = (border * 255).astype(np.uint8)

    if thickness <= 1:
        return border

    # Dilatazione semplice con max filter ripetuto, usando PIL per evitare dipendenze.
    pil_b = Image.fromarray(border, mode="L")
    for _ in range(int(thickness) - 1):
        pil_b = pil_b.filter(ImageFilter.MaxFilter(size=3))
    return np.asarray(pil_b, dtype=np.uint8)


def blend_only_on_border(hard_rgb: np.ndarray, blur_radius: int, border_mask: np.ndarray) -> np.ndarray:
    """
    Applica un blur all'immagine hard e lo usa solo sul bordo come blending.

    Motivazione:
    - Il blur globale rovinerebbe le regioni interne.
    - Usare il blur solo dove c'Ã¨ bordo preserva i fill piatti.
    """
    if blur_radius <= 0:
        return hard_rgb

    pil_hard = Image.fromarray(hard_rgb, mode="RGB")
    pil_blur = pil_hard.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))

    blur_rgb = np.asarray(pil_blur, dtype=np.uint8)

    # Normalizzazione maschera bordo in [0,1].
    a = border_mask.astype(np.float32) / 255.0
    a = a[:, :, None]

    out = (hard_rgb.astype(np.float32) * (1.0 - a)) + (blur_rgb.astype(np.float32) * a)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def save_debug_json(
    path: Path,
    centers: np.ndarray,
    target: np.ndarray,
    forced_mask: np.ndarray | None = None,
    mapping_debug: dict | None = None,
) -> None:
    """
    Salva un JSON con corrispondenza centro sorgente verso colore target.
    """
    ensure_parent_dir(path)
    payload = []
    for i in range(int(centers.shape[0])):
        forced = bool(forced_mask[i]) if forced_mask is not None else False
        payload.append({
            "center_index": int(i),
            "source_center_rgb": [int(centers[i, 0]), int(centers[i, 1]), int(centers[i, 2])],
            "target_rgb": [int(target[i, 0]), int(target[i, 1]), int(target[i, 2])],
            "metadata_forced": forced,
        })

    out = {"centers": payload}
    if mapping_debug is not None:
        out["metadata_guided_mapping"] = mapping_debug

    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    """
    Esegue rimappatura boundary-aware.
    """
    if not INPUT_IMAGE_PATH.exists():
        raise FileNotFoundError(f"File di input non trovato: {INPUT_IMAGE_PATH}")

    img, fmt = load_image_and_format(INPUT_IMAGE_PATH)
    rgb, alpha = image_to_rgb_alpha(img)

    # Estrazione colori unici e riduzione dei colori simili (anti-aliasing).
    uniq = unique_colors_first_occurrence(rgb)
    centers = merge_close_colors(uniq, MERGE_DISTANCE_RGB)

    # Creazione label map hard.
    labels = compute_hard_labels(rgb, centers)

    # Riduzione classi opzionale (qui normalmente disattivata).
    if bool(ENABLE_CLASS_REDUCTION) and int(MACRO_CLASS_MAX) > 0:
        labels, centers = reduce_to_macro_classes(
            labels=labels,
            centers=centers,
            min_region_pixels=int(MIN_REGION_PIXELS),
            min_macro_classes=int(MACRO_CLASS_MIN),
            max_macro_classes=int(MACRO_CLASS_MAX),
        )

    # Rifinisce i contorni: riassegna ogni pixel ai macro-centri finali.
    labels = compute_hard_labels(rgb, centers)

    if ENABLE_SOFT_GUIDED_REFINEMENT:
        top1, top2, gap = compute_top2_labels_and_gap(rgb, centers)
        labels = refine_labels_soft_guided(
            labels_top1=top1,
            labels_top2=top2,
            gap_ratio=gap,
            confident_thr=float(REFINE_CONFIDENT_GAP_RATIO),
            uncertain_thr=float(REFINE_UNCERTAIN_GAP_RATIO),
            iters=int(REFINE_ITERS),
        )

    label_counts = np.bincount(labels.reshape(-1), minlength=int(centers.shape[0]))

    forced_mask = None
    forced_colors = None
    mapping_debug = None
    if (
        ENABLE_METADATA_GUIDED_MAPPING
        and SCENE_MANIFEST_PATH.exists()
        and ADE_SUBSET_PATH.exists()
    ):
        mapping_palette, scene_palette_debug = build_scene_palette_from_manifest(
            scene_manifest_path=SCENE_MANIFEST_PATH,
            ade_subset_path=ADE_SUBSET_PATH,
        )
        wire_to_ade_rgb, wire_debug = build_wirecolor_to_ade_rgb_from_manifest(
            scene_manifest_path=SCENE_MANIFEST_PATH,
            ade_subset_path=ADE_SUBSET_PATH,
        )
        mapping_debug = {
            "scene_palette": scene_palette_debug,
            "wire_mapping": wire_debug,
        }
        if ENABLE_METADATA_FORCE_BY_WIRECOLOR:
            forced_mask, forced_colors = compute_center_forced_targets_from_wire_map(
                centers=centers,
                wire_to_ade_rgb=wire_to_ade_rgb,
                max_dist=float(MAX_CENTER_TO_MANIFEST_WIRECOLOR_DIST),
            )
        else:
            forced_mask = None
            forced_colors = None
    else:
        mapping_palette = PALETTE

    # Mapping centro->palette ADE20K:
    # - se un colore e' gia' in palette rimane invariato
    # - altrimenti va al colore ADE20K piu' vicino
    target_colors = build_centers_to_palette_mapping(
        centers,
        mapping_palette,
        counts=label_counts,
        unique_palette=bool(UNIQUE_PALETTE_MATCH),
        forced_mask=forced_mask,
        forced_colors=forced_colors,
    )
    hard_rgb = labels_to_color(labels, target_colors)

    # Stima bordo e blending solo sul bordo.
    border = compute_border_mask(labels, BORDER_THICKNESS)
    out_rgb = blend_only_on_border(hard_rgb, BORDER_BLUR_RADIUS, border)

    # Ricostruzione alpha se presente.
    if alpha is not None:
        out_rgba = np.dstack([out_rgb, alpha.astype(np.uint8)])
        out_img = Image.fromarray(out_rgba, mode="RGBA")
    else:
        out_img = Image.fromarray(out_rgb, mode="RGB")

    ensure_parent_dir(OUTPUT_IMAGE_PATH)
    out_img.save(OUTPUT_IMAGE_PATH, format=fmt)

    if SAVE_DEBUG_JSON:
        save_debug_json(
            OUTPUT_DEBUG_JSON_PATH,
            centers,
            target_colors,
            forced_mask=forced_mask,
            mapping_debug=mapping_debug,
        )

    print(f"completato: output salvati in {OUTPUT_IMAGE_PATH}")


if __name__ == "__main__":
    main()
