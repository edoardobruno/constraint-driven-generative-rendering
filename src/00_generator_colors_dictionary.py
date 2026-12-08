import json
from pathlib import Path
import colorsys

# =============================================================================
# PATH CONFIGURATION (EDIT HERE)
# =============================================================================
OUTPUT_JSON_PATH = Path(r"src\colors_dictionary\colors_dictionary.json")

# =============================================================================
# GENERATION CONFIGURATION (EDIT HERE)
# =============================================================================
TARGET_COLOR_COUNT = 500

# La lista definisce quante varianti vengono prodotte per ogni colore base.
# Più varianti aumentano il numero totale e la copertura del parser.
VARIANTS = [
    "base",
    "light",
    "dark",
    "pale",
    "deep",
    "muted",
    "soft",
    "warm",
    "cool",
    "warm light",
    "cool light",
]

# Intensità delle trasformazioni.
VALUE_FACTORS = {
    "light": 1.18,
    "dark": 0.72,
    "pale": 1.10,
    "deep": 0.62,
}

SAT_FACTORS = {
    "muted": 0.55,
    "soft": 0.75,
}

HUE_SHIFTS = {
    "warm": -0.015,
    "cool": 0.015,
}

# =============================================================================
# BASE COLORS (INTERIOR DESIGN ORIENTED)
# =============================================================================
BASE_COLORS = {
    # Nomi semplici obbligatori.
    "red": (190, 40, 40),
    "green": (60, 140, 85),
    "blue": (65, 105, 170),
    "yellow": (215, 190, 60),
    "orange": (210, 120, 60),
    "purple": (125, 80, 140),
    "pink": (200, 120, 140),
    "brown": (140, 100, 80),
    "grey": (150, 150, 150),
    "gray": (150, 150, 150),
    "black": (10, 10, 10),
    "white": (245, 245, 245),

    # Neutri archviz.
    "off white": (235, 230, 220),
    "warm white": (250, 245, 235),
    "cool white": (240, 245, 250),
    "ivory": (255, 250, 240),
    "cream": (255, 245, 220),
    "eggshell": (245, 240, 225),
    "chalk white": (245, 245, 235),

    # Neri e quasi-neri.
    "jet black": (5, 5, 5),
    "matte black": (20, 20, 20),
    "carbon black": (18, 18, 18),
    "onyx": (15, 15, 15),
    "ink black": (12, 12, 15),

    # Antraciti e grigi scuri.
    "anthracite": (50, 50, 50),
    "anthracite grey": (54, 54, 54),
    "charcoal": (70, 70, 70),
    "graphite": (60, 60, 60),
    "gunmetal": (70, 75, 80),
    "slate grey": (90, 95, 100),
    "steel grey": (95, 100, 105),
    "smoke grey": (100, 100, 100),
    "ash grey": (110, 110, 110),

    # Grigi caldi e greige.
    "warm grey": (165, 160, 150),
    "greige": (180, 170, 160),
    "mushroom": (175, 165, 155),
    "stone": (150, 145, 135),

    # Beige e taupe (molto comuni in tinteggiature).
    "beige": (220, 200, 170),
    "light beige": (235, 215, 190),
    "sand": (210, 190, 160),
    "linen": (250, 240, 225),
    "taupe": (170, 150, 130),
    "dark taupe": (140, 125, 110),
    "putty": (190, 175, 155),
    "camel": (200, 170, 120),

    # Toni caldi terra.
    "terracotta": (200, 90, 60),
    "rust": (160, 70, 50),
    "brick red": (170, 60, 50),
    "clay": (175, 80, 60),
    "caramel": (190, 130, 80),
    "walnut": (120, 85, 60),

    # Accenti interior-friendly.
    "sage": (150, 165, 140),
    "sage green": (150, 165, 140),
    "olive": (130, 140, 90),
    "moss green": (110, 120, 80),
    "forest green": (50, 90, 60),

    "navy": (40, 50, 90),
    "midnight blue": (25, 35, 70),
    "dusty blue": (120, 140, 160),
    "steel blue": (90, 120, 150),
    "petrol blue": (30, 80, 90),
    "teal": (40, 120, 120),

    "burgundy": (128, 32, 54),
    "maroon": (128, 0, 0),
    "crimson": (180, 30, 30),
    "scarlet": (200, 35, 35),

    # Combinazioni frequenti che conviene avere come chiavi esplicite.
    "beige taupe": (195, 175, 155),
    "warm greige": (185, 175, 165),
    "cool greige": (175, 180, 185),
    "light anthracite": (75, 75, 75),
}

# =============================================================================
# COLOR TRANSFORMS
# =============================================================================
def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

def _rgb_to_hsv(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    r, g, b = rgb
    return colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)

def _hsv_to_rgb(hsv: tuple[float, float, float]) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(hsv[0], hsv[1], hsv[2])
    return (int(round(_clamp01(r) * 255)), int(round(_clamp01(g) * 255)), int(round(_clamp01(b) * 255)))

def _apply_variant(name: str, rgb: tuple[int, int, int], variant: str) -> tuple[str, tuple[int, int, int]]:
    # La funzione applica trasformazioni in HSV per ottenere varianti coerenti.
    # Il modello HSV permette di controllare luminosità e saturazione in modo interpretabile.
    h, s, v = _rgb_to_hsv(rgb)

    label = variant.strip().lower()
    if label == "base":
        return name, rgb

    # La logica gestisce anche varianti composte tipo "warm light".
    parts = label.split()
    for p in parts:
        if p in VALUE_FACTORS:
            v = _clamp01(v * VALUE_FACTORS[p])
        if p in SAT_FACTORS:
            s = _clamp01(s * SAT_FACTORS[p])
        if p in HUE_SHIFTS:
            h = (h + HUE_SHIFTS[p]) % 1.0

    out_rgb = _hsv_to_rgb((h, s, v))
    out_name = f"{label} {name}".strip().lower()
    return out_name, out_rgb

# =============================================================================
# DICTIONARY BUILD
# =============================================================================
def build_named_colors(target_count: int) -> dict[str, list[int]]:
    """
    Costruisce un dizionario colori con esattamente target_count voci.
    Le voci sono generate applicando varianti HSV a una base interior-oriented.
    """

    items: dict[str, tuple[int, int, int]] = {}

    # Inserimento dei colori base e delle varianti.
    for base_name, base_rgb in BASE_COLORS.items():
        base_name_l = base_name.strip().lower()
        for var in VARIANTS:
            k, v = _apply_variant(base_name_l, base_rgb, var)
            items[k] = v

    # Se le varianti non bastano, si introduce un set di tinte aggiuntive controllate.
    # Questa sezione serve solo per raggiungere un numero fisso di voci in modo deterministico.
    if len(items) < target_count:
        extra_hues = [
            ("soft blue", (120, 145, 165)),
            ("powder blue", (180, 200, 220)),
            ("dusty teal", (90, 135, 135)),
            ("sage grey", (165, 170, 160)),
            ("warm taupe", (175, 155, 135)),
            ("cool taupe", (160, 155, 150)),
            ("stone beige", (205, 190, 170)),
            ("oat", (215, 205, 185)),
            ("almond", (225, 210, 185)),
            ("pebble", (170, 165, 160)),
            ("cement grey", (140, 145, 150)),
            ("concrete grey", (125, 130, 135)),
        ]
        for n, rgb in extra_hues:
            n_l = n.strip().lower()
            for var in VARIANTS:
                k, v = _apply_variant(n_l, rgb, var)
                items[k] = v

    # Se ci sono troppe voci, si tronca in modo deterministico ordinando per chiave.
    keys_sorted = sorted(items.keys())
    keys_sorted = keys_sorted[:target_count]

    out: dict[str, list[int]] = {}
    for k in keys_sorted:
        r, g, b = items[k]
        out[k] = [int(r), int(g), int(b)]

    return out

# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    named_colors = build_named_colors(target_count=int(TARGET_COLOR_COUNT))

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as f:
        # Scrittura del JSON con una riga per entry.
        # Questa strategia evita che il modulo json espanda gli array su più righe (con indent)
        # oppure compatti tutto su un'unica riga (senza indent).
        f.write("{\n")

        items = sorted(named_colors.items())

        for i, (k, v) in enumerate(items):
            # Ogni entry viene scritta su una singola riga con RGB inline.
            line = f'  "{k}": [{v[0]}, {v[1]}, {v[2]}]'
            if i < len(items) - 1:
                line += ","
            f.write(line + "\n")

        f.write("}\n")


if __name__ == "__main__":
    main()
