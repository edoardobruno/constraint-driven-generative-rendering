"""
Scopo
-----
Questo script costruisce una tabella completa ADE20K-150 unendo:
1) object150_info.csv (metadati e nomi delle classi)
2) color150.mat (palette RGB ufficiale, variabile 'colors')

Output
------
Un file CSV con 150 righe, una per classe ADE20K, contenente:
- ADE_ID (1..150)
- class_name (nome principale)
- class_name_raw (campo originale con sinonimi)
- color_hex (codice colore in formato esadecimale)
Opzionalmente:
- R, G, B (componenti RGB)
- layer_name (nome "safe" per layer/oggetti, utile in DCC come 3ds Max)
"""

from pathlib import Path
import re

import pandas as pd
from scipy.io import loadmat


# =========================
# Percorsi configurabili
# =========================
INPUT_CSV_PATH = Path(r"src\ADE20K\input\object150_info.csv")
INPUT_MAT_PATH = Path(r"src\ADE20K\input\color150.mat")

OUTPUT_CSV_PATH = Path(r"src\ADE20K\output\ade20k_150_colors_hex.csv")


# =========================
# Parametri configurabili
# =========================
INCLUDE_RGB_COLUMNS = False
INCLUDE_LAYER_SAFE_NAME = True

# Separatore dei sinonimi nel CSV ADE20K (nel file originale è ';')
SYNONYM_SEPARATOR = ";"


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    """
    Converte un colore RGB (0..255) nel formato esadecimale '#RRGGBB'.

    Nota tecnica:
    - Il formato a due cifre esadecimali per canale è lo standard per molte pipeline grafiche.
    - L'uso di maiuscole è convenzionale e facilita confronti testuali.
    """
    return f"#{r:02X}{g:02X}{b:02X}"


def _make_layer_safe_name(name: str) -> str:
    """
    Normalizza un nome per l'uso come layer/object name in DCC.

    Razionale:
    - I nomi ADE20K possono contenere spazi, slash, apostrofi e altri caratteri.
    - La normalizzazione riduce problemi di compatibilità tra tool e filesystem.

    Regole adottate:
    - minuscolo
    - sostituzione di spazi e trattini con underscore
    - rimozione di caratteri non alfanumerici/underscore
    - compressione di underscore multipli
    """
    s = name.strip().lower()
    s = s.replace("-", " ")
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    s = re.sub(r"_+", "_", s)
    s = s.strip("_")
    return s


def build_ade20k_table(
    csv_path: Path,
    mat_path: Path,
    include_rgb: bool,
    include_layer_name: bool,
    synonym_separator: str,
) -> pd.DataFrame:
    """
    Costruisce la tabella ADE20K-150 unendo metadati e palette colori.

    Aspetti teorici:
    - ADE20K definisce un vocabolario di 150 classi (stuff e object).
    - La palette 'color150' assegna un colore unico a ciascuna classe.
    - La corrispondenza è per indice: riga 1 della palette corrisponde alla classe con Idx=1, e così via.
    """

    # Lettura CSV con metadati classi
    df_classes = pd.read_csv(csv_path)

    # Controlli minimi per robustezza
    required_cols = {"Idx", "Name"}
    missing = required_cols.difference(set(df_classes.columns))
    if missing:
        raise ValueError(
            "Il CSV non contiene le colonne attese. "
            f"Colonne mancanti: {sorted(missing)}. Colonne presenti: {df_classes.columns.tolist()}"
        )

    # Lettura MAT con palette colori
    mat = loadmat(mat_path)
    if "colors" not in mat:
        raise ValueError(
            "Il file MAT non contiene la variabile attesa 'colors'. "
            f"Variabili presenti: {list(mat.keys())}"
        )

    colors = mat["colors"]

    # Verifica dimensioni attese: 150 righe, 3 colonne (RGB)
    if colors.shape != (150, 3):
        raise ValueError(
            "La matrice 'colors' non ha dimensione (150, 3). "
            f"Dimensione trovata: {colors.shape}"
        )

    # Verifica anche il CSV: normalmente contiene 150 righe
    if len(df_classes) != 150:
        # Non si blocca per forza, ma si avvisa via eccezione per evitare output incoerenti
        raise ValueError(
            "Il CSV non contiene 150 righe. "
            f"Righe trovate: {len(df_classes)}. "
            "Per ADE20K-150 ci si aspetta esattamente 150 classi."
        )

    rows = []
    for _, row in df_classes.iterrows():
        ade_id = int(row["Idx"])

        # 'Name' può contenere sinonimi separati da ';'
        name_raw = str(row["Name"])
        primary_name = name_raw.split(synonym_separator)[0].strip()

        # La palette è in ordine 1..150, quindi l'indice numpy è ade_id - 1
        r = int(colors[ade_id - 1, 0])
        g = int(colors[ade_id - 1, 1])
        b = int(colors[ade_id - 1, 2])

        hex_code = _rgb_to_hex(r, g, b)

        out_row = {
            "ADE_ID": ade_id,
            "class_name": primary_name,
            "class_name_raw": name_raw,
            "color_hex": hex_code,
        }

        if include_rgb:
            out_row["R"] = r
            out_row["G"] = g
            out_row["B"] = b

        if include_layer_name:
            out_row["layer_name"] = _make_layer_safe_name(primary_name)

        rows.append(out_row)

    df_out = pd.DataFrame(rows)

    # Ordinamento stabile per ADE_ID crescente
    df_out = df_out.sort_values("ADE_ID", ascending=True).reset_index(drop=True)

    return df_out


def main() -> None:
    """
    Entry point dello script.

    Nota tecnica:
    - La scrittura CSV usa encoding UTF-8 per preservare caratteri speciali.
    - index=False evita una colonna indice aggiuntiva non richiesta.
    """
    df_out = build_ade20k_table(
        csv_path=INPUT_CSV_PATH,
        mat_path=INPUT_MAT_PATH,
        include_rgb=INCLUDE_RGB_COLUMNS,
        include_layer_name=INCLUDE_LAYER_SAFE_NAME,
        synonym_separator=SYNONYM_SEPARATOR,
    )

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8")

    print(f"CSV generato: {OUTPUT_CSV_PATH}")
    print(f"Numero righe: {len(df_out)}")
    print("Prime 5 righe:")
    print(df_out.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
