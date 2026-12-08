"""
Visualizzazione sintetica dei risultati aggregati del judge Qwen3-VL.

Obiettivo
- Leggere gli output di 15c_aggregate_judge_results.py.
- Produrre poche figure robuste, leggibili e adatte a tesi/presentazione.
- Esplicitare sempre quando la base dati deriva da subset volontario.

Nota metodologica
- Le figure distinguono dato mancante e valore zero.
- I denominatori selected/valid sono mostrati in etichette e sottotitoli.
- I gruppi con campione ridotto sono segnalati, non nascosti.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import Qwen3VL_judge_config as cfg


# -----------------------------------------------------------------------------
# COSTANTI LOCALI
# -----------------------------------------------------------------------------

AGG_ITEMS_CSV_FILENAME = "judge_items_aggregated.csv"
AGG_SUMMARY_RUN_FAMILY_CSV = "judge_summary_by_run_family.csv"
AGG_SUMMARY_SOURCE_TYPE_CSV = "judge_summary_by_source_type.csv"
AGG_COVERAGE_SUMMARY_CSV = "judge_coverage_summary.csv"
AGG_PRESENTATION_TABLE_CSV = "judge_presentation_table.csv"
AGG_AUDIT_JSON_FILENAME = "judge_aggregation_audit.json"

FIGURE_COVERAGE_RUN_FAMILY = "coverage_by_run_family.png"
FIGURE_COVERAGE_SOURCE_TYPE = "coverage_by_source_type.png"
FIGURE_HEATMAP_RUN_FAMILY = "heatmap_mean_scores_by_run_family.png"
FIGURE_HEATMAP_SOURCE_TYPE = "heatmap_mean_scores_by_source_type.png"
FIGURE_OVERALL_BAND_RUN_FAMILY = "overall_band_distribution_by_run_family.png"
FIGURE_FAILURE_RUN_FAMILY = "failure_counts_by_run_family.png"
FIGURE_TEXTURE_STATUS_RUN_FAMILY = "texture_preservation_status_by_run_family.png"
FIGURE_TEXTURE_STATUS_SOURCE_TYPE = "texture_preservation_status_by_source_type.png"
FIGURE_LIGHTING_STATUS_RUN_FAMILY = "lighting_consistency_status_by_run_family.png"
FIGURE_LIGHTING_STATUS_SOURCE_TYPE = "lighting_consistency_status_by_source_type.png"
FIGURE_ATTRIBUTE_STATUS_RUN_FAMILY = "attribute_fidelity_status_by_run_family.png"
FIGURE_ATTRIBUTE_STATUS_SOURCE_TYPE = "attribute_fidelity_status_by_source_type.png"

FIGURE_COVERAGE_RUN_FAMILY_SELECTED_ONLY = "coverage_by_run_family_selected_only.png"
FIGURE_COVERAGE_SOURCE_TYPE_SELECTED_ONLY = "coverage_by_source_type_selected_only.png"
FIGURE_HEATMAP_RUN_FAMILY_SELECTED_ONLY = "heatmap_mean_scores_by_run_family_selected_only.png"
FIGURE_HEATMAP_SOURCE_TYPE_SELECTED_ONLY = "heatmap_mean_scores_by_source_type_selected_only.png"
FIGURE_OVERALL_BAND_RUN_FAMILY_SELECTED_ONLY = "overall_band_distribution_by_run_family_selected_only.png"

STATUS_TEXTURE_VOCAB: Tuple[str, ...] = (
    "preserved",
    "flattened",
    "exaggerated",
    "inconsistent",
    "uncertain",
    "missing",
    "other",
)
STATUS_LIGHTING_VOCAB: Tuple[str, ...] = (
    "consistent",
    "partially_shifted",
    "inconsistent",
    "uncertain",
    "missing",
    "other",
)
STATUS_ATTRIBUTE_VOCAB: Tuple[str, ...] = (
    "on_target",
    "near_target",
    "off_target",
    "uncertain",
    "missing",
    "other",
)


# -----------------------------------------------------------------------------
# LOGGING
# -----------------------------------------------------------------------------

def log_info(message: str) -> None:
    """Stampa messaggi informativi con formato uniforme."""
    print(f"[INFO] {message}")


def log_warning(message: str) -> None:
    """Stampa warning non bloccanti con formato uniforme."""
    print(f"[WARN] {message}")


# -----------------------------------------------------------------------------
# UTILITA GENERICHE
# -----------------------------------------------------------------------------

def to_project_relative_str(path_value: Path) -> str:
    """Converte path in stringa relativa al progetto quando possibile."""
    return str(cfg.to_project_relative(path_value, cfg.PROJECT_ROOT))


def read_csv_safe(path_value: Path) -> Optional[pd.DataFrame]:
    """Legge CSV in modo robusto restituendo None in caso di errore."""
    if not path_value.exists():
        log_warning(f"CSV non trovato: {path_value}")
        return None
    try:
        return pd.read_csv(path_value)
    except Exception as exc:
        log_warning(f"Errore lettura CSV: {path_value} | dettaglio={exc}")
        return None


def read_json_safe(path_value: Path) -> Optional[Any]:
    """Legge JSON in modo robusto restituendo None in caso di errore."""
    try:
        return json.loads(path_value.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def ensure_columns(df: pd.DataFrame, required: Sequence[str], context: str) -> bool:
    """Verifica presenza colonne richieste senza crash immediato."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        log_warning(f"Colonne mancanti in {context}: {missing}")
        return False
    return True


def normalize_bool_series(series: pd.Series) -> pd.Series:
    """Normalizza serie eterogenea in booleano."""
    def _to_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and not pd.isna(value):
            return bool(int(value))
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "1", "yes"}:
                return True
            if lowered in {"false", "0", "no"}:
                return False
        return False

    return series.map(_to_bool)


def sanitize_group_label(value: Any) -> str:
    """Converte un valore gruppo in etichetta testuale stabile."""
    if value is None:
        return "na"
    text = str(value).strip()
    return text if text else "na"


def get_score_mean_columns() -> List[str]:
    """Restituisce colonne score_mean J1-J6."""
    return [f"{criterion_id}_score_mean" for criterion_id in cfg.JUDGE_ACTIVE_CRITERIA]


def get_failure_count_columns() -> List[str]:
    """Restituisce colonne failure_true_count J1-J6."""
    return [f"{criterion_id}_failure_true_count" for criterion_id in cfg.JUDGE_ACTIVE_CRITERIA]


def add_group_labels_with_denominators(
    data: pd.DataFrame,
    group_col: str,
    context: str,
) -> pd.DataFrame:
    """
    Aggiunge etichette gruppo con denominatori validi/selezionati e nota campione ridotto.

    La funzione non converte NaN in zero per evitare letture fuorvianti.
    In presenza di NaN nei denominatori la figura viene considerata non producibile.
    """
    required = [group_col, "valid_items_count", "selected_items_count"]
    if not ensure_columns(data, required, context=f"{context}_labels"):
        return pd.DataFrame()

    out = data.copy()
    out[group_col] = out[group_col].map(sanitize_group_label)
    out["valid_items_count"] = pd.to_numeric(out["valid_items_count"], errors="coerce")
    out["selected_items_count"] = pd.to_numeric(out["selected_items_count"], errors="coerce")

    if out["valid_items_count"].isna().any() or out["selected_items_count"].isna().any():
        log_warning(
            f"Figura non producibile in {context}: denominatori valid/selected non numerici o mancanti."
        )
        return pd.DataFrame()

    out["valid_items_count"] = out["valid_items_count"].astype(int)
    out["selected_items_count"] = out["selected_items_count"].astype(int)

    min_valid = int(cfg.MIN_VALID_ITEMS_FOR_COMPARATIVE_PLOT)
    labels: List[str] = []
    for _, row in out.iterrows():
        valid = int(row["valid_items_count"])
        selected = int(row["selected_items_count"])
        reduced = " [campione ridotto]" if valid < min_valid else ""
        labels.append(f"{row[group_col]} [validi {valid} su selezionati {selected}]{reduced}")
    out["group_label"] = labels
    return out


def derive_subset_note(
    coverage_df: Optional[pd.DataFrame],
    audit_payload: Optional[Mapping[str, Any]],
) -> str:
    """Deriva una nota subset leggibile da coverage o audit."""
    if isinstance(audit_payload, dict):
        note = audit_payload.get("subset_note")
        if isinstance(note, str) and note.strip():
            return note.strip()

    if coverage_df is not None and not coverage_df.empty and "coverage_scope" in coverage_df.columns:
        global_rows = coverage_df[coverage_df["coverage_scope"].astype(str) == "global"]
        if not global_rows.empty and "subset_note" in global_rows.columns:
            value = str(global_rows.iloc[0]["subset_note"]).strip()
            if value and value.lower() != "nan":
                return value

    return "Run subset o completo non specificato nei metadati disponibili."


def is_subset_run_context(
    coverage_df: Optional[pd.DataFrame],
    audit_payload: Optional[Mapping[str, Any]],
) -> bool:
    """Determina se la run corrente e subset usando audit e fallback coverage."""
    if isinstance(audit_payload, Mapping) and "is_subset_run" in audit_payload:
        raw = audit_payload.get("is_subset_run")
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            lowered = raw.strip().lower()
            if lowered in {"true", "1", "yes"}:
                return True
            if lowered in {"false", "0", "no"}:
                return False

    if coverage_df is None or coverage_df.empty:
        return False
    if "coverage_scope" not in coverage_df.columns:
        return False

    global_rows = coverage_df[coverage_df["coverage_scope"].astype(str) == "global"]
    if global_rows.empty:
        return False

    selected = pd.to_numeric(global_rows["selected_count"], errors="coerce")
    available = pd.to_numeric(global_rows["available_count"], errors="coerce")
    if selected.isna().all() or available.isna().all():
        return False

    sel = float(selected.fillna(0).iloc[0])
    avail = float(available.fillna(0).iloc[0])
    return avail > 0 and sel < avail


def filter_selected_only_groups(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Filtra i gruppi con selected_items_count > 0 mantenendo ordine e colonne.
    """
    if "selected_items_count" not in summary_df.columns:
        return pd.DataFrame()
    out = summary_df.copy()
    out["selected_items_count"] = pd.to_numeric(out["selected_items_count"], errors="coerce")
    out = out[out["selected_items_count"] > 0].copy()
    return out.reset_index(drop=True)


def save_dataframe_csv(df: pd.DataFrame, path_value: Path) -> None:
    """Salva dataframe in CSV UTF-8."""
    df.to_csv(path_value, index=False, encoding="utf-8")


# -----------------------------------------------------------------------------
# INPUT/OUTPUT ROOTS
# -----------------------------------------------------------------------------

def resolve_aggregation_root(aggregation_root_override: Optional[str]) -> Path:
    """Risoluzione root aggregazione con fallback current legacy."""
    if aggregation_root_override:
        return Path(aggregation_root_override)

    if cfg.USE_SIMPLIFIED_JUDGE_LAYOUT:
        return cfg.get_judge_aggregations_current_root()

    return (
        cfg.JUDGE_AGGREGATIONS_ROOT
        / cfg.JUDGE_OUTPUT_VERSION
        / cfg.JUDGE_SYSTEM_VERSION
        / cfg.JUDGE_PROMPT_VERSION
        / cfg.JUDGE_RUBRIC_VERSION
    )


def resolve_visualization_output_roots(output_root_override: Optional[str]) -> Dict[str, Path]:
    """Prepara output root visualizzazioni con sottocartelle tables/figures."""
    if output_root_override:
        base_root = Path(output_root_override)
    else:
        cfg.ensure_judge_output_dirs()
        if cfg.USE_SIMPLIFIED_JUDGE_LAYOUT:
            base_root = cfg.get_judge_reports_current_root()
        else:
            base_root = (
                cfg.JUDGE_VISUALIZATIONS_ROOT
                / cfg.JUDGE_OUTPUT_VERSION
                / cfg.JUDGE_SYSTEM_VERSION
                / cfg.JUDGE_PROMPT_VERSION
                / cfg.JUDGE_RUBRIC_VERSION
            )

    tables_root = base_root / "tables"
    figures_root = base_root / "figures"

    base_root.mkdir(parents=True, exist_ok=True)
    tables_root.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)

    return {
        "base_root": base_root,
        "tables_root": tables_root,
        "figures_root": figures_root,
    }


def resolve_input_paths(aggregation_root: Path) -> Dict[str, Path]:
    """Costruisce mappa dei path input prodotti da 15c."""
    return {
        "items_csv": aggregation_root / AGG_ITEMS_CSV_FILENAME,
        "summary_run_family_csv": aggregation_root / AGG_SUMMARY_RUN_FAMILY_CSV,
        "summary_source_type_csv": aggregation_root / AGG_SUMMARY_SOURCE_TYPE_CSV,
        "coverage_summary_csv": aggregation_root / AGG_COVERAGE_SUMMARY_CSV,
        "presentation_table_csv": aggregation_root / AGG_PRESENTATION_TABLE_CSV,
        "aggregation_audit_json": aggregation_root / AGG_AUDIT_JSON_FILENAME,
    }


# -----------------------------------------------------------------------------
# COVERAGE FIGURE
# -----------------------------------------------------------------------------

def build_coverage_chart_dataframe(summary_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Costruisce dataframe coverage con componenti mutualmente interpretabili.

    Le componenti stacked principali sono:
    - available_not_selected
    - selected_not_present
    - present_invalid
    - present_valid

    I conteggi repair e semantic drift restano colonne dedicate sovrapposte a marker.
    """
    required = [
        group_col,
        "available_items_count",
        "selected_items_count",
        "present_items_count",
        "valid_items_count",
        "invalid_items_count",
        "repair_attempted_count",
        "repair_success_count",
        "semantic_drift_suspected_count",
    ]
    if not ensure_columns(summary_df, required, context=f"summary_{group_col}"):
        return pd.DataFrame()

    data = summary_df.copy()
    for col in required[1:]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].isna().any():
            log_warning(
                f"Coverage chart non producibile per {group_col}: valori mancanti/non numerici in colonna {col}."
            )
            return pd.DataFrame()

    data = add_group_labels_with_denominators(data, group_col=group_col, context=f"coverage_{group_col}")
    if data.empty:
        return pd.DataFrame()

    data = data.sort_values(group_col).reset_index(drop=True)

    data["available_not_selected"] = (data["available_items_count"] - data["selected_items_count"]).clip(lower=0)
    data["selected_not_present"] = (data["selected_items_count"] - data["present_items_count"]).clip(lower=0)
    data["present_invalid"] = data["invalid_items_count"].clip(lower=0)
    data["present_valid"] = data["valid_items_count"].clip(lower=0)

    return data


def plot_coverage_chart(
    coverage_df: pd.DataFrame,
    group_col: str,
    output_path: Path,
    subset_note: str,
) -> bool:
    """Produce grafico coverage stacked con marker diagnostici repair/drift."""
    if coverage_df.empty:
        log_warning(f"Coverage chart non prodotto per {group_col}: dataframe vuoto.")
        return False

    x = np.arange(len(coverage_df))
    labels = (
        coverage_df["group_label"].astype(str).tolist()
        if "group_label" in coverage_df.columns
        else coverage_df[group_col].astype(str).tolist()
    )

    layers = [
        ("available_not_selected", "available - selected", "#d0d7de"),
        ("selected_not_present", "selected - present", "#8da0cb"),
        ("present_invalid", "present invalid", "#fc8d62"),
        ("present_valid", "present valid", "#66c2a5"),
    ]

    plt.figure(figsize=(12, 6))
    bottom = np.zeros(len(coverage_df))
    for col, label, color in layers:
        values = coverage_df[col].to_numpy(dtype=float)
        plt.bar(x, values, bottom=bottom, label=label, color=color)
        bottom += values

    # Marker diagnostici non stacked per evitare letture fuorvianti.
    plt.plot(
        x,
        coverage_df["repair_attempted_count"].to_numpy(dtype=float),
        marker="o",
        linestyle="--",
        color="#1f78b4",
        label="repair attempted",
    )
    plt.plot(
        x,
        coverage_df["repair_success_count"].to_numpy(dtype=float),
        marker="s",
        linestyle="--",
        color="#33a02c",
        label="repair success",
    )
    plt.plot(
        x,
        coverage_df["semantic_drift_suspected_count"].to_numpy(dtype=float),
        marker="^",
        linestyle=":",
        color="#e31a1c",
        label="semantic drift suspected",
    )

    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel("item count")
    plt.title(f"Coverage diagnostico per {group_col}")
    plt.suptitle(subset_note, fontsize=10, y=0.98)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()
    return True


# -----------------------------------------------------------------------------
# HEATMAP FIGURES
# -----------------------------------------------------------------------------

def build_heatmap_dataframe(summary_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Costruisce matrice mean J1-J6 con etichette gruppo + denominatori."""
    required = [group_col, "valid_items_count", "selected_items_count"] + get_score_mean_columns()
    if not ensure_columns(summary_df, required, context=f"heatmap_{group_col}"):
        return pd.DataFrame()

    data = add_group_labels_with_denominators(summary_df, group_col=group_col, context=f"heatmap_{group_col}")
    if data.empty:
        return pd.DataFrame()

    for col in get_score_mean_columns():
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.sort_values(group_col).reset_index(drop=True)

    matrix = data[get_score_mean_columns()].copy()
    matrix.index = data["group_label"].astype(str).tolist()
    matrix.columns = [col.replace("_score_mean", "") for col in matrix.columns]
    return matrix


def plot_heatmap(
    heatmap_df: pd.DataFrame,
    output_path: Path,
    title: str,
    subset_note: str,
) -> bool:
    """Produce heatmap con annotazioni e gestione esplicita NaN."""
    if heatmap_df.empty:
        log_warning(f"Heatmap non prodotta: {title} | dataframe vuoto.")
        return False

    values = heatmap_df.to_numpy(dtype=float)
    if np.isnan(values).all():
        log_warning(f"Heatmap non prodotta: {title} | tutti i valori risultano mancanti (NaN).")
        return False
    masked = np.ma.masked_invalid(values)

    plt.figure(figsize=(10, max(4.5, 0.7 * len(heatmap_df.index))))
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#f0f0f0")

    img = plt.imshow(masked, aspect="auto", interpolation="nearest", cmap=cmap, vmin=1.0, vmax=5.0)
    plt.colorbar(img, label="mean score")

    plt.xticks(np.arange(len(heatmap_df.columns)), heatmap_df.columns, rotation=0)
    plt.yticks(np.arange(len(heatmap_df.index)), heatmap_df.index)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if np.isnan(value):
                text = "n/a"
                color = "#333333"
            else:
                text = f"{value:.2f}"
                color = "black" if value < 4.0 else "white"
            plt.text(j, i, text, ha="center", va="center", fontsize=9, color=color)

    plt.title(title)
    plt.suptitle(subset_note, fontsize=10, y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    return True


# -----------------------------------------------------------------------------
# DISTRIBUZIONE BAND E FAILURE
# -----------------------------------------------------------------------------

def build_overall_band_distribution_df(summary_run_family_df: pd.DataFrame) -> pd.DataFrame:
    """Costruisce dataframe conteggi overall_band per run_family."""
    required = ["run_family", "valid_items_count", "selected_items_count"] + [
        f"overall_band_count_{band}"
        for band in ["excellent", "good", "acceptable_with_issues", "not_professionally_credible"]
    ]
    if not ensure_columns(summary_run_family_df, required, context="overall_band_distribution"):
        return pd.DataFrame()

    data = add_group_labels_with_denominators(
        summary_run_family_df[required].copy(),
        group_col="run_family",
        context="overall_band_distribution",
    )
    if data.empty:
        return pd.DataFrame()

    for col in [
        "overall_band_count_excellent",
        "overall_band_count_good",
        "overall_band_count_acceptable_with_issues",
        "overall_band_count_not_professionally_credible",
    ]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].isna().any():
            log_warning(
                "Figura overall_band_distribution non producibile: conteggi band mancanti/non numerici."
            )
            return pd.DataFrame()

    return data.sort_values("run_family").reset_index(drop=True)


def plot_overall_band_distribution(
    data_df: pd.DataFrame,
    output_path: Path,
    subset_note: str,
) -> bool:
    """Produce stacked bar distribuzione overall_band per run_family."""
    if data_df.empty:
        log_warning("Figura overall_band_distribution non prodotta: dataframe vuoto.")
        return False

    labels = (
        data_df["group_label"].astype(str).tolist()
        if "group_label" in data_df.columns
        else data_df["run_family"].astype(str).tolist()
    )
    x = np.arange(len(labels))
    band_columns = [
        "overall_band_count_excellent",
        "overall_band_count_good",
        "overall_band_count_acceptable_with_issues",
        "overall_band_count_not_professionally_credible",
    ]
    band_labels = ["excellent", "good", "acceptable_with_issues", "not_professionally_credible"]
    colors = ["#1b9e77", "#66a61e", "#e6ab02", "#d95f02"]
    total_counts = data_df[band_columns].to_numpy(dtype=float).sum()
    if total_counts <= 0:
        log_warning("Figura overall_band_distribution non prodotta: nessun conteggio valido disponibile.")
        return False

    plt.figure(figsize=(12, 6))
    bottom = np.zeros(len(labels))
    for col, label, color in zip(band_columns, band_labels, colors):
        values = data_df[col].to_numpy(dtype=float)
        plt.bar(x, values, bottom=bottom, label=label, color=color)
        bottom += values

    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel("valid item count")
    plt.title("Distribuzione overall_band per run_family")
    plt.suptitle(subset_note, fontsize=10, y=0.98)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()
    return True


def build_failure_counts_df(summary_run_family_df: pd.DataFrame) -> pd.DataFrame:
    """Costruisce dataframe failure counts per run_family e criterio."""
    required = ["run_family", "valid_items_count", "selected_items_count"] + get_failure_count_columns()
    if not ensure_columns(summary_run_family_df, required, context="failure_counts"):
        return pd.DataFrame()

    data = add_group_labels_with_denominators(
        summary_run_family_df[required].copy(),
        group_col="run_family",
        context="failure_counts",
    )
    if data.empty:
        return pd.DataFrame()

    for col in get_failure_count_columns():
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].isna().any():
            log_warning("Figura failure_counts non producibile: conteggi failure mancanti/non numerici.")
            return pd.DataFrame()

    return data.sort_values("run_family").reset_index(drop=True)


def plot_failure_counts_by_run_family(
    data_df: pd.DataFrame,
    output_path: Path,
    subset_note: str,
) -> bool:
    """Produce stacked bar failure per run_family con segmenti J1-J6."""
    if data_df.empty:
        log_warning("Figura failure_counts non prodotta: dataframe vuoto.")
        return False

    labels = (
        data_df["group_label"].astype(str).tolist()
        if "group_label" in data_df.columns
        else data_df["run_family"].astype(str).tolist()
    )
    x = np.arange(len(labels))
    total_counts = data_df[get_failure_count_columns()].to_numpy(dtype=float).sum()

    plt.figure(figsize=(12, 6))
    bottom = np.zeros(len(labels))
    colors = ["#4e79a7", "#59a14f", "#9c755f", "#f28e2b", "#e15759", "#76b7b2"]

    for idx, criterion_id in enumerate(cfg.JUDGE_ACTIVE_CRITERIA):
        col = f"{criterion_id}_failure_true_count"
        values = data_df[col].to_numpy(dtype=float)
        plt.bar(x, values, bottom=bottom, label=criterion_id, color=colors[idx % len(colors)])
        bottom += values

    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel("failure true count")
    plt.title("Failure counts per criterio e run_family")
    plt.suptitle(subset_note, fontsize=10, y=0.98)
    if total_counts <= 0:
        plt.text(
            0.5,
            0.92,
            "No failures observed",
            transform=plt.gca().transAxes,
            ha="center",
            va="center",
            fontsize=11,
            color="#666666",
        )
    plt.legend(loc="upper right", fontsize=9, ncol=3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()
    return True


# -----------------------------------------------------------------------------
# STATUS DISTRIBUTION FIGURES (OPZIONALI)
# -----------------------------------------------------------------------------

def normalize_status_token(value: Any) -> Optional[str]:
    """Normalizza token status in lowercase o None se non disponibile."""
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


def build_status_distribution_dataframe(
    items_df: pd.DataFrame,
    group_col: str,
    status_col: str,
    allowed_statuses: Sequence[str],
) -> pd.DataFrame:
    """
    Costruisce una tabella conteggi status per gruppo usando solo item validi.

    Gli status assenti sono marcati come `missing`; valori fuori vocabolario
    sono ricondotti a `other` per mantenere robustezza retrocompatibile.
    """
    required = [group_col, status_col]
    if not ensure_columns(items_df, required, context=f"status_{status_col}_{group_col}"):
        return pd.DataFrame()

    data = items_df.copy()
    if "is_json_valid" in data.columns:
        data = data[normalize_bool_series(data["is_json_valid"])].copy()
    if data.empty:
        return pd.DataFrame()

    normalized_statuses = [str(token).strip().lower() for token in allowed_statuses]
    status_set = set(normalized_statuses)

    data[group_col] = data[group_col].map(sanitize_group_label)
    data[status_col] = data[status_col].map(normalize_status_token)
    data[status_col] = data[status_col].apply(lambda value: value if value in status_set else ("missing" if value is None else "other"))

    count_matrix = (
        data.groupby([group_col, status_col], dropna=False)
        .size()
        .unstack(fill_value=0)
    )
    for status in normalized_statuses:
        if status not in count_matrix.columns:
            count_matrix[status] = 0

    count_matrix = count_matrix[normalized_statuses].sort_index().reset_index()
    count_matrix["valid_items_count"] = count_matrix[normalized_statuses].sum(axis=1)
    count_matrix["group_label"] = count_matrix.apply(
        lambda row: f"{row[group_col]} [validi {int(row['valid_items_count'])}]",
        axis=1,
    )
    return count_matrix


def plot_status_distribution(
    status_df: pd.DataFrame,
    group_col: str,
    status_vocab: Sequence[str],
    output_path: Path,
    title: str,
    subset_note: str,
) -> bool:
    """Produce stacked bar chart degli status qualitativi per gruppo."""
    if status_df.empty:
        return False

    if not ensure_columns(status_df, [group_col, *status_vocab], context=f"plot_{title}"):
        return False

    labels = (
        status_df["group_label"].astype(str).tolist()
        if "group_label" in status_df.columns
        else status_df[group_col].astype(str).tolist()
    )
    x = np.arange(len(labels))
    palette = {
        "preserved": "#1b9e77",
        "flattened": "#d95f02",
        "exaggerated": "#7570b3",
        "inconsistent": "#e7298a",
        "uncertain": "#666666",
        "consistent": "#1b9e77",
        "partially_shifted": "#e6ab02",
        "on_target": "#1b9e77",
        "near_target": "#66a61e",
        "off_target": "#d95f02",
        "missing": "#bdbdbd",
        "other": "#969696",
    }

    plt.figure(figsize=(12, 6))
    bottom = np.zeros(len(labels))
    for status in status_vocab:
        values = pd.to_numeric(status_df[status], errors="coerce").fillna(0).to_numpy(dtype=float)
        plt.bar(
            x,
            values,
            bottom=bottom,
            label=status,
            color=palette.get(status, "#cccccc"),
        )
        bottom += values

    plt.xticks(x, labels, rotation=30, ha="right")
    plt.ylabel("valid item count")
    plt.title(title)
    plt.suptitle(subset_note, fontsize=10, y=0.98)
    plt.legend(loc="upper right", fontsize=9, ncol=3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=170)
    plt.close()
    return True


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Costruisce parser CLI per override input/output opzionali."""
    parser = argparse.ArgumentParser(description="Visualize aggregated judge outputs from 15c.")
    parser.add_argument(
        "--aggregation-root",
        type=str,
        default=None,
        help="Override opzionale della cartella output aggregazioni (15c).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Override opzionale della cartella output report/visualizzazioni.",
    )
    return parser


def main() -> None:
    """Entry point visualizzazione risultati judge."""
    args = build_arg_parser().parse_args()

    aggregation_root = resolve_aggregation_root(args.aggregation_root)
    output_roots = resolve_visualization_output_roots(args.output_root)
    input_paths = resolve_input_paths(aggregation_root)

    log_info(f"Aggregation root: {aggregation_root}")
    log_info(f"Visualization output root: {output_roots['base_root']}")

    df_items = read_csv_safe(input_paths["items_csv"])
    df_summary_run_family = read_csv_safe(input_paths["summary_run_family_csv"])
    df_summary_source_type = read_csv_safe(input_paths["summary_source_type_csv"])
    df_coverage = read_csv_safe(input_paths["coverage_summary_csv"])
    df_presentation = read_csv_safe(input_paths["presentation_table_csv"])
    aggregation_audit = read_json_safe(input_paths["aggregation_audit_json"])

    if df_items is None or df_summary_run_family is None or df_summary_source_type is None:
        raise FileNotFoundError(
            "Input aggregazione incompleto. "
            "Sono richiesti almeno judge_items_aggregated.csv, "
            "judge_summary_by_run_family.csv e judge_summary_by_source_type.csv."
        )

    for bool_col in ["is_json_valid", "was_repair_attempted", "was_repair_successful", "semantic_drift_suspected"]:
        if bool_col in df_items.columns:
            df_items[bool_col] = normalize_bool_series(df_items[bool_col])

    total_valid_items_for_visualization: Optional[int] = None
    if "valid_items_count" in df_summary_run_family.columns:
        valid_total = pd.to_numeric(df_summary_run_family["valid_items_count"], errors="coerce").fillna(0).sum()
        total_valid_items_for_visualization = int(valid_total)
        if float(valid_total) <= 0.0:
            log_warning(
                "Nessun item valido disponibile per plotting qualitativo. "
                "Verificare parse_status, schema_status e is_json_valid dei payload item-level."
            )

    items_present_count = int(len(df_items))
    items_valid_count = (
        total_valid_items_for_visualization
        if total_valid_items_for_visualization is not None
        else int(pd.to_numeric(df_items.get("is_json_valid"), errors="coerce").fillna(0).sum())
    )
    data_quality_status = (
        "no_valid_judge_items"
        if (
            total_valid_items_for_visualization is not None
            and int(total_valid_items_for_visualization) <= 0
        )
        else "has_valid_judge_items"
    )

    subset_note = derive_subset_note(df_coverage, aggregation_audit if isinstance(aggregation_audit, dict) else None)
    subset_run_detected = is_subset_run_context(
        df_coverage,
        aggregation_audit if isinstance(aggregation_audit, dict) else None,
    )
    selection_mode_detected: Optional[str] = None
    selection_source_detected: Optional[str] = None
    if isinstance(aggregation_audit, dict):
        raw_selection_mode = aggregation_audit.get("selection_mode")
        if isinstance(raw_selection_mode, str) and raw_selection_mode.strip():
            selection_mode_detected = raw_selection_mode.strip()
        raw_selection_source = aggregation_audit.get("selection_source")
        if isinstance(raw_selection_source, str) and raw_selection_source.strip():
            selection_source_detected = raw_selection_source.strip()
    subset_selected_only_enabled = bool(
        getattr(cfg, "VISUALIZE_SELECTED_GROUPS_ONLY_FOR_SUBSET", False)
    )
    produce_selected_only = subset_run_detected and subset_selected_only_enabled

    tables_root = output_roots["tables_root"]
    figures_root = output_roots["figures_root"]

    generated_files: List[str] = []
    artifact_entries: List[Dict[str, Any]] = []

    def register_artifact(
        artifact_name: str,
        path_value: Path,
        generated: bool,
        reason: Optional[str] = None,
        rows_count: Optional[int] = None,
    ) -> None:
        """Registra stato artefatto nel manifest finale in modo esplicito."""
        if generated:
            generated_files.append(str(path_value))
        artifact_kind = "other"
        if artifact_name.startswith("table_"):
            artifact_kind = "table"
        elif artifact_name.startswith("figure_"):
            artifact_kind = "figure"
        is_selected_only_artifact = "_selected_only" in artifact_name
        artifact_entries.append(
            {
                # Campi legacy mantenuti per compatibilita retroattiva.
                "artifact_name": artifact_name,
                "path": str(path_value),
                "path_relative": to_project_relative_str(path_value),
                "generated": bool(generated),
                "reason": reason,
                "rows_count": rows_count,
                # Campi strutturati per consumer nuovi.
                "artifact_key": artifact_name,
                "artifact_kind": artifact_kind,
                "generated_path": str(path_value) if generated else None,
                "relative_path": to_project_relative_str(path_value),
                "not_produced_reason": (None if generated else reason),
                "items_present_count": items_present_count,
                "items_valid_count": items_valid_count,
                "data_quality_status": data_quality_status,
                "selected_only": bool(is_selected_only_artifact),
            }
        )

    # -------------------------------------------------------------------------
    # TABELLE DI SUPPORTO
    # -------------------------------------------------------------------------

    coverage_table_path = tables_root / "coverage_summary.csv"
    if df_coverage is not None and not df_coverage.empty:
        save_dataframe_csv(df_coverage, coverage_table_path)
        register_artifact(
            "table_coverage_summary",
            coverage_table_path,
            generated=True,
            rows_count=int(len(df_coverage)),
        )
    else:
        register_artifact(
            "table_coverage_summary",
            coverage_table_path,
            generated=False,
            reason="coverage_summary_missing_or_empty",
            rows_count=(None if df_coverage is None else int(len(df_coverage))),
        )

    presentation_table_path = tables_root / "presentation_summary_table.csv"
    if df_presentation is not None and not df_presentation.empty:
        save_dataframe_csv(df_presentation, presentation_table_path)
        register_artifact(
            "table_presentation_summary",
            presentation_table_path,
            generated=True,
            rows_count=int(len(df_presentation)),
        )
    else:
        register_artifact(
            "table_presentation_summary",
            presentation_table_path,
            generated=False,
            reason="presentation_table_missing_or_empty",
            rows_count=(None if df_presentation is None else int(len(df_presentation))),
        )

    # -------------------------------------------------------------------------
    # COVERAGE CHARTS
    # -------------------------------------------------------------------------

    coverage_run_family_df = build_coverage_chart_dataframe(df_summary_run_family, "run_family")
    coverage_source_type_df = build_coverage_chart_dataframe(df_summary_source_type, "source_type")

    coverage_run_family_csv = tables_root / "coverage_by_run_family_data.csv"
    coverage_source_type_csv = tables_root / "coverage_by_source_type_data.csv"
    if not coverage_run_family_df.empty:
        save_dataframe_csv(coverage_run_family_df, coverage_run_family_csv)
        register_artifact(
            "table_coverage_by_run_family_data",
            coverage_run_family_csv,
            generated=True,
            rows_count=int(len(coverage_run_family_df)),
        )
    else:
        register_artifact(
            "table_coverage_by_run_family_data",
            coverage_run_family_csv,
            generated=False,
            reason="coverage_run_family_dataframe_empty_or_not_producible",
            rows_count=0,
        )
    if not coverage_source_type_df.empty:
        save_dataframe_csv(coverage_source_type_df, coverage_source_type_csv)
        register_artifact(
            "table_coverage_by_source_type_data",
            coverage_source_type_csv,
            generated=True,
            rows_count=int(len(coverage_source_type_df)),
        )
    else:
        register_artifact(
            "table_coverage_by_source_type_data",
            coverage_source_type_csv,
            generated=False,
            reason="coverage_source_type_dataframe_empty_or_not_producible",
            rows_count=0,
        )

    fig_cov_run_family = figures_root / FIGURE_COVERAGE_RUN_FAMILY
    generated_cov_run_family = plot_coverage_chart(
        coverage_run_family_df, "run_family", fig_cov_run_family, subset_note=subset_note
    )
    register_artifact(
        "figure_coverage_by_run_family",
        fig_cov_run_family,
        generated=generated_cov_run_family,
        reason=(None if generated_cov_run_family else "coverage_run_family_plot_not_producible"),
    )

    fig_cov_source_type = figures_root / FIGURE_COVERAGE_SOURCE_TYPE
    generated_cov_source_type = plot_coverage_chart(
        coverage_source_type_df, "source_type", fig_cov_source_type, subset_note=subset_note
    )
    register_artifact(
        "figure_coverage_by_source_type",
        fig_cov_source_type,
        generated=generated_cov_source_type,
        reason=(None if generated_cov_source_type else "coverage_source_type_plot_not_producible"),
    )

    # -------------------------------------------------------------------------
    # HEATMAP PRINCIPALI
    # -------------------------------------------------------------------------

    heatmap_run_family_df = build_heatmap_dataframe(df_summary_run_family, "run_family")
    heatmap_source_type_df = build_heatmap_dataframe(df_summary_source_type, "source_type")

    heatmap_run_family_csv = tables_root / "heatmap_mean_scores_by_run_family_data.csv"
    heatmap_source_type_csv = tables_root / "heatmap_mean_scores_by_source_type_data.csv"
    if not heatmap_run_family_df.empty:
        save_dataframe_csv(
            heatmap_run_family_df.reset_index().rename(columns={"index": "run_family_label"}),
            heatmap_run_family_csv,
        )
        register_artifact(
            "table_heatmap_by_run_family_data",
            heatmap_run_family_csv,
            generated=True,
            rows_count=int(len(heatmap_run_family_df)),
        )
    else:
        register_artifact(
            "table_heatmap_by_run_family_data",
            heatmap_run_family_csv,
            generated=False,
            reason="heatmap_run_family_dataframe_empty_or_not_producible",
            rows_count=0,
        )
    if not heatmap_source_type_df.empty:
        save_dataframe_csv(
            heatmap_source_type_df.reset_index().rename(columns={"index": "source_type_label"}),
            heatmap_source_type_csv,
        )
        register_artifact(
            "table_heatmap_by_source_type_data",
            heatmap_source_type_csv,
            generated=True,
            rows_count=int(len(heatmap_source_type_df)),
        )
    else:
        register_artifact(
            "table_heatmap_by_source_type_data",
            heatmap_source_type_csv,
            generated=False,
            reason="heatmap_source_type_dataframe_empty_or_not_producible",
            rows_count=0,
        )

    fig_heatmap_run_family = figures_root / FIGURE_HEATMAP_RUN_FAMILY
    generated_heatmap_run_family = plot_heatmap(
        heatmap_run_family_df,
        fig_heatmap_run_family,
        title="Heatmap mean scores J1-J6 per run_family",
        subset_note=subset_note,
    )
    register_artifact(
        "figure_heatmap_by_run_family",
        fig_heatmap_run_family,
        generated=generated_heatmap_run_family,
        reason=(None if generated_heatmap_run_family else "heatmap_run_family_not_producible"),
    )

    fig_heatmap_source_type = figures_root / FIGURE_HEATMAP_SOURCE_TYPE
    generated_heatmap_source_type = plot_heatmap(
        heatmap_source_type_df,
        fig_heatmap_source_type,
        title="Heatmap mean scores J1-J6 per source_type",
        subset_note=subset_note,
    )
    register_artifact(
        "figure_heatmap_by_source_type",
        fig_heatmap_source_type,
        generated=generated_heatmap_source_type,
        reason=(None if generated_heatmap_source_type else "heatmap_source_type_not_producible"),
    )

    # -------------------------------------------------------------------------
    # OVERALL BAND DISTRIBUTION
    # -------------------------------------------------------------------------

    overall_band_df = build_overall_band_distribution_df(df_summary_run_family)
    overall_band_csv = tables_root / "overall_band_distribution_by_run_family_data.csv"
    if not overall_band_df.empty:
        save_dataframe_csv(overall_band_df, overall_band_csv)
        register_artifact(
            "table_overall_band_distribution_data",
            overall_band_csv,
            generated=True,
            rows_count=int(len(overall_band_df)),
        )
    else:
        register_artifact(
            "table_overall_band_distribution_data",
            overall_band_csv,
            generated=False,
            reason="overall_band_distribution_dataframe_empty_or_not_producible",
            rows_count=0,
        )

    fig_overall_band = figures_root / FIGURE_OVERALL_BAND_RUN_FAMILY
    generated_overall_band = plot_overall_band_distribution(overall_band_df, fig_overall_band, subset_note=subset_note)
    register_artifact(
        "figure_overall_band_distribution_by_run_family",
        fig_overall_band,
        generated=generated_overall_band,
        reason=(None if generated_overall_band else "overall_band_distribution_plot_not_producible"),
    )

    # -------------------------------------------------------------------------
    # FAILURE COUNTS
    # -------------------------------------------------------------------------

    failure_counts_df = build_failure_counts_df(df_summary_run_family)
    failure_counts_csv = tables_root / "failure_counts_by_run_family_data.csv"
    if not failure_counts_df.empty:
        save_dataframe_csv(failure_counts_df, failure_counts_csv)
        register_artifact(
            "table_failure_counts_by_run_family_data",
            failure_counts_csv,
            generated=True,
            rows_count=int(len(failure_counts_df)),
        )
    else:
        register_artifact(
            "table_failure_counts_by_run_family_data",
            failure_counts_csv,
            generated=False,
            reason="failure_counts_dataframe_empty_or_not_producible",
            rows_count=0,
        )

    fig_failure = figures_root / FIGURE_FAILURE_RUN_FAMILY
    generated_failure = plot_failure_counts_by_run_family(failure_counts_df, fig_failure, subset_note=subset_note)
    register_artifact(
        "figure_failure_counts_by_run_family",
        fig_failure,
        generated=generated_failure,
        reason=(None if generated_failure else "failure_counts_plot_not_producible"),
    )

    # -------------------------------------------------------------------------
    # STATUS QUALITATIVI STRUTTURATI (TEXTURE/LIGHTING/ATTRIBUTE)
    # -------------------------------------------------------------------------

    structured_status_enabled = bool(
        getattr(cfg, "VISUALIZE_STRUCTURED_STATUS_DISTRIBUTIONS", True)
    )
    status_specs = [
        {
            "status_col": "texture_preservation_status",
            "status_vocab": STATUS_TEXTURE_VOCAB,
            "title_run_family": "Texture preservation status per run_family",
            "title_source_type": "Texture preservation status per source_type",
            "table_run_family_name": "table_texture_preservation_status_by_run_family_data",
            "table_source_type_name": "table_texture_preservation_status_by_source_type_data",
            "figure_run_family_name": "figure_texture_preservation_status_by_run_family",
            "figure_source_type_name": "figure_texture_preservation_status_by_source_type",
            "table_run_family_file": "texture_preservation_status_by_run_family_data.csv",
            "table_source_type_file": "texture_preservation_status_by_source_type_data.csv",
            "figure_run_family_file": FIGURE_TEXTURE_STATUS_RUN_FAMILY,
            "figure_source_type_file": FIGURE_TEXTURE_STATUS_SOURCE_TYPE,
        },
        {
            "status_col": "lighting_consistency_status",
            "status_vocab": STATUS_LIGHTING_VOCAB,
            "title_run_family": "Lighting consistency status per run_family",
            "title_source_type": "Lighting consistency status per source_type",
            "table_run_family_name": "table_lighting_consistency_status_by_run_family_data",
            "table_source_type_name": "table_lighting_consistency_status_by_source_type_data",
            "figure_run_family_name": "figure_lighting_consistency_status_by_run_family",
            "figure_source_type_name": "figure_lighting_consistency_status_by_source_type",
            "table_run_family_file": "lighting_consistency_status_by_run_family_data.csv",
            "table_source_type_file": "lighting_consistency_status_by_source_type_data.csv",
            "figure_run_family_file": FIGURE_LIGHTING_STATUS_RUN_FAMILY,
            "figure_source_type_file": FIGURE_LIGHTING_STATUS_SOURCE_TYPE,
        },
        {
            "status_col": "attribute_fidelity_status",
            "status_vocab": STATUS_ATTRIBUTE_VOCAB,
            "title_run_family": "Attribute fidelity status per run_family",
            "title_source_type": "Attribute fidelity status per source_type",
            "table_run_family_name": "table_attribute_fidelity_status_by_run_family_data",
            "table_source_type_name": "table_attribute_fidelity_status_by_source_type_data",
            "figure_run_family_name": "figure_attribute_fidelity_status_by_run_family",
            "figure_source_type_name": "figure_attribute_fidelity_status_by_source_type",
            "table_run_family_file": "attribute_fidelity_status_by_run_family_data.csv",
            "table_source_type_file": "attribute_fidelity_status_by_source_type_data.csv",
            "figure_run_family_file": FIGURE_ATTRIBUTE_STATUS_RUN_FAMILY,
            "figure_source_type_file": FIGURE_ATTRIBUTE_STATUS_SOURCE_TYPE,
        },
    ]

    for spec in status_specs:
        status_col = str(spec["status_col"])
        status_vocab = [str(token) for token in spec["status_vocab"]]
        status_disabled = not structured_status_enabled
        status_col_missing = status_col not in df_items.columns

        run_family_status_df = (
            pd.DataFrame()
            if status_disabled or status_col_missing
            else build_status_distribution_dataframe(
                df_items,
                group_col="run_family",
                status_col=status_col,
                allowed_statuses=status_vocab,
            )
        )
        source_type_status_df = (
            pd.DataFrame()
            if status_disabled or status_col_missing
            else build_status_distribution_dataframe(
                df_items,
                group_col="source_type",
                status_col=status_col,
                allowed_statuses=status_vocab,
            )
        )

        table_run_family_path = tables_root / str(spec["table_run_family_file"])
        table_source_type_path = tables_root / str(spec["table_source_type_file"])

        if not run_family_status_df.empty:
            save_dataframe_csv(run_family_status_df, table_run_family_path)
            register_artifact(
                str(spec["table_run_family_name"]),
                table_run_family_path,
                generated=True,
                rows_count=int(len(run_family_status_df)),
            )
        else:
            register_artifact(
                str(spec["table_run_family_name"]),
                table_run_family_path,
                generated=False,
                reason=(
                    "structured_status_distributions_disabled_by_config"
                    if status_disabled
                    else (
                        f"{status_col}_column_missing"
                        if status_col_missing
                        else f"{status_col}_run_family_dataframe_empty_or_not_producible"
                    )
                ),
                rows_count=0,
            )

        if not source_type_status_df.empty:
            save_dataframe_csv(source_type_status_df, table_source_type_path)
            register_artifact(
                str(spec["table_source_type_name"]),
                table_source_type_path,
                generated=True,
                rows_count=int(len(source_type_status_df)),
            )
        else:
            register_artifact(
                str(spec["table_source_type_name"]),
                table_source_type_path,
                generated=False,
                reason=(
                    "structured_status_distributions_disabled_by_config"
                    if status_disabled
                    else (
                        f"{status_col}_column_missing"
                        if status_col_missing
                        else f"{status_col}_source_type_dataframe_empty_or_not_producible"
                    )
                ),
                rows_count=0,
            )

        figure_run_family_path = figures_root / str(spec["figure_run_family_file"])
        generated_status_run_family = (
            plot_status_distribution(
                run_family_status_df,
                group_col="run_family",
                status_vocab=status_vocab,
                output_path=figure_run_family_path,
                title=str(spec["title_run_family"]),
                subset_note=subset_note,
            )
            if not run_family_status_df.empty
            else False
        )
        register_artifact(
            str(spec["figure_run_family_name"]),
            figure_run_family_path,
            generated=generated_status_run_family,
            reason=(
                None
                if generated_status_run_family
                else (
                    "structured_status_distributions_disabled_by_config"
                    if status_disabled
                    else (
                        f"{status_col}_column_missing"
                        if status_col_missing
                        else f"{status_col}_run_family_plot_not_producible"
                    )
                )
            ),
        )

        figure_source_type_path = figures_root / str(spec["figure_source_type_file"])
        generated_status_source_type = (
            plot_status_distribution(
                source_type_status_df,
                group_col="source_type",
                status_vocab=status_vocab,
                output_path=figure_source_type_path,
                title=str(spec["title_source_type"]),
                subset_note=subset_note,
            )
            if not source_type_status_df.empty
            else False
        )
        register_artifact(
            str(spec["figure_source_type_name"]),
            figure_source_type_path,
            generated=generated_status_source_type,
            reason=(
                None
                if generated_status_source_type
                else (
                    "structured_status_distributions_disabled_by_config"
                    if status_disabled
                    else (
                        f"{status_col}_column_missing"
                        if status_col_missing
                        else f"{status_col}_source_type_plot_not_producible"
                    )
                )
            ),
        )

    # -------------------------------------------------------------------------
    # SUBSET-FOCUSED FIGURES (OPZIONALI, SENZA SOSTITUIRE LE GLOBALI)
    # -------------------------------------------------------------------------

    summary_run_family_selected_only = filter_selected_only_groups(df_summary_run_family)
    summary_source_type_selected_only = filter_selected_only_groups(df_summary_source_type)

    selected_only_coverage_run_family = build_coverage_chart_dataframe(
        summary_run_family_selected_only,
        "run_family",
    )
    selected_only_coverage_source_type = build_coverage_chart_dataframe(
        summary_source_type_selected_only,
        "source_type",
    )
    selected_only_heatmap_run_family = build_heatmap_dataframe(
        summary_run_family_selected_only,
        "run_family",
    )
    selected_only_heatmap_source_type = build_heatmap_dataframe(
        summary_source_type_selected_only,
        "source_type",
    )
    selected_only_overall_band = build_overall_band_distribution_df(summary_run_family_selected_only)

    selected_only_reason = None
    if not produce_selected_only:
        selected_only_reason = "selected_only_disabled_or_not_subset"
    elif summary_run_family_selected_only.empty and summary_source_type_selected_only.empty:
        selected_only_reason = "selected_only_groups_absent"

    selected_cov_run_family_csv = tables_root / "coverage_by_run_family_selected_only_data.csv"
    selected_cov_source_type_csv = tables_root / "coverage_by_source_type_selected_only_data.csv"
    selected_heatmap_run_family_csv = tables_root / "heatmap_mean_scores_by_run_family_selected_only_data.csv"
    selected_heatmap_source_type_csv = tables_root / "heatmap_mean_scores_by_source_type_selected_only_data.csv"
    selected_overall_band_csv = tables_root / "overall_band_distribution_by_run_family_selected_only_data.csv"

    if produce_selected_only and not selected_only_coverage_run_family.empty:
        save_dataframe_csv(selected_only_coverage_run_family, selected_cov_run_family_csv)
        register_artifact(
            "table_coverage_by_run_family_selected_only_data",
            selected_cov_run_family_csv,
            generated=True,
            rows_count=int(len(selected_only_coverage_run_family)),
        )
    else:
        register_artifact(
            "table_coverage_by_run_family_selected_only_data",
            selected_cov_run_family_csv,
            generated=False,
            reason=selected_only_reason or "coverage_run_family_selected_only_not_producible",
            rows_count=(0 if selected_only_coverage_run_family.empty else int(len(selected_only_coverage_run_family))),
        )

    if produce_selected_only and not selected_only_coverage_source_type.empty:
        save_dataframe_csv(selected_only_coverage_source_type, selected_cov_source_type_csv)
        register_artifact(
            "table_coverage_by_source_type_selected_only_data",
            selected_cov_source_type_csv,
            generated=True,
            rows_count=int(len(selected_only_coverage_source_type)),
        )
    else:
        register_artifact(
            "table_coverage_by_source_type_selected_only_data",
            selected_cov_source_type_csv,
            generated=False,
            reason=selected_only_reason or "coverage_source_type_selected_only_not_producible",
            rows_count=(0 if selected_only_coverage_source_type.empty else int(len(selected_only_coverage_source_type))),
        )

    if produce_selected_only and not selected_only_heatmap_run_family.empty:
        save_dataframe_csv(
            selected_only_heatmap_run_family.reset_index().rename(columns={"index": "run_family_label"}),
            selected_heatmap_run_family_csv,
        )
        register_artifact(
            "table_heatmap_by_run_family_selected_only_data",
            selected_heatmap_run_family_csv,
            generated=True,
            rows_count=int(len(selected_only_heatmap_run_family)),
        )
    else:
        register_artifact(
            "table_heatmap_by_run_family_selected_only_data",
            selected_heatmap_run_family_csv,
            generated=False,
            reason=selected_only_reason or "heatmap_run_family_selected_only_not_producible",
            rows_count=(0 if selected_only_heatmap_run_family.empty else int(len(selected_only_heatmap_run_family))),
        )

    if produce_selected_only and not selected_only_heatmap_source_type.empty:
        save_dataframe_csv(
            selected_only_heatmap_source_type.reset_index().rename(columns={"index": "source_type_label"}),
            selected_heatmap_source_type_csv,
        )
        register_artifact(
            "table_heatmap_by_source_type_selected_only_data",
            selected_heatmap_source_type_csv,
            generated=True,
            rows_count=int(len(selected_only_heatmap_source_type)),
        )
    else:
        register_artifact(
            "table_heatmap_by_source_type_selected_only_data",
            selected_heatmap_source_type_csv,
            generated=False,
            reason=selected_only_reason or "heatmap_source_type_selected_only_not_producible",
            rows_count=(0 if selected_only_heatmap_source_type.empty else int(len(selected_only_heatmap_source_type))),
        )

    if produce_selected_only and not selected_only_overall_band.empty:
        save_dataframe_csv(selected_only_overall_band, selected_overall_band_csv)
        register_artifact(
            "table_overall_band_distribution_selected_only_data",
            selected_overall_band_csv,
            generated=True,
            rows_count=int(len(selected_only_overall_band)),
        )
    else:
        register_artifact(
            "table_overall_band_distribution_selected_only_data",
            selected_overall_band_csv,
            generated=False,
            reason=selected_only_reason or "overall_band_selected_only_not_producible",
            rows_count=(0 if selected_only_overall_band.empty else int(len(selected_only_overall_band))),
        )

    fig_cov_run_family_selected_only = figures_root / FIGURE_COVERAGE_RUN_FAMILY_SELECTED_ONLY
    generated_cov_run_family_selected_only = (
        plot_coverage_chart(
            selected_only_coverage_run_family,
            "run_family",
            fig_cov_run_family_selected_only,
            subset_note=subset_note,
        )
        if produce_selected_only
        else False
    )
    register_artifact(
        "figure_coverage_by_run_family_selected_only",
        fig_cov_run_family_selected_only,
        generated=generated_cov_run_family_selected_only,
        reason=(
            None
            if generated_cov_run_family_selected_only
            else (selected_only_reason or "coverage_run_family_selected_only_plot_not_producible")
        ),
    )

    fig_cov_source_type_selected_only = figures_root / FIGURE_COVERAGE_SOURCE_TYPE_SELECTED_ONLY
    generated_cov_source_type_selected_only = (
        plot_coverage_chart(
            selected_only_coverage_source_type,
            "source_type",
            fig_cov_source_type_selected_only,
            subset_note=subset_note,
        )
        if produce_selected_only
        else False
    )
    register_artifact(
        "figure_coverage_by_source_type_selected_only",
        fig_cov_source_type_selected_only,
        generated=generated_cov_source_type_selected_only,
        reason=(
            None
            if generated_cov_source_type_selected_only
            else (selected_only_reason or "coverage_source_type_selected_only_plot_not_producible")
        ),
    )

    fig_heatmap_run_family_selected_only = figures_root / FIGURE_HEATMAP_RUN_FAMILY_SELECTED_ONLY
    generated_heatmap_run_family_selected_only = (
        plot_heatmap(
            selected_only_heatmap_run_family,
            fig_heatmap_run_family_selected_only,
            title="Heatmap mean scores J1-J6 per run_family (selected only)",
            subset_note=subset_note,
        )
        if produce_selected_only
        else False
    )
    register_artifact(
        "figure_heatmap_by_run_family_selected_only",
        fig_heatmap_run_family_selected_only,
        generated=generated_heatmap_run_family_selected_only,
        reason=(
            None
            if generated_heatmap_run_family_selected_only
            else (selected_only_reason or "heatmap_run_family_selected_only_not_producible")
        ),
    )

    fig_heatmap_source_type_selected_only = figures_root / FIGURE_HEATMAP_SOURCE_TYPE_SELECTED_ONLY
    generated_heatmap_source_type_selected_only = (
        plot_heatmap(
            selected_only_heatmap_source_type,
            fig_heatmap_source_type_selected_only,
            title="Heatmap mean scores J1-J6 per source_type (selected only)",
            subset_note=subset_note,
        )
        if produce_selected_only
        else False
    )
    register_artifact(
        "figure_heatmap_by_source_type_selected_only",
        fig_heatmap_source_type_selected_only,
        generated=generated_heatmap_source_type_selected_only,
        reason=(
            None
            if generated_heatmap_source_type_selected_only
            else (selected_only_reason or "heatmap_source_type_selected_only_not_producible")
        ),
    )

    fig_overall_band_selected_only = figures_root / FIGURE_OVERALL_BAND_RUN_FAMILY_SELECTED_ONLY
    generated_overall_band_selected_only = (
        plot_overall_band_distribution(
            selected_only_overall_band,
            fig_overall_band_selected_only,
            subset_note=subset_note,
        )
        if produce_selected_only
        else False
    )
    register_artifact(
        "figure_overall_band_distribution_by_run_family_selected_only",
        fig_overall_band_selected_only,
        generated=generated_overall_band_selected_only,
        reason=(
            None
            if generated_overall_band_selected_only
            else (selected_only_reason or "overall_band_selected_only_plot_not_producible")
        ),
    )

    # -------------------------------------------------------------------------
    # MANIFEST VISUALIZZAZIONI
    # -------------------------------------------------------------------------

    artifact_tables_index: Dict[str, Dict[str, Any]] = {}
    artifact_figures_index: Dict[str, Dict[str, Any]] = {}
    for artifact_entry in artifact_entries:
        artifact_key = str(artifact_entry.get("artifact_key") or "")
        artifact_kind = str(artifact_entry.get("artifact_kind") or "other")
        compact_entry = {
            "produced": bool(artifact_entry.get("generated", False)),
            "generated_path": artifact_entry.get("generated_path"),
            "relative_path": artifact_entry.get("relative_path"),
            "not_produced_reason": artifact_entry.get("not_produced_reason"),
            "rows_count": artifact_entry.get("rows_count"),
            "items_present_count": artifact_entry.get("items_present_count"),
            "items_valid_count": artifact_entry.get("items_valid_count"),
            "data_quality_status": artifact_entry.get("data_quality_status"),
            "selected_only": bool(artifact_entry.get("selected_only", False)),
        }
        if not artifact_key:
            continue
        if artifact_kind == "table":
            artifact_tables_index[artifact_key] = compact_entry
        elif artifact_kind == "figure":
            artifact_figures_index[artifact_key] = compact_entry

    visualization_manifest = {
        "judge_output_version_target": cfg.TARGET_JUDGE_OUTPUT_VERSION,
        "judge_system_version": cfg.JUDGE_SYSTEM_VERSION,
        "judge_prompt_version": cfg.JUDGE_PROMPT_VERSION,
        "judge_rubric_version": cfg.JUDGE_RUBRIC_VERSION,
        "active_criteria": list(cfg.JUDGE_ACTIVE_CRITERIA),
        "aggregation_root": str(aggregation_root),
        "aggregation_root_relative": to_project_relative_str(aggregation_root),
        "visualization_output_root": str(output_roots["base_root"]),
        "visualization_output_root_relative": to_project_relative_str(output_roots["base_root"]),
        "input_files": {key: str(path_value) for key, path_value in input_paths.items()},
        "subset_note": subset_note,
        "is_subset_run": bool(subset_run_detected),
        "is_subset_run_detected": bool(subset_run_detected),
        "selection_mode": selection_mode_detected,
        "selection_source": selection_source_detected,
        "items_present_count": items_present_count,
        "items_valid_count": items_valid_count,
        "data_quality_status": data_quality_status,
        "data_quality_summary": {
            "items_present_count": items_present_count,
            "items_valid_count": items_valid_count,
            "data_quality_status": data_quality_status,
        },
        "visualize_selected_groups_only_for_subset": bool(subset_selected_only_enabled),
        "visualize_structured_status_distributions": bool(structured_status_enabled),
        "selected_only_artifacts_requested": bool(produce_selected_only),
        "min_valid_items_for_comparative_plot": int(cfg.MIN_VALID_ITEMS_FOR_COMPARATIVE_PLOT),
        "generated_files": generated_files,
        "generated_count": len(generated_files),
        "artifacts": artifact_entries,
        "tables": artifact_tables_index,
        "figures": artifact_figures_index,
        "note": (
            "Le figure sono orientate a confronto rubric-based con logica subset esplicita. "
            "I gruppi con campione ridotto restano visibili e segnalati."
        ),
    }

    manifest_path = output_roots["base_root"] / "visualization_manifest.json"
    manifest_path.write_text(json.dumps(visualization_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    log_info("Visualizzazioni completate.")
    log_info(subset_note)
    log_info(f"Manifest visualizzazioni: {manifest_path}")


if __name__ == "__main__":
    main()
