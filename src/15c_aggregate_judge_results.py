"""
Aggregazione rigorosa dei risultati per-item del judge Qwen3-VL.

Obiettivo
- Leggere i file per-item prodotti dal runner 15b.
- Normalizzare i campi principali e i criteri J1-J6 in formato tabellare.
- Produrre output aggregati quantitativi e qualitativi con logica subset esplicita.

Nota metodologica
- Il modulo non interpreta un subset volontario come errore di copertura.
- Il modulo distingue sempre disponibile, selezionato, presente, processato e valido.
- Il modulo non costruisce score finale composito opaco.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import Qwen3VL_judge_config as cfg


# -----------------------------------------------------------------------------
# COSTANTI LOCALI
# -----------------------------------------------------------------------------

RUN_MANIFEST_FILENAME = "run_manifest.json"
RUN_SUMMARY_FILENAME = "run_summary.json"
RUN_ITEMS_INDEX_FILENAME = "run_items_index.csv"
RUNNER_ITEM_FINAL_JSON_FILENAME = "judge_item_output.json"

# Nomi file output aggregazione.
AGG_ITEMS_STEM = "judge_items_aggregated"
AGG_SUMMARY_RUN_FAMILY_STEM = "judge_summary_by_run_family"
AGG_SUMMARY_SOURCE_TYPE_STEM = "judge_summary_by_source_type"
AGG_SUMMARY_SCENE_ID_STEM = "judge_summary_by_scene_id"
AGG_SUMMARY_SCENE_RUN_FAMILY_STEM = "judge_summary_by_scene_id_run_family"
AGG_COVERAGE_SUMMARY_STEM = "judge_coverage_summary"
AGG_PRESENTATION_TABLE_STEM = "judge_presentation_table"

# Layout legacy storico.
LEGACY_RUNNER_OUTPUT_SUBDIRNAME = "runner_outputs"
LEGACY_RUNNER_ITEMS_SUBDIRNAME = "items"
LEGACY_RUNNER_SUMMARIES_SUBDIRNAME = "summaries"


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

def safe_read_json(path_value: Path) -> Optional[Any]:
    """Legge JSON in modo robusto restituendo None in caso di errore."""
    try:
        return json.loads(path_value.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def write_json(path_value: Path, payload: Any, compact: bool = False) -> None:
    """Scrive JSON in formato compatto o leggibile."""
    if compact:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=2)
    path_value.write_text(text, encoding="utf-8")


def write_csv(path_value: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    """Scrive CSV UTF-8 con ordine colonne stabile."""
    with path_value.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


def safe_read_csv_rows(path_value: Path) -> List[Dict[str, Any]]:
    """Legge CSV in lista di dict con fallback vuoto."""
    if not path_value.exists():
        return []
    try:
        with path_value.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def to_project_relative_str(path_value: Path) -> str:
    """Converte path in stringa relativa al progetto quando possibile."""
    return str(cfg.to_project_relative(path_value, cfg.PROJECT_ROOT))


def resolve_path_from_string(path_string: Optional[str]) -> Optional[Path]:
    """Risolve un path serializzato in assoluto, relativo al progetto se necessario."""
    if path_string is None:
        return None
    candidate = Path(str(path_string))
    if candidate.is_absolute():
        return candidate
    return cfg.PROJECT_ROOT / candidate


def normalize_string(value: Any) -> Optional[str]:
    """Normalizza valori testuali in stringa pulita o None."""
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    cleaned = value.strip()
    return cleaned or None


def to_bool_if_possible(value: Any) -> Optional[bool]:
    """Converte un valore in bool quando possibile."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return None


def to_float_if_possible(value: Any) -> Optional[float]:
    """Converte un valore in float quando possibile."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


def normalize_string_list(value: Any) -> List[str]:
    """Converte un valore in lista di stringhe non vuote."""
    if not isinstance(value, list):
        return []
    out: List[str] = []
    for entry in value:
        text = normalize_string(entry)
        if text:
            out.append(text)
    return out


def safe_ratio(numerator: int, denominator: int) -> Optional[float]:
    """Calcola un rapporto con fallback None su denominatore nullo."""
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    """Calcola media o None se la sequenza e vuota."""
    if not values:
        return None
    return float(statistics.mean(values))


def std_or_none(values: Sequence[float]) -> Optional[float]:
    """Calcola deviazione standard campionaria o 0.0 su singolo valore."""
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    try:
        return float(statistics.stdev(values))
    except statistics.StatisticsError:
        return None


def mode_or_none(values: Sequence[str]) -> Optional[str]:
    """Restituisce la moda lessicale stabile in caso di pareggio."""
    if not values:
        return None
    counts: Dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    max_count = max(counts.values())
    candidates = sorted([key for key, count in counts.items() if count == max_count])
    return candidates[0] if candidates else None


def compute_fieldnames(rows: Sequence[Mapping[str, Any]], preferred: Sequence[str]) -> List[str]:
    """Determina ordine colonne CSV in modo stabile e leggibile."""
    existing = set()
    for row in rows:
        existing.update(row.keys())

    ordered = [name for name in preferred if name in existing]
    remaining = sorted(existing - set(ordered))
    return ordered + remaining


# -----------------------------------------------------------------------------
# DISCOVERY INPUT RUN
# -----------------------------------------------------------------------------

def get_legacy_runner_base_root() -> Path:
    """Restituisce la root legacy runner versionata."""
    return (
        cfg.JUDGE_RESULTS_ROOT
        / LEGACY_RUNNER_OUTPUT_SUBDIRNAME
        / cfg.JUDGE_OUTPUT_VERSION
        / cfg.JUDGE_SYSTEM_VERSION
        / cfg.JUDGE_PROMPT_VERSION
        / cfg.JUDGE_RUBRIC_VERSION
    )


def resolve_latest_run_root() -> Optional[Path]:
    """
    Risolve la run root piu recente preferendo il layout semplificato.
    """
    if cfg.USE_SIMPLIFIED_JUDGE_LAYOUT and cfg.JUDGE_RUNS_ROOT.exists():
        runs = [p for p in cfg.JUDGE_RUNS_ROOT.iterdir() if p.is_dir() and p.name.startswith("run_")]
        if runs:
            return sorted(runs)[-1]

    if cfg.KEEP_LEGACY_LAYOUT_READ_COMPATIBILITY:
        legacy_base = get_legacy_runner_base_root()
        if legacy_base.exists():
            run_dirs = [p for p in legacy_base.iterdir() if p.is_dir() and p.name.startswith("run_")]
            if run_dirs:
                return sorted(run_dirs)[-1]
            # Compatibilita con layout legacy senza cartella run dedicata.
            if (legacy_base / LEGACY_RUNNER_ITEMS_SUBDIRNAME).exists():
                return legacy_base

    return None


def resolve_run_paths(run_root: Path) -> Dict[str, Path]:
    """Costruisce la mappa path principali run-level."""
    return {
        "run_root": run_root,
        "run_manifest": run_root / RUN_MANIFEST_FILENAME,
        "run_summary": run_root / RUN_SUMMARY_FILENAME,
        "run_items_index": run_root / RUN_ITEMS_INDEX_FILENAME,
        "items_root": run_root / "items",
        "legacy_items_root": run_root / LEGACY_RUNNER_ITEMS_SUBDIRNAME,
        "legacy_summaries_root": run_root / LEGACY_RUNNER_SUMMARIES_SUBDIRNAME,
    }


def resolve_items_root(paths: Mapping[str, Path]) -> Path:
    """Risoluzione robusta della cartella items per run corrente."""
    if paths["items_root"].exists():
        return paths["items_root"]
    if paths["legacy_items_root"].exists():
        return paths["legacy_items_root"]
    return paths["items_root"]


def find_item_output_files(items_root: Path) -> List[Path]:
    """Trova i file finali per-item con fallback robusto."""
    if not items_root.exists():
        return []
    canonical = sorted(items_root.rglob(RUNNER_ITEM_FINAL_JSON_FILENAME))
    if canonical:
        return canonical
    fallback = sorted(items_root.rglob("*.json"))
    if fallback:
        log_warning(
            "File per-item canonici non trovati; attivato fallback su JSON generici in "
            f"{items_root}"
        )
    return fallback


def prepare_aggregation_output_root(output_override: Optional[str]) -> Path:
    """Prepara output root aggregazione con supporto current/release."""
    if output_override:
        root = Path(output_override)
        root.mkdir(parents=True, exist_ok=True)
        return root

    cfg.ensure_judge_output_dirs()
    if cfg.USE_SIMPLIFIED_JUDGE_LAYOUT:
        root = cfg.get_judge_aggregations_current_root()
    else:
        root = (
            cfg.JUDGE_AGGREGATIONS_ROOT
            / cfg.JUDGE_OUTPUT_VERSION
            / cfg.JUDGE_SYSTEM_VERSION
            / cfg.JUDGE_PROMPT_VERSION
            / cfg.JUDGE_RUBRIC_VERSION
        )
    root.mkdir(parents=True, exist_ok=True)
    return root


# -----------------------------------------------------------------------------
# LETTURA PAYLOAD E FLATTEN
# -----------------------------------------------------------------------------

def build_criteria_map(criteria_value: Any) -> Dict[str, Dict[str, Any]]:
    """Converte lista criteria in mappa criterion_id -> payload criterio."""
    out: Dict[str, Dict[str, Any]] = {}
    if not isinstance(criteria_value, list):
        return out
    for entry in criteria_value:
        if not isinstance(entry, dict):
            continue
        criterion_id = normalize_string(entry.get("criterion_id"))
        if not criterion_id:
            continue
        out[criterion_id] = entry
    return out


def infer_schema_status(payload: Mapping[str, Any]) -> str:
    """Inferisce schema_status per payload legacy privo del campo."""
    status = normalize_string(payload.get("schema_status"))
    if status:
        return status
    if bool(to_bool_if_possible(payload.get("is_json_valid"))):
        return "schema_valid"
    return "schema_invalid"


def infer_parse_status(payload: Mapping[str, Any]) -> str:
    """Inferisce parse_status per payload legacy privo del campo."""
    status = normalize_string(payload.get("parse_status"))
    if status:
        return status
    if bool(to_bool_if_possible(payload.get("is_json_valid"))):
        return "legacy_valid_status_unknown"
    return "legacy_invalid_status_unknown"


def flatten_item_row(
    item_payload: Mapping[str, Any],
    run_manifest_payload: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Appiattisce payload item-level in una riga tabellare estesa."""
    criteria_map = build_criteria_map(item_payload.get("criteria"))

    selection_mode = item_payload.get("selection_mode")
    selection_source = item_payload.get("selection_source")
    is_subset_run = item_payload.get("is_subset_run")
    subset_reason = item_payload.get("subset_reason")

    if run_manifest_payload:
        selection_mode = selection_mode or run_manifest_payload.get("selection_mode")
        selection_source = selection_source or run_manifest_payload.get("selection_source")
        if is_subset_run is None:
            is_subset_run = run_manifest_payload.get("is_subset_run")
        subset_reason = subset_reason or run_manifest_payload.get("subset_reason")

    row: Dict[str, Any] = {
        "item_id": item_payload.get("item_id"),
        "short_item_id": item_payload.get("short_item_id"),
        "selection_order": item_payload.get("selection_order"),
        "scene_id": item_payload.get("scene_id"),
        "sample_id": item_payload.get("sample_id"),
        "run_family": item_payload.get("run_family"),
        "run_id": item_payload.get("run_id"),
        "mode": item_payload.get("mode"),
        "source_type": item_payload.get("source_type"),
        "model_id": item_payload.get("model_id"),
        "instruction_text": item_payload.get("instruction_text"),
        "instruction_source": item_payload.get("instruction_source"),
        "instruction_reliability": item_payload.get("instruction_reliability"),
        "task_type": item_payload.get("task_type"),
        "target_object": item_payload.get("target_object"),
        "target_attribute": item_payload.get("target_attribute"),
        "target_attribute_type": item_payload.get("target_attribute_type"),
        "target_attribute_value": item_payload.get("target_attribute_value"),
        "target_color_name": item_payload.get("target_color_name"),
        "target_color_rgb": item_payload.get("target_color_rgb"),
        "edit_protocol_type": item_payload.get("edit_protocol_type"),
        "external_mask_usage_mode": item_payload.get("external_mask_usage_mode"),
        "mask_usage_semantics_source": item_payload.get("mask_usage_semantics_source"),
        "use_mask": to_bool_if_possible(item_payload.get("use_mask")),
        "input_fidelity": item_payload.get("input_fidelity"),
        "judge_output_version": item_payload.get("judge_output_version"),
        "judge_system_version": item_payload.get("judge_system_version"),
        "judge_prompt_version": item_payload.get("judge_prompt_version"),
        "judge_rubric_version": item_payload.get("judge_rubric_version"),
        "parse_status": infer_parse_status(item_payload),
        "schema_status": infer_schema_status(item_payload),
        "is_json_valid": to_bool_if_possible(item_payload.get("is_json_valid")),
        "was_repair_attempted": to_bool_if_possible(item_payload.get("was_repair_attempted")),
        "was_repair_successful": to_bool_if_possible(item_payload.get("was_repair_successful")),
        "semantic_drift_suspected": to_bool_if_possible(item_payload.get("semantic_drift_suspected")),
        "timestamp": item_payload.get("timestamp"),
        "relative_original_path": item_payload.get("relative_original_path"),
        "relative_generated_path": item_payload.get("relative_generated_path"),
        "original_image_path": item_payload.get("original_image_path"),
        "generated_image_path": item_payload.get("generated_image_path"),
        "overall_band": item_payload.get("overall_band"),
        "executive_summary": item_payload.get("executive_summary"),
        "presentation_reason": item_payload.get("presentation_reason"),
        "recommended_use": item_payload.get("recommended_use"),
        "main_strengths": " | ".join(normalize_string_list(item_payload.get("main_strengths"))),
        "main_weaknesses": " | ".join(normalize_string_list(item_payload.get("main_weaknesses"))),
        "critical_failures": " | ".join(normalize_string_list(item_payload.get("critical_failures"))),
        "global_notes": item_payload.get("global_notes"),
        "selection_mode": selection_mode,
        "selection_source": selection_source,
        "is_subset_run": to_bool_if_possible(is_subset_run),
        "subset_reason": subset_reason,
        "matching_reliability": item_payload.get("matching_reliability"),
        "qwen3vl_inference_path_used": item_payload.get("qwen3vl_inference_path_used"),
        "qwen3vl_repair_inference_path_used": item_payload.get("qwen3vl_repair_inference_path_used"),
        "primary_inference_attempted": to_bool_if_possible(item_payload.get("primary_inference_attempted")),
        "primary_inference_error": item_payload.get("primary_inference_error"),
        "fallback_reason": item_payload.get("fallback_reason"),
        "fallback_exception_type": item_payload.get("fallback_exception_type"),
        "mask_inclusion_mode": item_payload.get("mask_inclusion_mode"),
        "mask_reference_used": to_bool_if_possible(item_payload.get("mask_reference_used")),
        "mask_reference_reason": item_payload.get("mask_reference_reason"),
        "mask_reference_path": item_payload.get("mask_reference_path"),
        "error_type": item_payload.get("error_type"),
        "error_message": item_payload.get("error_message"),
        "validation_errors": " | ".join(normalize_string_list(item_payload.get("validation_errors"))),
        "texture_preservation_status": item_payload.get("texture_preservation_status"),
        "lighting_consistency_status": item_payload.get("lighting_consistency_status"),
        "attribute_fidelity_status": item_payload.get("attribute_fidelity_status"),
    }

    for criterion_id in cfg.JUDGE_ACTIVE_CRITERIA:
        entry = criteria_map.get(criterion_id, {})
        row[f"{criterion_id}_score"] = to_float_if_possible(entry.get("score"))
        row[f"{criterion_id}_rationale"] = entry.get("rationale")
        row[f"{criterion_id}_failure_flag"] = to_bool_if_possible(entry.get("failure_flag"))

    return row


def load_item_rows(
    item_json_paths: Sequence[Path],
    run_manifest_payload: Optional[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Legge file per-item e restituisce righe flattened + statistiche read."""
    stats = {
        "files_found": len(item_json_paths),
        "files_read_ok": 0,
        "files_skipped_unusable": 0,
    }
    rows: List[Dict[str, Any]] = []

    for path_value in item_json_paths:
        payload = safe_read_json(path_value)
        if not isinstance(payload, dict):
            stats["files_skipped_unusable"] += 1
            continue

        row = flatten_item_row(payload, run_manifest_payload=run_manifest_payload)
        row["_source_file_path"] = str(path_value)
        row["_source_file_relative_path"] = to_project_relative_str(path_value)
        rows.append(row)
        stats["files_read_ok"] += 1

    return rows, stats


# -----------------------------------------------------------------------------
# COPERTURA E GROUP SUMMARY
# -----------------------------------------------------------------------------

def build_group_key(record: Mapping[str, Any], group_fields: Sequence[str]) -> Tuple[Any, ...]:
    """Costruisce chiave di gruppo da un record generico."""
    return tuple(record.get(field) for field in group_fields)


def count_by_group(
    rows: Sequence[Mapping[str, Any]],
    group_fields: Sequence[str],
    predicate: Optional[Any] = None,
) -> Dict[Tuple[Any, ...], int]:
    """Conta record per gruppo con predicato opzionale."""
    out: Dict[Tuple[Any, ...], int] = {}
    for row in rows:
        if predicate is not None and not predicate(row):
            continue
        key = build_group_key(row, group_fields)
        out[key] = out.get(key, 0) + 1
    return out


def build_available_counts_by_group_with_fallback(
    available_rows: Sequence[Mapping[str, Any]],
    selected_rows: Sequence[Mapping[str, Any]],
    index_rows: Sequence[Mapping[str, Any]],
    item_rows: Sequence[Mapping[str, Any]],
    group_fields: Sequence[str],
) -> Dict[Tuple[Any, ...], int]:
    """
    Costruisce available_counts per gruppo con fallback prudente e tracciabile.

    Regola:
    - Se available_rows e disponibile, la funzione usa il manifest globale reale.
    - In assenza di available_rows, la funzione stima un lower bound osservabile
      usando selected_rows, poi index_rows, infine item_rows.
    - La funzione non distribuisce AVAILABLE_ITEMS_COUNT_HINT tra gruppi.
    """
    if available_rows:
        return count_by_group(available_rows, group_fields)

    if selected_rows:
        log_warning(
            "Fallback group-level available counts stimato da selected_rows per assenza di manifest globale. "
            "Il conteggio rappresenta un available lower bound estimate, non l'universo completo reale."
        )
        return count_by_group(selected_rows, group_fields)

    if index_rows:
        log_warning(
            "Fallback group-level available counts stimato da index_rows per assenza di manifest globale. "
            "Il conteggio rappresenta un available lower bound estimate, non l'universo completo reale."
        )
        return count_by_group(index_rows, group_fields)

    if item_rows:
        log_warning(
            "Fallback group-level available counts stimato da item_rows come lower bound operativo. "
            "Il conteggio rappresenta un available lower bound estimate, non l'universo completo reale."
        )
        return count_by_group(item_rows, group_fields)

    return {}


def load_available_manifest_rows(run_manifest_payload: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Carica l'universo disponibile dal manifest globale quando il path e noto."""
    if not run_manifest_payload:
        return []

    manifest_path = resolve_path_from_string(run_manifest_payload.get("manifest_jsonl_path"))
    if manifest_path is None or not manifest_path.exists():
        return []

    rows: List[Dict[str, Any]] = []
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                if not bool(payload.get("is_valid_for_judge")):
                    continue
                rows.append(payload)
    except OSError:
        return []

    return rows


def get_selected_snapshot_rows(run_manifest_payload: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Restituisce snapshot item selezionati dal run manifest se disponibile."""
    if not run_manifest_payload:
        return []
    snapshot = run_manifest_payload.get("selected_items_snapshot")
    if not isinstance(snapshot, list):
        return []
    out: List[Dict[str, Any]] = []
    for entry in snapshot:
        if isinstance(entry, dict):
            out.append(entry)
    return out


def parse_int_field_if_present(mapping: Mapping[str, Any], key: str) -> Optional[int]:
    """Converte un campo numerico in intero solo quando la chiave e presente e valida."""
    if key not in mapping:
        return None
    raw_value = mapping.get(key)
    if raw_value is None:
        return None
    try:
        return max(0, int(raw_value))
    except (TypeError, ValueError):
        return None


def extract_run_summary_counter(
    run_summary_payload: Optional[Mapping[str, Any]],
    counter_key: str,
) -> Optional[int]:
    """
    Legge un contatore run summary con priorita counters e fallback legacy top-level.

    Priorita:
    1) payload["counters"][counter_key]
    2) payload[counter_key] (legacy)
    """
    if not isinstance(run_summary_payload, Mapping):
        return None

    counters = run_summary_payload.get("counters")
    if isinstance(counters, Mapping):
        parsed = parse_int_field_if_present(counters, counter_key)
        if parsed is not None:
            return parsed

    return parse_int_field_if_present(run_summary_payload, counter_key)


def resolve_available_count_fallback(
    available_rows: Sequence[Mapping[str, Any]],
    selected_rows: Sequence[Mapping[str, Any]],
    index_rows: Sequence[Mapping[str, Any]],
    item_rows: Sequence[Mapping[str, Any]],
) -> int:
    """
    Risolve total_available_manifest_items con fallback prudente e tracciabile.

    Priorita:
    1) universo disponibile letto dal manifest globale (available_rows);
    2) AVAILABLE_ITEMS_COUNT_HINT da configurazione, se valorizzato;
    3) stima conservativa basata su selected/index/items (lower bound operativo).
    """
    if len(available_rows) > 0:
        return len(available_rows)

    hint_value = cfg.AVAILABLE_ITEMS_COUNT_HINT
    if hint_value is not None:
        try:
            parsed_hint = int(hint_value)
        except (TypeError, ValueError):
            parsed_hint = None
        if parsed_hint is not None and parsed_hint >= 0:
            log_warning(
                "Fallback coverage disponibile applicato da AVAILABLE_ITEMS_COUNT_HINT "
                f"(valore={parsed_hint})."
            )
            return parsed_hint

    selected_count = len(selected_rows) if selected_rows else len(index_rows)
    if selected_count == 0:
        selected_count = len(item_rows)

    if selected_count > 0:
        log_warning(
            "Fallback coverage disponibile stimato da universo selezionato/presente "
            f"(valore={selected_count})."
        )
    return selected_count


def derive_coverage_counts_global(
    run_summary_payload: Optional[Mapping[str, Any]],
    available_rows: Sequence[Mapping[str, Any]],
    selected_rows: Sequence[Mapping[str, Any]],
    index_rows: Sequence[Mapping[str, Any]],
    item_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, int]:
    """Deriva conteggi globali coverage con priorita ai counters del runner."""
    selected_count_fallback = len(selected_rows) if selected_rows else len(index_rows)
    if selected_count_fallback == 0:
        selected_count_fallback = len(item_rows)

    processed_count_fallback = (
        sum(1 for row in index_rows if row.get("parse_status") != "skipped_existing_valid")
        if index_rows
        else len(item_rows)
    )
    valid_count_fallback = sum(1 for row in item_rows if row.get("is_json_valid") is True)
    invalid_count_fallback = len(item_rows) - valid_count_fallback
    repair_attempted_fallback = sum(1 for row in item_rows if row.get("was_repair_attempted") is True)
    repair_success_fallback = sum(1 for row in item_rows if row.get("was_repair_successful") is True)
    semantic_drift_fallback = sum(1 for row in item_rows if row.get("semantic_drift_suspected") is True)
    available_count_fallback = resolve_available_count_fallback(
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=index_rows,
        item_rows=item_rows,
    )

    available_from_counters = extract_run_summary_counter(
        run_summary_payload, "total_available_manifest_items"
    )
    selected_from_counters = extract_run_summary_counter(run_summary_payload, "total_selected_items")
    processed_from_counters = extract_run_summary_counter(run_summary_payload, "processed_items")
    valid_from_counters = extract_run_summary_counter(run_summary_payload, "json_valid_items")
    invalid_from_counters = extract_run_summary_counter(run_summary_payload, "json_invalid_items")
    repair_attempted_from_counters = extract_run_summary_counter(
        run_summary_payload, "repair_attempted_items"
    )
    repair_success_from_counters = extract_run_summary_counter(run_summary_payload, "repair_success_items")
    semantic_drift_from_counters = extract_run_summary_counter(
        run_summary_payload, "semantic_drift_suspected_items"
    )

    if any(
        value is not None
        for value in (
            available_from_counters,
            selected_from_counters,
            processed_from_counters,
            valid_from_counters,
            invalid_from_counters,
            repair_attempted_from_counters,
            repair_success_from_counters,
            semantic_drift_from_counters,
        )
    ):
        return {
            "total_available_manifest_items": (
                available_from_counters if available_from_counters is not None else available_count_fallback
            ),
            "total_selected_items": (
                selected_from_counters if selected_from_counters is not None else selected_count_fallback
            ),
            "total_present_items": len(item_rows),
            "total_processed_items": (
                processed_from_counters if processed_from_counters is not None else processed_count_fallback
            ),
            "total_valid_items": valid_from_counters if valid_from_counters is not None else valid_count_fallback,
            "total_invalid_items": invalid_from_counters if invalid_from_counters is not None else invalid_count_fallback,
            "repair_attempted_items": (
                repair_attempted_from_counters
                if repair_attempted_from_counters is not None
                else repair_attempted_fallback
            ),
            "repair_success_items": (
                repair_success_from_counters if repair_success_from_counters is not None else repair_success_fallback
            ),
            "semantic_drift_suspected_items": (
                semantic_drift_from_counters if semantic_drift_from_counters is not None else semantic_drift_fallback
            ),
        }

    # Fallback completo quando summary non disponibile.
    return {
        "total_available_manifest_items": available_count_fallback,
        "total_selected_items": selected_count_fallback,
        "total_present_items": len(item_rows),
        "total_processed_items": processed_count_fallback,
        "total_valid_items": valid_count_fallback,
        "total_invalid_items": invalid_count_fallback,
        "repair_attempted_items": repair_attempted_fallback,
        "repair_success_items": repair_success_fallback,
        "semantic_drift_suspected_items": semantic_drift_fallback,
    }


def build_group_summary_rows(
    item_rows: Sequence[Mapping[str, Any]],
    available_rows: Sequence[Mapping[str, Any]],
    selected_rows: Sequence[Mapping[str, Any]],
    index_rows: Sequence[Mapping[str, Any]],
    group_fields: Sequence[str],
) -> List[Dict[str, Any]]:
    """
    Costruisce summary per gruppo con coverage, score, failure, band e recommended_use.
    """
    available_counts = build_available_counts_by_group_with_fallback(
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=index_rows,
        item_rows=item_rows,
        group_fields=group_fields,
    )

    # Il selected universe usa snapshot run manifest quando disponibile.
    selected_source = selected_rows if selected_rows else index_rows
    selected_counts = count_by_group(selected_source, group_fields)

    present_counts = count_by_group(item_rows, group_fields)

    processed_source = index_rows if index_rows else item_rows
    processed_counts = count_by_group(
        processed_source,
        group_fields,
        predicate=lambda r: normalize_string(r.get("parse_status")) != "skipped_existing_valid",
    )

    valid_counts = count_by_group(item_rows, group_fields, predicate=lambda r: r.get("is_json_valid") is True)
    invalid_counts = count_by_group(item_rows, group_fields, predicate=lambda r: r.get("is_json_valid") is not True)
    repair_attempt_counts = count_by_group(
        item_rows,
        group_fields,
        predicate=lambda r: r.get("was_repair_attempted") is True,
    )
    repair_success_counts = count_by_group(
        item_rows,
        group_fields,
        predicate=lambda r: r.get("was_repair_successful") is True,
    )
    semantic_drift_counts = count_by_group(
        item_rows,
        group_fields,
        predicate=lambda r: r.get("semantic_drift_suspected") is True,
    )

    grouped_item_rows: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = {}
    for row in item_rows:
        key = build_group_key(row, group_fields)
        grouped_item_rows.setdefault(key, []).append(row)

    all_keys = set(available_counts.keys()) | set(selected_counts.keys()) | set(present_counts.keys()) | set(grouped_item_rows.keys())

    out_rows: List[Dict[str, Any]] = []
    for key in sorted(all_keys, key=lambda x: tuple("" if v is None else str(v) for v in x)):
        group_rows = grouped_item_rows.get(key, [])
        valid_rows = [row for row in group_rows if row.get("is_json_valid") is True]

        summary: Dict[str, Any] = {}
        for field, value in zip(group_fields, key):
            summary[field] = value

        available = int(available_counts.get(key, 0))
        selected = int(selected_counts.get(key, 0))
        present = int(present_counts.get(key, 0))
        processed = int(processed_counts.get(key, 0))
        valid = int(valid_counts.get(key, 0))
        invalid = int(invalid_counts.get(key, 0))
        repair_attempted = int(repair_attempt_counts.get(key, 0))
        repair_success = int(repair_success_counts.get(key, 0))
        semantic_drift = int(semantic_drift_counts.get(key, 0))

        summary.update(
            {
                "available_items_count": available,
                "selected_items_count": selected,
                "present_items_count": present,
                "processed_items_count": processed,
                "valid_items_count": valid,
                "invalid_items_count": invalid,
                "valid_ratio_on_selected": safe_ratio(valid, selected),
                "selected_ratio_on_available": safe_ratio(selected, available),
                "repair_attempted_count": repair_attempted,
                "repair_success_count": repair_success,
                "semantic_drift_suspected_count": semantic_drift,
            }
        )

        for criterion_id in cfg.JUDGE_ACTIVE_CRITERIA:
            score_key = f"{criterion_id}_score"
            failure_key = f"{criterion_id}_failure_flag"

            scores = [float(row[score_key]) for row in valid_rows if row.get(score_key) is not None]
            failure_true = sum(1 for row in valid_rows if row.get(failure_key) is True)

            summary[f"{criterion_id}_score_mean"] = mean_or_none(scores)
            summary[f"{criterion_id}_score_std"] = std_or_none(scores)
            summary[f"{criterion_id}_failure_true_count"] = failure_true

        # Conteggi band e recommended_use con colonne esplicite.
        bands = [normalize_string(row.get("overall_band")) for row in valid_rows]
        uses = [normalize_string(row.get("recommended_use")) for row in valid_rows]
        bands = [b for b in bands if b]
        uses = [u for u in uses if u]

        for band_value in sorted({"excellent", "good", "acceptable_with_issues", "not_professionally_credible"}):
            summary[f"overall_band_count_{band_value}"] = bands.count(band_value)
        for use_value in sorted({"benchmark_candidate", "presentation_candidate", "needs_manual_review", "discard"}):
            summary[f"recommended_use_count_{use_value}"] = uses.count(use_value)

        summary["overall_band_mode"] = mode_or_none(bands)
        summary["recommended_use_mode"] = mode_or_none(uses)

        out_rows.append(summary)

    return out_rows


def build_coverage_summary_rows(
    global_counts: Mapping[str, int],
    summary_by_run_family: Sequence[Mapping[str, Any]],
    summary_by_source_type: Sequence[Mapping[str, Any]],
    subset_note: str,
) -> List[Dict[str, Any]]:
    """Costruisce tabella coverage globale e per gruppi principali."""
    rows: List[Dict[str, Any]] = []

    global_selected = int(global_counts.get("total_selected_items", 0) or 0)
    global_available = int(global_counts.get("total_available_manifest_items", 0) or 0)
    global_valid = int(global_counts.get("total_valid_items", 0) or 0)
    global_repair_attempted = int(global_counts.get("repair_attempted_items", 0) or 0)
    global_repair_success = int(global_counts.get("repair_success_items", 0) or 0)

    rows.append(
        {
            "coverage_scope": "global",
            "group_name": "all",
            "available_count": global_available,
            "selected_count": global_selected,
            "present_count": int(global_counts.get("total_present_items", 0) or 0),
            "processed_count": int(global_counts.get("total_processed_items", 0) or 0),
            "valid_count": global_valid,
            "invalid_count": int(global_counts.get("total_invalid_items", 0) or 0),
            "selected_ratio_on_available": safe_ratio(global_selected, global_available),
            "valid_ratio_on_selected": safe_ratio(global_valid, global_selected),
            "repair_attempted_count": global_repair_attempted,
            "repair_success_count": global_repair_success,
            "repair_success_ratio": safe_ratio(global_repair_success, global_repair_attempted),
            "semantic_drift_suspected_count": int(global_counts.get("semantic_drift_suspected_items", 0) or 0),
            "subset_note": subset_note,
        }
    )

    for entry in summary_by_run_family:
        selected = int(entry.get("selected_items_count", 0) or 0)
        available = int(entry.get("available_items_count", 0) or 0)
        valid = int(entry.get("valid_items_count", 0) or 0)
        repair_attempted = int(entry.get("repair_attempted_count", 0) or 0)
        repair_success = int(entry.get("repair_success_count", 0) or 0)
        rows.append(
            {
                "coverage_scope": "run_family",
                "group_name": entry.get("run_family"),
                "available_count": available,
                "selected_count": selected,
                "present_count": int(entry.get("present_items_count", 0) or 0),
                "processed_count": int(entry.get("processed_items_count", 0) or 0),
                "valid_count": valid,
                "invalid_count": int(entry.get("invalid_items_count", 0) or 0),
                "selected_ratio_on_available": safe_ratio(selected, available),
                "valid_ratio_on_selected": safe_ratio(valid, selected),
                "repair_attempted_count": repair_attempted,
                "repair_success_count": repair_success,
                "repair_success_ratio": safe_ratio(repair_success, repair_attempted),
                "semantic_drift_suspected_count": int(entry.get("semantic_drift_suspected_count", 0) or 0),
                "subset_note": subset_note,
            }
        )

    for entry in summary_by_source_type:
        selected = int(entry.get("selected_items_count", 0) or 0)
        available = int(entry.get("available_items_count", 0) or 0)
        valid = int(entry.get("valid_items_count", 0) or 0)
        repair_attempted = int(entry.get("repair_attempted_count", 0) or 0)
        repair_success = int(entry.get("repair_success_count", 0) or 0)
        rows.append(
            {
                "coverage_scope": "source_type",
                "group_name": entry.get("source_type"),
                "available_count": available,
                "selected_count": selected,
                "present_count": int(entry.get("present_items_count", 0) or 0),
                "processed_count": int(entry.get("processed_items_count", 0) or 0),
                "valid_count": valid,
                "invalid_count": int(entry.get("invalid_items_count", 0) or 0),
                "selected_ratio_on_available": safe_ratio(selected, available),
                "valid_ratio_on_selected": safe_ratio(valid, selected),
                "repair_attempted_count": repair_attempted,
                "repair_success_count": repair_success,
                "repair_success_ratio": safe_ratio(repair_success, repair_attempted),
                "semantic_drift_suspected_count": int(entry.get("semantic_drift_suspected_count", 0) or 0),
                "subset_note": subset_note,
            }
        )

    return rows


def build_presentation_table(summary_by_run_family: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Costruisce tabella sintetica presentation-ready per run_family."""
    rows: List[Dict[str, Any]] = []

    for entry in summary_by_run_family:
        mean_values: List[float] = []
        for criterion_id in cfg.JUDGE_ACTIVE_CRITERIA:
            value = to_float_if_possible(entry.get(f"{criterion_id}_score_mean"))
            if value is not None:
                mean_values.append(value)

        mean_j1_j6_support = mean_or_none(mean_values)
        mean_j6 = to_float_if_possible(entry.get("J6_score_mean"))

        valid_count = int(entry.get("valid_items_count", 0) or 0)
        selected_count = int(entry.get("selected_items_count", 0) or 0)

        rows.append(
            {
                "group": entry.get("run_family"),
                "valid_on_selected": f"{valid_count}/{selected_count}",
                "valid_items_count": valid_count,
                "selected_items_count": selected_count,
                "support_sorting_metric_experimental": mean_j1_j6_support,
                "mean_j1_to_j6_support": mean_j1_j6_support,
                "mean_J6": mean_j6,
                "overall_band_dominant": entry.get("overall_band_mode"),
                "recommended_use_dominant": entry.get("recommended_use_mode"),
                "support_metric_note": (
                    "support_sorting_metric_experimental e una metrica secondaria ordinabile. "
                    "Non rappresenta uno score composito ufficiale rubric-based."
                ),
                "legacy_support_metric_alias_note": (
                    "mean_j1_to_j6_support e mantenuto come alias legacy per compatibilita."
                ),
            }
        )

    return rows


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Costruisce parser CLI per override input/output opzionali."""
    parser = argparse.ArgumentParser(description="Aggregate judge item results from 15b outputs.")
    parser.add_argument(
        "--run-root",
        type=str,
        default=None,
        help="Override opzionale della run root prodotta dal runner 15b.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Override opzionale della cartella output aggregazioni.",
    )
    return parser


def main() -> None:
    """Entry point aggregazione risultati judge."""
    args = build_arg_parser().parse_args()

    run_root = Path(args.run_root) if args.run_root else resolve_latest_run_root()
    if run_root is None:
        raise FileNotFoundError("Nessuna run root disponibile per aggregazione.")

    run_paths = resolve_run_paths(run_root)
    items_root = resolve_items_root(run_paths)
    output_root = prepare_aggregation_output_root(args.output_root)

    log_info(f"Run root: {run_root}")
    log_info(f"Items root: {items_root}")
    log_info(f"Aggregation output root: {output_root}")

    run_manifest_payload = safe_read_json(run_paths["run_manifest"])
    run_summary_payload = safe_read_json(run_paths["run_summary"])

    # Compatibilita legacy: ricerca ultimo summary nella cartella summaries.
    if run_summary_payload is None and run_paths["legacy_summaries_root"].exists():
        legacy_summaries = sorted(run_paths["legacy_summaries_root"].glob("judge_run_summary_*.json"))
        if legacy_summaries:
            run_summary_payload = safe_read_json(legacy_summaries[-1])

    item_json_paths = find_item_output_files(items_root)
    item_rows, read_stats = load_item_rows(item_json_paths, run_manifest_payload)

    log_info(f"File per-item trovati: {len(item_json_paths)}")
    log_info(f"File per-item letti: {read_stats['files_read_ok']}")
    log_info(f"File per-item scartati: {read_stats['files_skipped_unusable']}")

    run_items_index_rows = safe_read_csv_rows(run_paths["run_items_index"])
    if not run_items_index_rows and run_summary_payload:
        # Fallback: si usano item rows in assenza index esplicito.
        run_items_index_rows = [dict(row) for row in item_rows]

    available_rows = load_available_manifest_rows(run_manifest_payload)
    selected_rows = get_selected_snapshot_rows(run_manifest_payload)

    global_counts = derive_coverage_counts_global(
        run_summary_payload=run_summary_payload,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=run_items_index_rows,
        item_rows=item_rows,
    )

    selection_mode = None
    selection_source = None
    is_subset_run = None
    subset_reason = None
    score_vector_diagnostics = None
    if isinstance(run_manifest_payload, dict):
        selection_mode = run_manifest_payload.get("selection_mode")
        selection_source = run_manifest_payload.get("selection_source")
        is_subset_run = run_manifest_payload.get("is_subset_run")
        subset_reason = run_manifest_payload.get("subset_reason")
        score_vector_diagnostics = run_manifest_payload.get("score_vector_diagnostics")
    if isinstance(run_summary_payload, dict):
        selection_mode = selection_mode or run_summary_payload.get("selection_mode")
        selection_source = selection_source or run_summary_payload.get("selection_source")
        if is_subset_run is None:
            is_subset_run = run_summary_payload.get("is_subset_run")
        if subset_reason is None:
            subset_reason = run_summary_payload.get("subset_reason")
        if score_vector_diagnostics is None:
            score_vector_diagnostics = run_summary_payload.get("score_vector_diagnostics")

    selected_global = int(global_counts.get("total_selected_items", 0) or 0)
    available_global = int(global_counts.get("total_available_manifest_items", 0) or 0)
    if bool(is_subset_run):
        subset_note = (
            f"Run subset {selection_mode or 'manuale'}: {selected_global} item selezionati su "
            f"{available_global} disponibili. Motivo: {subset_reason or 'non specificato'}."
        )
    else:
        subset_note = (
            f"Run completo: {selected_global} item selezionati su {available_global} disponibili."
        )

    summary_by_run_family = build_group_summary_rows(
        item_rows=item_rows,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=run_items_index_rows,
        group_fields=["run_family"],
    )
    summary_by_source_type = build_group_summary_rows(
        item_rows=item_rows,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=run_items_index_rows,
        group_fields=["source_type"],
    )
    summary_by_scene_id = build_group_summary_rows(
        item_rows=item_rows,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=run_items_index_rows,
        group_fields=["scene_id"],
    )
    summary_by_scene_run_family = build_group_summary_rows(
        item_rows=item_rows,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=run_items_index_rows,
        group_fields=["scene_id", "run_family"],
    )

    coverage_summary_rows = build_coverage_summary_rows(
        global_counts=global_counts,
        summary_by_run_family=summary_by_run_family,
        summary_by_source_type=summary_by_source_type,
        subset_note=subset_note,
    )

    presentation_rows = build_presentation_table(summary_by_run_family)

    output_registry: Dict[str, str] = {}

    datasets = [
        (AGG_ITEMS_STEM, item_rows),
        (AGG_SUMMARY_RUN_FAMILY_STEM, summary_by_run_family),
        (AGG_SUMMARY_SOURCE_TYPE_STEM, summary_by_source_type),
        (AGG_SUMMARY_SCENE_ID_STEM, summary_by_scene_id),
        (AGG_SUMMARY_SCENE_RUN_FAMILY_STEM, summary_by_scene_run_family),
        (AGG_COVERAGE_SUMMARY_STEM, coverage_summary_rows),
        (AGG_PRESENTATION_TABLE_STEM, presentation_rows),
    ]

    preferred_fields_items = [
        "item_id",
        "short_item_id",
        "selection_order",
        "scene_id",
        "sample_id",
        "run_family",
        "run_id",
        "mode",
        "source_type",
        "model_id",
        "task_type",
        "instruction_text",
        "instruction_source",
        "instruction_reliability",
        "target_object",
        "target_attribute",
        "target_attribute_type",
        "target_attribute_value",
        "target_color_name",
        "target_color_rgb",
        "edit_protocol_type",
        "external_mask_usage_mode",
        "mask_usage_semantics_source",
        "use_mask",
        "input_fidelity",
        "judge_output_version",
        "parse_status",
        "schema_status",
        "is_json_valid",
        "was_repair_attempted",
        "was_repair_successful",
        "semantic_drift_suspected",
        "overall_band",
        "recommended_use",
        "presentation_reason",
        "selection_mode",
        "selection_source",
        "is_subset_run",
        "subset_reason",
        "qwen3vl_inference_path_used",
        "qwen3vl_repair_inference_path_used",
        "primary_inference_attempted",
        "primary_inference_error",
        "fallback_reason",
        "fallback_exception_type",
        "mask_inclusion_mode",
        "mask_reference_used",
        "mask_reference_reason",
        "mask_reference_path",
        "error_type",
        "error_message",
        "validation_errors",
        "texture_preservation_status",
        "lighting_consistency_status",
        "attribute_fidelity_status",
    ] + [
        item
        for criterion_id in cfg.JUDGE_ACTIVE_CRITERIA
        for item in (f"{criterion_id}_score", f"{criterion_id}_rationale", f"{criterion_id}_failure_flag")
    ]

    for stem, rows in datasets:
        json_path = output_root / f"{stem}.json"
        csv_path = output_root / f"{stem}.csv"

        write_json(json_path, rows, compact=False)

        preferred = preferred_fields_items if stem == AGG_ITEMS_STEM else []
        fieldnames = compute_fieldnames(rows, preferred=preferred)
        if fieldnames:
            write_csv(csv_path, rows, fieldnames)
        else:
            csv_path.write_text("", encoding="utf-8")

        output_registry[f"{stem}_json"] = str(json_path)
        output_registry[f"{stem}_csv"] = str(csv_path)

    runner_summaries_snapshot = {
        "run_manifest": run_manifest_payload,
        "run_summary": run_summary_payload,
    }
    runner_summaries_path = output_root / "judge_runner_summaries_snapshot.json"
    write_json(runner_summaries_path, runner_summaries_snapshot, compact=False)
    output_registry["judge_runner_summaries_snapshot_json"] = str(runner_summaries_path)

    audit_payload = {
        "judge_output_version_target": cfg.TARGET_JUDGE_OUTPUT_VERSION,
        "judge_system_version": cfg.JUDGE_SYSTEM_VERSION,
        "judge_prompt_version": cfg.JUDGE_PROMPT_VERSION,
        "judge_rubric_version": cfg.JUDGE_RUBRIC_VERSION,
        "active_criteria": list(cfg.JUDGE_ACTIVE_CRITERIA),
        "run_root": str(run_root),
        "run_root_relative": to_project_relative_str(run_root),
        "items_root": str(items_root),
        "items_root_relative": to_project_relative_str(items_root),
        "aggregation_output_root": str(output_root),
        "aggregation_output_root_relative": to_project_relative_str(output_root),
        "read_stats": read_stats,
        "global_counts": global_counts,
        "selection_mode": selection_mode,
        "selection_source": selection_source,
        "is_subset_run": bool(is_subset_run),
        "subset_reason": subset_reason,
        "subset_note": subset_note,
        "score_vector_diagnostics": score_vector_diagnostics,
        "rows_count": {
            "items": len(item_rows),
            "summary_by_run_family": len(summary_by_run_family),
            "summary_by_source_type": len(summary_by_source_type),
            "summary_by_scene_id": len(summary_by_scene_id),
            "summary_by_scene_id_run_family": len(summary_by_scene_run_family),
            "coverage_summary": len(coverage_summary_rows),
            "presentation_table": len(presentation_rows),
        },
        "output_files": output_registry,
        "support_metric_note": (
            "support_sorting_metric_experimental viene usato solo come metrica di supporto ordinabile e non "
            "sostituisce la lettura rubric-based criteriale. mean_j1_to_j6_support resta disponibile come alias legacy."
        ),
    }

    audit_path = output_root / "judge_aggregation_audit.json"
    write_json(audit_path, audit_payload, compact=False)
    output_registry["judge_aggregation_audit_json"] = str(audit_path)

    log_info("Aggregazione completata.")
    log_info(subset_note)
    for label, path_value in output_registry.items():
        log_info(f"{label}: {path_value}")


if __name__ == "__main__":
    main()
