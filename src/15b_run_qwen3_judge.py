"""
Runner operativo del judge qualitativo basato su Qwen3-VL.

Obiettivo
- Leggere il manifest prodotto da 15a_prepare_judge_manifest.py.
- Caricare Qwen/Qwen3-VL-8B-Instruct tramite Transformers.
- Valutare ogni item valido con protocollo rubric-based (J1-J6).
- Salvare output raw, output normalizzato, output finale e diagnostica item-level.

Nota metodologica
- Il modulo tratta i run subset come modalita operativa normale.
- Il modulo distingue sempre universo disponibile, selezionato, processato e validato.
- Il modulo non introduce score compositi opachi.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import Qwen3VL_judge_config as cfg


# -----------------------------------------------------------------------------
# COSTANTI LOCALI
# -----------------------------------------------------------------------------

MANIFEST_JSONL_FILENAME = "judge_manifest_items.jsonl"
HF_TOKEN_FILE_RELATIVE_PATH = Path("src") / "secrets" / "hf_master_pw.txt"
DEFAULT_SKIP_IF_VALID_OUTPUT_EXISTS = True

# Nomi file run-level nel layout semplificato.
RUN_MANIFEST_FILENAME = "run_manifest.json"
RUN_SUMMARY_FILENAME = "run_summary.json"
RUN_ITEMS_INDEX_FILENAME = "run_items_index.csv"

# Nomi file item-level nel layout semplificato.
ITEM_OUTPUT_FILENAME = "judge_item_output.json"
ITEM_DIAGNOSTICS_FILENAME = "judge_item_diagnostics.json"
ITEM_RAW_RESPONSE_FILENAME = "judge_response_raw.txt"
ITEM_REPAIR_RAW_RESPONSE_FILENAME = "judge_response_repair_raw.txt"
ITEM_NORMALIZED_PAYLOAD_FILENAME = "judge_response_normalized.json"
ITEM_EXTRACTED_PAYLOAD_FILENAME = "judge_response_extracted.json"
ITEM_VALIDATION_REPORT_FILENAME = "judge_validation_report.json"
ITEM_REPAIR_REPORT_FILENAME = "judge_repair_report.json"

# Nomi cartelle del layout legacy per compatibilita.
LEGACY_RUNNER_OUTPUT_SUBDIRNAME = "runner_outputs"
LEGACY_RUNNER_ITEMS_SUBDIRNAME = "items"
LEGACY_RUNNER_SUMMARIES_SUBDIRNAME = "summaries"

# Stati parse_status normalizzati e non ambigui.
PARSE_STATUS_FULLY_VALID_DIRECT = "fully_valid_direct"
PARSE_STATUS_VALID_AFTER_SAFE_REPAIR = "valid_after_safe_repair"
PARSE_STATUS_INVALID_PARSE = "invalid_parse"
PARSE_STATUS_INVALID_SCHEMA = "invalid_schema"
PARSE_STATUS_SEMANTIC_DRIFT_SUSPECTED = "semantic_drift_suspected"
PARSE_STATUS_SKIPPED_EXISTING_VALID = "skipped_existing_valid"

SCHEMA_STATUS_VALID = "schema_valid"
SCHEMA_STATUS_INVALID = "schema_invalid"

# Vocabolari controllati per output descrittivo v2.
ALLOWED_OVERALL_BANDS = {
    "excellent",
    "good",
    "acceptable_with_issues",
    "not_professionally_credible",
}

ALLOWED_RECOMMENDED_USE = {
    "benchmark_candidate",
    "presentation_candidate",
    "needs_manual_review",
    "discard",
}

# Alias enum v2 gestiti in modo conservativo prima della validazione schema.
ENUM_ALIAS_MAP_VERSION = "judge_v2_enum_alias_v1"
OVERALL_BAND_ALIAS_MAP = {
    "unacceptable": "not_professionally_credible",
}
RECOMMENDED_USE_ALIAS_MAP = {
    "reject": "discard",
}

ALLOWED_TEXTURE_PRESERVATION_STATUS = {
    "preserved",
    "flattened",
    "exaggerated",
    "inconsistent",
    "uncertain",
}

ALLOWED_LIGHTING_CONSISTENCY_STATUS = {
    "consistent",
    "partially_shifted",
    "inconsistent",
    "uncertain",
}

ALLOWED_ATTRIBUTE_FIDELITY_STATUS = {
    "on_target",
    "near_target",
    "off_target",
    "uncertain",
}

QWEN3VL_INFERENCE_PATH_OFFICIAL = "official_one_pass"
QWEN3VL_INFERENCE_PATH_COMPAT_FALLBACK = "compatibility_two_stage_fallback"
QWEN3VL_INFERENCE_PATH_PRIORITY: Tuple[str, ...] = (
    QWEN3VL_INFERENCE_PATH_OFFICIAL,
    QWEN3VL_INFERENCE_PATH_COMPAT_FALLBACK,
)

RUN_FAMILY_TAG_MAP: Dict[str, str] = {
    "06_sd15_cn": "s15",
    "06_sd15_ui_loop_cn": "s15u",
    "06b_sd15_cn_lora": "s15l",
    "07_sdxl_cn": "sxl",
    "07_sdxl_ui_loop_cn": "sxlu",
    "07b_sdxl_cn_lora": "sxll",
    "runs_gemini": "gem",
    "runs_openai": "oai",
}


def get_effective_target_output_version() -> str:
    """
    Restituisce la versione output effettiva in base ai toggle di configurazione.
    """
    # Il contratto ufficiale corrente e judge_output_v2.
    # Il fallback v1 resta disponibile per retrocompatibilita controllata.
    if cfg.ENABLE_EXECUTIVE_SUMMARY_FIELDS:
        return cfg.TARGET_JUDGE_OUTPUT_VERSION
    return "judge_output_v1"


# -----------------------------------------------------------------------------
# LOGGING
# -----------------------------------------------------------------------------

def log_info(message: str) -> None:
    """Stampa messaggi informativi con formato uniforme."""
    print(f"[INFO] {message}")


def log_warning(message: str) -> None:
    """Stampa warning non bloccanti con formato uniforme."""
    print(f"[WARN] {message}")


def log_error(message: str) -> None:
    """Stampa errori con formato uniforme."""
    print(f"[ERROR] {message}")


# -----------------------------------------------------------------------------
# UTILITA GENERICHE
# -----------------------------------------------------------------------------

def now_utc_iso() -> str:
    """Restituisce timestamp UTC in formato ISO."""
    return datetime.now(timezone.utc).isoformat()


def now_utc_compact() -> str:
    """Restituisce timestamp UTC compatto per naming run."""
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def now_utc_compact_run_id() -> str:
    """
    Restituisce timestamp UTC compatto per run_id leggibile.

    Il formato e configurabile e usa per default YYMMDD_HHMM.
    """
    configured_format = normalize_string(getattr(cfg, "JUDGE_RUN_ID_TIME_FORMAT", None))
    fmt = configured_format or "%y%m%d_%H%M"
    try:
        return datetime.now(timezone.utc).strftime(fmt)
    except Exception:
        return datetime.now(timezone.utc).strftime("%y%m%d_%H%M")


def build_unique_run_id(run_parent_root: Path) -> str:
    """
    Costruisce un run_id compatto evitando collisioni nel parent root.
    """
    base_run_id = f"run_{now_utc_compact_run_id()}"
    candidate = base_run_id
    if not (run_parent_root / candidate).exists():
        return candidate

    width_raw = getattr(cfg, "JUDGE_RUN_ID_COLLISION_WIDTH", 2)
    try:
        width = max(1, int(width_raw))
    except Exception:
        width = 2

    for idx in range(1, 1000):
        candidate = f"{base_run_id}_{idx:0{width}d}"
        if not (run_parent_root / candidate).exists():
            return candidate

    # Fallback estremo: suffisso secondi UTC per garantire progresso.
    return f"{base_run_id}_{datetime.now(timezone.utc).strftime('%S')}"


def sanitize_token(value: Optional[str], fallback: str = "na") -> str:
    """Normalizza una stringa per uso in nomi file/cartella."""
    if value is None:
        return fallback
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(value))
    cleaned = cleaned.strip("_")
    return cleaned or fallback


def extract_generated_image_basename(item: Mapping[str, Any]) -> str:
    """Estrae il basename dell'immagine generata da relative/absolute path."""
    relative_generated = normalize_string(item.get("relative_generated_path"))
    generated_path = normalize_string(item.get("generated_image_path"))
    source = relative_generated or generated_path or "generated_image"
    return Path(str(source).replace("\\", "/")).name or "generated_image"


def build_readable_generated_slug(item: Mapping[str, Any]) -> str:
    """
    Costruisce uno slug corto e leggibile a partire dal nome immagine.

    La riduzione privilegia la parte informativa del nome e tronca parametri
    di sampling lunghi (seed/s/g/n) per contenere la profondita dei path.
    """
    basename = extract_generated_image_basename(item)
    stem = Path(basename).stem
    lowered_parts = [token for token in re.split(r"[_\\-]+", stem.lower()) if token]
    kept_parts: List[str] = []
    for token in lowered_parts:
        if token.startswith("seed"):
            break
        if re.fullmatch(r"[sgn]\d.*", token):
            break
        kept_parts.append(token)

    compact = "_".join(kept_parts) if kept_parts else stem.lower()
    compact = sanitize_token(compact, fallback="img").lower()
    while "__" in compact:
        compact = compact.replace("__", "_")

    max_len_raw = getattr(cfg, "JUDGE_ITEM_DIR_SLUG_MAX_LEN", 24)
    try:
        max_len = max(8, int(max_len_raw))
    except Exception:
        max_len = 24
    return compact[:max_len].rstrip("_") or "img"


def compact_numeric_token(value: str) -> str:
    """Compatta una stringa numerica preservando il valore semantico."""
    stripped = value.lstrip("0")
    return stripped or "0"


def build_run_family_tag(item: Mapping[str, Any]) -> str:
    """
    Restituisce un tag corto per la famiglia sorgente del candidato judge.
    """
    run_family = sanitize_token(normalize_string(item.get("run_family")), fallback="na").lower()
    mapped = RUN_FAMILY_TAG_MAP.get(run_family)
    if mapped:
        return mapped

    compact = re.sub(r"[^a-z0-9]+", "", run_family)
    if not compact:
        return "na"
    return compact[:4]


def build_run_variant_tag(item: Mapping[str, Any]) -> str:
    """
    Restituisce un tag corto per la variante/run specifica del candidato.
    """
    run_id = sanitize_token(normalize_string(item.get("run_id")), fallback="na").lower()
    run_id_norm = re.sub(r"[^a-z0-9]+", "_", run_id).strip("_")

    match_standard = re.fullmatch(r"run_(\d+)", run_id_norm)
    if match_standard:
        return f"r{compact_numeric_token(match_standard.group(1))}"

    match_openai = re.fullmatch(r"run_openai_(\d+)(?:_mask_fidelity)?", run_id_norm)
    if match_openai:
        suffix = "m" if run_id_norm.endswith("_mask_fidelity") else ""
        return f"o{compact_numeric_token(match_openai.group(1))}{suffix}"

    if run_id_norm == "gemini_2_5_flash_image":
        return "g25f"
    if run_id_norm == "gemini_3_pro_image_preview":
        return "g3p"

    compact = re.sub(r"[^a-z0-9]+", "", run_id_norm)
    if not compact:
        return "na"
    return compact[:5]


def build_item_source_tag(item: Mapping[str, Any]) -> str:
    """
    Costruisce un tag compatto che identifica modello/famiglia e variante.
    """
    return f"{build_run_family_tag(item)}{build_run_variant_tag(item)}"


def build_item_dir_name(items_root: Path, item: Mapping[str, Any]) -> str:
    """
    Costruisce nome cartella item corto e leggibile con fallback robusto.
    """
    prefix_raw = normalize_string(getattr(cfg, "JUDGE_ITEM_DIR_PREFIX", "i")) or "i"
    prefix = sanitize_token(prefix_raw.lower(), fallback="i")

    selection_order = item.get("selection_order")
    order_token = "0000"
    try:
        order_token = f"{int(selection_order):04d}"
    except Exception:
        pass

    base_name = f"{prefix}{order_token}"
    source_tag = build_item_source_tag(item)
    slug = build_readable_generated_slug(item)
    candidate_name = f"{base_name}_{source_tag}_{slug}"

    max_path_len_raw = getattr(cfg, "JUDGE_ITEM_DIR_MAX_PATH_SAFE_LEN", 220)
    try:
        max_path_len = max(120, int(max_path_len_raw))
    except Exception:
        max_path_len = 220

    candidate_path = items_root / candidate_name
    if len(str(candidate_path)) <= max_path_len:
        return candidate_name
    short_candidate_name = f"{base_name}_{source_tag}"
    short_candidate_path = items_root / short_candidate_name
    if len(str(short_candidate_path)) <= max_path_len:
        return short_candidate_name
    return base_name


def safe_read_json(path_value: Path) -> Optional[Any]:
    """Legge un file JSON e restituisce None in caso di errore."""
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


def resolve_manifest_path_string(path_string: Optional[str]) -> Optional[Path]:
    """Risolve un path serializzato nel manifest in path assoluto."""
    if path_string is None:
        return None
    candidate = Path(path_string)
    if candidate.is_absolute():
        return candidate
    return cfg.PROJECT_ROOT / candidate


def to_project_relative_str(path_value: Optional[Path]) -> Optional[str]:
    """Converte un path in stringa relativa al progetto quando possibile."""
    if path_value is None:
        return None
    return str(cfg.to_project_relative(path_value, cfg.PROJECT_ROOT))


def normalize_string(value: Any) -> Optional[str]:
    """Normalizza valori testuali in stringa pulita o None."""
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    cleaned = value.strip()
    return cleaned or None


def normalize_string_list(value: Any, allow_empty: bool = True) -> Optional[List[str]]:
    """Normalizza una lista di stringhe non vuote."""
    if value is None:
        return [] if allow_empty else None
    if not isinstance(value, list):
        return None
    out: List[str] = []
    for entry in value:
        item = normalize_string(entry)
        if item:
            out.append(item)
    if not out and not allow_empty:
        return None
    return out


def canonicalize_enum_token(value: Any) -> Optional[str]:
    """
    Canonicalizza un token enum in forma confrontabile e stabile.

    La canonicalizzazione e usata solo per matching alias/allowed e non
    sostituisce i valori ufficiali nel payload normalizzato.
    """
    raw = normalize_string(value)
    if not raw:
        return None
    token = raw.strip().lower()
    token = re.sub(r"[^a-z0-9]+", "_", token)
    token = re.sub(r"_+", "_", token).strip("_")
    return token or None


def normalize_enum_with_alias(
    *,
    field_name: str,
    value: Any,
    allowed_values: Sequence[str],
    alias_map: Mapping[str, str],
    validation_meta: Dict[str, Any],
) -> Optional[str]:
    """
    Normalizza un valore enum con alias map conservativa e tracciabile.

    Regole:
    - se il valore corrisponde a un allowed (anche in forma canonicalizzata),
      viene restituito il valore allowed ufficiale;
    - se il valore corrisponde a un alias esplicito, viene mappato al valore
      ufficiale target;
    - in caso di non-risoluzione, il valore originale normalizzato viene
      restituito per permettere al validatore di segnalare errore schema.
    """
    normalized = normalize_string(value)
    if normalized is None:
        return None

    token = canonicalize_enum_token(normalized)
    if token is None:
        return normalized

    allowed_token_map: Dict[str, str] = {}
    for allowed in allowed_values:
        allowed_token = canonicalize_enum_token(allowed)
        if allowed_token:
            allowed_token_map[allowed_token] = allowed

    if token in allowed_token_map:
        resolved = allowed_token_map[token]
    else:
        alias_target = alias_map.get(token)
        alias_target_token = canonicalize_enum_token(alias_target)
        resolved = allowed_token_map.get(alias_target_token, normalized)

    if resolved != normalized:
        validation_meta["enum_normalization_applied"] = True
        changes = validation_meta.setdefault("enum_normalization_changes", [])
        if isinstance(changes, list):
            changes.append(
                {
                    "field": field_name,
                    "original": normalized,
                    "normalized": resolved,
                    "alias_map_version": ENUM_ALIAS_MAP_VERSION,
                }
            )

    return resolved


def coerce_score_to_int(value: Any) -> Optional[int]:
    """Converte score in intero in modo conservativo."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def coerce_bool(value: Any) -> Optional[bool]:
    """Converte un valore in booleano in modo conservativo."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return None


def compact_text_for_prompt(value: Any, max_chars: int = 800) -> Optional[str]:
    """Compatta testo per prompt evitando payload eccessivi."""
    normalized = normalize_string(value)
    if not normalized:
        return None
    if len(normalized) <= max_chars:
        return normalized
    return f"{normalized[:max_chars].rstrip()} ...[truncated]"


def resolve_mask_inclusion_mode() -> str:
    """
    Risolve la modalita mask dal config mantenendo compatibilita legacy.

    Valori supportati:
    - disabled: mask non inviata.
    - auto: invia mask se presente e leggibile.
    - always: tenta invio mask e segnala errore se non disponibile.
    """
    raw_mode = normalize_string(getattr(cfg, "JUDGE_INCLUDE_MASK_EDIT_IMAGE_MODE", None))
    lowered = raw_mode.lower() if raw_mode else None
    if lowered in {"disabled", "auto", "always"}:
        return lowered

    legacy_toggle = bool(getattr(cfg, "JUDGE_INCLUDE_MASK_EDIT_IMAGE", False))
    return "always" if legacy_toggle else "disabled"


def append_stage(
    history: List[Dict[str, Any]],
    stage: str,
    status: str,
    note: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Aggiunge uno stage alla history diagnostica item-level."""
    entry: Dict[str, Any] = {
        "timestamp": now_utc_iso(),
        "stage": stage,
        "status": status,
    }
    if note:
        entry["note"] = note
    if extra:
        entry.update(extra)
    history.append(entry)


# -----------------------------------------------------------------------------
# LETTURA MANIFEST E SELEZIONE ITEM
# -----------------------------------------------------------------------------

def resolve_manifest_jsonl_path(explicit_path: Optional[str]) -> Path:
    """
    Determina il path del manifest JSONL da usare come input.

    Priorita:
    1) path esplicito CLI;
    2) path standard versione manifest;
    3) primo JSONL disponibile nella cartella manifest versione.
    """
    if explicit_path:
        return Path(explicit_path)

    default_path = cfg.JUDGE_MANIFEST_ROOT / cfg.JUDGE_MANIFEST_VERSION / MANIFEST_JSONL_FILENAME
    if default_path.exists():
        return default_path

    version_dir = cfg.JUDGE_MANIFEST_ROOT / cfg.JUDGE_MANIFEST_VERSION
    if version_dir.exists():
        candidates = sorted(version_dir.glob("*.jsonl"))
        if candidates:
            return candidates[0]

    return default_path


def load_manifest_jsonl_records(manifest_jsonl_path: Path) -> List[Dict[str, Any]]:
    """Carica i record JSONL del manifest con gestione robusta errori."""
    if not manifest_jsonl_path.exists():
        raise FileNotFoundError(f"Manifest JSONL non trovato: {manifest_jsonl_path}")

    records: List[Dict[str, Any]] = []
    with manifest_jsonl_path.open("r", encoding="utf-8") as handle:
        for line_idx, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                log_warning(
                    "Linea JSONL non valida, record ignorato: "
                    f"{manifest_jsonl_path}:{line_idx} | dettaglio={exc}"
                )
                continue
            if not isinstance(payload, dict):
                log_warning(
                    "Linea JSONL non oggetto, record ignorato: "
                    f"{manifest_jsonl_path}:{line_idx}"
                )
                continue
            records.append(payload)
    return records


def filter_manifest_records_available(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Seleziona l'universo disponibile per il judge.

    Il progetto considera disponibili i record con is_valid_for_judge=true.
    """
    return [r for r in records if bool(r.get("is_valid_for_judge"))]


def normalize_selector_values(values: Sequence[str]) -> List[str]:
    """Normalizza selettori testuali in lista pulita."""
    out: List[str] = []
    for value in values:
        cleaned = normalize_string(value)
        if cleaned:
            out.append(cleaned)
    return out


def get_manifest_relative_generated_path(item: Dict[str, Any]) -> Optional[str]:
    """Restituisce relative_generated_path in forma normalizzata."""
    return normalize_string(item.get("relative_generated_path"))


def resolve_effective_max_items(cli_max_items: Optional[int]) -> Optional[int]:
    """Determina max-items effettivo combinando config, CLI e debug."""
    effective_limit = cli_max_items if cli_max_items is not None else cfg.JUDGE_MAX_ITEMS_DEFAULT

    if cfg.DEBUG_MODE:
        debug_limit = cfg.DEBUG_MAX_TOTAL_ITEMS
        effective_limit = debug_limit if effective_limit is None else min(effective_limit, debug_limit)
        log_info(f"DEBUG_MODE attivo: limite item effettivo = {effective_limit}")

    return effective_limit


def infer_selection_metadata(
    effective_selection_mode: str,
    selected_count: int,
    available_count: int,
    effective_limit: Optional[int],
    selectors_by_path_count: int,
    selectors_by_key_count: int,
) -> Dict[str, Any]:
    """Deriva metadati subset espliciti in forma coerente con i report."""
    selection_mode = cfg.SELECTION_MODE
    selection_source = cfg.SELECTION_SOURCE

    if cfg.DEBUG_MODE:
        selection_mode = "debug_subset"
        selection_source = "filtered_manifest"
    elif effective_selection_mode == "all" and effective_limit is None:
        manifest_input_mode = str(getattr(cfg, "JUDGE_MANIFEST_INPUT_MODE", "discover_all")).strip().lower()
        if manifest_input_mode == "discover_all":
            selection_mode = "full_manifest"
            selection_source = "full_manifest"
        else:
            # In modalita folders/items il manifest puo essere gia filtrato a monte.
            # Manteniamo quindi i metadati semantici dichiarati in config.
            selection_mode = cfg.SELECTION_MODE
            selection_source = cfg.SELECTION_SOURCE
    elif effective_selection_mode == "all" and effective_limit is not None:
        selection_mode = "max_items_subset"
        selection_source = "max_items"
    elif effective_selection_mode == "list":
        selection_mode = "manual_subset"
        selection_source = "config_manual_list"
        if selectors_by_key_count > 0:
            selection_source = "explicit_item_ids"

    is_subset_run = bool(cfg.IS_SUBSET_RUN)
    if available_count > 0:
        is_subset_run = is_subset_run or (selected_count < available_count)

    subset_reason = normalize_string(cfg.SUBSET_REASON)
    if not subset_reason:
        if selection_mode == "full_manifest":
            subset_reason = "run su universo completo disponibile"
        elif selection_mode == "debug_subset":
            subset_reason = "test tecnico di validazione pipeline"
        elif selection_mode == "max_items_subset":
            subset_reason = "subset limitato tramite max-items"
        else:
            subset_reason = "selezione manuale per analisi qualitativa"

    return {
        "selection_mode": selection_mode,
        "selection_source": selection_source,
        "is_subset_run": is_subset_run,
        "subset_reason": subset_reason,
        "selection_filters": {
            "manifest_selection_mode": effective_selection_mode,
            "selectors_by_relative_path_count": selectors_by_path_count,
            "selectors_by_item_key_count": selectors_by_key_count,
            "max_items_effective": effective_limit,
        },
    }


def select_manifest_items_for_judge(
    records: Sequence[Dict[str, Any]],
    max_items: Optional[int],
    selection_mode_override: Optional[str],
    selected_relative_generated_paths_cli: Sequence[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Applica la selezione item del runner e produce metadati subset espliciti.
    """
    available_items = filter_manifest_records_available(records)
    log_info(f"Record disponibili per judge (is_valid_for_judge=true): {len(available_items)}")

    effective_selection_mode = selection_mode_override or cfg.JUDGE_ITEM_SELECTION_MODE
    if effective_selection_mode not in {"all", "list"}:
        raise ValueError("selection_mode non supportata. Valori ammessi: 'all' oppure 'list'.")

    selectors_from_config = normalize_selector_values(cfg.JUDGE_SELECTED_RELATIVE_GENERATED_PATHS)
    selectors_from_cli = normalize_selector_values(selected_relative_generated_paths_cli)
    selected_relative_paths = set(selectors_from_config + selectors_from_cli)
    selected_item_keys = set(normalize_selector_values(cfg.JUDGE_SELECTED_ITEM_KEYS))
    selector_scene_diagnostics = cfg.build_manual_selector_scene_diagnostics(
        selected_relative_paths=sorted(selected_relative_paths),
        active_scene_id=cfg.JUDGE_OUTPUT_SCENE_ID_EFFECTIVE,
    )

    if effective_selection_mode == "list":
        log_warning(
            "Runner in modalita list: la copertura risultante e intenzionalmente subset e non rappresenta "
            "automaticamente l'universo completo disponibile."
        )
        if selected_relative_paths or selected_item_keys:
            log_warning(
                "Modalita list con selettori espliciti attivi: "
                f"relative_paths={len(selected_relative_paths)}, item_keys={len(selected_item_keys)}."
            )
            if bool(selector_scene_diagnostics.get("has_scene_mismatch")):
                log_warning(
                    "Incoerenza scena nei selettori manuali: la scena output judge effettiva e "
                    f"{cfg.JUDGE_OUTPUT_SCENE_ID_EFFECTIVE}, ma alcuni path puntano ad altre scene."
                )
            unresolved_scene_count = int(selector_scene_diagnostics.get("unresolved_scene_count", 0))
            if unresolved_scene_count > 0:
                log_warning(
                    "Impossibile inferire la scena da alcuni selettori manuali "
                    f"(count={unresolved_scene_count})."
                )
    else:
        if selected_relative_paths or selected_item_keys:
            log_warning(
                "Selettori manuali configurati ma modalita effettiva 'all': i selettori vengono ignorati. "
                "Attivare --selection-mode list per usarli esplicitamente."
            )

    selected_items = list(available_items)
    matched_relative_paths: set[str] = set()
    matched_item_keys: set[str] = set()

    if effective_selection_mode == "list":
        selected_items = []
        for item in available_items:
            relative_generated_path = get_manifest_relative_generated_path(item)
            item_key = cfg.build_manifest_item_selector_key(item)

            match_by_relative_path = (
                relative_generated_path is not None
                and relative_generated_path in selected_relative_paths
            )
            match_by_item_key = item_key in selected_item_keys

            if match_by_relative_path or match_by_item_key:
                selected_items.append(item)
                if match_by_relative_path and relative_generated_path is not None:
                    matched_relative_paths.add(relative_generated_path)
                if match_by_item_key:
                    matched_item_keys.add(item_key)

    missing_relative_paths = selected_relative_paths - matched_relative_paths
    missing_item_keys = selected_item_keys - matched_item_keys
    if missing_relative_paths:
        log_warning(
            "Selettori relative_generated_path non trovati nel manifest: "
            f"{sorted(missing_relative_paths)}"
        )
    if missing_item_keys:
        log_warning(
            "Selettori item key non trovati nel manifest: "
            f"{sorted(missing_item_keys)}"
        )

    effective_limit = resolve_effective_max_items(max_items)
    if effective_limit is not None:
        selected_items = selected_items[:effective_limit]

    metadata = infer_selection_metadata(
        effective_selection_mode=effective_selection_mode,
        selected_count=len(selected_items),
        available_count=len(available_items),
        effective_limit=effective_limit,
        selectors_by_path_count=len(selected_relative_paths),
        selectors_by_key_count=len(selected_item_keys),
    )

    metadata.update(
        {
            "total_manifest_records": len(records),
            "total_available_manifest_items": len(available_items),
            "total_selected_items": len(selected_items),
            "judge_output_scene_id_effective": cfg.JUDGE_OUTPUT_SCENE_ID_EFFECTIVE,
            "judge_results_root": str(cfg.JUDGE_RESULTS_ROOT),
            "selector_scene_diagnostics": selector_scene_diagnostics,
        }
    )

    log_info(
        "Selezione completata: "
        f"available={metadata['total_available_manifest_items']} | "
        f"selected={metadata['total_selected_items']} | "
        f"selection_mode={metadata['selection_mode']}"
    )

    return selected_items, metadata


# -----------------------------------------------------------------------------
# PREPARAZIONE OUTPUT RUN
# -----------------------------------------------------------------------------

def prepare_runner_output_roots() -> Dict[str, Path]:
    """Prepara struttura output run con supporto layout semplificato e legacy."""
    cfg.ensure_judge_output_dirs()

    if cfg.USE_SIMPLIFIED_JUDGE_LAYOUT:
        run_id = build_unique_run_id(cfg.JUDGE_RUNS_ROOT)
        run_root = cfg.JUDGE_RUNS_ROOT / run_id
        items_root = run_root / "items"
        run_root.mkdir(parents=True, exist_ok=True)
        items_root.mkdir(parents=True, exist_ok=True)

        return {
            "layout_mode": "simplified",
            "run_id": run_id,
            "run_root": run_root,
            "items_root": items_root,
            "run_manifest_path": run_root / RUN_MANIFEST_FILENAME,
            "run_summary_path": run_root / RUN_SUMMARY_FILENAME,
            "run_items_index_path": run_root / RUN_ITEMS_INDEX_FILENAME,
        }

    # Il layout legacy mantiene la gerarchia storica per continuita operativa.
    base_root = (
        cfg.JUDGE_RESULTS_ROOT
        / LEGACY_RUNNER_OUTPUT_SUBDIRNAME
        / cfg.JUDGE_OUTPUT_VERSION
        / cfg.JUDGE_SYSTEM_VERSION
        / cfg.JUDGE_PROMPT_VERSION
        / cfg.JUDGE_RUBRIC_VERSION
    )
    base_root.mkdir(parents=True, exist_ok=True)
    run_id = build_unique_run_id(base_root)
    run_root = base_root / run_id
    items_root = run_root / LEGACY_RUNNER_ITEMS_SUBDIRNAME
    summaries_root = run_root / LEGACY_RUNNER_SUMMARIES_SUBDIRNAME

    items_root.mkdir(parents=True, exist_ok=True)
    summaries_root.mkdir(parents=True, exist_ok=True)

    return {
        "layout_mode": "legacy",
        "run_id": run_id,
        "run_root": run_root,
        "items_root": items_root,
        "run_manifest_path": run_root / RUN_MANIFEST_FILENAME,
        "run_summary_path": run_root / RUN_SUMMARY_FILENAME,
        "run_items_index_path": run_root / RUN_ITEMS_INDEX_FILENAME,
        "legacy_summaries_root": summaries_root,
    }


def enrich_item_identity(item: Dict[str, Any], item_order: int) -> Dict[str, Any]:
    """Arricchisce un record manifest con item_id e short_item_id stabili."""
    item_key = cfg.build_manifest_item_selector_key(item)
    digest = hashlib.sha1(item_key.encode("utf-8")).hexdigest()[:10]
    short_item_id = f"it_{item_order:04d}_{digest}"
    enriched = dict(item)
    enriched["item_id"] = item_key
    enriched["short_item_id"] = short_item_id
    enriched["selection_order"] = item_order
    return enriched


def prepare_item_output_paths(items_root: Path, item: Mapping[str, Any]) -> Dict[str, Path]:
    """Prepara i path output per un singolo item."""
    item_dir_name = build_item_dir_name(items_root=items_root, item=item)
    item_dir = items_root / item_dir_name
    item_dir.mkdir(parents=True, exist_ok=True)

    return {
        "item_dir_name": item_dir_name,
        "item_dir": item_dir,
        "raw_response_path": item_dir / ITEM_RAW_RESPONSE_FILENAME,
        "repair_raw_response_path": item_dir / ITEM_REPAIR_RAW_RESPONSE_FILENAME,
        "extracted_payload_path": item_dir / ITEM_EXTRACTED_PAYLOAD_FILENAME,
        "normalized_payload_path": item_dir / ITEM_NORMALIZED_PAYLOAD_FILENAME,
        "validation_report_path": item_dir / ITEM_VALIDATION_REPORT_FILENAME,
        "repair_report_path": item_dir / ITEM_REPAIR_REPORT_FILENAME,
        "diagnostics_path": item_dir / ITEM_DIAGNOSTICS_FILENAME,
        "final_json_path": item_dir / ITEM_OUTPUT_FILENAME,
    }


def should_skip_item_by_resume(final_json_path: Path, skip_if_valid_output_exists: bool) -> bool:
    """
    Applica la logica idempotente di skip per item gia validati.

    La funzione supporta:
    - payload nel formato runner corrente (parse/schema status espliciti);
    - payload legacy validi con criteria non vuoto e assenza di segnali invalidanti.
    """
    if not skip_if_valid_output_exists:
        return False
    if not final_json_path.exists():
        return False

    payload = safe_read_json(final_json_path)
    if not isinstance(payload, dict):
        return False

    parse_status = normalize_string(payload.get("parse_status"))
    schema_status = normalize_string(payload.get("schema_status"))
    error_type = normalize_string(payload.get("error_type"))

    # Parsing robusto del flag is_json_valid per compatibilita con serializzazioni eterogenee.
    raw_is_json_valid = payload.get("is_json_valid")
    parsed_is_json_valid = coerce_bool(raw_is_json_valid)
    if parsed_is_json_valid is None and isinstance(raw_is_json_valid, (int, float)) and raw_is_json_valid in {0, 1}:
        parsed_is_json_valid = bool(int(raw_is_json_valid))
    is_json_valid = parsed_is_json_valid is True

    if not is_json_valid:
        return False

    if error_type:
        return False

    # Percorso principale: payload nel formato corrente con stati espliciti.
    if (
        schema_status == SCHEMA_STATUS_VALID
        and parse_status in {PARSE_STATUS_FULLY_VALID_DIRECT, PARSE_STATUS_VALID_AFTER_SAFE_REPAIR}
    ):
        return True

    # Guardie conservative: stati esplicitamente invalidi non sono mai skippabili.
    if schema_status == SCHEMA_STATUS_INVALID:
        return False
    if parse_status in {PARSE_STATUS_INVALID_PARSE, PARSE_STATUS_INVALID_SCHEMA, PARSE_STATUS_SEMANTIC_DRIFT_SUSPECTED}:
        return False

    # Fallback legacy-compatibile: criteria non vuoto e con struttura minima credibile.
    criteria = payload.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        return False

    valid_criteria_count = 0
    for entry in criteria:
        if not isinstance(entry, dict):
            continue
        criterion_id = normalize_string(entry.get("criterion_id"))
        score_value = coerce_score_to_int(entry.get("score"))
        rationale = normalize_string(entry.get("rationale"))
        if criterion_id and score_value is not None and rationale:
            valid_criteria_count += 1

    return valid_criteria_count > 0


# -----------------------------------------------------------------------------
# PROMPT JUDGE
# -----------------------------------------------------------------------------

def get_criterion_name_map() -> Dict[str, str]:
    """Restituisce la mappa criterion_id -> criterion_name in italiano."""
    return {
        "J1": "Localizzazione percettiva dell'edit",
        "J2": "Preservazione strutturale globale",
        "J3": "Continuita locale ai bordi e integrazione dell'edit",
        "J4": "Correttezza cromatica percettiva",
        "J5": "Plausibilita superficiale e microstrutturale",
        "J6": "Credibilita professionale archviz complessiva",
    }


def build_json_schema_example_v2(active_criteria: Sequence[str]) -> Dict[str, Any]:
    """Costruisce uno schema esempio v2 con blocco descrittivo obbligatorio."""
    name_map = get_criterion_name_map()
    criteria = []
    for criterion_id in active_criteria:
        criteria.append(
            {
                "criterion_id": criterion_id,
                "criterion_name": name_map.get(criterion_id, criterion_id),
                "score": 3,
                "rationale": "Razionale tecnico specifico e non stereotipato.",
                "failure_flag": False,
            }
        )

    return {
        "criteria": criteria,
        "overall_band": "acceptable_with_issues",
        "executive_summary": (
            "La resa complessiva e coerente con il compito ma mostra criticita visibili. "
            "La struttura resta sufficientemente stabile. "
            "La componente cromatica e la credibilita archviz richiedono revisione."
        ),
        "main_strengths": ["Preservazione volumetrica complessiva adeguata"],
        "main_weaknesses": ["Coerenza cromatica non pienamente plausibile"],
        "critical_failures": [],
        "presentation_reason": "Output stabile ma con limiti cromatici rilevanti in contesto archviz.",
        "recommended_use": "needs_manual_review",
        "texture_preservation_status": "preserved",
        "lighting_consistency_status": "consistent",
        "attribute_fidelity_status": "near_target",
        "global_notes": "Campo legacy mantenuto per retrocompatibilita.",
    }


def build_json_schema_example_v1(active_criteria: Sequence[str]) -> Dict[str, Any]:
    """Costruisce uno schema esempio v1 per compatibilita controllata."""
    name_map = get_criterion_name_map()
    criteria = []
    for criterion_id in active_criteria:
        criteria.append(
            {
                "criterion_id": criterion_id,
                "criterion_name": name_map.get(criterion_id, criterion_id),
                "score": 3,
                "rationale": "Razionale tecnico specifico.",
                "failure_flag": False,
            }
        )
    return {
        "criteria": criteria,
        "global_notes": "Sintesi legacy breve.",
    }


def build_judge_text_prompt(item: Mapping[str, Any]) -> str:
    """
    Costruisce il prompt principale del judge con schema v2 esplicito.

    Il prompt richiede coerenza stretta tra score e testo descrittivo finale.
    """
    active_criteria = list(cfg.JUDGE_ACTIVE_CRITERIA)
    criteria_name_map = get_criterion_name_map()
    target_output_version = get_effective_target_output_version()

    criteria_lines = [f"- {cid}: {criteria_name_map.get(cid, cid)}" for cid in active_criteria]
    if target_output_version == "judge_output_v2":
        schema_example = build_json_schema_example_v2(active_criteria)
    else:
        schema_example = build_json_schema_example_v1(active_criteria)
    schema_json = json.dumps(schema_example, ensure_ascii=False, indent=2)

    output_constraints = [
        "- Le rationale devono essere tecniche, specifiche e non ripetitive.",
        "- Non aggiungere testo prima o dopo il JSON.",
        "- Non usare markdown fence o blocchi ```json```.",
        f"- Il campo criteria deve essere una lista JSON con esattamente {len(active_criteria)} elementi.",
        "- Ogni elemento di criteria deve contenere: criterion_id, criterion_name, score, rationale, failure_flag.",
    ]
    if target_output_version == "judge_output_v2":
        output_constraints.extend(
            [
                "- I testi devono essere coerenti con i punteggi assegnati.",
                "- executive_summary deve avere 3-4 frasi in italiano.",
                "- I punteggi bassi devono essere esplicitati chiaramente in executive_summary.",
                "- main_strengths e main_weaknesses devono essere liste informative e non banali.",
                "- critical_failures deve essere lista vuota solo quando non emergono problemi gravi.",
                "- presentation_reason deve essere una frase breve riusabile in slide/tesi.",
                "- recommended_use deve appartenere al vocabolario controllato.",
                "- Se possibile valorizzare: texture_preservation_status, lighting_consistency_status, attribute_fidelity_status.",
                "- texture_preservation_status usa: preserved, flattened, exaggerated, inconsistent, uncertain.",
                "- lighting_consistency_status usa: consistent, partially_shifted, inconsistent, uncertain.",
                "- attribute_fidelity_status usa: on_target, near_target, off_target, uncertain.",
                "- Se sono visibili bleeding/sbordamenti ai bordi architettonici (travi, imbotti, soffitto), J3 non deve superare 2.",
                "- Non classificare automaticamente come flattened quando la superficie mostra gradiente di luce coerente e variazioni tonali locali.",
                "- In caso di dubbio tra due output, privilegiare quello con minori artefatti di compositing ai bordi.",
            ]
        )

    instruction_text = compact_text_for_prompt(item.get("instruction_text"))
    target_attribute_value = item.get("target_attribute_value")
    if isinstance(target_attribute_value, (dict, list)):
        target_attribute_value_text = json.dumps(target_attribute_value, ensure_ascii=False)
    else:
        target_attribute_value_text = compact_text_for_prompt(target_attribute_value)

    prompt_lines = [
        "Contesto: valutazione qualitativa di editing controllato su render architettonico fotorealistico.",
        "Immagine 1: originale.",
        "Immagine 2: generata dopo edit.",
        "Il task riguarda una regione editabile localizzata; le aree fuori regione devono restare preservate.",
        "La valutazione deve penalizzare alterazioni non giustificate fuori dalla regione editabile.",
        "Il compito richiede analisi rubric-based single-output.",
        "Non usare metriche quantitative M1-M6.",
        "Non produrre ranking.",
        "Non produrre score totale unico.",
        "Usare scala intera 1-5 per ciascun criterio.",
        "J2 valuta anche il mantenimento delle proporzioni geometriche e della coerenza dimensionale globale.",
        "J4 valuta la fedelta all'attributo richiesto (es. colore, materiale, texture).",
        "J5 valuta mantenimento texture e microstruttura (grana, pattern, scala percettiva).",
        "J6 valuta coerenza globale archviz inclusi luce, ombre, riflessi e plausibilita finale.",
        "Penalizzare esplicitamente: flat tint non richiesta, texture ingrandita/rimpicciolita in modo incoerente, deformazioni proporzionali non richieste, riflessi o illuminazione non plausibili.",
        "Bleeding o aloni cromatici sui bordi architettonici devono pesare in modo forte su J3.",
        "La presenza di gradiente di luce coerente sulla parete editata e indicatore a favore di J5 e lighting_consistency_status.",
        "Per J4 distinguere deviazione cromatica reale da variazioni dovute a illuminazione locale plausibile.",
        "Rispondere esclusivamente con JSON valido.",
        "Non includere spiegazioni aggiuntive, commenti o testo fuori dal JSON.",
        "Non usare markdown code fences.",
        "",
        "Criteri da valutare:",
        *criteria_lines,
        "",
        f"Schema JSON richiesto ({target_output_version}):",
        schema_json,
        "",
        "Vincoli qualitativi obbligatori:",
        *output_constraints,
        "",
        "Metadati item:",
        f"- item_id: {item.get('item_id')}",
        f"- scene_id: {item.get('scene_id')}",
        f"- sample_id: {item.get('sample_id')}",
        f"- source_type: {item.get('source_type')}",
        f"- run_family: {item.get('run_family')}",
        f"- run_id: {item.get('run_id')}",
        f"- mode: {item.get('mode')}",
        f"- task_type: {item.get('task_type')}",
        f"- edit_protocol_type: {item.get('edit_protocol_type')}",
        f"- external_mask_usage_mode: {item.get('external_mask_usage_mode')}",
        f"- instruction_text: {instruction_text}",
        f"- instruction_source: {item.get('instruction_source')}",
        f"- instruction_reliability: {item.get('instruction_reliability')}",
        f"- target_object: {item.get('target_object')}",
        f"- target_attribute: {item.get('target_attribute')}",
        f"- target_attribute_type: {item.get('target_attribute_type')}",
        f"- target_attribute_value: {target_attribute_value_text}",
        f"- target_color_name: {item.get('target_color_name')}",
        f"- target_color_rgb: {item.get('target_color_rgb')}",
    ]

    return "\n".join(prompt_lines)


def build_main_multimodal_messages(
    item: Mapping[str, Any],
    original_image: Any,
    generated_image: Any,
    mask_edit_image: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Costruisce messaggi multimodali per la valutazione principale."""
    system_text = (
        "Si comporta come valutatore qualitativo di image editing archviz. "
        "L'output deve essere JSON valido conforme allo schema richiesto."
    )
    user_text = build_judge_text_prompt(item)

    user_content: List[Dict[str, Any]] = [
        {"type": "text", "text": user_text},
        {"type": "image", "image": original_image},
        {"type": "image", "image": generated_image},
    ]

    # La maschera edit viene aggiunta solo quando esplicitamente abilitata da config.
    if mask_edit_image is not None:
        user_content.append(
            {
                "type": "text",
                "text": (
                    "Immagine 3: mask_edit binaria di riferimento della regione editabile. "
                    "La maschera e informativa e supporta la verifica di localizzazione e preservazione."
                ),
            }
        )
        user_content.append({"type": "image", "image": mask_edit_image})

    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_text}],
        },
        {
            "role": "user",
            "content": user_content,
        },
    ]


def build_repair_messages(raw_text: str) -> List[Dict[str, Any]]:
    """
    Costruisce prompt di safe repair.

    Il repair richiede conversione sintattico-strutturale senza nuova valutazione.
    """
    target_output_version = get_effective_target_output_version()
    schema_example = (
        build_json_schema_example_v2(list(cfg.JUDGE_ACTIVE_CRITERIA))
        if target_output_version == "judge_output_v2"
        else build_json_schema_example_v1(list(cfg.JUDGE_ACTIVE_CRITERIA))
    )
    schema_json = json.dumps(schema_example, ensure_ascii=False, indent=2)

    repair_text = (
        "Il testo seguente deriva da una valutazione gia eseguita. "
        "Non rivalutare immagini e non introdurre nuove informazioni semantiche. "
        "Eseguire solo conversione strutturale in JSON valido. "
        "I punteggi score devono rimanere invariati salvo correzioni tecniche inevitabili.\n\n"
        f"Schema richiesto ({target_output_version}):\n{schema_json}\n\n"
        f"Vincoli obbligatori:\n"
        f"- Restituire un singolo oggetto JSON.\n"
        f"- Il campo criteria deve essere una lista con esattamente {len(cfg.JUDGE_ACTIVE_CRITERIA)} criteri.\n"
        "- Non usare markdown fence.\n"
        "- Non aggiungere testo prima o dopo il JSON.\n\n"
        "Testo da convertire:\n"
        f"{raw_text}\n\n"
        "Restituire esclusivamente JSON valido."
    )

    return [
        # Il ruolo system resta supportato dal chat template e viene mantenuto
        # per delimitare il repair come trasformazione sintattico-strutturale.
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Si comporta come convertitore testo->JSON con preservazione semantica.",
                }
            ],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": repair_text}],
        },
    ]


# -----------------------------------------------------------------------------
# JSON PARSING E VALIDAZIONE
# -----------------------------------------------------------------------------

def strip_markdown_fences(text: str) -> str:
    """Rimuove fence markdown comuni dal testo modello."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    return stripped


def parse_json_with_fallback(raw_text: str) -> Tuple[Optional[Any], str, Optional[str]]:
    """
    Tenta parsing JSON con strategie progressive e diagnostica esplicita.
    """
    stripped = strip_markdown_fences(raw_text)

    try:
        return json.loads(stripped), "parsed_direct", None
    except Exception as exc:
        direct_error = str(exc)

    decoder = json.JSONDecoder()
    for idx, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            obj, end = decoder.raw_decode(stripped[idx:])
            if isinstance(obj, (dict, list)) and end > 0:
                return obj, "parsed_decoder_segment", None
        except Exception:
            continue

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = stripped[first_brace : last_brace + 1]
        try:
            return json.loads(candidate), "parsed_braced_segment", None
        except Exception as exc:
            return None, "parse_failed", f"direct_error={direct_error}; braced_error={exc}"

    return None, "parse_failed", f"direct_error={direct_error}; no_json_object_found"


def canonicalize_alias_token(value: Any) -> Optional[str]:
    """Converte un identificatore in token alfanumerico canonico."""
    text = normalize_string(value)
    if not text:
        return None
    return "".join(ch for ch in text.lower() if ch.isalnum()) or None


def build_criterion_alias_map(
    active_criteria: Sequence[str],
    criterion_name_map: Mapping[str, str],
) -> Dict[str, str]:
    """
    Costruisce una mappa alias->criterion_id per risoluzione robusta e deterministica.

    La mappa include:
    - identificatori canonici (J1..J6) in forma normalizzata;
    - nomi criterio ufficiali in forma normalizzata.
    """
    alias_map: Dict[str, str] = {}
    for criterion_id in active_criteria:
        cid_token = canonicalize_alias_token(criterion_id)
        cname_token = canonicalize_alias_token(criterion_name_map.get(criterion_id))
        if cid_token:
            alias_map[cid_token] = criterion_id
        if cname_token:
            alias_map[cname_token] = criterion_id
    return alias_map


def resolve_criterion_id_from_alias(
    value: Any,
    alias_map: Mapping[str, str],
) -> Optional[str]:
    """Risolve un criterion_id da alias testuale in modo conservativo."""
    token = canonicalize_alias_token(value)
    if not token:
        return None
    return alias_map.get(token)


def normalize_criteria_to_list(
    criteria_raw: Any,
    active_criteria: Sequence[str],
    criterion_name_map: Mapping[str, str],
) -> Tuple[Optional[List[Dict[str, Any]]], List[str], List[str]]:
    """
    Normalizza il campo criteria in lista di oggetti in modo controllato.

    Regole:
    - Se criteria e gia una lista, la funzione valida la risolvibilita degli id.
    - Se criteria e un dizionario, la funzione converte in lista solo quando
      la mappatura ai criterion_id e non ambigua.
    - In caso di ambiguita o dati non risolvibili, la funzione non inventa
      contenuti e restituisce errori espliciti.
    """
    alias_map = build_criterion_alias_map(active_criteria, criterion_name_map)
    errors: List[str] = []
    notes: List[str] = []

    def _register_entry(
        target_id: str,
        entry_payload: Any,
        out_by_id: Dict[str, Dict[str, Any]],
        source_label: str,
    ) -> None:
        if target_id in out_by_id:
            errors.append(f"criteria_duplicate_criterion_id_{target_id}")
            return
        if isinstance(entry_payload, dict):
            candidate = dict(entry_payload)
        else:
            # La conversione conserva il valore originale su score senza inferenze.
            candidate = {"score": entry_payload}
        candidate["criterion_id"] = target_id
        candidate["criterion_name"] = criterion_name_map.get(target_id, target_id)
        candidate["_criteria_source"] = source_label
        out_by_id[target_id] = candidate

    if isinstance(criteria_raw, list):
        notes.append("criteria_input_list")
        by_id: Dict[str, Dict[str, Any]] = {}
        for idx, entry in enumerate(criteria_raw):
            if not isinstance(entry, dict):
                errors.append(f"criteria_list_entry_not_object_at_{idx}")
                continue

            resolved_id = resolve_criterion_id_from_alias(entry.get("criterion_id"), alias_map)
            if resolved_id is None:
                resolved_id = resolve_criterion_id_from_alias(entry.get("criterion_name"), alias_map)
            if resolved_id is None:
                errors.append(f"criteria_list_entry_unresolved_criterion_at_{idx}")
                continue

            _register_entry(resolved_id, entry, by_id, source_label=f"list_index_{idx}")

        if errors:
            return None, errors, notes

        normalized_list = [by_id[cid] for cid in active_criteria if cid in by_id]
        return normalized_list, [], notes

    if isinstance(criteria_raw, dict):
        notes.append("criteria_input_dict")
        by_id = {}
        for raw_key, raw_value in criteria_raw.items():
            resolved_candidates = set()

            key_resolved = resolve_criterion_id_from_alias(raw_key, alias_map)
            if key_resolved is not None:
                resolved_candidates.add(key_resolved)

            if isinstance(raw_value, dict):
                from_value_id = resolve_criterion_id_from_alias(raw_value.get("criterion_id"), alias_map)
                if from_value_id is not None:
                    resolved_candidates.add(from_value_id)
                from_value_name = resolve_criterion_id_from_alias(raw_value.get("criterion_name"), alias_map)
                if from_value_name is not None:
                    resolved_candidates.add(from_value_name)

            if len(resolved_candidates) == 0:
                errors.append(f"criteria_dict_key_unresolved_{str(raw_key)}")
                continue
            if len(resolved_candidates) > 1:
                errors.append(f"criteria_dict_key_ambiguous_{str(raw_key)}")
                continue

            resolved_id = next(iter(resolved_candidates))
            _register_entry(
                resolved_id,
                raw_value,
                by_id,
                source_label=f"dict_key_{str(raw_key)}",
            )

        if errors:
            return None, errors, notes

        notes.append("criteria_dict_converted_to_list")
        normalized_list = [by_id[cid] for cid in active_criteria if cid in by_id]
        return normalized_list, [], notes

    return None, ["criteria_not_list_or_dict"], notes


def build_criteria_map(criteria_value: Any) -> Dict[str, Dict[str, Any]]:
    """Converte la lista criteria in mappa criterion_id -> record criterio."""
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


def validate_and_normalize_judge_payload(
    payload: Any,
    target_output_version: str,
) -> Tuple[bool, Optional[Dict[str, Any]], List[str], str, Dict[str, Any]]:
    """
    Valida e normalizza payload judge in schema v1/v2.

    Il runner usa target_output_version per richiedere v2, ma la funzione
    mantiene compatibilita per letture legacy.
    """
    errors: List[str] = []
    detected_version = "unknown"
    validation_meta: Dict[str, Any] = {
        "criteria_input_type": None,
        "criteria_conversion_notes": [],
        "criteria_input_count": None,
        "criteria_normalized_count": 0,
        "expected_criteria_count": len(cfg.JUDGE_ACTIVE_CRITERIA),
        "enum_normalization_applied": False,
        "enum_normalization_changes": [],
    }

    if not isinstance(payload, dict):
        return False, None, ["payload_not_object"], detected_version, validation_meta

    has_v2_fields = any(
        key in payload
        for key in (
            "overall_band",
            "executive_summary",
            "main_strengths",
            "main_weaknesses",
            "critical_failures",
            "presentation_reason",
            "recommended_use",
        )
    )
    detected_version = "judge_output_v2" if has_v2_fields else "judge_output_v1"

    active_ids = list(cfg.JUDGE_ACTIVE_CRITERIA)
    name_map = get_criterion_name_map()

    criteria_raw = payload.get("criteria")
    validation_meta["criteria_input_type"] = type(criteria_raw).__name__ if criteria_raw is not None else "NoneType"
    if isinstance(criteria_raw, (list, dict)):
        validation_meta["criteria_input_count"] = len(criteria_raw)

    criteria_normalized_list, criteria_pre_errors, criteria_notes = normalize_criteria_to_list(
        criteria_raw=criteria_raw,
        active_criteria=active_ids,
        criterion_name_map=name_map,
    )
    validation_meta["criteria_conversion_notes"] = criteria_notes
    if criteria_pre_errors:
        return False, None, criteria_pre_errors, detected_version, validation_meta

    by_id = build_criteria_map(criteria_normalized_list)

    normalized_criteria: List[Dict[str, Any]] = []
    for criterion_id in active_ids:
        entry = by_id.get(criterion_id)
        if entry is None:
            errors.append(f"criteria_missing_criterion_{criterion_id}")
            continue

        score = coerce_score_to_int(entry.get("score"))
        if score is None or score < 1 or score > 5:
            errors.append(f"criteria_invalid_score_{criterion_id}")

        failure_flag = coerce_bool(entry.get("failure_flag"))
        if failure_flag is None:
            errors.append(f"criteria_invalid_failure_flag_{criterion_id}")

        rationale = normalize_string(entry.get("rationale"))
        if not rationale:
            errors.append(f"criteria_invalid_rationale_{criterion_id}")

        normalized_criteria.append(
            {
                "criterion_id": criterion_id,
                "criterion_name": name_map.get(criterion_id, criterion_id),
                "score": score,
                "rationale": rationale,
                "failure_flag": failure_flag,
            }
        )
    validation_meta["criteria_normalized_count"] = len(normalized_criteria)

    global_notes = normalize_string(payload.get("global_notes"))

    normalized_payload: Dict[str, Any] = {
        "criteria": normalized_criteria,
        "global_notes": global_notes,
    }

    if target_output_version == "judge_output_v2":
        overall_band = normalize_enum_with_alias(
            field_name="overall_band",
            value=payload.get("overall_band"),
            allowed_values=tuple(ALLOWED_OVERALL_BANDS),
            alias_map=OVERALL_BAND_ALIAS_MAP,
            validation_meta=validation_meta,
        )
        executive_summary = normalize_string(payload.get("executive_summary"))
        main_strengths = normalize_string_list(payload.get("main_strengths"), allow_empty=False)
        main_weaknesses = normalize_string_list(payload.get("main_weaknesses"), allow_empty=False)
        critical_failures = normalize_string_list(payload.get("critical_failures"), allow_empty=True)
        presentation_reason = normalize_string(payload.get("presentation_reason"))
        recommended_use = normalize_enum_with_alias(
            field_name="recommended_use",
            value=payload.get("recommended_use"),
            allowed_values=tuple(ALLOWED_RECOMMENDED_USE),
            alias_map=RECOMMENDED_USE_ALIAS_MAP,
            validation_meta=validation_meta,
        )
        texture_preservation_status = normalize_string(payload.get("texture_preservation_status"))
        lighting_consistency_status = normalize_string(payload.get("lighting_consistency_status"))
        attribute_fidelity_status = normalize_string(payload.get("attribute_fidelity_status"))

        if overall_band not in ALLOWED_OVERALL_BANDS:
            errors.append("invalid_overall_band")
        if not executive_summary:
            errors.append("invalid_executive_summary")
        if main_strengths is None:
            errors.append("invalid_main_strengths")
        if main_weaknesses is None:
            errors.append("invalid_main_weaknesses")
        if critical_failures is None:
            errors.append("invalid_critical_failures")
        if not presentation_reason:
            errors.append("invalid_presentation_reason")
        if recommended_use not in ALLOWED_RECOMMENDED_USE:
            errors.append("invalid_recommended_use")
        if (
            texture_preservation_status is not None
            and texture_preservation_status not in ALLOWED_TEXTURE_PRESERVATION_STATUS
        ):
            errors.append("invalid_texture_preservation_status")
        if (
            lighting_consistency_status is not None
            and lighting_consistency_status not in ALLOWED_LIGHTING_CONSISTENCY_STATUS
        ):
            errors.append("invalid_lighting_consistency_status")
        if (
            attribute_fidelity_status is not None
            and attribute_fidelity_status not in ALLOWED_ATTRIBUTE_FIDELITY_STATUS
        ):
            errors.append("invalid_attribute_fidelity_status")

        normalized_payload.update(
            {
                "overall_band": overall_band,
                "executive_summary": executive_summary,
                "main_strengths": main_strengths,
                "main_weaknesses": main_weaknesses,
                "critical_failures": critical_failures if critical_failures is not None else [],
                "presentation_reason": presentation_reason,
                "recommended_use": recommended_use,
                "texture_preservation_status": texture_preservation_status,
                "lighting_consistency_status": lighting_consistency_status,
                "attribute_fidelity_status": attribute_fidelity_status,
                # Il campo legacy viene mantenuto come alias operativo sintetico.
                "global_notes": global_notes or executive_summary,
            }
        )

    is_valid = len(errors) == 0
    return is_valid, (normalized_payload if is_valid else None), errors, detected_version, validation_meta


def extract_scores_from_payload(payload: Any) -> Dict[str, int]:
    """Estrae score criterio da payload parziale o completo."""
    out: Dict[str, int] = {}
    if not isinstance(payload, dict):
        return out

    criteria = payload.get("criteria")
    if not isinstance(criteria, list):
        return out

    for entry in criteria:
        if not isinstance(entry, dict):
            continue
        criterion_id = normalize_string(entry.get("criterion_id"))
        score = coerce_score_to_int(entry.get("score"))
        if criterion_id and score is not None:
            out[criterion_id] = score
    return out


def evaluate_semantic_drift(
    direct_payload: Optional[Any],
    repaired_payload: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Applica semantic repair guard su variazioni score tra parse diretto e repair.
    """
    result: Dict[str, Any] = {
        "enabled": bool(cfg.ENABLE_SEMANTIC_DRIFT_CHECK),
        "checked": False,
        "suspected": False,
        "reasons": [],
        "score_deltas": {},
    }

    if not cfg.ENABLE_SEMANTIC_DRIFT_CHECK:
        result["reasons"].append("semantic_drift_check_disabled")
        return result

    baseline = extract_scores_from_payload(direct_payload)
    repaired = extract_scores_from_payload(repaired_payload)

    if not baseline:
        result["reasons"].append("baseline_scores_unavailable")
        return result

    result["checked"] = True
    max_delta = int(cfg.MAX_SCORE_DELTA_ALLOWED_DURING_REPAIR)

    for criterion_id in sorted(set(baseline.keys()) | set(repaired.keys())):
        old = baseline.get(criterion_id)
        new = repaired.get(criterion_id)
        if old is None or new is None:
            result["suspected"] = True
            result["reasons"].append(f"missing_score_after_repair_{criterion_id}")
            continue
        delta = abs(old - new)
        result["score_deltas"][criterion_id] = {
            "direct_score": old,
            "repaired_score": new,
            "abs_delta": delta,
        }
        if delta > max_delta:
            result["suspected"] = True
            result["reasons"].append(
                f"score_delta_exceeds_limit_{criterion_id}_delta_{delta}_limit_{max_delta}"
            )

    return result


# -----------------------------------------------------------------------------
# SELF-CHECK PARSER/VALIDATORE
# -----------------------------------------------------------------------------

def run_parser_validation_self_check() -> Dict[str, Any]:
    """
    Esegue mini test locali su parsing/normalizzazione/validazione.

    I casi coprono:
    - JSON valido
    - JSON con markdown fences
    - JSON con testo extra prima del blocco
    - criteria come dict convertibile
    - criteria non recuperabile
    """
    target_output_version = get_effective_target_output_version()
    active_criteria = list(cfg.JUDGE_ACTIVE_CRITERIA)
    name_map = get_criterion_name_map()

    valid_payload = build_json_schema_example_v2(active_criteria)
    if target_output_version == "judge_output_v1":
        valid_payload = build_json_schema_example_v1(active_criteria)

    dict_convertible: Dict[str, Any] = dict(valid_payload)
    dict_convertible["criteria"] = {
        criterion_id: {
            "criterion_id": criterion_id,
            "criterion_name": name_map.get(criterion_id, criterion_id),
            "score": 3,
            "rationale": f"Razionale sintetico per {criterion_id}.",
            "failure_flag": False,
        }
        for criterion_id in active_criteria
    }

    dict_unrecoverable: Dict[str, Any] = dict(valid_payload)
    dict_unrecoverable["criteria"] = {
        "classeA": {"score": 3, "rationale": "Struttura non mappabile.", "failure_flag": False},
        "classeB": {"score": 2, "rationale": "Struttura non mappabile.", "failure_flag": True},
    }

    fixtures: List[Dict[str, Any]] = [
        {
            "name": "json_perfettamente_valido",
            "raw_text": json.dumps(valid_payload, ensure_ascii=False),
            "expect_valid": True,
        },
        {
            "name": "json_con_code_fences",
            "raw_text": f"```json\n{json.dumps(valid_payload, ensure_ascii=False, indent=2)}\n```",
            "expect_valid": True,
        },
        {
            "name": "json_con_testo_extra_prima",
            "raw_text": f"Introduzione non richiesta.\n{json.dumps(valid_payload, ensure_ascii=False)}",
            "expect_valid": True,
        },
        {
            "name": "criteria_dict_convertibile",
            "raw_text": json.dumps(dict_convertible, ensure_ascii=False),
            "expect_valid": True,
        },
        {
            "name": "criteria_non_recuperabile",
            "raw_text": json.dumps(dict_unrecoverable, ensure_ascii=False),
            "expect_valid": False,
        },
    ]

    results: List[Dict[str, Any]] = []
    all_passed = True

    for fixture in fixtures:
        parsed_payload, parse_mode, parse_error = parse_json_with_fallback(fixture["raw_text"])
        is_valid, normalized, errors, detected_version, validation_meta = validate_and_normalize_judge_payload(
            parsed_payload,
            target_output_version=target_output_version,
        )
        passed = bool(is_valid) == bool(fixture["expect_valid"])
        all_passed = all_passed and passed
        results.append(
            {
                "name": fixture["name"],
                "expect_valid": fixture["expect_valid"],
                "actual_valid": bool(is_valid),
                "passed": passed,
                "parse_mode": parse_mode,
                "parse_error": parse_error,
                "detected_version": detected_version,
                "validation_errors": errors,
                "validation_meta": validation_meta,
                "normalized_payload_present": normalized is not None,
            }
        )

    return {
        "target_output_version": target_output_version,
        "all_passed": all_passed,
        "tests_count": len(fixtures),
        "results": results,
    }


# -----------------------------------------------------------------------------
# CARICAMENTO MODELLO QWEN3-VL
# -----------------------------------------------------------------------------

def configure_hf_cache_environment(cache_root: Path) -> None:
    """Configura variabili ambiente cache Hugging Face in modo esplicito."""
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root)
    os.environ["TRANSFORMERS_CACHE"] = str(cache_root)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_root)


def load_hf_token_from_file() -> str:
    """Legge il token Hugging Face da file progetto e lo esporta in ambiente."""
    token_path = cfg.PROJECT_ROOT / HF_TOKEN_FILE_RELATIVE_PATH
    if not token_path.exists():
        raise FileNotFoundError(f"File token HF non trovato: {token_path}")

    token = token_path.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError(f"Token HF vuoto nel file: {token_path}")

    os.environ["HF_TOKEN"] = token
    return token


def resolve_torch_dtype(torch_module: Any, dtype_mode: str) -> Any:
    """Risolve dtype torch richiesto con fallback esplicito."""
    mode = str(dtype_mode).strip().lower()

    if mode in {"bfloat16", "bf16"}:
        if torch_module.cuda.is_available():
            is_bf16_supported = getattr(torch_module.cuda, "is_bf16_supported", None)
            if callable(is_bf16_supported) and bool(is_bf16_supported()):
                return torch_module.bfloat16
            log_warning("bfloat16 non supportato su GPU attuale, fallback a float16.")
            return torch_module.float16
        log_warning("bfloat16 richiesto senza GPU, fallback a float32.")
        return torch_module.float32

    if mode in {"float16", "fp16"}:
        if torch_module.cuda.is_available():
            return torch_module.float16
        log_warning("float16 richiesto senza GPU, fallback a float32.")
        return torch_module.float32

    if mode in {"float32", "fp32"}:
        return torch_module.float32

    log_warning(f"TORCH_DTYPE_MODE non riconosciuto ({dtype_mode}), fallback automatico.")
    if torch_module.cuda.is_available():
        return torch_module.float16
    return torch_module.float32


def load_qwen3vl_model_and_processor() -> Tuple[Any, Any, Any]:
    """
    Carica modello e processor Qwen3-VL via Transformers.
    """
    try:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except Exception as exc:
        raise RuntimeError(
            "Import Transformers/PyTorch non riuscito. "
            "In Colab verificare installazione di transformers e torch."
        ) from exc

    configure_hf_cache_environment(cfg.resolve_hf_cache_root(cfg.RUNTIME_MODE))
    hf_token = load_hf_token_from_file()
    hf_cache_root = cfg.resolve_hf_cache_root(cfg.RUNTIME_MODE)

    torch_dtype = resolve_torch_dtype(torch, cfg.TORCH_DTYPE_MODE)
    model_kwargs: Dict[str, Any] = {
        "cache_dir": str(hf_cache_root),
        "device_map": cfg.DEVICE_MAP_MODE,
        "torch_dtype": torch_dtype,
        "token": hf_token,
    }
    if cfg.USE_FLASH_ATTENTION_2:
        model_kwargs["attn_implementation"] = "flash_attention_2"

    log_info(f"Caricamento modello: {cfg.JUDGE_MODEL_ID}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.JUDGE_MODEL_ID,
        **model_kwargs,
    )
    processor = AutoProcessor.from_pretrained(
        cfg.JUDGE_MODEL_ID,
        cache_dir=str(hf_cache_root),
        token=hf_token,
    )
    return model, processor, torch


def infer_input_device(model: Any, torch_module: Any) -> Any:
    """Determina il device su cui inviare gli input prima della generazione."""
    model_device = getattr(model, "device", None)
    if model_device is not None and str(model_device) != "meta":
        return model_device
    if torch_module.cuda.is_available():
        return torch_module.device("cuda:0")
    return torch_module.device("cpu")


def normalize_messages_for_qwen3vl(
    messages: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Normalizza i messaggi in formato robusto per chat template Qwen3-VL.

    La funzione converte varianti legacy del campo content in blocchi tipizzati
    per ridurre incompatibilita tra versioni Transformers e payload eterogenei.
    """
    normalized_messages: List[Dict[str, Any]] = []
    notes: List[str] = []

    for msg_index, message in enumerate(messages):
        role = str(message.get("role") or "user")
        raw_content = message.get("content")
        content_blocks: List[Any]
        if isinstance(raw_content, list):
            content_blocks = list(raw_content)
        elif isinstance(raw_content, dict):
            content_blocks = [raw_content]
            notes.append(f"message_{msg_index}_dict_content_wrapped")
        elif isinstance(raw_content, str):
            content_blocks = [{"type": "text", "text": raw_content}]
            notes.append(f"message_{msg_index}_string_content_wrapped")
        else:
            content_blocks = []
            notes.append(f"message_{msg_index}_content_unusable_type={type(raw_content).__name__}")

        normalized_content: List[Dict[str, Any]] = []
        for block_index, block in enumerate(content_blocks):
            if isinstance(block, str):
                normalized_content.append({"type": "text", "text": block})
                notes.append(f"message_{msg_index}_block_{block_index}_string_to_text")
                continue
            if not isinstance(block, Mapping):
                notes.append(
                    f"message_{msg_index}_block_{block_index}_unsupported_type={type(block).__name__}"
                )
                continue

            block_type = block.get("type")
            if isinstance(block_type, str):
                lowered_type = block_type.strip().lower()
            else:
                lowered_type = None

            if lowered_type == "text":
                text_value = block.get("text")
                if text_value is None:
                    notes.append(f"message_{msg_index}_block_{block_index}_text_missing")
                    continue
                normalized_content.append({"type": "text", "text": str(text_value)})
                continue

            if lowered_type == "image":
                image_value = block.get("image")
                if image_value is None and block.get("url") is not None:
                    image_value = block.get("url")
                    notes.append(f"message_{msg_index}_block_{block_index}_image_from_url")
                if image_value is None and isinstance(block.get("image_url"), Mapping):
                    image_value = block["image_url"].get("url")
                    notes.append(f"message_{msg_index}_block_{block_index}_image_from_image_url")
                if image_value is None:
                    notes.append(f"message_{msg_index}_block_{block_index}_image_missing")
                    continue
                normalized_content.append({"type": "image", "image": image_value})
                continue

            if lowered_type == "image_url":
                image_url = block.get("image_url")
                image_value = image_url.get("url") if isinstance(image_url, Mapping) else None
                if image_value is None:
                    notes.append(f"message_{msg_index}_block_{block_index}_image_url_missing")
                    continue
                normalized_content.append({"type": "image", "image": image_value})
                notes.append(f"message_{msg_index}_block_{block_index}_image_url_to_image")
                continue

            if lowered_type == "video":
                video_value = block.get("video")
                if video_value is None:
                    notes.append(f"message_{msg_index}_block_{block_index}_video_missing")
                    continue
                normalized_content.append({"type": "video", "video": video_value})
                continue

            # Fallback: inferenza tipo da chiavi presenti senza hard-code rigido.
            if block.get("text") is not None:
                normalized_content.append({"type": "text", "text": str(block.get("text"))})
                notes.append(f"message_{msg_index}_block_{block_index}_inferred_text_type")
                continue

            image_value = block.get("image")
            if image_value is None and block.get("url") is not None:
                image_value = block.get("url")
                notes.append(f"message_{msg_index}_block_{block_index}_inferred_image_from_url")
            if image_value is None and isinstance(block.get("image_url"), Mapping):
                image_value = block["image_url"].get("url")
                notes.append(f"message_{msg_index}_block_{block_index}_inferred_image_from_image_url")
            if image_value is not None:
                normalized_content.append({"type": "image", "image": image_value})
                notes.append(f"message_{msg_index}_block_{block_index}_inferred_image_type")
                continue

            if block.get("video") is not None:
                normalized_content.append({"type": "video", "video": block.get("video")})
                notes.append(f"message_{msg_index}_block_{block_index}_inferred_video_type")
                continue

            notes.append(f"message_{msg_index}_block_{block_index}_discarded_unrecognized")

        if not normalized_content:
            normalized_content = [{"type": "text", "text": ""}]
            notes.append(f"message_{msg_index}_empty_content_guard_applied")

        normalized_messages.append(
            {
                "role": role,
                "content": normalized_content,
            }
        )

    return normalized_messages, list(dict.fromkeys(notes))


def extract_images_from_messages(messages: Sequence[Mapping[str, Any]]) -> List[Any]:
    """Estrae immagini dai blocchi contenuto nel formato type=image."""
    images: List[Any] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") != "image":
                continue
            image_value = block.get("image")
            if image_value is None:
                continue
            images.append(image_value)
    return images


def should_use_compatibility_two_stage_fallback(exc: Exception) -> bool:
    """
    Decide se attivare il fallback due-stadi solo per incompatibilita template.

    Il fallback non deve mascherare errori runtime generici.
    """
    lowered = str(exc).lower()
    compatibility_markers = (
        "unexpected keyword argument",
        "return_tensors",
        "return_dict",
        "tokenize",
        "add_generation_prompt",
        "chat template",
        "apply_chat_template",
        "string indices must be integers",
        "list indices must be integers",
        "is not subscriptable",
        "message['content']",
        "message content",
    )
    if any(marker in lowered for marker in compatibility_markers):
        return True
    if isinstance(exc, (TypeError, KeyError, ValueError, AttributeError)):
        if "content" in lowered and ("chat" in lowered or "template" in lowered or "message" in lowered):
            return True
    return False


def raise_inference_error_with_diagnostics(
    exc: Exception,
    inference_diagnostics: Mapping[str, Any],
) -> None:
    """
    Rilancia eccezione inference preservando diagnostica minima strutturata.
    """
    wrapped = RuntimeError(str(exc))
    setattr(wrapped, "inference_diagnostics", dict(inference_diagnostics))
    raise wrapped from exc


def is_primary_inputs_usable(inputs: Any) -> bool:
    """
    Verifica minima usabilita degli input costruiti dal path ufficiale.

    Il controllo evita che un output incompleto del template ufficiale venga
    propagato silenziosamente, attivando invece fallback tracciato.
    """
    if inputs is None:
        return False
    try:
        as_dict = dict(inputs) if not isinstance(inputs, dict) else inputs
    except Exception:
        return False
    input_ids = as_dict.get("input_ids")
    return input_ids is not None


def generate_text_with_qwen3vl(
    model: Any,
    processor: Any,
    torch_module: Any,
    messages: List[Dict[str, Any]],
) -> Tuple[str, Dict[str, Any]]:
    """
    Esegue generazione testuale a partire da messaggi chat e immagini opzionali.

    La funzione privilegia il pattern ufficiale Qwen3-VL in singolo passaggio:
    apply_chat_template(..., tokenize=True, return_dict=True, return_tensors="pt").
    Per compatibilita con versioni precedenti di transformers, la funzione
    mantiene un fallback controllato in due passaggi.
    """
    normalized_messages, normalization_notes = normalize_messages_for_qwen3vl(messages)
    images = extract_images_from_messages(normalized_messages)
    inference_diagnostics: Dict[str, Any] = {
        "qwen3vl_inference_path_used": QWEN3VL_INFERENCE_PATH_OFFICIAL,
        "qwen3vl_inference_path_priority": list(QWEN3VL_INFERENCE_PATH_PRIORITY),
        "primary_inference_attempted": True,
        "primary_inference_error": None,
        "fallback_reason": None,
        "fallback_exception_type": None,
        "message_normalization_applied": bool(normalization_notes),
        "message_normalization_notes": normalization_notes,
    }

    inputs: Any = None
    primary_exception: Optional[Exception] = None
    try:
        inputs = processor.apply_chat_template(
            normalized_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
    except Exception as exc:
        primary_exception = exc
        inference_diagnostics["primary_inference_error"] = str(exc)
        inference_diagnostics["fallback_exception_type"] = type(exc).__name__
        if not should_use_compatibility_two_stage_fallback(exc):
            inference_diagnostics["fallback_reason"] = "primary_exception_not_fallback_eligible"
            raise_inference_error_with_diagnostics(exc, inference_diagnostics)
        inference_diagnostics["fallback_reason"] = "primary_apply_chat_template_incompatible"
    else:
        if not is_primary_inputs_usable(inputs):
            inference_diagnostics["primary_inference_error"] = "primary_inputs_unusable_or_missing_input_ids"
            inference_diagnostics["fallback_reason"] = "primary_output_unusable"
            inference_diagnostics["fallback_exception_type"] = "PrimaryOutputUnusable"
            primary_exception = RuntimeError("primary_inputs_unusable_or_missing_input_ids")

    if primary_exception is not None:
        inference_diagnostics["qwen3vl_inference_path_used"] = QWEN3VL_INFERENCE_PATH_COMPAT_FALLBACK
        log_warning(
            "Fallback compatibilita attivato: path inferenza non ufficiale Qwen3-VL. "
            "Il runner usa compatibility_two_stage_fallback solo quando il path primario fallisce o risulta non usabile. "
            f"dettaglio={primary_exception}"
        )
        try:
            chat_text = processor.apply_chat_template(
                normalized_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if images:
                inputs = processor(text=[chat_text], images=images, return_tensors="pt")
            else:
                inputs = processor(text=[chat_text], return_tensors="pt")
        except Exception as exc:
            if inference_diagnostics.get("fallback_reason") is None:
                inference_diagnostics["fallback_reason"] = "fallback_preparation_failed"
            inference_diagnostics["fallback_exception_type"] = type(exc).__name__
            raise_inference_error_with_diagnostics(exc, inference_diagnostics)
    else:
        log_info("Qwen3-VL inference path used: official_one_pass.")

    try:
        if not isinstance(inputs, dict):
            inputs = dict(inputs)
    except Exception as exc:
        inference_diagnostics["fallback_reason"] = (
            inference_diagnostics.get("fallback_reason")
            or "inputs_cast_to_dict_failed"
        )
        inference_diagnostics["fallback_exception_type"] = type(exc).__name__
        raise_inference_error_with_diagnostics(exc, inference_diagnostics)

    input_device = infer_input_device(model, torch_module)
    for key, value in list(inputs.items()):
        try:
            if hasattr(value, "to"):
                inputs[key] = value.to(input_device)
        except Exception as exc:
            inference_diagnostics["fallback_reason"] = (
                inference_diagnostics.get("fallback_reason")
                or f"inputs_to_device_failed:{key}"
            )
            inference_diagnostics["fallback_exception_type"] = type(exc).__name__
            raise_inference_error_with_diagnostics(exc, inference_diagnostics)

    generation_profile = cfg.resolve_judge_generation_parameters()
    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": int(generation_profile["max_new_tokens"]),
        "do_sample": bool(generation_profile["do_sample"]),
    }
    if bool(generation_profile["do_sample"]):
        generation_kwargs["temperature"] = float(generation_profile["temperature"])
        generation_kwargs["top_p"] = float(generation_profile["top_p"])
        if generation_profile.get("top_k") is not None:
            generation_kwargs["top_k"] = int(generation_profile["top_k"])

    if generation_profile.get("repetition_penalty") is not None:
        generation_kwargs["repetition_penalty"] = float(generation_profile["repetition_penalty"])
    if generation_profile.get("presence_penalty") is not None:
        generation_kwargs["presence_penalty"] = float(generation_profile["presence_penalty"])

    with torch_module.no_grad():
        try:
            output_ids = model.generate(**inputs, **generation_kwargs)
        except (TypeError, ValueError) as exc:
            # Alcune versioni Transformers/model wrappers segnalano kwargs non
            # supportati con TypeError oppure ValueError (es. "not used by the model").
            error_text = str(exc)
            can_retry_without_presence = (
                "presence_penalty" in generation_kwargs
                and "presence_penalty" in error_text
            )
            if can_retry_without_presence:
                log_warning(
                    "presence_penalty non supportato dal runtime corrente. "
                    "Retry automatico senza presence_penalty."
                )
                generation_kwargs.pop("presence_penalty", None)
                inference_diagnostics["generation_kwargs_adjustment"] = "presence_penalty_removed_after_runtime_error"
                try:
                    output_ids = model.generate(**inputs, **generation_kwargs)
                except Exception as retry_exc:
                    inference_diagnostics["fallback_reason"] = (
                        inference_diagnostics.get("fallback_reason")
                        or "model_generate_failed_after_presence_penalty_retry"
                    )
                    inference_diagnostics["fallback_exception_type"] = type(retry_exc).__name__
                    raise_inference_error_with_diagnostics(retry_exc, inference_diagnostics)
            else:
                inference_diagnostics["fallback_reason"] = (
                    inference_diagnostics.get("fallback_reason")
                    or "model_generate_unsupported_kwargs_or_type_error"
                )
                inference_diagnostics["fallback_exception_type"] = type(exc).__name__
                raise_inference_error_with_diagnostics(exc, inference_diagnostics)
        except Exception as exc:
            inference_diagnostics["fallback_reason"] = (
                inference_diagnostics.get("fallback_reason")
                or "model_generate_failed"
            )
            inference_diagnostics["fallback_exception_type"] = type(exc).__name__
            raise_inference_error_with_diagnostics(exc, inference_diagnostics)

    try:
        prompt_tokens = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, prompt_tokens:]
        output_text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            # Il cleanup spazi viene disabilitato per evitare alterazioni del JSON testuale.
            clean_up_tokenization_spaces=False,
        )[0]
    except Exception as exc:
        inference_diagnostics["fallback_reason"] = (
            inference_diagnostics.get("fallback_reason")
            or "postprocess_decode_failed"
        )
        inference_diagnostics["fallback_exception_type"] = type(exc).__name__
        raise_inference_error_with_diagnostics(exc, inference_diagnostics)

    return output_text.strip(), inference_diagnostics


# -----------------------------------------------------------------------------
# PROCESSAMENTO ITEM-LEVEL
# -----------------------------------------------------------------------------

def load_item_images(item: Mapping[str, Any]) -> Tuple[Path, Path, Any, Any]:
    """Carica immagine originale e generata da un record manifest."""
    original_path = resolve_manifest_path_string(item.get("original_image_path"))
    generated_path = resolve_manifest_path_string(item.get("generated_image_path"))

    if original_path is None or generated_path is None:
        raise ValueError("Path immagini assenti nel record manifest.")
    if not original_path.exists():
        raise FileNotFoundError(f"Immagine originale non trovata: {original_path}")
    if not generated_path.exists():
        raise FileNotFoundError(f"Immagine generata non trovata: {generated_path}")

    try:
        from PIL import Image
    except Exception as exc:
        raise RuntimeError("Import PIL non riuscito. Verificare pillow installato.") from exc

    with Image.open(original_path) as orig:
        original_image = orig.convert("RGB")
        original_image.load()
    with Image.open(generated_path) as gen:
        generated_image = gen.convert("RGB")
        generated_image.load()

    return original_path, generated_path, original_image, generated_image


def load_optional_mask_edit_image(item: Mapping[str, Any]) -> Tuple[Optional[Any], Dict[str, Any]]:
    """Carica mask_edit in modo opzionale con diagnostica esplicita della decisione."""
    inclusion_mode = resolve_mask_inclusion_mode()
    diagnostics = {
        "mask_inclusion_mode": inclusion_mode,
        "mask_reference_used": False,
        "mask_reference_reason": None,
        "mask_reference_path": None,
    }

    if inclusion_mode == "disabled":
        diagnostics["mask_reference_reason"] = "disabled_by_config"
        return None, diagnostics

    mask_path = resolve_manifest_path_string(item.get("mask_edit_path"))
    if mask_path is None:
        diagnostics["mask_reference_reason"] = "mask_edit_path_missing_in_manifest"
        if inclusion_mode == "always":
            raise ValueError("mask_edit_path assente ma richiesto in modalita mask=always.")
        return None, diagnostics

    diagnostics["mask_reference_path"] = to_project_relative_str(mask_path) or str(mask_path)
    if not mask_path.exists():
        diagnostics["mask_reference_reason"] = "mask_edit_path_missing_on_disk"
        if inclusion_mode == "always":
            raise FileNotFoundError(f"mask_edit_path richiesto ma non trovato: {mask_path}")
        return None, diagnostics

    try:
        from PIL import Image
    except Exception as exc:
        raise RuntimeError("Import PIL non riuscito. Verificare pillow installato.") from exc

    with Image.open(mask_path) as mask_img:
        mask_edit_image = mask_img.convert("RGB")
        mask_edit_image.load()

    diagnostics["mask_reference_used"] = True
    diagnostics["mask_reference_reason"] = "mask_loaded"
    return mask_edit_image, diagnostics


def build_empty_payload(target_output_version: str) -> Dict[str, Any]:
    """Costruisce payload vuoto coerente con la versione output effettiva."""
    if target_output_version == "judge_output_v1":
        return {
            "criteria": [],
            "global_notes": None,
        }
    return {
        "criteria": [],
        "overall_band": None,
        "executive_summary": None,
        "main_strengths": [],
        "main_weaknesses": [],
        "critical_failures": [],
        "presentation_reason": None,
        "recommended_use": None,
        "texture_preservation_status": None,
        "lighting_consistency_status": None,
        "attribute_fidelity_status": None,
        "global_notes": None,
    }


def write_item_diagnostics(
    diagnostics_path: Path,
    diagnostics_payload: Mapping[str, Any],
) -> None:
    """Salva la diagnostica item-level quando abilitata da config."""
    if not cfg.SAVE_ITEM_DIAGNOSTICS:
        return
    write_json(diagnostics_path, diagnostics_payload, compact=False)


def write_debug_json_if_enabled(path_value: Path, payload: Any) -> None:
    """Salva un JSON diagnostico solo quando la diagnostica item-level e attiva."""
    if not cfg.SAVE_ITEM_DIAGNOSTICS:
        return
    write_json(path_value, payload, compact=False)


def run_safe_repair_stage(
    model: Any,
    processor: Any,
    torch_module: Any,
    raw_text: str,
    parse_stage_history: List[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[Any], str, Optional[str], Dict[str, Any]]:
    """
    Esegue safe repair completo: generation + parse.

    Restituisce:
    - repair_raw_text
    - parsed_payload
    - parse_mode
    - parse_error
    - qwen3vl_inference_diagnostics
    """
    append_stage(
        parse_stage_history,
        stage="safe_repair_generation",
        status="started",
        note="Avvio conversione testo->JSON senza rivalutazione immagini.",
    )

    repair_messages = build_repair_messages(raw_text)
    repair_raw_text, repair_inference_diagnostics = generate_text_with_qwen3vl(
        model=model,
        processor=processor,
        torch_module=torch_module,
        messages=repair_messages,
    )

    append_stage(
        parse_stage_history,
        stage="safe_repair_generation",
        status="completed",
        extra={"qwen3vl_inference_path_used": repair_inference_diagnostics.get("qwen3vl_inference_path_used")},
    )

    append_stage(
        parse_stage_history,
        stage="second_parse",
        status="started",
    )
    parsed_payload, parse_mode, parse_error = parse_json_with_fallback(repair_raw_text)
    append_stage(
        parse_stage_history,
        stage="second_parse",
        status="completed" if parsed_payload is not None else "failed",
        note=parse_mode,
        extra={"parse_error": parse_error},
    )

    return repair_raw_text, parsed_payload, parse_mode, parse_error, repair_inference_diagnostics


def process_single_item(
    item: Mapping[str, Any],
    model: Any,
    processor: Any,
    torch_module: Any,
    item_paths: Mapping[str, Path],
    run_context: Mapping[str, Any],
) -> Dict[str, Any]:
    """Esegue il flusso completo per un item con diagnostica strutturata."""
    timestamp = now_utc_iso()
    target_output_version = get_effective_target_output_version()
    generation_profile = cfg.resolve_judge_generation_parameters()
    generation_profile_name = str(generation_profile.get("profile"))
    parse_stage_history: List[Dict[str, Any]] = []

    diagnostics: Dict[str, Any] = {
        "item_id": item.get("item_id"),
        "short_item_id": item.get("short_item_id"),
        "parse_stage_history": parse_stage_history,
        "error_type": None,
        "validation_errors": [],
        "repair_was_attempted": False,
        "repair_succeeded": False,
        "semantic_drift_check": {},
        "semantic_drift_suspected": False,
        "qwen3vl_generation_profile": generation_profile_name,
        "qwen3vl_inference_path_used": None,
        "qwen3vl_repair_inference_path_used": None,
        "primary_inference_attempted": None,
        "primary_inference_error": None,
        "fallback_reason": None,
        "fallback_exception_type": None,
        "mask_inclusion_mode": resolve_mask_inclusion_mode(),
        "mask_reference_used": False,
        "mask_reference_reason": None,
        "mask_reference_path": None,
    }

    normalized_payload: Optional[Dict[str, Any]] = None
    direct_parsed_payload: Optional[Any] = None
    repair_parsed_payload: Optional[Any] = None
    direct_detected_version = "unknown"
    effective_detected_version = "unknown"
    direct_validation_meta: Dict[str, Any] = {}
    second_validation_meta: Dict[str, Any] = {}
    repair_raw_text: Optional[str] = None
    direct_parse_mode: str = "not_executed"
    direct_parse_error: Optional[str] = None
    repair_parse_mode: str = "not_executed"
    repair_parse_error: Optional[str] = None
    direct_inference_path_used: Optional[str] = None
    repair_inference_path_used: Optional[str] = None
    direct_inference_diagnostics: Dict[str, Any] = {}
    repair_inference_diagnostics: Dict[str, Any] = {}
    raw_text = ""

    parse_status = PARSE_STATUS_INVALID_PARSE
    schema_status = SCHEMA_STATUS_INVALID
    is_json_valid = False
    repair_attempted = False
    repair_successful = False

    try:
        append_stage(parse_stage_history, stage="raw_generation", status="started")
        original_path, generated_path, original_image, generated_image = load_item_images(item)
        mask_edit_image, mask_reference_diagnostics = load_optional_mask_edit_image(item)
        diagnostics.update(mask_reference_diagnostics)
        messages = build_main_multimodal_messages(
            item=item,
            original_image=original_image,
            generated_image=generated_image,
            mask_edit_image=mask_edit_image,
        )
        try:
            raw_text, direct_inference_diagnostics = generate_text_with_qwen3vl(
                model=model,
                processor=processor,
                torch_module=torch_module,
                messages=messages,
            )
        except Exception as exc:
            inherited_diagnostics = getattr(exc, "inference_diagnostics", None)
            if isinstance(inherited_diagnostics, Mapping):
                direct_inference_diagnostics = dict(inherited_diagnostics)
                diagnostics["qwen3vl_inference_path_used"] = direct_inference_diagnostics.get(
                    "qwen3vl_inference_path_used"
                )
                diagnostics["primary_inference_attempted"] = direct_inference_diagnostics.get(
                    "primary_inference_attempted"
                )
                diagnostics["primary_inference_error"] = direct_inference_diagnostics.get(
                    "primary_inference_error"
                ) or str(exc)
                diagnostics["fallback_reason"] = direct_inference_diagnostics.get("fallback_reason")
                diagnostics["fallback_exception_type"] = direct_inference_diagnostics.get(
                    "fallback_exception_type"
                ) or type(exc).__name__
            else:
                diagnostics["qwen3vl_inference_path_used"] = QWEN3VL_INFERENCE_PATH_OFFICIAL
                diagnostics["primary_inference_attempted"] = True
                diagnostics["primary_inference_error"] = str(exc)
                diagnostics["fallback_reason"] = "primary_exception_unhandled"
                diagnostics["fallback_exception_type"] = type(exc).__name__
            raise
        direct_inference_path_used = direct_inference_diagnostics.get("qwen3vl_inference_path_used")
        diagnostics["qwen3vl_inference_path_used"] = direct_inference_path_used
        diagnostics["primary_inference_attempted"] = direct_inference_diagnostics.get("primary_inference_attempted")
        diagnostics["primary_inference_error"] = direct_inference_diagnostics.get("primary_inference_error")
        diagnostics["fallback_reason"] = direct_inference_diagnostics.get("fallback_reason")
        diagnostics["fallback_exception_type"] = direct_inference_diagnostics.get("fallback_exception_type")
        append_stage(
            parse_stage_history,
            stage="raw_generation",
            status="completed",
            extra={
                "mask_inclusion_mode": diagnostics.get("mask_inclusion_mode"),
                "mask_reference_used": diagnostics.get("mask_reference_used"),
                "mask_reference_reason": diagnostics.get("mask_reference_reason"),
                "qwen3vl_inference_path_used": direct_inference_path_used,
                "primary_inference_attempted": direct_inference_diagnostics.get("primary_inference_attempted"),
                "primary_inference_error": direct_inference_diagnostics.get("primary_inference_error"),
                "fallback_reason": direct_inference_diagnostics.get("fallback_reason"),
                "fallback_exception_type": direct_inference_diagnostics.get("fallback_exception_type"),
            },
        )

        if cfg.SAVE_RAW_RESPONSE:
            item_paths["raw_response_path"].write_text(raw_text, encoding="utf-8")

        append_stage(parse_stage_history, stage="direct_parse", status="started")
        direct_parsed_payload, direct_parse_mode, direct_parse_error = parse_json_with_fallback(raw_text)
        append_stage(
            parse_stage_history,
            stage="direct_parse",
            status="completed" if direct_parsed_payload is not None else "failed",
            note=direct_parse_mode,
            extra={"parse_error": direct_parse_error},
        )

        append_stage(parse_stage_history, stage="schema_validation_direct", status="started")
        direct_valid, direct_normalized, direct_errors, direct_detected_version, direct_validation_meta = validate_and_normalize_judge_payload(
            direct_parsed_payload,
            target_output_version=target_output_version,
        )
        effective_detected_version = direct_detected_version
        append_stage(
            parse_stage_history,
            stage="schema_validation_direct",
            status="completed" if direct_valid else "failed",
            extra={
                "validation_errors": direct_errors,
                "detected_version": direct_detected_version,
                "validation_meta": direct_validation_meta,
            },
        )

        diagnostics["validation_errors"] = list(direct_errors)

        if direct_valid and direct_normalized is not None:
            normalized_payload = direct_normalized
            parse_status = PARSE_STATUS_FULLY_VALID_DIRECT
            schema_status = SCHEMA_STATUS_VALID
            is_json_valid = True
            diagnostics["error_type"] = None
        else:
            repair_attempted = True
            diagnostics["repair_was_attempted"] = True

            (
                repair_raw_text,
                repair_parsed_payload,
                repair_parse_mode,
                repair_parse_error,
                repair_inference_diagnostics,
            ) = run_safe_repair_stage(
                model=model,
                processor=processor,
                torch_module=torch_module,
                raw_text=raw_text,
                parse_stage_history=parse_stage_history,
            )
            repair_inference_path_used = repair_inference_diagnostics.get("qwen3vl_inference_path_used")
            diagnostics["qwen3vl_repair_inference_path_used"] = repair_inference_path_used

            if cfg.SAVE_REPAIR_RESPONSE and repair_raw_text is not None:
                item_paths["repair_raw_response_path"].write_text(repair_raw_text, encoding="utf-8")

            append_stage(parse_stage_history, stage="schema_validation_second", status="started")
            second_valid, second_normalized, second_errors, second_detected_version, second_validation_meta = validate_and_normalize_judge_payload(
                repair_parsed_payload,
                target_output_version=target_output_version,
            )
            append_stage(
                parse_stage_history,
                stage="schema_validation_second",
                status="completed" if second_valid else "failed",
                extra={
                    "validation_errors": second_errors,
                    "detected_version": second_detected_version,
                    "validation_meta": second_validation_meta,
                },
            )

            diagnostics["validation_errors"] = list(second_errors)

            if second_valid and second_normalized is not None:
                repair_successful = True
                diagnostics["repair_succeeded"] = True
                normalized_payload = second_normalized
                effective_detected_version = second_detected_version
                parse_status = PARSE_STATUS_VALID_AFTER_SAFE_REPAIR
                schema_status = SCHEMA_STATUS_VALID
                is_json_valid = True

                drift_result = evaluate_semantic_drift(
                    direct_payload=direct_parsed_payload,
                    repaired_payload=second_normalized,
                )
                diagnostics["semantic_drift_check"] = drift_result
                diagnostics["semantic_drift_suspected"] = bool(drift_result.get("suspected"))

                append_stage(
                    parse_stage_history,
                    stage="semantic_repair_guard",
                    status="completed" if drift_result.get("checked") else "skipped",
                    extra={
                        "semantic_drift_suspected": bool(drift_result.get("suspected")),
                        "semantic_drift_reasons": drift_result.get("reasons", []),
                    },
                )

                if drift_result.get("suspected"):
                    parse_status = PARSE_STATUS_SEMANTIC_DRIFT_SUSPECTED
                    diagnostics["error_type"] = "semantic_drift_suspected"
                    if cfg.SEMANTIC_DRIFT_POLICY == "fail_on_drift":
                        is_json_valid = False
            else:
                # Il parse puo fallire totalmente oppure produrre JSON con schema non valido.
                if repair_parsed_payload is None:
                    parse_status = PARSE_STATUS_INVALID_PARSE
                    diagnostics["error_type"] = "invalid_parse_after_repair"
                else:
                    parse_status = PARSE_STATUS_INVALID_SCHEMA
                    diagnostics["error_type"] = "invalid_schema_after_repair"
                schema_status = SCHEMA_STATUS_INVALID
                is_json_valid = False

        extracted_payload_report = {
            "item_id": item.get("item_id"),
            "short_item_id": item.get("short_item_id"),
            "qwen3vl_generation_profile": generation_profile_name,
            "mask_inclusion_mode": diagnostics.get("mask_inclusion_mode"),
            "mask_reference_used": diagnostics.get("mask_reference_used"),
            "mask_reference_reason": diagnostics.get("mask_reference_reason"),
            "mask_reference_path": diagnostics.get("mask_reference_path"),
            "qwen3vl_inference_path_used": direct_inference_path_used,
            "qwen3vl_inference_diagnostics": direct_inference_diagnostics,
            "qwen3vl_repair_inference_path_used": repair_inference_path_used,
            "qwen3vl_repair_inference_diagnostics": repair_inference_diagnostics,
            "direct_parse_mode": direct_parse_mode,
            "direct_parse_error": direct_parse_error,
            "direct_parsed_payload": direct_parsed_payload,
            "repair_parse_mode": repair_parse_mode,
            "repair_parse_error": repair_parse_error,
            "repair_parsed_payload": repair_parsed_payload,
        }
        write_debug_json_if_enabled(item_paths["extracted_payload_path"], extracted_payload_report)

        validation_report_payload = {
            "item_id": item.get("item_id"),
            "short_item_id": item.get("short_item_id"),
            "target_output_version": target_output_version,
            "qwen3vl_generation_profile": generation_profile_name,
            "mask_inclusion_mode": diagnostics.get("mask_inclusion_mode"),
            "mask_reference_used": diagnostics.get("mask_reference_used"),
            "mask_reference_reason": diagnostics.get("mask_reference_reason"),
            "mask_reference_path": diagnostics.get("mask_reference_path"),
            "qwen3vl_inference_path_used": direct_inference_path_used,
            "qwen3vl_inference_diagnostics": direct_inference_diagnostics,
            "qwen3vl_repair_inference_path_used": repair_inference_path_used,
            "qwen3vl_repair_inference_diagnostics": repair_inference_diagnostics,
            "direct_parse_mode": direct_parse_mode,
            "direct_parse_error": direct_parse_error,
            "direct_extra_text_detected": direct_parse_mode in {"parsed_decoder_segment", "parsed_braced_segment"},
            "repair_parse_mode": repair_parse_mode if repair_attempted else None,
            "repair_parse_error": repair_parse_error if repair_attempted else None,
            "direct_validation": {
                "detected_version": direct_detected_version,
                "is_valid": bool(direct_valid),
                "errors": list(direct_errors),
                "meta": direct_validation_meta,
            },
            "second_validation": {
                "detected_version": second_detected_version if repair_attempted else None,
                "is_valid": bool(second_valid) if repair_attempted else None,
                "errors": list(second_errors) if repair_attempted else [],
                "meta": second_validation_meta if repair_attempted else {},
            },
            "effective_detected_version": effective_detected_version,
            "final_parse_status": parse_status,
            "final_schema_status": schema_status,
            "is_json_valid": bool(is_json_valid),
        }
        write_debug_json_if_enabled(item_paths["validation_report_path"], validation_report_payload)

        repair_report_payload = {
            "item_id": item.get("item_id"),
            "short_item_id": item.get("short_item_id"),
            "qwen3vl_generation_profile": generation_profile_name,
            "mask_inclusion_mode": diagnostics.get("mask_inclusion_mode"),
            "mask_reference_used": diagnostics.get("mask_reference_used"),
            "mask_reference_reason": diagnostics.get("mask_reference_reason"),
            "qwen3vl_repair_inference_path_used": repair_inference_path_used,
            "qwen3vl_repair_inference_diagnostics": repair_inference_diagnostics,
            "repair_was_attempted": bool(repair_attempted),
            "repair_succeeded": bool(repair_successful),
            "repair_parse_mode": repair_parse_mode if repair_attempted else None,
            "repair_parse_error": repair_parse_error if repair_attempted else None,
            "semantic_drift_check": diagnostics.get("semantic_drift_check"),
            "semantic_drift_suspected": bool(diagnostics.get("semantic_drift_suspected")),
        }
        write_debug_json_if_enabled(item_paths["repair_report_path"], repair_report_payload)

        if normalized_payload is not None:
            write_json(item_paths["normalized_payload_path"], normalized_payload, compact=False)

        merged_payload = build_empty_payload(target_output_version)
        if normalized_payload is not None:
            merged_payload.update(normalized_payload)

        final_payload: Dict[str, Any] = {
            "judge_output_version": target_output_version,
            "judge_output_version_detected": effective_detected_version,
            "judge_system_version": cfg.JUDGE_SYSTEM_VERSION,
            "judge_prompt_version": cfg.JUDGE_PROMPT_VERSION,
            "judge_rubric_version": cfg.JUDGE_RUBRIC_VERSION,
            "model_id": cfg.JUDGE_MODEL_ID,
            "timestamp": timestamp,
            "run_id": item.get("run_id"),
            "run_family": item.get("run_family"),
            "scene_id": item.get("scene_id"),
            "sample_id": item.get("sample_id"),
            "mode": item.get("mode"),
            "source_type": item.get("source_type"),
            "item_id": item.get("item_id"),
            "short_item_id": item.get("short_item_id"),
            "selection_order": item.get("selection_order"),
            "selection_mode": run_context.get("selection_mode"),
            "selection_source": run_context.get("selection_source"),
            "is_subset_run": bool(run_context.get("is_subset_run")),
            "subset_reason": run_context.get("subset_reason"),
            "manifest_jsonl_path": run_context.get("manifest_jsonl_path"),
            "manifest_jsonl_relative_path": run_context.get("manifest_jsonl_relative_path"),
            "matching_reliability": item.get("matching_reliability"),
            "original_image_path": item.get("original_image_path"),
            "generated_image_path": item.get("generated_image_path"),
            "mask_edit_path": item.get("mask_edit_path"),
            "mask_protect_path": item.get("mask_protect_path"),
            "mask_border_path": item.get("mask_border_path"),
            "metadata_json_path": item.get("metadata_json_path"),
            "instruction_text": item.get("instruction_text"),
            "instruction_source": item.get("instruction_source"),
            "instruction_reliability": item.get("instruction_reliability"),
            "target_object": item.get("target_object"),
            "target_attribute": item.get("target_attribute"),
            "target_attribute_type": item.get("target_attribute_type"),
            "target_attribute_value": item.get("target_attribute_value"),
            "target_color_name": item.get("target_color_name"),
            "target_color_rgb": item.get("target_color_rgb"),
            "task_type": item.get("task_type"),
            "edit_protocol_type": item.get("edit_protocol_type"),
            "external_mask_usage_mode": item.get("external_mask_usage_mode"),
            "mask_usage_semantics_source": item.get("mask_usage_semantics_source"),
            "use_mask": item.get("use_mask"),
            "input_fidelity": item.get("input_fidelity"),
            "relative_original_path": item.get("relative_original_path"),
            "relative_generated_path": item.get("relative_generated_path"),
            "generated_image_basename": extract_generated_image_basename(item),
            "runner_item_dir_name": item_paths.get("item_dir_name"),
            "runner_item_dir": to_project_relative_str(item_paths["item_dir"]),
            "raw_response_path": (
                to_project_relative_str(item_paths["raw_response_path"])
                if cfg.SAVE_RAW_RESPONSE and item_paths["raw_response_path"].exists()
                else None
            ),
            "repair_raw_response_path": (
                to_project_relative_str(item_paths["repair_raw_response_path"])
                if cfg.SAVE_REPAIR_RESPONSE and item_paths["repair_raw_response_path"].exists()
                else None
            ),
            "normalized_payload_path": (
                to_project_relative_str(item_paths["normalized_payload_path"])
                if item_paths["normalized_payload_path"].exists()
                else None
            ),
            "extracted_payload_path": (
                to_project_relative_str(item_paths["extracted_payload_path"])
                if item_paths["extracted_payload_path"].exists()
                else None
            ),
            "validation_report_path": (
                to_project_relative_str(item_paths["validation_report_path"])
                if item_paths["validation_report_path"].exists()
                else None
            ),
            "repair_report_path": (
                to_project_relative_str(item_paths["repair_report_path"])
                if item_paths["repair_report_path"].exists()
                else None
            ),
            "diagnostics_path": to_project_relative_str(item_paths["diagnostics_path"]),
            "parse_status": parse_status,
            "schema_status": schema_status,
            "is_json_valid": bool(is_json_valid),
            "was_repair_attempted": bool(repair_attempted),
            "was_repair_successful": bool(repair_successful),
            "semantic_drift_suspected": bool(diagnostics.get("semantic_drift_suspected")),
            "semantic_drift_details": diagnostics.get("semantic_drift_check"),
            "qwen3vl_inference_path_used": diagnostics.get("qwen3vl_inference_path_used"),
            "qwen3vl_repair_inference_path_used": diagnostics.get("qwen3vl_repair_inference_path_used"),
            "primary_inference_attempted": diagnostics.get("primary_inference_attempted"),
            "primary_inference_error": diagnostics.get("primary_inference_error"),
            "fallback_reason": diagnostics.get("fallback_reason"),
            "fallback_exception_type": diagnostics.get("fallback_exception_type"),
            "mask_inclusion_mode": diagnostics.get("mask_inclusion_mode"),
            "mask_reference_used": diagnostics.get("mask_reference_used"),
            "mask_reference_reason": diagnostics.get("mask_reference_reason"),
            "mask_reference_path": diagnostics.get("mask_reference_path"),
            "criteria": merged_payload.get("criteria", []),
            "overall_band": merged_payload.get("overall_band"),
            "executive_summary": merged_payload.get("executive_summary"),
            "main_strengths": merged_payload.get("main_strengths", []),
            "main_weaknesses": merged_payload.get("main_weaknesses", []),
            "critical_failures": merged_payload.get("critical_failures", []),
            "presentation_reason": merged_payload.get("presentation_reason"),
            "recommended_use": merged_payload.get("recommended_use"),
            "texture_preservation_status": merged_payload.get("texture_preservation_status"),
            "lighting_consistency_status": merged_payload.get("lighting_consistency_status"),
            "attribute_fidelity_status": merged_payload.get("attribute_fidelity_status"),
            "global_notes": merged_payload.get("global_notes"),
            "error_type": diagnostics.get("error_type"),
            "validation_errors": diagnostics.get("validation_errors", []),
        }

        write_item_diagnostics(item_paths["diagnostics_path"], diagnostics)
        return final_payload

    except Exception as exc:
        diagnostics["error_type"] = "exception_during_item_processing"
        diagnostics["validation_errors"] = diagnostics.get("validation_errors", [])
        append_stage(
            parse_stage_history,
            stage="final_packaging",
            status="failed",
            note=str(exc),
        )

        if raw_text and cfg.SAVE_RAW_RESPONSE:
            try:
                item_paths["raw_response_path"].write_text(raw_text, encoding="utf-8")
            except Exception:
                pass
        if repair_raw_text and cfg.SAVE_REPAIR_RESPONSE:
            try:
                item_paths["repair_raw_response_path"].write_text(repair_raw_text, encoding="utf-8")
            except Exception:
                pass

        try:
            write_debug_json_if_enabled(
                item_paths["extracted_payload_path"],
                {
                    "item_id": item.get("item_id"),
                    "short_item_id": item.get("short_item_id"),
                    "qwen3vl_generation_profile": generation_profile_name,
                    "mask_inclusion_mode": diagnostics.get("mask_inclusion_mode"),
                    "mask_reference_used": diagnostics.get("mask_reference_used"),
                    "mask_reference_reason": diagnostics.get("mask_reference_reason"),
                    "mask_reference_path": diagnostics.get("mask_reference_path"),
                    "qwen3vl_inference_path_used": direct_inference_path_used,
                    "qwen3vl_inference_diagnostics": direct_inference_diagnostics,
                    "qwen3vl_repair_inference_path_used": repair_inference_path_used,
                    "qwen3vl_repair_inference_diagnostics": repair_inference_diagnostics,
                    "direct_parse_mode": direct_parse_mode,
                    "direct_parse_error": direct_parse_error,
                    "direct_parsed_payload": direct_parsed_payload,
                    "repair_parse_mode": repair_parse_mode,
                    "repair_parse_error": repair_parse_error,
                    "repair_parsed_payload": repair_parsed_payload,
                },
            )
            write_debug_json_if_enabled(
                item_paths["validation_report_path"],
                {
                    "item_id": item.get("item_id"),
                    "short_item_id": item.get("short_item_id"),
                    "target_output_version": target_output_version,
                    "qwen3vl_generation_profile": generation_profile_name,
                    "mask_inclusion_mode": diagnostics.get("mask_inclusion_mode"),
                    "mask_reference_used": diagnostics.get("mask_reference_used"),
                    "mask_reference_reason": diagnostics.get("mask_reference_reason"),
                    "qwen3vl_inference_path_used": direct_inference_path_used,
                    "qwen3vl_inference_diagnostics": direct_inference_diagnostics,
                    "qwen3vl_repair_inference_path_used": repair_inference_path_used,
                    "qwen3vl_repair_inference_diagnostics": repair_inference_diagnostics,
                    "direct_validation_meta": direct_validation_meta,
                    "second_validation_meta": second_validation_meta,
                    "validation_errors": diagnostics.get("validation_errors", []),
                    "error_type": diagnostics.get("error_type"),
                    "exception_message": str(exc),
                },
            )
            write_debug_json_if_enabled(
                item_paths["repair_report_path"],
                {
                    "item_id": item.get("item_id"),
                    "short_item_id": item.get("short_item_id"),
                    "qwen3vl_generation_profile": generation_profile_name,
                    "mask_inclusion_mode": diagnostics.get("mask_inclusion_mode"),
                    "mask_reference_used": diagnostics.get("mask_reference_used"),
                    "mask_reference_reason": diagnostics.get("mask_reference_reason"),
                    "qwen3vl_repair_inference_path_used": repair_inference_path_used,
                    "qwen3vl_repair_inference_diagnostics": repair_inference_diagnostics,
                    "repair_was_attempted": bool(diagnostics.get("repair_was_attempted")),
                    "repair_succeeded": bool(diagnostics.get("repair_succeeded")),
                    "semantic_drift_check": diagnostics.get("semantic_drift_check"),
                    "semantic_drift_suspected": bool(diagnostics.get("semantic_drift_suspected")),
                    "exception_message": str(exc),
                },
            )
        except Exception:
            pass

        write_item_diagnostics(item_paths["diagnostics_path"], diagnostics)

        return {
            "judge_output_version": target_output_version,
            "judge_system_version": cfg.JUDGE_SYSTEM_VERSION,
            "judge_prompt_version": cfg.JUDGE_PROMPT_VERSION,
            "judge_rubric_version": cfg.JUDGE_RUBRIC_VERSION,
            "model_id": cfg.JUDGE_MODEL_ID,
            "timestamp": timestamp,
            "item_id": item.get("item_id"),
            "short_item_id": item.get("short_item_id"),
            "selection_order": item.get("selection_order"),
            "scene_id": item.get("scene_id"),
            "sample_id": item.get("sample_id"),
            "run_family": item.get("run_family"),
            "run_id": item.get("run_id"),
            "mode": item.get("mode"),
            "source_type": item.get("source_type"),
            "matching_reliability": item.get("matching_reliability"),
            "relative_original_path": item.get("relative_original_path"),
            "relative_generated_path": item.get("relative_generated_path"),
            "generated_image_basename": extract_generated_image_basename(item),
            "runner_item_dir_name": item_paths.get("item_dir_name"),
            "original_image_path": item.get("original_image_path"),
            "generated_image_path": item.get("generated_image_path"),
            "mask_edit_path": item.get("mask_edit_path"),
            "mask_protect_path": item.get("mask_protect_path"),
            "mask_border_path": item.get("mask_border_path"),
            "runner_item_dir": to_project_relative_str(item_paths["item_dir"]),
            "instruction_text": item.get("instruction_text"),
            "instruction_source": item.get("instruction_source"),
            "instruction_reliability": item.get("instruction_reliability"),
            "target_object": item.get("target_object"),
            "target_attribute": item.get("target_attribute"),
            "target_attribute_type": item.get("target_attribute_type"),
            "target_attribute_value": item.get("target_attribute_value"),
            "target_color_name": item.get("target_color_name"),
            "target_color_rgb": item.get("target_color_rgb"),
            "task_type": item.get("task_type"),
            "edit_protocol_type": item.get("edit_protocol_type"),
            "external_mask_usage_mode": item.get("external_mask_usage_mode"),
            "mask_usage_semantics_source": item.get("mask_usage_semantics_source"),
            "use_mask": item.get("use_mask"),
            "input_fidelity": item.get("input_fidelity"),
            "raw_response_path": (
                to_project_relative_str(item_paths["raw_response_path"])
                if item_paths["raw_response_path"].exists()
                else None
            ),
            "repair_raw_response_path": (
                to_project_relative_str(item_paths["repair_raw_response_path"])
                if item_paths["repair_raw_response_path"].exists()
                else None
            ),
            "extracted_payload_path": (
                to_project_relative_str(item_paths["extracted_payload_path"])
                if item_paths["extracted_payload_path"].exists()
                else None
            ),
            "validation_report_path": (
                to_project_relative_str(item_paths["validation_report_path"])
                if item_paths["validation_report_path"].exists()
                else None
            ),
            "repair_report_path": (
                to_project_relative_str(item_paths["repair_report_path"])
                if item_paths["repair_report_path"].exists()
                else None
            ),
            "diagnostics_path": to_project_relative_str(item_paths["diagnostics_path"]),
            "parse_status": PARSE_STATUS_INVALID_PARSE,
            "schema_status": SCHEMA_STATUS_INVALID,
            "is_json_valid": False,
            "was_repair_attempted": bool(diagnostics.get("repair_was_attempted")),
            "was_repair_successful": False,
            "semantic_drift_suspected": False,
            "qwen3vl_inference_path_used": diagnostics.get("qwen3vl_inference_path_used"),
            "qwen3vl_repair_inference_path_used": diagnostics.get("qwen3vl_repair_inference_path_used"),
            "primary_inference_attempted": diagnostics.get("primary_inference_attempted"),
            "primary_inference_error": diagnostics.get("primary_inference_error"),
            "fallback_reason": diagnostics.get("fallback_reason"),
            "fallback_exception_type": diagnostics.get("fallback_exception_type"),
            "mask_inclusion_mode": diagnostics.get("mask_inclusion_mode"),
            "mask_reference_used": diagnostics.get("mask_reference_used"),
            "mask_reference_reason": diagnostics.get("mask_reference_reason"),
            "mask_reference_path": diagnostics.get("mask_reference_path"),
            "criteria": [],
            "overall_band": None,
            "executive_summary": None,
            "main_strengths": [],
            "main_weaknesses": [],
            "critical_failures": [],
            "presentation_reason": None,
            "recommended_use": None,
            "texture_preservation_status": None,
            "lighting_consistency_status": None,
            "attribute_fidelity_status": None,
            "global_notes": None,
            "error_type": "exception_during_item_processing",
            "error_message": str(exc),
            "validation_errors": diagnostics.get("validation_errors", []),
        }


# -----------------------------------------------------------------------------
# OUTPUT RUN-LEVEL
# -----------------------------------------------------------------------------

def write_csv(path_value: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    """Scrive righe in CSV UTF-8 con ordine colonne stabile."""
    with path_value.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


def build_run_items_index_rows(
    outputs_by_item: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Costruisce righe indicizzate per tracciabilita item-level."""
    rows: List[Dict[str, Any]] = []
    for item in outputs_by_item:
        rows.append(
            {
                "item_id": item.get("item_id"),
                "short_item_id": item.get("short_item_id"),
                "selection_order": item.get("selection_order"),
                "scene_id": item.get("scene_id"),
                "sample_id": item.get("sample_id"),
                "run_family": item.get("run_family"),
                "run_id": item.get("run_id"),
                "source_type": item.get("source_type"),
                "mode": item.get("mode"),
                "parse_status": item.get("parse_status"),
                "schema_status": item.get("schema_status"),
                "judge_output_version": item.get("judge_output_version"),
                "item_dir_name": item.get("runner_item_dir_name"),
                "item_dir": item.get("runner_item_dir"),
                "generated_image_basename": item.get("generated_image_basename"),
                "original_image_path": item.get("original_image_path"),
                "generated_image_path": item.get("generated_image_path"),
                "is_json_valid": item.get("is_json_valid"),
                "semantic_drift_suspected": item.get("semantic_drift_suspected"),
            }
        )
    return rows


def build_subset_note(selection_metadata: Mapping[str, Any]) -> str:
    """Costruisce una nota subset leggibile e riusabile nei report."""
    selected = int(selection_metadata.get("total_selected_items", 0) or 0)
    available = int(selection_metadata.get("total_available_manifest_items", 0) or 0)
    reason = normalize_string(selection_metadata.get("subset_reason")) or "motivazione non specificata"
    if bool(selection_metadata.get("is_subset_run")):
        return f"Run subset: {selected} item selezionati su {available} disponibili. Motivo: {reason}."
    return f"Run completo: {selected} item su {available} disponibili."


def build_score_vector_diagnostics(
    final_outputs: Sequence[Mapping[str, Any]],
    selection_metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Valuta la diversita dei vettori score J1-J6 per subset piccoli.

    Il controllo non invalida la run: produce solo warning diagnostico quando
    molti item validi condividono lo stesso profilo punteggi.
    """
    valid_items = [row for row in final_outputs if bool(row.get("is_json_valid"))]
    vectors: List[Tuple[Optional[int], ...]] = []
    for row in valid_items:
        criteria = row.get("criteria")
        if not isinstance(criteria, list):
            continue
        score_by_id: Dict[str, Optional[int]] = {}
        for entry in criteria:
            if not isinstance(entry, Mapping):
                continue
            cid = normalize_string(entry.get("criterion_id"))
            if not cid:
                continue
            score_by_id[cid] = coerce_score_to_int(entry.get("score"))
        vector = tuple(score_by_id.get(cid) for cid in cfg.JUDGE_ACTIVE_CRITERIA)
        if any(value is not None for value in vector):
            vectors.append(vector)

    vector_counter: Counter = Counter(vectors)
    most_common_count = 0
    most_common_vector: Optional[Tuple[Optional[int], ...]] = None
    if vector_counter:
        most_common_vector, most_common_count = vector_counter.most_common(1)[0]

    valid_count = len(vectors)
    ratio = (float(most_common_count) / float(valid_count)) if valid_count > 0 else None
    is_subset = bool(selection_metadata.get("is_subset_run"))
    warning_triggered = bool(
        is_subset
        and valid_count >= 2
        and valid_count <= int(getattr(cfg, "IDENTICAL_SCORE_VECTOR_WARNING_MAX_VALID_ITEMS", 8))
        and ratio is not None
        and ratio >= float(getattr(cfg, "IDENTICAL_SCORE_VECTOR_WARNING_RATIO_THRESHOLD", 0.8))
    )

    return {
        "checked": True,
        "is_subset_run": is_subset,
        "valid_items_count": valid_count,
        "distinct_score_vectors": int(len(vector_counter)),
        "most_common_vector": list(most_common_vector) if most_common_vector is not None else None,
        "most_common_vector_count": int(most_common_count),
        "most_common_vector_ratio": ratio,
        "warning_triggered": warning_triggered,
        "warning_note": (
            "Alta omogeneita dei vettori score J1-J6 su campione ridotto: "
            "la capacita discriminativa statistica del subset puo essere limitata."
            if warning_triggered
            else None
        ),
    }


def run_batch(
    items: Sequence[Mapping[str, Any]],
    model: Any,
    processor: Any,
    torch_module: Any,
    outputs: Mapping[str, Path],
    skip_if_valid_output_exists: bool,
    manifest_path: Path,
    selection_metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    """Esegue il batch item-by-item e produce run manifest/summary/index."""
    items_root = outputs["items_root"]
    target_output_version = get_effective_target_output_version()
    generation_profile = cfg.resolve_judge_generation_parameters()
    selection_default_is_restrictive = cfg.JUDGE_ITEM_SELECTION_MODE == "list"
    available_count_hint = (
        int(cfg.AVAILABLE_ITEMS_COUNT_HINT)
        if cfg.AVAILABLE_ITEMS_COUNT_HINT is not None
        else None
    )
    selection_available_raw = selection_metadata.get("total_available_manifest_items")
    if selection_available_raw is None:
        resolved_available_count = available_count_hint or 0
    else:
        resolved_available_count = int(selection_available_raw or 0)
    selection_metadata_for_notes = dict(selection_metadata)
    selection_metadata_for_notes["total_available_manifest_items"] = resolved_available_count

    counters = {
        "total_available_manifest_items": int(resolved_available_count),
        "total_selected_items": len(items),
        "processed_items": 0,
        "skipped_items": 0,
        "json_valid_items": 0,
        "json_invalid_items": 0,
        "schema_valid_items": 0,
        "schema_invalid_items": 0,
        "repair_attempted_items": 0,
        "repair_success_items": 0,
        "semantic_drift_suspected_items": 0,
        "failed_items": 0,
    }

    run_context = {
        "selection_mode": selection_metadata.get("selection_mode"),
        "selection_source": selection_metadata.get("selection_source"),
        "judge_output_scene_id_effective": selection_metadata.get("judge_output_scene_id_effective"),
        "judge_results_root": selection_metadata.get("judge_results_root"),
        "selector_scene_diagnostics": selection_metadata.get("selector_scene_diagnostics"),
        "judge_item_selection_mode_default": cfg.JUDGE_ITEM_SELECTION_MODE,
        "selection_default_is_restrictive": selection_default_is_restrictive,
        "is_subset_run": bool(selection_metadata.get("is_subset_run")),
        "subset_reason": selection_metadata.get("subset_reason"),
        "manifest_jsonl_path": str(manifest_path),
        "manifest_jsonl_relative_path": to_project_relative_str(manifest_path),
    }

    final_outputs: List[Dict[str, Any]] = []

    for idx, item in enumerate(items, start=1):
        item_paths = prepare_item_output_paths(items_root=items_root, item=item)
        final_json_path = item_paths["final_json_path"]

        if should_skip_item_by_resume(final_json_path, skip_if_valid_output_exists):
            counters["skipped_items"] += 1
            existing_payload = safe_read_json(final_json_path)
            if isinstance(existing_payload, dict):
                skip_payload = dict(existing_payload)
                skip_payload["parse_status"] = PARSE_STATUS_SKIPPED_EXISTING_VALID
                skip_payload["schema_status"] = skip_payload.get("schema_status", SCHEMA_STATUS_VALID)
                skip_payload["is_json_valid"] = True
                skip_payload["short_item_id"] = item.get("short_item_id")
                skip_payload["item_id"] = item.get("item_id")
                skip_payload["selection_order"] = item.get("selection_order")
                skip_payload["generated_image_basename"] = extract_generated_image_basename(item)
                skip_payload["runner_item_dir_name"] = item_paths.get("item_dir_name")
                skip_payload["runner_item_dir"] = to_project_relative_str(item_paths["item_dir"])
                final_outputs.append(skip_payload)
            log_info(f"[{idx}/{len(items)}] Skip idempotente: {to_project_relative_str(final_json_path)}")
            continue

        log_info(
            f"[{idx}/{len(items)}] Avvio item short_item_id={item.get('short_item_id')} "
            f"scene={item.get('scene_id')} sample={item.get('sample_id')}"
        )

        final_payload = process_single_item(
            item=item,
            model=model,
            processor=processor,
            torch_module=torch_module,
            item_paths=item_paths,
            run_context=run_context,
        )
        write_json(final_json_path, final_payload, compact=False)
        final_outputs.append(final_payload)

        counters["processed_items"] += 1

        if bool(final_payload.get("is_json_valid")):
            counters["json_valid_items"] += 1
        else:
            counters["json_invalid_items"] += 1

        if normalize_string(final_payload.get("schema_status")) == SCHEMA_STATUS_VALID:
            counters["schema_valid_items"] += 1
        else:
            counters["schema_invalid_items"] += 1

        if bool(final_payload.get("was_repair_attempted")):
            counters["repair_attempted_items"] += 1
        if bool(final_payload.get("was_repair_successful")):
            counters["repair_success_items"] += 1
        if bool(final_payload.get("semantic_drift_suspected")):
            counters["semantic_drift_suspected_items"] += 1

        parse_status = normalize_string(final_payload.get("parse_status"))
        if parse_status in {PARSE_STATUS_INVALID_PARSE, PARSE_STATUS_INVALID_SCHEMA} or final_payload.get("error_type"):
            counters["failed_items"] += 1

    # Il conteggio valid/invalid viene completato includendo eventuali item saltati ma gia validi.
    if counters["json_valid_items"] + counters["json_invalid_items"] < len(final_outputs):
        counters["json_valid_items"] = sum(1 for p in final_outputs if bool(p.get("is_json_valid")))
        counters["json_invalid_items"] = len(final_outputs) - counters["json_valid_items"]

    if counters["schema_valid_items"] + counters["schema_invalid_items"] < len(final_outputs):
        counters["schema_valid_items"] = sum(
            1
            for p in final_outputs
            if normalize_string(p.get("schema_status")) == SCHEMA_STATUS_VALID
        )
        counters["schema_invalid_items"] = len(final_outputs) - counters["schema_valid_items"]

    # I conteggi repair/drift sono riallineati sull'universo selezionato,
    # includendo item saltati ma gia presenti nel run index.
    counters["repair_attempted_items"] = sum(
        1 for p in final_outputs if bool(p.get("was_repair_attempted"))
    )
    counters["repair_success_items"] = sum(
        1 for p in final_outputs if bool(p.get("was_repair_successful"))
    )
    counters["semantic_drift_suspected_items"] = sum(
        1 for p in final_outputs if bool(p.get("semantic_drift_suspected"))
    )
    score_vector_diagnostics = build_score_vector_diagnostics(
        final_outputs=final_outputs,
        selection_metadata=selection_metadata,
    )
    if bool(score_vector_diagnostics.get("warning_triggered")):
        log_warning(str(score_vector_diagnostics.get("warning_note")))

    run_items_index_rows = build_run_items_index_rows(final_outputs)
    run_items_index_fieldnames = [
        "item_id",
        "short_item_id",
        "selection_order",
        "scene_id",
        "sample_id",
        "run_family",
        "run_id",
        "source_type",
        "mode",
        "parse_status",
        "schema_status",
        "judge_output_version",
        "item_dir_name",
        "item_dir",
        "generated_image_basename",
        "original_image_path",
        "generated_image_path",
        "is_json_valid",
        "semantic_drift_suspected",
    ]
    write_csv(outputs["run_items_index_path"], run_items_index_rows, run_items_index_fieldnames)

    selected_item_ids = [str(item.get("item_id")) for item in items]
    selected_items_snapshot = [
        {
            "item_id": item.get("item_id"),
            "short_item_id": item.get("short_item_id"),
            "scene_id": item.get("scene_id"),
            "sample_id": item.get("sample_id"),
            "run_family": item.get("run_family"),
            "run_id": item.get("run_id"),
            "source_type": item.get("source_type"),
            "mode": item.get("mode"),
            "relative_generated_path": item.get("relative_generated_path"),
            "instruction_text": item.get("instruction_text"),
            "instruction_source": item.get("instruction_source"),
            "target_object": item.get("target_object"),
            "target_attribute": item.get("target_attribute"),
            "target_attribute_type": item.get("target_attribute_type"),
            "target_attribute_value": item.get("target_attribute_value"),
            "target_color_name": item.get("target_color_name"),
            "target_color_rgb": item.get("target_color_rgb"),
            "edit_protocol_type": item.get("edit_protocol_type"),
            "external_mask_usage_mode": item.get("external_mask_usage_mode"),
        }
        for item in items
    ]

    run_manifest_payload = {
        "timestamp": now_utc_iso(),
        "run_id": outputs.get("run_id"),
        "layout_mode": outputs.get("layout_mode"),
        "project_root": str(cfg.PROJECT_ROOT),
        "runtime_mode": cfg.RUNTIME_MODE,
        "manifest_jsonl_path": str(manifest_path),
        "manifest_jsonl_relative_path": to_project_relative_str(manifest_path),
        "selection_mode": selection_metadata.get("selection_mode"),
        "selection_source": selection_metadata.get("selection_source"),
        "judge_output_scene_id_effective": selection_metadata.get("judge_output_scene_id_effective"),
        "judge_results_root": selection_metadata.get("judge_results_root"),
        "selector_scene_diagnostics": selection_metadata.get("selector_scene_diagnostics"),
        "is_subset_run": bool(selection_metadata.get("is_subset_run")),
        "subset_reason": selection_metadata.get("subset_reason"),
        "selection_filters": selection_metadata.get("selection_filters", {}),
        "total_manifest_records": selection_metadata.get("total_manifest_records"),
        "total_available_manifest_items": resolved_available_count,
        "total_selected_items": len(items),
        "available_items_count_hint": available_count_hint,
        "selected_item_ids": selected_item_ids,
        "selected_items_snapshot": selected_items_snapshot,
        "subset_note": build_subset_note(selection_metadata_for_notes),
        "score_vector_diagnostics": score_vector_diagnostics,
        "target_judge_output_version": target_output_version,
        "qwen3vl_generation_profile": generation_profile.get("profile"),
        "qwen3vl_generation_profile_note": generation_profile.get("profile_note"),
    }
    write_json(outputs["run_manifest_path"], run_manifest_payload, compact=False)

    run_summary_payload = {
        "timestamp": now_utc_iso(),
        "run_id": outputs.get("run_id"),
        "layout_mode": outputs.get("layout_mode"),
        "project_root": str(cfg.PROJECT_ROOT),
        "runtime_mode": cfg.RUNTIME_MODE,
        "model_id": cfg.JUDGE_MODEL_ID,
        "judge_output_version": target_output_version,
        "judge_system_version": cfg.JUDGE_SYSTEM_VERSION,
        "judge_prompt_version": cfg.JUDGE_PROMPT_VERSION,
        "judge_rubric_version": cfg.JUDGE_RUBRIC_VERSION,
        "manifest_version": cfg.JUDGE_MANIFEST_VERSION,
        "active_criteria": list(cfg.JUDGE_ACTIVE_CRITERIA),
        "selection_mode": selection_metadata.get("selection_mode"),
        "selection_source": selection_metadata.get("selection_source"),
        "judge_output_scene_id_effective": selection_metadata.get("judge_output_scene_id_effective"),
        "judge_results_root": selection_metadata.get("judge_results_root"),
        "selector_scene_diagnostics": selection_metadata.get("selector_scene_diagnostics"),
        "judge_item_selection_mode_default": cfg.JUDGE_ITEM_SELECTION_MODE,
        "selection_default_is_restrictive": selection_default_is_restrictive,
        "is_subset_run": bool(selection_metadata.get("is_subset_run")),
        "subset_reason": selection_metadata.get("subset_reason"),
        "subset_note": build_subset_note(selection_metadata_for_notes),
        "available_items_count_hint": available_count_hint,
        "qwen3vl_generation_profile": generation_profile.get("profile"),
        "qwen3vl_generation_profile_note": generation_profile.get("profile_note"),
        "qwen3vl_generation_parameters_resolved": generation_profile,
        "manifest_jsonl_path": str(manifest_path),
        "manifest_jsonl_relative_path": to_project_relative_str(manifest_path),
        "run_manifest_path": to_project_relative_str(outputs["run_manifest_path"]),
        "run_items_index_path": to_project_relative_str(outputs["run_items_index_path"]),
        "counters": counters,
        "score_vector_diagnostics": score_vector_diagnostics,
    }
    write_json(outputs["run_summary_path"], run_summary_payload, compact=False)

    # Il file summary legacy viene mantenuto per compatibilita di lettura esistente.
    if outputs.get("legacy_summaries_root"):
        legacy_summary_name = f"judge_run_summary_{now_utc_compact()}.json"
        legacy_summary_path = Path(outputs["legacy_summaries_root"]) / legacy_summary_name
        write_json(legacy_summary_path, run_summary_payload, compact=False)

    run_summary_payload["run_summary_path"] = str(outputs["run_summary_path"])
    run_summary_payload["run_summary_path_relative"] = to_project_relative_str(outputs["run_summary_path"])
    return run_summary_payload


# -----------------------------------------------------------------------------
# CLI E MAIN
# -----------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Costruisce parser CLI del runner."""
    parser = argparse.ArgumentParser(description="Run judge qualitativo Qwen3-VL su manifest 15a.")
    parser.add_argument(
        "--manifest-jsonl",
        type=str,
        default=None,
        help="Path esplicito del manifest JSONL. Se assente usa il default da config.",
    )
    parser.add_argument(
        "--selection-mode",
        type=str,
        choices=["all", "list"],
        default=None,
        help="Override della modalita selezione item del runner.",
    )
    parser.add_argument(
        "--selected-relative-generated-path",
        action="append",
        default=[],
        help="Selettore ripetibile per relative_generated_path, utile in modalita list.",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Limite massimo item da processare.",
    )
    parser.add_argument(
        "--skip-existing",
        dest="skip_existing",
        action="store_true",
        default=DEFAULT_SKIP_IF_VALID_OUTPUT_EXISTS,
        help="Salta item con output finale gia valido.",
    )
    parser.add_argument(
        "--no-skip-existing",
        dest="skip_existing",
        action="store_false",
        help="Disabilita skip idempotente e forza rigenerazione item.",
    )
    parser.add_argument(
        "--self-check-parser",
        action="store_true",
        help="Esegue mini test parser/validator senza caricare il modello.",
    )
    return parser


def main() -> None:
    """Entry point completo del runner judge."""
    args = build_arg_parser().parse_args()

    log_info("Avvio runner Qwen3-VL judge.")
    log_info(f"Runtime mode: {cfg.RUNTIME_MODE}")
    log_info(f"Project root: {cfg.PROJECT_ROOT}")
    runtime_diag = cfg.build_judge_runtime_diagnostics()
    log_info(
        "Judge scene context: "
        f"effective_scene={runtime_diag.get('judge_output_scene_id_effective')} | "
        f"active_scenes={runtime_diag.get('active_scene_count')}"
    )
    log_info(f"Judge results root: {cfg.JUDGE_RESULTS_ROOT}")
    log_info(f"TARGET_JUDGE_OUTPUT_VERSION: {cfg.TARGET_JUDGE_OUTPUT_VERSION}")
    log_info(f"effective_target_output_version: {get_effective_target_output_version()}")
    resolved_generation = cfg.resolve_judge_generation_parameters()
    log_info(
        "Qwen3-VL generation profile: "
        f"{resolved_generation.get('profile')} | "
        f"max_new_tokens={resolved_generation.get('max_new_tokens')} | "
        f"do_sample={resolved_generation.get('do_sample')}"
    )
    if cfg.JUDGE_ITEM_SELECTION_MODE == "list":
        log_warning(
            "Default config JUDGE_ITEM_SELECTION_MODE='list': il default e restrittivo e produce subset "
            "selettivi salvo override esplicito."
        )

    if bool(args.self_check_parser):
        log_info("Avvio self-check parser/validator.")
        self_check = run_parser_validation_self_check()
        print(json.dumps(self_check, ensure_ascii=False, indent=2))
        if not bool(self_check.get("all_passed")):
            raise RuntimeError("Self-check parser/validator fallito su almeno un caso.")
        log_info("Self-check parser/validator completato con esito positivo.")
        return

    manifest_path = resolve_manifest_jsonl_path(args.manifest_jsonl)
    log_info(f"Manifest JSONL selezionato: {manifest_path}")

    manifest_records = load_manifest_jsonl_records(manifest_path)
    selected_items_raw, selection_metadata = select_manifest_items_for_judge(
        records=manifest_records,
        max_items=args.max_items,
        selection_mode_override=args.selection_mode,
        selected_relative_generated_paths_cli=args.selected_relative_generated_path,
    )

    selected_items = [enrich_item_identity(item, idx) for idx, item in enumerate(selected_items_raw, start=1)]

    log_info(
        f"Record manifest letti={len(manifest_records)} | "
        f"item selezionati={len(selected_items)} | "
        f"is_subset_run={selection_metadata.get('is_subset_run')}"
    )
    log_info(build_subset_note(selection_metadata))

    outputs = prepare_runner_output_roots()

    # Il run produce comunque manifest e summary anche quando non vi sono item da processare.
    if not selected_items:
        empty_summary = run_batch(
            items=[],
            model=None,
            processor=None,
            torch_module=None,
            outputs=outputs,
            skip_if_valid_output_exists=bool(args.skip_existing),
            manifest_path=manifest_path,
            selection_metadata=selection_metadata,
        )
        log_warning("Nessun item selezionato. Run chiuso con summary diagnostico.")
        log_info(f"Summary path: {empty_summary.get('run_summary_path')}")
        return

    model, processor, torch_module = load_qwen3vl_model_and_processor()

    summary = run_batch(
        items=selected_items,
        model=model,
        processor=processor,
        torch_module=torch_module,
        outputs=outputs,
        skip_if_valid_output_exists=bool(args.skip_existing),
        manifest_path=manifest_path,
        selection_metadata=selection_metadata,
    )

    counters = summary["counters"]
    log_info("Run completato.")
    log_info(
        "Riepilogo: "
        f"available={counters['total_available_manifest_items']}, "
        f"selected={counters['total_selected_items']}, "
        f"processed={counters['processed_items']}, "
        f"skipped={counters['skipped_items']}, "
        f"json_valid={counters['json_valid_items']}, "
        f"json_invalid={counters['json_invalid_items']}, "
        f"schema_valid={counters['schema_valid_items']}, "
        f"schema_invalid={counters['schema_invalid_items']}, "
        f"repair_attempted={counters['repair_attempted_items']}, "
        f"repair_success={counters['repair_success_items']}, "
        f"semantic_drift={counters['semantic_drift_suspected_items']}, "
        f"failed={counters['failed_items']}"
    )
    log_info(f"Summary path: {summary.get('run_summary_path')}")


if __name__ == "__main__":
    main()
