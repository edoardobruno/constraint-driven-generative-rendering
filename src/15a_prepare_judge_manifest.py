"""
Primo modulo operativo per la preparazione del manifest judge Qwen3-VL.

Obiettivo
- Analizzare le cartelle di output delle scene attive.
- Usare dataset_v1 come sorgente canonica dei sample.
- Costruire un manifest strutturato e tracciabile degli item candidati al judge.

Nota metodologica
- Questo script non esegue inferenza e non carica modelli.
- Questo script non produce ranking o score.
- Questo script si limita alla preparazione rigorosa del manifest.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import Qwen3VL_judge_config as cfg


# ---------------------------------------------------------------------------
# CAMPI CANONICI DEL RECORD MANIFEST
# ---------------------------------------------------------------------------

MANIFEST_FIELD_ORDER: Tuple[str, ...] = (
    "manifest_version",
    "source_type",
    "scene_id",
    "sample_id",
    "run_family",
    "run_id",
    "mode",
    "model_family",
    "model_variant",
    "model_id",
    "condition_id",
    "condition_id_source",
    "condition_id_resolution_note",
    "task_type",
    "instruction_text",
    "instruction_source",
    "instruction_reliability",
    "edit_protocol_type",
    "external_mask_usage_mode",
    "mask_usage_semantics_source",
    "use_mask",
    "input_fidelity",
    "target_object",
    "target_attribute",
    "target_attribute_type",
    "target_attribute_value",
    "target_color_name",
    "target_color_rgb",
    "semantic_enrichment_source",
    "semantic_enrichment_reliability",
    "original_image_path",
    "generated_image_path",
    "mask_edit_path",
    "mask_protect_path",
    "mask_border_path",
    "sample_json_path",
    "metadata_json_path",
    "relative_generated_path",
    "relative_original_path",
    "is_valid_for_judge",
    "matching_reliability",
    "validation_notes",
)

IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")

CONDITION_ID_SOURCE_RUNTIME_DIAGNOSTICS = "runtime_diagnostics_match"
CONDITION_ID_SOURCE_EXPLICIT_METADATA = "explicit_metadata"
CONDITION_ID_SOURCE_FILENAME_REGEX = "filename_regex"
CONDITION_ID_SOURCE_PROTOCOL_CONDITIONS = "protocol_conditions_verified"
CONDITION_ID_SOURCE_UNRESOLVED = "unresolved"

KNOWN_WALL_COLOR_PHRASES: Mapping[str, str] = {
    "crimson red": "crimson_red",
    "crimson": "crimson_red",
}

INSTRUCTION_PRIORITY_KEYS: Tuple[str, ...] = (
    "prompt_effective_final",
    "instruction",
    "user_instruction",
    "edit_prompt",
    "initial_edit_prompt",
    "prompt_raw",
    "prompt",
    "request",
    "prompt_structured_lora",
    "refinement_prompt",
)


# ---------------------------------------------------------------------------
# UTILITA GENERICHE
# ---------------------------------------------------------------------------

def log_info(message: str) -> None:
    """Stampa un messaggio informativo con prefisso uniforme."""
    print(f"[INFO] {message}")


def log_warning(message: str) -> None:
    """Stampa un warning con prefisso uniforme."""
    print(f"[WARN] {message}")


def safe_read_json(json_path: Path) -> Optional[Any]:
    """
    Legge un file JSON in modo robusto.

    In caso di errore, la funzione non interrompe il flusso principale e
    restituisce None.
    """
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        log_warning(f"JSON mancante: {json_path}")
        return None
    except json.JSONDecodeError as exc:
        log_warning(f"JSON non valido: {json_path} | dettaglio: {exc}")
        return None
    except OSError as exc:
        log_warning(f"Errore lettura JSON: {json_path} | dettaglio: {exc}")
        return None


def is_image_file(file_path: Path) -> bool:
    """Riconosce se un path rappresenta un file immagine supportato."""
    return file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS


def iter_deep_key_values(data: Any) -> Iterable[Tuple[str, Any]]:
    """
    Itera ricorsivamente tutte le coppie chiave-valore presenti in una struttura
    JSON (dict/list).
    """
    if isinstance(data, dict):
        for key, value in data.items():
            yield key, value
            yield from iter_deep_key_values(value)
    elif isinstance(data, list):
        for item in data:
            yield from iter_deep_key_values(item)


def flatten_text_values(data: Any) -> List[str]:
    """
    Estrae ricorsivamente i valori testuali da una struttura JSON.

    L'output viene usato per matching prudente tra metadata e sample canonici.
    """
    texts: List[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            texts.append(node)
            return
        if isinstance(node, dict):
            for value in node.values():
                _walk(value)
            return
        if isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(data)
    return texts


def first_scalar_for_keys(data: Any, candidate_keys: Sequence[str]) -> Optional[Any]:
    """
    Restituisce il primo valore scalare trovato per una lista di chiavi candidate.

    La ricerca è case-insensitive e ricorsiva.
    """
    key_set = {k.lower() for k in candidate_keys}
    for key, value in iter_deep_key_values(data):
        if key.lower() not in key_set:
            continue
        if isinstance(value, (str, int, float, bool)):
            return value
    return None


def normalize_non_empty_text(value: Any) -> Optional[str]:
    """Normalizza un valore in testo non vuoto o None."""
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    cleaned = value.strip()
    return cleaned or None


def to_manifest_path(path_value: Optional[Path]) -> Optional[str]:
    """
    Converte un Path nel formato definito dalla configurazione manifest.

    - Se MANIFEST_PATH_MODE è project_relative, il path viene convertito in
      relativo alla root progetto quando possibile.
    - In alternativa il path viene serializzato come assoluto.
    """
    if path_value is None:
        return None

    if cfg.MANIFEST_PATH_MODE == "project_relative":
        rel = cfg.to_project_relative(path_value, cfg.PROJECT_ROOT)
        return str(rel)

    return str(path_value)


def to_relative_project_path(path_value: Optional[Path]) -> Optional[str]:
    """
    Converte un Path in forma relativa alla root progetto quando possibile.

    Questo campo resta sempre orientato alla tracciabilita relativa, anche
    quando il campo principale del path viene serializzato come assoluto.
    """
    if path_value is None:
        return None
    rel = cfg.to_project_relative(path_value, cfg.PROJECT_ROOT)
    return str(rel)


def sorted_subdirs(root_dir: Path) -> List[Path]:
    """Restituisce le sottocartelle ordinate alfabeticamente."""
    if not root_dir.exists() or not root_dir.is_dir():
        return []
    return sorted([p for p in root_dir.iterdir() if p.is_dir()], key=lambda p: p.name)


def sorted_files(root_dir: Path) -> List[Path]:
    """Restituisce i file ordinati alfabeticamente."""
    if not root_dir.exists() or not root_dir.is_dir():
        return []
    return sorted([p for p in root_dir.iterdir() if p.is_file()], key=lambda p: p.name)


def list_image_files(root_dir: Path) -> List[Path]:
    """
    Restituisce immagini valide per il judge all'interno di una cartella.
    """
    return [p for p in sorted_files(root_dir) if is_image_file(p)]


def enumerate_scene_source_roots(scene_paths: Mapping[str, Path]) -> Dict[str, Path]:
    """
    Elenca le root sorgente realmente presenti per una scena.

    Le chiavi non disponibili non vengono incluse per mantenere discovery
    aderente allo stato reale del filesystem.
    """
    roots: Dict[str, Path] = {}
    for key in ("runs_root", "runs_gemini_root", "runs_openai_root"):
        root = scene_paths.get(key)
        if isinstance(root, Path) and root.exists() and root.is_dir():
            roots[key] = root
    return roots


def enumerate_run_families(runs_root: Path) -> List[Path]:
    """
    Elenca in modo dinamico tutte le famiglie presenti sotto runs/.
    """
    return sorted_subdirs(runs_root)


def enumerate_run_dirs(run_family_dir: Path) -> List[Path]:
    """
    Elenca in modo robusto le cartelle run presenti in una famiglia.

    La funzione non dipende dal prefisso run_ e considera una cartella
    "run-like" quando contiene manifest locale, immagini dirette o mode dirs
    con immagini candidabili.
    """
    run_dirs: List[Path] = []
    for candidate_dir in sorted_subdirs(run_family_dir):
        if candidate_dir.name in {"debug", "inputs", "__pycache__"}:
            continue

        has_manifest = (candidate_dir / "run_manifest.json").is_file()
        has_direct_images = bool(list_image_files(candidate_dir))
        has_mode_images = False
        for mode_dir in sorted_subdirs(candidate_dir):
            if mode_dir.name in {"debug", "inputs", "__pycache__"}:
                continue
            if list_image_files(mode_dir):
                has_mode_images = True
                break

        if has_manifest or has_direct_images or has_mode_images:
            run_dirs.append(candidate_dir)

    return run_dirs


def enumerate_mode_search_units(run_dir: Path) -> List[Tuple[str, Path]]:
    """
    Elenca le mode reali presenti in un run, con fallback al run root.
    """
    units: List[Tuple[str, Path]] = []
    for mode_dir in sorted_subdirs(run_dir):
        if mode_dir.name in {"debug", "inputs", "__pycache__"}:
            continue
        if list_image_files(mode_dir):
            units.append((mode_dir.name, mode_dir))

    if units:
        return units
    return [("run_root", run_dir)]


def normalize_condition_id(raw_value: Any) -> Optional[str]:
    """
    Normalizza un condition_id eterogeneo nel formato canonico cXX[_croma].

    Esempi supportati:
    - c01
    - condc01
    - cond_01
    - condition02
    - condc00_croma
    """
    if raw_value is None:
        return None

    text = str(raw_value).strip().lower()
    if not text:
        return None
    text = text.replace("-", "_")

    patterns = (
        r"(?<![a-z0-9])c(?P<idx>\d{1,3})(?P<suffix>(?:_[a-z0-9]+)*)(?=$|[^a-z0-9_])",
        r"cond(?:ition)?_?c?(?P<idx>\d{1,3})(?P<suffix>(?:_[a-z0-9]+)*)(?=$|[^a-z0-9_])",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        try:
            idx = int(match.group("idx"))
        except (TypeError, ValueError):
            continue
        idx_token = f"{idx:02d}" if idx < 100 else str(idx)
        normalized = f"c{idx_token}"
        raw_suffix = str(match.groupdict().get("suffix") or "")
        if raw_suffix:
            cleaned_suffix = "_".join(
                token for token in raw_suffix.split("_") if token
            )
            if cleaned_suffix:
                normalized = f"{normalized}_{cleaned_suffix}"
        return normalized

    return None


def normalize_optional_bool(raw_value: Any) -> Optional[bool]:
    """
    Normalizza valori eterogenei in booleano opzionale.

    La funzione preserva `None` quando il dato non e interpretabile in modo
    affidabile.
    """
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, (int, float)):
        if raw_value == 1:
            return True
        if raw_value == 0:
            return False
        return None
    if isinstance(raw_value, str):
        lowered = raw_value.strip().lower()
        if lowered in {"true", "1", "yes", "y", "on"}:
            return True
        if lowered in {"false", "0", "no", "n", "off"}:
            return False
    return None


def extract_condition_id_from_text(text_value: str) -> Optional[str]:
    """
    Estrae condition_id da testo libero con priorita al token dopo `cond`.

    La strategia evita elenchi chiusi di condition note e supporta futuri
    pattern come c07, c20_variant, c11_experimental.
    """
    lowered = str(text_value or "").lower()
    lowered = lowered.replace("-", "_")

    cond_marker = re.search(r"(?:^|[^a-z0-9])cond(?:ition)?_?", lowered)
    if cond_marker:
        tail = lowered[cond_marker.end():].lstrip("_")
        if tail:
            parts = [token for token in tail.split("_") if token]
            if parts:
                stop_tokens = {
                    "seed",
                    "s",
                    "g",
                    "n",
                    "step",
                    "idx",
                    "image",
                    "img",
                    "output",
                    "edited",
                    "final",
                    "generated",
                    "result",
                }
                kept: List[str] = []
                for token in parts:
                    if not token:
                        continue
                    if token in stop_tokens:
                        break
                    if re.fullmatch(r"seed\d*", token):
                        break
                    if re.fullmatch(r"[sgn]\d.*", token):
                        break
                    if re.fullmatch(r"step\d+", token):
                        break
                    kept.append(token)
                if kept:
                    candidate = normalize_condition_id(f"c{'_'.join(kept)}")
                    if candidate is not None:
                        return candidate
                    candidate = normalize_condition_id("_".join(kept))
                    if candidate is not None:
                        return candidate

    return normalize_condition_id(text_value)


def normalize_path_for_matching(path_value: Any) -> Optional[str]:
    """Normalizza un path testuale per confronti robusti cross-platform."""
    if path_value is None:
        return None
    text = str(path_value).strip()
    if not text:
        return None
    return text.replace("\\", "/").lower()


def try_extract_runtime_diagnostics(metadata_payload: Any) -> List[Dict[str, Any]]:
    """
    Estrae la lista runtime_diagnostics quando disponibile nel metadata payload.
    """
    if not isinstance(metadata_payload, dict):
        return []

    diagnostics = metadata_payload.get("runtime_diagnostics")
    if isinstance(diagnostics, list):
        return [entry for entry in diagnostics if isinstance(entry, dict)]

    for key, value in iter_deep_key_values(metadata_payload):
        if key != "runtime_diagnostics" or not isinstance(value, list):
            continue
        return [entry for entry in value if isinstance(entry, dict)]
    return []


def get_protocol_conditions(metadata_payload: Any) -> List[Dict[str, Any]]:
    """
    Restituisce protocol.conditions in forma lista di dict quando disponibile.
    """
    if not isinstance(metadata_payload, dict):
        return []

    protocol = metadata_payload.get("protocol")
    if isinstance(protocol, dict) and isinstance(protocol.get("conditions"), list):
        return [entry for entry in protocol["conditions"] if isinstance(entry, dict)]

    for key, value in iter_deep_key_values(metadata_payload):
        if key != "conditions" or not isinstance(value, list):
            continue
        if all(isinstance(entry, dict) for entry in value):
            return [entry for entry in value if isinstance(entry, dict)]
    return []


def extract_condition_id_from_protocol_conditions(
    protocol_conditions: Sequence[Dict[str, Any]],
) -> List[str]:
    """Estrae condition_id normalizzati dalla lista protocol.conditions."""
    out: List[str] = []
    for entry in protocol_conditions:
        candidate = normalize_condition_id(
            entry.get("name")
            or entry.get("condition")
            or entry.get("condition_id")
            or entry.get("cond_id")
        )
        if candidate:
            out.append(candidate)
    return list(dict.fromkeys(out))


def runtime_output_matches_generated_path(
    generated_path: Path,
    runtime_output_path: Any,
) -> bool:
    """
    Confronta output_path runtime_diagnostics con il file immagine corrente.

    La verifica privilegia il basename per supportare run_id divergenti
    (ad esempio run_0001 vs run_0002) a parita di file prodotto.
    """
    normalized_runtime = normalize_path_for_matching(runtime_output_path)
    if normalized_runtime is None:
        return False

    generated_name = generated_path.name.lower()
    if normalized_runtime.endswith(f"/{generated_name}"):
        return True

    # Fallback prudente: confronto su basename puro.
    runtime_name = Path(normalized_runtime).name
    return runtime_name == generated_name


def resolve_condition_id_for_candidate(
    candidate: Dict[str, Any],
) -> Tuple[Optional[str], str, str]:
    """
    Risolve condition_id con strategia di priorita esplicita e tracciabile.

    Priorita:
    1) match esplicito su runtime_diagnostics.output_path;
    2) metadata esplicito item-level;
    3) parsing robusto filename (regex);
    4) protocol.conditions solo se non ambiguo.
    """
    generated_path: Path = candidate["generated_image_path"]
    metadata_payload = candidate.get("metadata_payload")
    notes: List[str] = []

    runtime_diagnostics = try_extract_runtime_diagnostics(metadata_payload)
    if runtime_diagnostics:
        matches: List[str] = []
        for entry in runtime_diagnostics:
            if not runtime_output_matches_generated_path(generated_path, entry.get("output_path")):
                continue
            condition = normalize_condition_id(
                entry.get("condition")
                or entry.get("condition_id")
                or entry.get("cond_id")
                or entry.get("name")
            )
            if condition:
                matches.append(condition)
        unique_matches = list(dict.fromkeys(matches))
        if len(unique_matches) == 1:
            return (
                unique_matches[0],
                CONDITION_ID_SOURCE_RUNTIME_DIAGNOSTICS,
                "condition_id resolved from runtime_diagnostics output_path match",
            )
        if len(unique_matches) > 1:
            notes.append("runtime_diagnostics_ambiguous_multiple_conditions")
        else:
            notes.append("runtime_diagnostics_present_no_output_match")
    else:
        notes.append("runtime_diagnostics_missing")

    explicit_hint = normalize_condition_id(candidate.get("condition_id_hint_from_manifest"))
    if explicit_hint and bool(candidate.get("condition_hint_manifest_is_item_level")):
        return (
            explicit_hint,
            CONDITION_ID_SOURCE_EXPLICIT_METADATA,
            "condition_id resolved from explicit metadata item-level",
        )
    if explicit_hint and not bool(candidate.get("condition_hint_manifest_is_item_level")):
        notes.append("explicit_metadata_condition_not_item_level_not_used")

    from_filename = normalize_condition_id(
        candidate.get("condition_id_hint_from_filename") or generated_path.stem
    )
    if from_filename:
        return (
            from_filename,
            CONDITION_ID_SOURCE_FILENAME_REGEX,
            "condition_id resolved from filename regex",
        )
    notes.append("filename_regex_no_condition_match")

    protocol_conditions = get_protocol_conditions(metadata_payload)
    protocol_condition_ids = extract_condition_id_from_protocol_conditions(protocol_conditions)
    if len(protocol_condition_ids) == 1:
        return (
            protocol_condition_ids[0],
            CONDITION_ID_SOURCE_PROTOCOL_CONDITIONS,
            "condition_id resolved from unique protocol.conditions",
        )
    if len(protocol_condition_ids) > 1:
        notes.append("protocol_conditions_ambiguous_multiple_conditions")
    else:
        notes.append("protocol_conditions_missing_or_unusable")

    return None, CONDITION_ID_SOURCE_UNRESOLVED, " | ".join(notes)


def find_protocol_condition_entry(
    metadata_payload: Any,
    condition_id: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Trova l'entry protocol.conditions che corrisponde al condition_id risolto."""
    if condition_id is None:
        return None
    for entry in get_protocol_conditions(metadata_payload):
        entry_condition = normalize_condition_id(
            entry.get("name")
            or entry.get("condition")
            or entry.get("condition_id")
            or entry.get("cond_id")
        )
        if entry_condition == condition_id:
            return entry
    return None


def normalize_rgb_triplet(value: Any) -> Optional[List[int]]:
    """Normalizza triplette RGB in lista di int [0..255]."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    rgb: List[int] = []
    for entry in value:
        if isinstance(entry, bool):
            return None
        try:
            channel = int(entry)
        except (TypeError, ValueError):
            return None
        if channel < 0 or channel > 255:
            return None
        rgb.append(channel)
    return rgb


def extract_prompt_text_candidates(candidate: Dict[str, Any]) -> List[str]:
    """Raccoglie testi prompt utili all'enrichment semantico prudente."""
    metadata_payload = candidate.get("metadata_payload")
    if metadata_payload is None:
        return []

    prompt_keys = (
        "prompt_effective_final",
        "prompt_structured_lora",
        "prompt_raw",
        "prompt",
        "edit_prompt",
        "initial_edit_prompt",
    )
    prompts: List[str] = []
    for key, value in iter_deep_key_values(metadata_payload):
        if key not in prompt_keys:
            continue
        if isinstance(value, str) and value.strip():
            prompts.append(value.strip())
    return list(dict.fromkeys(prompts))


def extract_instruction_from_metadata(metadata_payload: Any) -> Tuple[Optional[str], Optional[str]]:
    """
    Estrae instruction_text dai metadata usando priorita chiavi esplicite.

    La funzione evita inferenze arbitrarie: restituisce solo testo realmente
    presente nei JSON sorgente.
    """
    if metadata_payload is None:
        return None, None

    values_by_key: Dict[str, List[str]] = defaultdict(list)
    allowed_keys = {key.lower() for key in INSTRUCTION_PRIORITY_KEYS}
    for key, value in iter_deep_key_values(metadata_payload):
        lowered_key = str(key).lower()
        if lowered_key not in allowed_keys:
            continue
        normalized_value = normalize_non_empty_text(value)
        if normalized_value:
            values_by_key[lowered_key].append(normalized_value)

    for key in INSTRUCTION_PRIORITY_KEYS:
        lowered_key = key.lower()
        candidates = values_by_key.get(lowered_key, [])
        if candidates:
            return candidates[0], f"metadata.{lowered_key}"
    return None, None


def resolve_instruction_for_candidate(
    candidate: Dict[str, Any],
    matched_sample: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], str, str]:
    """
    Risolve instruction_text con priorita metadata -> sample -> prompt fallback.
    """
    metadata_text, metadata_source = extract_instruction_from_metadata(candidate.get("metadata_payload"))
    if metadata_text:
        return metadata_text, str(metadata_source or "metadata"), "explicit_metadata"

    if matched_sample is not None:
        sample_instruction = normalize_non_empty_text(matched_sample.get("instruction_text"))
        if sample_instruction:
            sample_source = normalize_non_empty_text(matched_sample.get("instruction_source"))
            return sample_instruction, str(sample_source or "sample_json"), "explicit_sample"

    prompt_candidates = extract_prompt_text_candidates(candidate)
    if prompt_candidates:
        return prompt_candidates[0], "prompt_candidates_fallback", "inferred_prompt_fallback"

    return None, "unresolved", "unresolved"


def infer_target_attribute_semantics(
    target_attribute: Optional[str],
    target_color_name: Optional[str],
    target_color_rgb: Optional[List[int]],
    instruction_text: Optional[str],
) -> Tuple[Optional[str], Optional[Any], str]:
    """
    Inferisce tipo/valore dell'attributo target in forma generalizzata.

    Il metodo resta conservativo: quando manca evidenza sufficiente, restituisce
    None con source=unresolved.
    """
    source_notes: List[str] = []
    attribute_type: Optional[str] = None
    attribute_value: Optional[Any] = None

    if target_color_name is not None or target_color_rgb is not None:
        attribute_type = "color"
        if target_color_name is not None:
            attribute_value = str(target_color_name)
            source_notes.append("target_color_name")
        elif target_color_rgb is not None:
            attribute_value = list(target_color_rgb)
            source_notes.append("target_color_rgb")

    normalized_attribute = normalize_non_empty_text(target_attribute)
    lowered_attribute = normalized_attribute.lower() if normalized_attribute else None
    if attribute_type is None and lowered_attribute:
        if "material" in lowered_attribute:
            attribute_type = "material"
        elif "texture" in lowered_attribute or "micro" in lowered_attribute:
            attribute_type = "texture"
        elif "color" in lowered_attribute or "colour" in lowered_attribute or "repaint" in lowered_attribute:
            attribute_type = "color"
        elif "style" in lowered_attribute:
            attribute_type = "style"
        if attribute_type is not None:
            attribute_value = normalized_attribute
            source_notes.append("target_attribute")

    normalized_instruction = normalize_non_empty_text(instruction_text)
    lowered_instruction = normalized_instruction.lower() if normalized_instruction else None
    if attribute_type is None and lowered_instruction:
        if "material" in lowered_instruction:
            attribute_type = "material"
            source_notes.append("instruction.keyword.material")
        elif (
            "texture" in lowered_instruction
            or "grain" in lowered_instruction
            or "roughness" in lowered_instruction
            or "pattern" in lowered_instruction
        ):
            attribute_type = "texture"
            source_notes.append("instruction.keyword.texture")
        elif "color" in lowered_instruction or "colour" in lowered_instruction or "repaint" in lowered_instruction:
            attribute_type = "color"
            source_notes.append("instruction.keyword.color")
        elif "style" in lowered_instruction:
            attribute_type = "style"
            source_notes.append("instruction.keyword.style")

    source_text = " | ".join(source_notes) if source_notes else "unresolved"
    return attribute_type, attribute_value, source_text


def infer_target_color_name_from_prompts(prompt_texts: Sequence[str]) -> Optional[str]:
    """Inferisce target_color_name da token strutturati o frasi cromatiche note."""
    for text_value in prompt_texts:
        lowered = text_value.lower().replace("-", "_")
        token_match = re.search(r"\bwall_color_([a-z0-9_]+)\b", lowered)
        if token_match:
            return token_match.group(1)

    joined = " ".join(text.lower() for text in prompt_texts)
    for phrase, normalized in KNOWN_WALL_COLOR_PHRASES.items():
        if phrase in joined:
            return normalized
    return None


def infer_semantic_fields_for_candidate(
    candidate: Dict[str, Any],
    base_target_object: Optional[str],
    base_target_attribute: Optional[str],
    base_target_color_name: Optional[str],
    condition_id: Optional[str],
) -> Dict[str, Any]:
    """
    Arricchisce campi semantici distinguendo fonti esplicite e inferite.
    """
    metadata_payload = candidate.get("metadata_payload")
    source_type = str(candidate.get("source_type") or "")
    mode = str(candidate.get("mode") or "")

    target_object = base_target_object
    target_attribute = base_target_attribute
    target_color_name = base_target_color_name
    target_color_rgb: Optional[List[int]] = None

    edit_protocol_type: Optional[str] = None
    external_mask_usage_mode: Optional[str] = None
    mask_usage_semantics_source: Optional[str] = None

    enrichment_sources: List[str] = []
    used_inference = False

    protocol_entry = find_protocol_condition_entry(metadata_payload, condition_id)
    if isinstance(protocol_entry, dict):
        rgb_value = normalize_rgb_triplet(protocol_entry.get("prompt_target_rgb"))
        if rgb_value is not None:
            target_color_rgb = rgb_value
            enrichment_sources.append("protocol_conditions.prompt_target_rgb")

    prompt_texts = extract_prompt_text_candidates(candidate)
    prompt_joined = " ".join(text.lower() for text in prompt_texts)

    if target_object is None and (
        "edit_wall" in prompt_joined
        or "wall_color_" in prompt_joined
        or "wall surfaces" in prompt_joined
        or "walls" in prompt_joined
    ):
        target_object = "wall"
        enrichment_sources.append("prompt_tokens.wall")
        used_inference = True

    if target_attribute is None and (
        "repaint" in prompt_joined or "wall_color_" in prompt_joined or "color" in prompt_joined
    ):
        target_attribute = "color_repaint"
        enrichment_sources.append("prompt_tokens.color_repaint")
        used_inference = True

    if target_color_name is None:
        inferred_color_name = infer_target_color_name_from_prompts(prompt_texts)
        if inferred_color_name is not None:
            target_color_name = inferred_color_name
            enrichment_sources.append("prompt_tokens.target_color_name")
            used_inference = True

    if source_type == cfg.SOURCE_TYPE_GEMINI_SINGLE_TURN:
        edit_protocol_type = "semantic_single_turn"
        external_mask_usage_mode = "not_sent_binary_mask"
        mask_usage_semantics_source = "gemini_run_metadata_notes"
        enrichment_sources.append("source_type_semantics.gemini_single_turn")
    elif source_type == cfg.SOURCE_TYPE_GEMINI_MULTI_TURN:
        edit_protocol_type = "semantic_multi_turn"
        external_mask_usage_mode = "not_sent_binary_mask"
        mask_usage_semantics_source = "gemini_run_metadata_notes"
        enrichment_sources.append("source_type_semantics.gemini_multi_turn")
    elif source_type == cfg.SOURCE_TYPE_OPENAI_RUN:
        use_mask_value = first_scalar_for_keys(metadata_payload, ("use_mask",))
        use_mask_bool = normalize_optional_bool(use_mask_value)
        if use_mask_bool is True:
            external_mask_usage_mode = "sent_binary_mask"
            mask_usage_semantics_source = "openai_metadata.use_mask"
            enrichment_sources.append("openai_metadata.use_mask=true")
        elif use_mask_bool is False:
            external_mask_usage_mode = "not_sent_binary_mask"
            mask_usage_semantics_source = "openai_metadata.use_mask"
            enrichment_sources.append("openai_metadata.use_mask=false")
        use_input_fidelity = first_scalar_for_keys(metadata_payload, ("input_fidelity",))
        if isinstance(use_input_fidelity, str) and use_input_fidelity.strip():
            enrichment_sources.append("openai_metadata.input_fidelity")
        edit_protocol_type = "semantic_single_turn"
    elif source_type == cfg.SOURCE_TYPE_OPEN_RUN:
        if mode == "masked_inpaint":
            edit_protocol_type = "local_masked_inpaint"
            external_mask_usage_mode = "local_binary_mask_inpainting"
            mask_usage_semantics_source = "open_run_mode"
            enrichment_sources.append("open_run.mode.masked_inpaint")
        elif mode == "prompt_only":
            edit_protocol_type = "local_prompt_only"
            external_mask_usage_mode = "not_used"
            mask_usage_semantics_source = "open_run_mode"
            enrichment_sources.append("open_run.mode.prompt_only")

    unique_sources = list(dict.fromkeys(enrichment_sources))
    if not unique_sources:
        reliability = "unresolved"
        source_text = "none"
    elif used_inference and len(unique_sources) > 1:
        reliability = "mixed"
        source_text = " | ".join(unique_sources)
    elif used_inference:
        reliability = "inferred"
        source_text = " | ".join(unique_sources)
    else:
        reliability = "explicit"
        source_text = " | ".join(unique_sources)

    return {
        "target_object": target_object,
        "target_attribute": target_attribute,
        "target_color_name": target_color_name,
        "target_color_rgb": target_color_rgb,
        "edit_protocol_type": edit_protocol_type,
        "external_mask_usage_mode": external_mask_usage_mode,
        "mask_usage_semantics_source": mask_usage_semantics_source,
        "semantic_enrichment_source": source_text,
        "semantic_enrichment_reliability": reliability,
    }


def pick_preferred_image(image_paths: Sequence[Path], source_type: str) -> Optional[Path]:
    """
    Seleziona in modo prudente l'immagine candidata più probabile.

    La funzione evita assunzioni rigide e usa priorità semplici per tipo sorgente.
    """
    if not image_paths:
        return None

    candidates = sorted(image_paths, key=lambda p: p.name.lower())
    lowered_names = {p: p.name.lower() for p in candidates}

    if source_type == cfg.SOURCE_TYPE_OPENAI_RUN:
        non_native = [p for p in candidates if "native" not in lowered_names[p]]
        if non_native:
            candidates = non_native

    priority_tokens: Tuple[str, ...]
    if source_type == cfg.SOURCE_TYPE_OPENAI_RUN:
        priority_tokens = ("_output", "output", "edited", "final", "generated")
    elif source_type in (cfg.SOURCE_TYPE_GEMINI_SINGLE_TURN, cfg.SOURCE_TYPE_GEMINI_MULTI_TURN):
        priority_tokens = ("edited", "output", "turn_image", "image", "generated")
    else:
        priority_tokens = ("output", "edited", "generated", "result", "mi_")

    for token in priority_tokens:
        for img_path in candidates:
            if token in lowered_names[img_path]:
                return img_path

    return candidates[0]


# ---------------------------------------------------------------------------
# RACCOLTA SAMPLE CANONICI DA DATASET_V1
# ---------------------------------------------------------------------------

def collect_canonical_samples_for_scene(scene_id: str, scene_paths: Dict[str, Path]) -> List[Dict[str, Any]]:
    """
    Raccoglie e valida i sample canonici da dataset_v1 per una singola scena.

    Un sample incompleto viene escluso con warning senza interrompere lo script.
    """
    dataset_root = scene_paths["dataset_v1_root"]
    required_map = dict(cfg.CANONICAL_SAMPLE_REQUIRED_FILES)

    samples: List[Dict[str, Any]] = []
    if not dataset_root.exists():
        log_warning(f"Dataset canonico assente per scena {scene_id}: {dataset_root}")
        return samples

    sample_dirs: List[Path] = []
    # Layout semplificato: i file canonici possono trovarsi direttamente in dataset_v1.
    if all((dataset_root / filename).exists() for filename in required_map.values()):
        sample_dirs.append(dataset_root)
    # Layout legacy: un sample per sottocartella sotto dataset_v1.
    sample_dirs.extend(sorted_subdirs(dataset_root))

    for sample_dir in sample_dirs:
        missing_keys: List[str] = []
        resolved_required_paths: Dict[str, Path] = {}
        for logical_key, filename in required_map.items():
            candidate_path = sample_dir / filename
            if candidate_path.exists():
                resolved_required_paths[logical_key] = candidate_path
            else:
                missing_keys.append(logical_key)

        if missing_keys:
            log_warning(
                "Sample canonico incompleto, escluso: "
                f"{sample_dir} | campi mancanti: {missing_keys}"
            )
            continue

        sample_json_path = resolved_required_paths["sample_json"]
        sample_json = safe_read_json(sample_json_path)
        if sample_json is None:
            log_warning(f"Sample escluso per JSON non leggibile: {sample_json_path}")
            continue

        sample_record: Dict[str, Any] = {
            "scene_id": scene_id,
            "sample_id": first_scalar_for_keys(sample_json, ("sample_id",)) or sample_dir.name,
            "sample_dir": sample_dir,
            "rgb_path": resolved_required_paths["rgb"],
            "mask_edit_path": resolved_required_paths["mask_edit"],
            "mask_protect_path": resolved_required_paths["mask_protect"],
            "mask_border_path": resolved_required_paths["mask_border"],
            "sample_json_path": sample_json_path,
            "sample_json_data": sample_json,
            "task_type": first_scalar_for_keys(sample_json, ("task_type", "task", "mode")),
            "target_object": first_scalar_for_keys(
                sample_json, ("target_object", "object", "object_name", "target")
            ),
            "target_attribute": first_scalar_for_keys(
                sample_json, ("target_attribute", "attribute", "material", "feature")
            ),
            "target_color_name": first_scalar_for_keys(
                sample_json, ("target_color_name", "target_color", "color_name", "color")
            ),
            "instruction_text": first_scalar_for_keys(
                sample_json,
                (
                    "instruction_text",
                    "instruction",
                    "edit_prompt",
                    "prompt_raw",
                    "prompt",
                ),
            ),
            "instruction_source": "sample_json",
            "condition_id": normalize_condition_id(
                first_scalar_for_keys(sample_json, ("condition_id", "condition", "cond_id"))
            ),
        }
        samples.append(sample_record)

    return samples


def collect_canonical_samples(scene_ids: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Raccoglie i sample canonici per tutte le scene attive."""
    by_scene: Dict[str, List[Dict[str, Any]]] = {}
    for scene_id in scene_ids:
        scene_paths = cfg.build_scene_paths(scene_id)
        by_scene[scene_id] = collect_canonical_samples_for_scene(scene_id, scene_paths)
        log_info(
            f"Scene {scene_id}: sample canonici validi trovati = {len(by_scene[scene_id])}"
        )
    return by_scene


# ---------------------------------------------------------------------------
# PARSER 1: RUNS LOCALI (open_run)
# ---------------------------------------------------------------------------

def parse_open_runs_for_scene(scene_id: str, scene_paths: Dict[str, Path]) -> List[Dict[str, Any]]:
    """
    Scansiona output/render_XX_out/runs e produce candidati source_type=open_run.

    La funzione:
    - separa famiglia run e run_id;
    - considera modalità come masked_inpaint e prompt_only;
    - usa run_manifest.json quando presente;
    - evita affidamento esclusivo sul nome file.
    """
    candidates: List[Dict[str, Any]] = []
    runs_root = scene_paths["runs_root"]

    if not runs_root.exists():
        log_warning(f"Cartella runs assente per scena {scene_id}: {runs_root}")
        return candidates

    for run_family_dir in enumerate_run_families(runs_root):
        run_family = run_family_dir.name
        run_dirs = enumerate_run_dirs(run_family_dir)
        if not run_dirs:
            continue

        for run_dir in run_dirs:
            run_id = run_dir.name
            run_manifest_path = run_dir / "run_manifest.json"
            run_manifest_data = safe_read_json(run_manifest_path) if run_manifest_path.exists() else None

            # La mode viene inferita da struttura reale, con fallback al root run.
            search_units = enumerate_mode_search_units(run_dir)

            for mode_name, mode_dir in search_units:
                image_paths = list_image_files(mode_dir)
                for image_path in image_paths:
                    condition_from_name = extract_condition_id_from_text(image_path.stem)
                    condition_from_manifest = None
                    if run_manifest_data is not None:
                        raw_condition = first_scalar_for_keys(
                            run_manifest_data,
                            ("condition_id", "condition", "cond_id", "target_condition_id"),
                        )
                        if raw_condition is not None:
                            condition_from_manifest = normalize_condition_id(raw_condition)

                    candidate: Dict[str, Any] = {
                        "source_type": cfg.SOURCE_TYPE_OPEN_RUN,
                        "scene_id": scene_id,
                        "generated_image_path": image_path,
                        "metadata_json_path": run_manifest_path if run_manifest_path.exists() else None,
                        "metadata_payload": run_manifest_data,
                        "run_family": run_family,
                        "run_id": run_id,
                        "mode": mode_name,
                        "model_family": run_family,
                        "model_variant": run_family,
                        "model_id": run_family,
                        "condition_id": None,
                        "condition_id_hint_from_manifest": condition_from_manifest,
                        "condition_id_hint_from_filename": condition_from_name,
                        "condition_hint_manifest_is_item_level": False,
                        "task_type": first_scalar_for_keys(run_manifest_data, ("task_type", "task", "mode"))
                        if run_manifest_data is not None else None,
                    }
                    candidates.append(candidate)

    return candidates


# ---------------------------------------------------------------------------
# PARSER 2: RUNS_GEMINI
# ---------------------------------------------------------------------------

def resolve_gemini_metadata_bundle(
    branch_root: Path,
    model_dir: Path,
) -> Tuple[Dict[str, Any], Optional[Path]]:
    """
    Risolve metadata Gemini con priorita model-level e fallback branch-level.

    Priorita:
    1) run_metadata.json nel model folder;
    2) run_config.json nel model folder, poi nel branch;
    3) summary_results.json nel model folder, poi nel branch.
    """
    run_metadata_path = model_dir / "run_metadata.json"
    model_run_config_path = model_dir / "run_config.json"
    branch_run_config_path = branch_root / "run_config.json"
    model_summary_path = model_dir / "summary_results.json"
    branch_summary_path = branch_root / "summary_results.json"

    run_metadata_data = safe_read_json(run_metadata_path) if run_metadata_path.exists() else None
    run_config_data = None
    run_config_source = None
    for candidate_path, source_name in (
        (model_run_config_path, "model_run_config"),
        (branch_run_config_path, "branch_run_config"),
    ):
        if not candidate_path.exists():
            continue
        payload = safe_read_json(candidate_path)
        if payload is None:
            continue
        run_config_data = payload
        run_config_source = source_name
        break

    summary_data = None
    summary_source = None
    for candidate_path, source_name in (
        (model_summary_path, "model_summary_results"),
        (branch_summary_path, "branch_summary_results"),
    ):
        if not candidate_path.exists():
            continue
        payload = safe_read_json(candidate_path)
        if payload is None:
            continue
        summary_data = payload
        summary_source = source_name
        break

    merged_metadata: Dict[str, Any] = {
        "run_metadata": run_metadata_data,
        "run_config": run_config_data,
        "summary_results": summary_data,
        "metadata_resolution": {
            "run_metadata_path": str(run_metadata_path) if run_metadata_path.exists() else None,
            "run_config_source": run_config_source,
            "summary_results_source": summary_source,
        },
    }

    metadata_json_path: Optional[Path] = None
    for candidate_path in (
        run_metadata_path,
        model_run_config_path,
        branch_run_config_path,
        model_summary_path,
        branch_summary_path,
    ):
        if candidate_path.exists():
            metadata_json_path = candidate_path
            break

    return merged_metadata, metadata_json_path


def parse_gemini_single_turn_for_scene(scene_id: str, scene_paths: Dict[str, Path]) -> List[Dict[str, Any]]:
    """
    Scansiona runs_gemini/single_turn e produce candidati gemini_single_turn.
    """
    candidates: List[Dict[str, Any]] = []
    single_turn_root = scene_paths["runs_gemini_root"] / "single_turn"
    if not single_turn_root.exists():
        return candidates

    for model_dir in sorted_subdirs(single_turn_root):
        model_variant = model_dir.name
        image_files = list_image_files(model_dir)
        preferred_image = pick_preferred_image(image_files, cfg.SOURCE_TYPE_GEMINI_SINGLE_TURN)
        if preferred_image is None:
            log_warning(f"Nessuna immagine candidata in single_turn: {model_dir}")
            continue

        merged_metadata, metadata_json_path = resolve_gemini_metadata_bundle(
            branch_root=single_turn_root,
            model_dir=model_dir,
        )
        model_id_value = first_scalar_for_keys(
            merged_metadata,
            ("model_id", "model", "model_name", "model_variant"),
        )
        if model_id_value is None:
            model_id_value = model_variant

        candidate = {
            "source_type": cfg.SOURCE_TYPE_GEMINI_SINGLE_TURN,
            "scene_id": scene_id,
            "generated_image_path": preferred_image,
            "metadata_json_path": metadata_json_path,
            "metadata_payload": merged_metadata,
            "run_family": cfg.RUNS_GEMINI_DIRNAME,
            "run_id": model_variant,
            "mode": "single_turn",
            "model_family": "gemini",
            "model_variant": model_variant,
            "model_id": str(model_id_value) if model_id_value is not None else None,
            "condition_id": None,
            "condition_id_hint_from_manifest": None,
            "condition_id_hint_from_filename": extract_condition_id_from_text(preferred_image.stem),
            "condition_hint_manifest_is_item_level": False,
            "task_type": first_scalar_for_keys(merged_metadata, ("task_type", "task", "mode")),
        }
        candidates.append(candidate)

    return candidates


def _sort_turn_dirs(turn_dirs: Sequence[Path]) -> List[Path]:
    """Ordina le cartelle turn_XX in modo numerico crescente."""
    def sort_key(path_value: Path) -> Tuple[int, str]:
        match = re.search(r"turn_(\d+)", path_value.name.lower())
        if match:
            return int(match.group(1)), path_value.name
        return 10**9, path_value.name

    return sorted(turn_dirs, key=sort_key)


def parse_gemini_multi_turn_for_scene(scene_id: str, scene_paths: Dict[str, Path]) -> List[Dict[str, Any]]:
    """
    Scansiona runs_gemini/multi_turn e produce candidati gemini_multi_turn.

    La funzione seleziona in modo prudente la turn finale disponibile.
    """
    candidates: List[Dict[str, Any]] = []
    multi_turn_root = scene_paths["runs_gemini_root"] / "multi_turn"
    if not multi_turn_root.exists():
        return candidates

    for model_dir in sorted_subdirs(multi_turn_root):
        turn_dirs = _sort_turn_dirs(
            [d for d in sorted_subdirs(model_dir) if d.name.lower().startswith("turn_")]
        )
        if not turn_dirs:
            log_warning(f"Nessuna turn trovata in multi_turn: {model_dir}")
            continue

        final_turn_dir = turn_dirs[-1]
        image_files = list_image_files(final_turn_dir)
        preferred_image = pick_preferred_image(image_files, cfg.SOURCE_TYPE_GEMINI_MULTI_TURN)
        if preferred_image is None:
            log_warning(f"Nessuna immagine nella turn finale: {final_turn_dir}")
            continue

        merged_metadata, metadata_json_path = resolve_gemini_metadata_bundle(
            branch_root=multi_turn_root,
            model_dir=model_dir,
        )
        model_id_value = first_scalar_for_keys(
            merged_metadata,
            ("model_id", "model", "model_name", "model_variant"),
        )
        if model_id_value is None:
            model_id_value = model_dir.name

        candidate = {
            "source_type": cfg.SOURCE_TYPE_GEMINI_MULTI_TURN,
            "scene_id": scene_id,
            "generated_image_path": preferred_image,
            "metadata_json_path": metadata_json_path,
            "metadata_payload": merged_metadata,
            "run_family": cfg.RUNS_GEMINI_DIRNAME,
            "run_id": model_dir.name,
            "mode": final_turn_dir.name,
            "model_family": "gemini",
            "model_variant": model_dir.name,
            "model_id": str(model_id_value) if model_id_value is not None else None,
            "condition_id": None,
            "condition_id_hint_from_manifest": None,
            "condition_id_hint_from_filename": extract_condition_id_from_text(preferred_image.stem),
            "condition_hint_manifest_is_item_level": False,
            "task_type": first_scalar_for_keys(merged_metadata, ("task_type", "task", "mode")),
        }
        candidates.append(candidate)

    return candidates


def parse_gemini_runs_for_scene(scene_id: str, scene_paths: Dict[str, Path]) -> List[Dict[str, Any]]:
    """Unisce parser single_turn e multi_turn per la scena corrente."""
    runs_root = scene_paths["runs_gemini_root"]
    if not runs_root.exists():
        log_warning(f"Cartella runs_gemini assente per scena {scene_id}: {runs_root}")
        return []
    branch_names = {branch_dir.name for branch_dir in sorted_subdirs(runs_root)}
    out: List[Dict[str, Any]] = []
    if "single_turn" in branch_names:
        out.extend(parse_gemini_single_turn_for_scene(scene_id, scene_paths))
    if "multi_turn" in branch_names:
        out.extend(parse_gemini_multi_turn_for_scene(scene_id, scene_paths))

    unsupported = sorted(branch for branch in branch_names if branch not in {"single_turn", "multi_turn"})
    if unsupported:
        log_info(
            f"Scene {scene_id}: rami runs_gemini non mappati nel builder manifest (ignorati) = {unsupported}"
        )
    return out


# ---------------------------------------------------------------------------
# PARSER 3: RUNS_OPENAI
# ---------------------------------------------------------------------------

def parse_openai_runs_for_scene(scene_id: str, scene_paths: Dict[str, Path]) -> List[Dict[str, Any]]:
    """
    Scansiona runs_openai e produce candidati source_type=openai_run.

    La funzione:
    - analizza run_openai_*;
    - legge metadata JSON quando presenti;
    - distingue in modo prudente output e native.
    """
    def normalize_metadata_prefix(stem_value: str) -> str:
        """
        Normalizza il prefisso di un file metadata OpenAI.

        Esempio:
        - gpt-image-1_metadata -> gpt-image-1
        """
        lowered = stem_value.lower()
        return re.sub(r"([_-]?metadata)$", "", lowered).strip("_- ")

    def split_image_prefix_and_role(stem_value: str) -> Tuple[str, str]:
        """
        Separa prefisso logico e ruolo dell'immagine OpenAI.

        Ruoli tipici:
        - output
        - native
        - edited
        - final
        - generated
        """
        lowered = stem_value.lower()
        match = re.match(r"^(.*?)(?:[_-](output|native|edited|final|generated))?$", lowered)
        if not match:
            return lowered, "unknown"
        prefix = (match.group(1) or lowered).strip("_- ")
        role = (match.group(2) or "unknown").strip("_- ")
        return prefix, role

    def match_metadata_for_prefix(
        image_prefix: str,
        metadata_by_prefix: Dict[str, List[Path]],
    ) -> Tuple[Optional[Path], str]:
        """
        Associa metadata a un'immagine usando prefisso condiviso con prudenza.

        Strategia:
        1) match esatto del prefisso;
        2) match parziale univoco (startswith in una sola direzione);
        3) nessun match se ambiguo.
        """
        exact = metadata_by_prefix.get(image_prefix, [])
        if len(exact) == 1:
            return exact[0], "exact_prefix"
        if len(exact) > 1:
            return None, "ambiguous_exact_prefix"

        partial_candidates: List[Path] = []
        for meta_prefix, meta_paths in metadata_by_prefix.items():
            if not meta_paths:
                continue
            if image_prefix.startswith(meta_prefix) or meta_prefix.startswith(image_prefix):
                partial_candidates.extend(meta_paths)

        unique_partial = list(dict.fromkeys(partial_candidates))
        if len(unique_partial) == 1:
            return unique_partial[0], "unique_partial_prefix"
        if len(unique_partial) > 1:
            return None, "ambiguous_partial_prefix"
        return None, "metadata_not_found_for_prefix"

    candidates: List[Dict[str, Any]] = []
    openai_root = scene_paths["runs_openai_root"]
    if not openai_root.exists():
        log_warning(f"Cartella runs_openai assente per scena {scene_id}: {openai_root}")
        return candidates

    for run_dir in sorted_subdirs(openai_root):
        all_files = sorted_files(run_dir)
        metadata_files = [
            p for p in all_files
            if p.suffix.lower() == ".json" and "metadata" in p.name.lower()
        ]
        image_files = list_image_files(run_dir)

        # Le cartelle non-run vengono ignorate silenziosamente se non contengono
        # ne metadata ne immagini candidabili.
        if not metadata_files and not image_files:
            continue

        if not image_files:
            log_warning(f"Nessuna immagine candidata in run_openai: {run_dir}")
            continue

        metadata_payload_by_path: Dict[Path, Any] = {}
        metadata_by_prefix: Dict[str, List[Path]] = defaultdict(list)
        for meta_path in metadata_files:
            metadata_payload_by_path[meta_path] = safe_read_json(meta_path)
            meta_prefix = normalize_metadata_prefix(meta_path.stem)
            if meta_prefix:
                metadata_by_prefix[meta_prefix].append(meta_path)

        images_by_prefix: Dict[str, List[Path]] = defaultdict(list)
        for image_path in image_files:
            prefix, _ = split_image_prefix_and_role(image_path.stem)
            images_by_prefix[prefix].append(image_path)

        for image_prefix, grouped_images in sorted(images_by_prefix.items(), key=lambda x: x[0]):
            selected_image = pick_preferred_image(grouped_images, cfg.SOURCE_TYPE_OPENAI_RUN)
            if selected_image is None:
                continue

            metadata_path, metadata_match_mode = match_metadata_for_prefix(
                image_prefix=image_prefix,
                metadata_by_prefix=metadata_by_prefix,
            )
            metadata_payload = metadata_payload_by_path.get(metadata_path) if metadata_path else None

            model_variant = None
            model_id = None
            if metadata_payload is not None:
                model_id = first_scalar_for_keys(
                    metadata_payload,
                    ("model", "model_name", "model_id", "model_variant"),
                )
                model_variant = model_id

            # L'inferenza filename viene usata solo se metadata non fornisce il modello.
            if model_variant is None:
                model_variant = image_prefix or None
            if model_id is None:
                model_id = model_variant

            task_type = None
            condition_id_from_filename = extract_condition_id_from_text(selected_image.stem)
            condition_id_from_metadata = None
            use_mask_value = None
            input_fidelity_value = None
            if metadata_payload is not None:
                task_type = first_scalar_for_keys(metadata_payload, ("task_type", "task", "mode"))
                meta_condition = first_scalar_for_keys(
                    metadata_payload,
                    ("condition_id", "condition", "cond_id", "target_condition_id"),
                )
                if meta_condition is not None:
                    condition_id_from_metadata = str(meta_condition)
                use_mask_value = normalize_optional_bool(
                    first_scalar_for_keys(metadata_payload, ("use_mask",))
                )
                raw_input_fidelity = first_scalar_for_keys(metadata_payload, ("input_fidelity",))
                if isinstance(raw_input_fidelity, (str, int, float)):
                    normalized_input_fidelity = str(raw_input_fidelity).strip()
                    input_fidelity_value = normalized_input_fidelity if normalized_input_fidelity else None

            candidate = {
                "source_type": cfg.SOURCE_TYPE_OPENAI_RUN,
                "scene_id": scene_id,
                "generated_image_path": selected_image,
                "metadata_json_path": metadata_path,
                "metadata_payload": metadata_payload,
                "run_family": cfg.RUNS_OPENAI_DIRNAME,
                "run_id": run_dir.name,
                "mode": metadata_match_mode,
                "model_family": "openai",
                "model_variant": str(model_variant) if model_variant is not None else None,
                "model_id": str(model_id) if model_id is not None else None,
                "condition_id": None,
                "condition_id_hint_from_manifest": condition_id_from_metadata,
                "condition_id_hint_from_filename": condition_id_from_filename,
                "condition_hint_manifest_is_item_level": bool(condition_id_from_metadata is not None),
                "task_type": task_type,
                "use_mask": use_mask_value,
                "input_fidelity": input_fidelity_value,
            }
            candidates.append(candidate)

    return candidates


# ---------------------------------------------------------------------------
# RACCOLTA CANDIDATI MULTI-SORGENTE
# ---------------------------------------------------------------------------

def collect_source_candidates(scene_ids: Sequence[str]) -> List[Dict[str, Any]]:
    """
    Raccoglie tutti i candidati provenienti da open runs, gemini e openai.
    """
    all_candidates: List[Dict[str, Any]] = []
    for scene_id in scene_ids:
        scene_paths = cfg.build_scene_paths(scene_id)
        discovered_roots = enumerate_scene_source_roots(scene_paths)
        log_info(
            f"Scene {scene_id}: source roots presenti = {sorted(discovered_roots.keys())}"
        )

        open_run_candidates = parse_open_runs_for_scene(scene_id, scene_paths)
        gemini_candidates = parse_gemini_runs_for_scene(scene_id, scene_paths)
        openai_candidates = parse_openai_runs_for_scene(scene_id, scene_paths)

        scene_candidates = open_run_candidates + gemini_candidates + openai_candidates
        all_candidates.extend(scene_candidates)

        per_type_counter = Counter(c["source_type"] for c in scene_candidates)
        log_info(
            f"Scene {scene_id}: candidati trovati = {len(scene_candidates)} | "
            f"per source_type = {dict(per_type_counter)}"
        )

    return all_candidates


def path_within_directory(path_value: Path, directory_value: Path) -> bool:
    """Verifica se un path appartiene a una cartella target."""
    try:
        path_value.resolve().relative_to(directory_value.resolve())
        return True
    except Exception:
        return False


def to_project_relative_posix(path_value: Path) -> str:
    """Converte un path in relativa progetto con separatori POSIX."""
    rel = cfg.to_project_relative(path_value, cfg.PROJECT_ROOT)
    return str(rel).replace("\\", "/").strip()


def apply_manifest_input_filters(
    candidates: Sequence[Dict[str, Any]],
    scene_ids: Sequence[str],
) -> List[Dict[str, Any]]:
    """
    Applica filtri input manifest dichiarativi dal pannello config.

    Modalita:
    - discover_all: nessun filtro aggiuntivo (legacy behavior).
    - folders: include solo immagini presenti nelle cartelle dichiarate.
    - items: include solo path immagine dichiarati esplicitamente.
    """
    mode = str(getattr(cfg, "JUDGE_MANIFEST_INPUT_MODE", "discover_all")).strip().lower()
    if mode == "discover_all":
        log_info("Manifest input mode=discover_all: nessun filtro manuale applicato.")
        return list(candidates)

    if mode == "items":
        selected_paths = {
            str(path).replace("\\", "/").strip()
            for path in cfg.JUDGE_SELECTED_RELATIVE_GENERATED_PATHS
            if str(path).strip()
        }
        if not selected_paths:
            log_warning(
                "Manifest input mode=items ma JUDGE_SELECTED_RELATIVE_GENERATED_PATHS è vuoto: "
                "nessun candidato verrà incluso."
            )
            return []

        filtered: List[Dict[str, Any]] = []
        for candidate in candidates:
            generated_path = candidate.get("generated_image_path")
            if not isinstance(generated_path, Path):
                continue
            relative_generated = to_project_relative_posix(generated_path)
            if relative_generated in selected_paths:
                filtered.append(candidate)

        log_info(
            "Manifest input mode=items: "
            f"candidati prima={len(candidates)}, dopo={len(filtered)}, "
            f"path espliciti={len(selected_paths)}"
        )
        return filtered

    if mode == "folders":
        folder_entries_by_scene: Dict[str, List[Dict[str, Any]]] = {}
        for scene_id in scene_ids:
            folder_entries_by_scene[scene_id] = cfg.resolve_manifest_folder_entries(scene_id=scene_id)

        missing_dirs: List[str] = []
        for scene_id, entries in folder_entries_by_scene.items():
            for entry in entries:
                folder_abs = entry.get("folder_abs")
                if isinstance(folder_abs, Path) and not folder_abs.exists():
                    missing_dirs.append(f"{scene_id}:{entry.get('folder_rel')}")
        if missing_dirs:
            log_warning(
                "Cartelle pannello non trovate (verificare scene e path): "
                f"{missing_dirs}"
            )

        filtered = []
        for candidate in candidates:
            scene_id = str(candidate.get("scene_id") or "").strip()
            generated_path = candidate.get("generated_image_path")
            if not scene_id or not isinstance(generated_path, Path):
                continue
            source_type = str(candidate.get("source_type") or "").strip()
            scene_entries = folder_entries_by_scene.get(scene_id, [])

            matched = False
            for entry in scene_entries:
                entry_source_type = str(entry.get("source_type") or "").strip()
                if entry_source_type and entry_source_type != source_type:
                    continue
                folder_abs = entry.get("folder_abs")
                if not isinstance(folder_abs, Path):
                    continue
                if path_within_directory(generated_path, folder_abs):
                    matched = True
                    break

            if matched:
                filtered.append(candidate)

        declared_count = sum(len(entries) for entries in folder_entries_by_scene.values())
        log_info(
            "Manifest input mode=folders: "
            f"candidati prima={len(candidates)}, dopo={len(filtered)}, "
            f"cartelle dichiarate={declared_count}"
        )
        return filtered

    log_warning(f"JUDGE_MANIFEST_INPUT_MODE non riconosciuta ('{mode}'): filtro non applicato.")
    return list(candidates)


def apply_debug_limits_if_needed(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Applica limiti debug da config senza alterare la logica standard.
    """
    if not cfg.DEBUG_MODE:
        return candidates

    limited: List[Dict[str, Any]] = []
    per_source_counter: Counter[str] = Counter()

    ordered = sorted(
        candidates,
        key=lambda c: (
            str(c.get("scene_id")),
            str(c.get("source_type")),
            str(c.get("run_family")),
            str(c.get("run_id")),
            str(c.get("generated_image_path")),
        ),
    )

    for candidate in ordered:
        source_type = str(candidate.get("source_type"))
        if per_source_counter[source_type] >= cfg.DEBUG_MAX_ITEMS_PER_SOURCE:
            continue
        if len(limited) >= cfg.DEBUG_MAX_TOTAL_ITEMS:
            break
        limited.append(candidate)
        per_source_counter[source_type] += 1

    log_info(
        "DEBUG_MODE attivo: "
        f"candidati originali={len(candidates)}, candidati limitati={len(limited)}"
    )
    return limited


# ---------------------------------------------------------------------------
# MATCHING PRUDENTE CANDIDATO -> SAMPLE CANONICO
# ---------------------------------------------------------------------------

def _explicit_match_from_metadata(
    candidate: Dict[str, Any],
    scene_samples: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Prova il matching esplicito usando metadata JSON come fonte prioritaria.

    La funzione cerca il sample_id nei valori testuali dei metadata.
    """
    metadata_payload = candidate.get("metadata_payload")
    if metadata_payload is None:
        return None

    texts = [text.lower() for text in flatten_text_values(metadata_payload)]
    matched_samples: List[Dict[str, Any]] = []
    for sample in scene_samples:
        sample_id = str(sample["sample_id"]).lower()
        if any(sample_id in text for text in texts):
            matched_samples.append(sample)

    if len(matched_samples) == 1:
        return matched_samples[0]
    return None


def _conservative_heuristic_match(
    candidate: Dict[str, Any],
    scene_samples: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Applica euristiche conservative solo quando manca matching esplicito.

    Le euristiche usano token testuali deboli ma tracciabili:
    - nome file generato
    - run_id e run_family
    """
    hint_parts = [
        str(candidate.get("generated_image_path", "")).lower(),
        str(candidate.get("run_id", "")).lower(),
        str(candidate.get("run_family", "")).lower(),
        str(candidate.get("mode", "")).lower(),
    ]
    joined_hint = " | ".join(hint_parts)

    matched_samples: List[Dict[str, Any]] = []
    for sample in scene_samples:
        sample_id = str(sample["sample_id"]).lower()
        if sample_id and sample_id in joined_hint:
            matched_samples.append(sample)

    if len(matched_samples) == 1:
        return matched_samples[0]
    return None


def match_candidate_to_sample(
    candidate: Dict[str, Any],
    canonical_samples_by_scene: Dict[str, List[Dict[str, Any]]],
) -> Tuple[Optional[Dict[str, Any]], List[str], str]:
    """
    Esegue matching prudente candidato -> sample canonico.

    Strategia:
    1) matching esplicito via metadata JSON;
    2) euristica conservativa solo se il punto 1 non risolve;
    3) fallback per scena con singolo sample canonico.
    """
    notes: List[str] = []
    scene_id = str(candidate["scene_id"])
    scene_samples = canonical_samples_by_scene.get(scene_id, [])

    if not scene_samples:
        notes.append("no_canonical_samples_for_scene")
        return None, notes, "unmatched"

    explicit_match = _explicit_match_from_metadata(candidate, scene_samples)
    if explicit_match is not None:
        notes.append("matched_by_explicit_metadata")
        return explicit_match, notes, "explicit"
    notes.append("explicit_metadata_match_not_found")

    heuristic_match = _conservative_heuristic_match(candidate, scene_samples)
    if heuristic_match is not None:
        notes.append("matched_by_conservative_heuristic")
        return heuristic_match, notes, "heuristic"
    notes.append("conservative_heuristic_match_not_found")

    if len(scene_samples) == 1:
        notes.append("matched_by_single_sample_scene_fallback")
        return scene_samples[0], notes, "weak_single_sample_fallback"

    notes.append("unreliable_match_multiple_samples_in_scene")
    return None, notes, "unmatched"


# ---------------------------------------------------------------------------
# COSTRUZIONE ITEM MANIFEST
# ---------------------------------------------------------------------------

def build_manifest_item(
    candidate: Dict[str, Any],
    matched_sample: Optional[Dict[str, Any]],
    match_notes: Sequence[str],
    matching_reliability: str,
) -> Dict[str, Any]:
    """
    Costruisce un record finale manifest con schema stabile.

    Se il matching non è affidabile, il record viene marcato non valido.
    """
    generated_path: Path = candidate["generated_image_path"]
    metadata_path: Optional[Path] = candidate.get("metadata_json_path")

    condition_id, condition_id_source, condition_id_resolution_note = resolve_condition_id_for_candidate(candidate)

    target_object = None
    target_attribute = None
    target_attribute_type = None
    target_attribute_value = None
    target_color_name = None
    target_color_rgb = None
    task_type = candidate.get("task_type")
    instruction_text: Optional[str] = None
    instruction_source = "unresolved"
    instruction_reliability = "unresolved"
    edit_protocol_type = None
    external_mask_usage_mode = None
    mask_usage_semantics_source = None
    semantic_enrichment_source = "none"
    semantic_enrichment_reliability = "unresolved"

    original_path: Optional[Path] = None
    mask_edit_path: Optional[Path] = None
    mask_protect_path: Optional[Path] = None
    mask_border_path: Optional[Path] = None
    sample_json_path: Optional[Path] = None
    sample_id: Optional[str] = None

    if matched_sample is not None:
        sample_id = str(matched_sample["sample_id"])
        original_path = matched_sample["rgb_path"]
        mask_edit_path = matched_sample["mask_edit_path"]
        mask_protect_path = matched_sample["mask_protect_path"]
        mask_border_path = matched_sample["mask_border_path"]
        sample_json_path = matched_sample["sample_json_path"]

        if task_type is None:
            task_type = matched_sample.get("task_type")
        target_object = matched_sample.get("target_object")
        target_attribute = matched_sample.get("target_attribute")
        target_color_name = matched_sample.get("target_color_name")
        instruction_text = normalize_non_empty_text(matched_sample.get("instruction_text"))
        if instruction_text:
            instruction_source = str(matched_sample.get("instruction_source") or "sample_json")
            instruction_reliability = "explicit_sample"

    if condition_id is None and matched_sample is not None:
        sample_condition = normalize_condition_id(matched_sample.get("condition_id"))
        if sample_condition is not None:
            condition_id = sample_condition
            condition_id_source = CONDITION_ID_SOURCE_EXPLICIT_METADATA
            condition_id_resolution_note = "condition_id resolved from sample.json explicit metadata"

    semantic_enrichment = infer_semantic_fields_for_candidate(
        candidate=candidate,
        base_target_object=target_object,
        base_target_attribute=target_attribute,
        base_target_color_name=target_color_name,
        condition_id=condition_id,
    )
    target_object = semantic_enrichment.get("target_object")
    target_attribute = semantic_enrichment.get("target_attribute")
    target_color_name = semantic_enrichment.get("target_color_name")
    target_color_rgb = semantic_enrichment.get("target_color_rgb")
    edit_protocol_type = semantic_enrichment.get("edit_protocol_type")
    external_mask_usage_mode = semantic_enrichment.get("external_mask_usage_mode")
    mask_usage_semantics_source = semantic_enrichment.get("mask_usage_semantics_source")
    semantic_enrichment_source = str(semantic_enrichment.get("semantic_enrichment_source") or "none")
    semantic_enrichment_reliability = str(
        semantic_enrichment.get("semantic_enrichment_reliability") or "unresolved"
    )
    resolved_instruction, resolved_instruction_source, resolved_instruction_reliability = (
        resolve_instruction_for_candidate(candidate, matched_sample)
    )
    if resolved_instruction:
        instruction_text = resolved_instruction
        instruction_source = resolved_instruction_source
        instruction_reliability = resolved_instruction_reliability
    elif not instruction_text:
        instruction_source = resolved_instruction_source
        instruction_reliability = resolved_instruction_reliability

    (
        target_attribute_type,
        target_attribute_value,
        target_attribute_semantics_source,
    ) = infer_target_attribute_semantics(
        target_attribute=target_attribute,
        target_color_name=target_color_name,
        target_color_rgb=target_color_rgb,
        instruction_text=instruction_text,
    )
    metadata_payload = candidate.get("metadata_payload")
    use_mask_value = candidate.get("use_mask")
    if use_mask_value is None:
        use_mask_value = normalize_optional_bool(
            first_scalar_for_keys(metadata_payload, ("use_mask",))
        )
    input_fidelity_value = candidate.get("input_fidelity")
    if input_fidelity_value is None:
        raw_input_fidelity = first_scalar_for_keys(metadata_payload, ("input_fidelity",))
        if isinstance(raw_input_fidelity, (str, int, float)):
            normalized_input_fidelity = str(raw_input_fidelity).strip()
            input_fidelity_value = normalized_input_fidelity if normalized_input_fidelity else None

    validation_notes = list(match_notes)
    validation_notes.append(f"matching_reliability={matching_reliability}")
    validation_notes.append(f"condition_id_source={condition_id_source}")
    validation_notes.append(f"semantic_enrichment_reliability={semantic_enrichment_reliability}")
    validation_notes.append(f"instruction_reliability={instruction_reliability}")
    validation_notes.append(f"target_attribute_type_source={target_attribute_semantics_source}")
    if condition_id_resolution_note:
        validation_notes.append(f"condition_id_resolution_note={condition_id_resolution_note}")
    if not generated_path.exists():
        validation_notes.append("generated_image_missing_on_disk")
    if condition_id is None:
        validation_notes.append("condition_id_unresolved")

    is_valid = (
        matched_sample is not None
        and generated_path.exists()
        and original_path is not None
        and original_path.exists()
    )

    if is_valid:
        validation_notes.append("record_valid_for_judge")
    else:
        validation_notes.append("record_excluded_for_unreliable_or_incomplete_data")

    record: Dict[str, Any] = {
        "manifest_version": cfg.JUDGE_MANIFEST_VERSION,
        "source_type": candidate.get("source_type"),
        "scene_id": candidate.get("scene_id"),
        "sample_id": sample_id,
        "run_family": candidate.get("run_family"),
        "run_id": candidate.get("run_id"),
        "mode": candidate.get("mode"),
        "model_family": candidate.get("model_family"),
        "model_variant": candidate.get("model_variant"),
        "model_id": candidate.get("model_id"),
        "condition_id": condition_id,
        "condition_id_source": condition_id_source,
        "condition_id_resolution_note": condition_id_resolution_note,
        "task_type": task_type,
        "instruction_text": instruction_text,
        "instruction_source": instruction_source,
        "instruction_reliability": instruction_reliability,
        "edit_protocol_type": edit_protocol_type,
        "external_mask_usage_mode": external_mask_usage_mode,
        "mask_usage_semantics_source": mask_usage_semantics_source,
        "use_mask": use_mask_value,
        "input_fidelity": input_fidelity_value,
        "target_object": target_object,
        "target_attribute": target_attribute,
        "target_attribute_type": target_attribute_type,
        "target_attribute_value": target_attribute_value,
        "target_color_name": target_color_name,
        "target_color_rgb": target_color_rgb,
        "semantic_enrichment_source": semantic_enrichment_source,
        "semantic_enrichment_reliability": semantic_enrichment_reliability,
        "original_image_path": to_manifest_path(original_path),
        "generated_image_path": to_manifest_path(generated_path),
        "mask_edit_path": to_manifest_path(mask_edit_path),
        "mask_protect_path": to_manifest_path(mask_protect_path),
        "mask_border_path": to_manifest_path(mask_border_path),
        "sample_json_path": to_manifest_path(sample_json_path),
        "metadata_json_path": to_manifest_path(metadata_path),
        "relative_generated_path": to_relative_project_path(generated_path),
        "relative_original_path": to_relative_project_path(original_path),
        "is_valid_for_judge": bool(is_valid),
        "matching_reliability": matching_reliability,
        "validation_notes": " | ".join(validation_notes),
    }

    # Il blocco finale normalizza lo schema: nessun campo extra, nessun campo assente.
    normalized_record = {field: record.get(field, None) for field in MANIFEST_FIELD_ORDER}
    return normalized_record


def build_manifest_items(
    candidates: Sequence[Dict[str, Any]],
    canonical_samples_by_scene: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Costruisce tutti i record manifest finali."""
    items: List[Dict[str, Any]] = []
    for candidate in candidates:
        matched_sample, notes, matching_reliability = match_candidate_to_sample(candidate, canonical_samples_by_scene)
        item = build_manifest_item(candidate, matched_sample, notes, matching_reliability)
        if not bool(item["is_valid_for_judge"]):
            log_warning(
                "Record manifest scartato: "
                f"scene={item['scene_id']}, source_type={item['source_type']}, "
                f"generated={item['generated_image_path']}, notes={item['validation_notes']}"
            )
        items.append(item)
    return items


# ---------------------------------------------------------------------------
# OUTPUT FILES MANIFEST
# ---------------------------------------------------------------------------

def ensure_manifest_output_dir() -> Path:
    """
    Crea la cartella di output manifest per la versione corrente.
    """
    cfg.ensure_judge_output_dirs()
    version_dir = cfg.JUDGE_MANIFEST_ROOT / cfg.JUDGE_MANIFEST_VERSION
    version_dir.mkdir(parents=True, exist_ok=True)
    return version_dir


def write_manifest_jsonl(output_path: Path, items: Sequence[Dict[str, Any]]) -> None:
    """Scrive il manifest in formato JSONL."""
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def write_manifest_json(output_path: Path, items: Sequence[Dict[str, Any]]) -> None:
    """Scrive il manifest in formato JSON compatto."""
    payload = {
        "manifest_version": cfg.JUDGE_MANIFEST_VERSION,
        "runtime_mode": cfg.RUNTIME_MODE,
        "path_mode": cfg.MANIFEST_PATH_MODE,
        "items_count": len(items),
        "items": list(items),
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def write_manifest_csv(output_path: Path, items: Sequence[Dict[str, Any]]) -> None:
    """Scrive il manifest in formato CSV tabellare."""
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_FIELD_ORDER))
        writer.writeheader()
        for item in items:
            writer.writerow(item)


def build_control_report(
    scene_ids: Sequence[str],
    canonical_samples_by_scene: Dict[str, List[Dict[str, Any]]],
    items: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Costruisce un report diagnostico con conteggi per scena e source_type.
    """
    valid_items = [item for item in items if bool(item["is_valid_for_judge"])]
    invalid_items = [item for item in items if not bool(item["is_valid_for_judge"])]

    per_scene_counter = Counter(str(item["scene_id"]) for item in items)
    per_scene_valid_counter = Counter(str(item["scene_id"]) for item in valid_items)
    per_source_counter = Counter(str(item["source_type"]) for item in items)
    per_source_valid_counter = Counter(str(item["source_type"]) for item in valid_items)
    matching_reliability_counter = Counter(str(item.get("matching_reliability")) for item in items)
    matching_reliability_valid_counter = Counter(
        str(item.get("matching_reliability")) for item in valid_items
    )

    canonical_counts = {scene_id: len(canonical_samples_by_scene.get(scene_id, [])) for scene_id in scene_ids}
    runtime_diag = cfg.build_judge_runtime_diagnostics()

    return {
        "manifest_version": cfg.JUDGE_MANIFEST_VERSION,
        "runtime_mode": cfg.RUNTIME_MODE,
        "path_mode": cfg.MANIFEST_PATH_MODE,
        "judge_output_scene_id_effective": cfg.JUDGE_OUTPUT_SCENE_ID_EFFECTIVE,
        "judge_results_root": str(cfg.JUDGE_RESULTS_ROOT),
        "judge_runtime_diagnostics": runtime_diag,
        "active_scenes": list(scene_ids),
        "canonical_samples_per_scene": canonical_counts,
        "canonical_samples_total": sum(canonical_counts.values()),
        "items_total": len(items),
        "items_valid_for_judge": len(valid_items),
        "items_discarded": len(invalid_items),
        "items_per_scene": dict(per_scene_counter),
        "valid_items_per_scene": dict(per_scene_valid_counter),
        "items_per_source_type": dict(per_source_counter),
        "valid_items_per_source_type": dict(per_source_valid_counter),
        "items_per_matching_reliability": dict(matching_reliability_counter),
        "valid_items_per_matching_reliability": dict(matching_reliability_valid_counter),
    }


def write_control_report(output_path: Path, report_data: Dict[str, Any]) -> None:
    """Scrive il report di controllo in formato JSON leggibile."""
    output_path.write_text(
        json.dumps(report_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def get_active_scene_ids_with_debug() -> List[str]:
    """
    Restituisce le scene attive applicando eventuale limite debug.
    """
    scene_ids = cfg.get_active_scene_ids()
    if cfg.DEBUG_MODE:
        scene_ids = scene_ids[: cfg.DEBUG_MAX_SCENES]
        log_info(f"DEBUG_MODE attivo: scene limitate a {scene_ids}")
    return scene_ids


def main() -> None:
    """
    Entry point principale.

    Flusso:
    1) risoluzione scene attive;
    2) raccolta sample canonici;
    3) raccolta candidati multi-sorgente;
    4) matching prudente;
    5) scrittura output manifest e report.
    """
    log_info("Avvio preparazione manifest judge.")
    log_info(f"Project root attiva: {cfg.PROJECT_ROOT}")
    log_info(f"Manifest path mode: {cfg.MANIFEST_PATH_MODE}")
    runtime_diag = cfg.build_judge_runtime_diagnostics()
    log_info(
        "Judge scene context: "
        f"effective_scene={runtime_diag.get('judge_output_scene_id_effective')} | "
        f"active_scenes={runtime_diag.get('active_scene_count')}"
    )
    log_info(f"Judge manifest root: {cfg.JUDGE_MANIFEST_ROOT}")

    scene_ids = get_active_scene_ids_with_debug()
    canonical_samples_by_scene = collect_canonical_samples(scene_ids)

    raw_candidates = collect_source_candidates(scene_ids)
    filtered_candidates = apply_manifest_input_filters(raw_candidates, scene_ids)
    candidates = apply_debug_limits_if_needed(filtered_candidates)

    manifest_items = build_manifest_items(candidates, canonical_samples_by_scene)
    output_dir = ensure_manifest_output_dir()

    jsonl_path = output_dir / "judge_manifest_items.jsonl"
    json_path = output_dir / "judge_manifest_items.json"
    csv_path = output_dir / "judge_manifest_items.csv"
    report_path = output_dir / "judge_manifest_report.json"

    write_manifest_jsonl(jsonl_path, manifest_items)
    write_manifest_json(json_path, manifest_items)
    write_manifest_csv(csv_path, manifest_items)

    report = build_control_report(scene_ids, canonical_samples_by_scene, manifest_items)
    write_control_report(report_path, report)

    log_info("Preparazione manifest completata.")
    log_info(f"Output JSONL: {jsonl_path}")
    log_info(f"Output JSON: {json_path}")
    log_info(f"Output CSV: {csv_path}")
    log_info(f"Output report: {report_path}")
    log_info(
        "Riepilogo finale: "
        f"sample canonici={report['canonical_samples_total']}, "
        f"item validi={report['items_valid_for_judge']}, "
        f"item scartati={report['items_discarded']}"
    )


if __name__ == "__main__":
    main()
